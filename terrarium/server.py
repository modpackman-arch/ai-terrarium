import asyncio
import json
import math
import os
import secrets
import shutil
import sqlite3
import time
from contextlib import asynccontextmanager, closing, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AliasChoices, BaseModel, Field, FiniteFloat, NonNegativeInt, PositiveInt, SecretStr, StrictInt

from . import abilities, analysis, environment, experiments, generations, messages, memory, observer, replay, run_setup, society, workspace
from .experiments import MAX_ROUNDS, MIB, call_cap, hosted_calls, limits_for
from .habitat import HEIGHT, MAX_SIDE, MIN_HEIGHT, MIN_WIDTH, WIDTH, dimensions
from .inference import (
    HOSTED_MODELS, HOSTED_OUTPUT_LIMIT, ContextBudgetError, Inference, action_schema,
    available_models, demo_action, encode, hosted_action, hosted_schema, model_view, prompt_suffix,
)
from .social import update_board
from .storage import MAX_RUN_BYTES, Storage
from .transactions import transaction
from .world import (
    DEFAULT_THINKING_TOKENS, LOCAL_RUN_MODES, MAX_AGENTS, MAX_LOCAL_AGENTS, SYSTEM_PROMPT,
    acknowledge_signals, action_error, add_agent, advance, apply, automatic_context_enabled, choices,
    observe, nearby_destinations, observer_state, remaining_agents, round_agents, send_signal,
    tile_encounters, visible_terrain,
)

STATIC = Path(__file__).with_name("static")
MAX_SIGNALS = 500
Spawn = tuple[StrictInt, StrictInt]
REASONS = {
    "time": "Run time limit reached.",
    "rounds": "Configured round limit reached.",
    "turns": "Turn limit reached.",
    "attempts": "Inference attempt limit reached.",
    "disk": "Storage limit reached.",
    "space": "Low disk space. The 64 MiB free space reserve was reached.",
    "calls": "Hosted call limit reached.",
    "cost": "Estimated cost budget reached.",
    "agents": "All agents reached their individual hosted call caps.",
}


class ModelAccess(BaseModel):
    provider: Literal["openai", "anthropic", "gemini", "xai", "openrouter", "deepseek"]
    api_key: SecretStr

    def key(self):
        key = self.api_key.get_secret_value().strip()
        if not 10 <= len(key) <= 512 or not key.isascii() or any(not 33 <= ord(char) <= 126 for char in key):
            raise HTTPException(422, "Enter a valid API key.")
        return key


class AgentPrompt(BaseModel):
    system_prompt: str | None = None

    def prompt(self):
        if self.system_prompt and self.system_prompt.strip():
            return self.system_prompt
        return SYSTEM_PROMPT


class HostedConfig(ModelAccess, AgentPrompt):
    model: str | None = Field(None, min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:/-]*$")
    budget: int = Field(20, ge=0)

    def model_id(self):
        return self.model or HOSTED_MODELS[self.provider]


class Starter(HostedConfig):
    count: int = Field(1, ge=1, le=MAX_AGENTS)


class LocalStarter(AgentPrompt):
    model: str = Field(min_length=1, max_length=200)
    count: int = Field(1, ge=1, le=MAX_LOCAL_AGENTS)


class MemoryOptions(TypedDict, total=False):
    mode: Literal["disabled", "original", "working", "history", "episodic", "semantic", "full"]
    token_budget: NonNegativeInt
    working_token_budget: NonNegativeInt
    context_window_tokens: PositiveInt
    retrieval_count: NonNegativeInt
    retrieval_token_budget: NonNegativeInt
    retrieval_diversity: FiniteFloat
    consolidation_frequency: NonNegativeInt
    max_working_entries: NonNegativeInt
    max_episodic_entries: NonNegativeInt
    max_semantic_entries: NonNegativeInt
    auto_create: bool
    cognitive_memory: bool
    reflection_interval: NonNegativeInt
    decay_half_life: NonNegativeInt
    use_embeddings: bool
    embedding_backend: Literal["tfidf", "feature_hash", "ollama"]
    embedding_model: str


class Start(BaseModel):
    seed: int = Field(41, ge=0, le=2147483647)
    width: int = Field(WIDTH, ge=MIN_WIDTH, le=MAX_SIDE)
    height: int = Field(HEIGHT, ge=MIN_HEIGHT, le=MAX_SIDE)
    workspace_width: int | None = Field(None, ge=1, le=MAX_SIDE)
    workspace_height: int | None = Field(None, ge=1, le=MAX_SIDE)
    agents: int = Field(MAX_LOCAL_AGENTS, ge=1, le=MAX_LOCAL_AGENTS)
    mode: Literal["demo", "model", "mixed", "api"] = "model"
    reasoning: bool = True
    parallel: bool = True
    local_slots: int = Field(2, ge=1, le=MAX_LOCAL_AGENTS)
    local: list[LocalStarter] = Field(default_factory=list, max_length=MAX_LOCAL_AGENTS)
    hosted: list[Starter] = Field(default_factory=list, max_length=MAX_AGENTS)
    spawns: list[Spawn | None] = Field(default_factory=list, max_length=MAX_AGENTS)
    round_limit: int | None = Field(None, ge=1, le=MAX_ROUNDS)
    limits: experiments.Limits = Field(default_factory=experiments.Limits)
    thinking_tokens: int = Field(DEFAULT_THINKING_TOKENS, ge=64)
    memory_config: MemoryOptions | None = None
    disable_inspect_terrain: bool = False
    spatial_memory: bool = True
    show_wait_count: bool = Field(True, strict=True, validation_alias=AliasChoices("show_wait_count", "wait_feedback"))
    show_tile_count: bool = Field(True, strict=True)
    environment_config: environment.EnvironmentConfig | None = None
    generation_config: generations.GenerationConfig | None = None
    societies: bool = Field(False, strict=True)
    agent_tools: bool = Field(False, strict=True)


class Batch(BaseModel, extra="forbid"):
    setup: Start
    count: StrictInt = Field(1, ge=1, le=100)
    seed_step: StrictInt = Field(1, ge=0, le=2147483647)


class ReconnectBatch(BaseModel, extra="forbid"):
    credentials: dict[str, ModelAccess] = Field(default_factory=dict, max_length=MAX_AGENTS)


class WarmLocal(BaseModel):
    models: list[str] = Field(min_length=1, max_length=MAX_LOCAL_AGENTS)


class Branch(BaseModel, extra="forbid"):
    round_limit: StrictInt | None = Field(None, ge=1, le=MAX_ROUNDS)


class Signal(BaseModel):
    run_id: int
    text: str = Field(min_length=1)
    recipient: str | None = None
    recipients: list[str] | None = Field(None, min_length=1, max_length=MAX_AGENTS)
    thread: str | None = Field(None, min_length=1, max_length=32)
    at_round: int | None = Field(None, ge=2, le=MAX_ROUNDS)


class Guest(HostedConfig):
    run_id: int
    reconnect: str | None = None
    spawn: Spawn | None = None


def event(kind, **details):
    return {"kind": kind, "time": time.time(), **details}


def byte_limit(run):
    return run["limits"]["storage_mib"] * MIB if run.get("limits") else MAX_RUN_BYTES


def end_reason(run, path):
    limits = limits_for(run)
    if run.get("round_limit") is not None and run["round"] > run["round_limit"]:
        return "rounds"
    if run.get("paused_at", time.time()) >= run["deadline"]:
        return "time"
    if run["turns"] >= limits["turns"]:
        return "turns"
    if run["attempts"] >= limits["attempts"]:
        return "attempts"
    if (cap := call_cap(limits)) is not None and hosted_calls(run) >= cap:
        return "calls" if limits.get("hosted_calls") == cap else "cost"
    if run.get("batch") and all(person["provider"] and person["budget"] and person["calls"] >= person["budget"]
                                for person in run["agents"].values()):
        return "agents"
    used = run["log_bytes"] + run.get("replay_bytes", 0)
    if used >= byte_limit(run):
        return "disk"
    if shutil.disk_usage(path.parent).free < experiments.RESERVE:
        return "space"
    return None


async def select_action(inference, keys, run, agent, view, reasoning):
    person = run["agents"][agent]
    system_prompt = person.get("system_prompt", SYSTEM_PROMPT)
    provider = person["provider"]
    if provider:
        return await hosted_action(inference.http, provider, keys[agent], view, reasoning,
                                   person.get("model"), person.get("wire_mode", "structured"), system_prompt=system_prompt)
    if run["mode"] == "demo":
        await asyncio.sleep(0.20)
        return encode(demo_action(view, person, *dimensions(run), agent=agent)), {}
    seed = (run["seed"] + ((run["round"] - 1) * MAX_AGENTS) + int(agent)) % 2147483647
    return await inference.act(view, seed, reasoning, person.get("model"), system_prompt=system_prompt,
                               thinking_tokens=run.get("thinking_tokens", DEFAULT_THINKING_TOKENS),
                               context_tokens=memory.memory_config(run)["context_window_tokens"])


def still_running(store, snapshot):
    run = store.load()
    if run and run["id"] == snapshot["id"] and run["epoch"] == snapshot["epoch"] and run["status"] == "running":
        return run
    return None


def available(person, agent, keys):
    return not person["provider"] or (
        agent in keys and (person["budget"] <= 0 or person["calls"] < person["budget"]) and person.get("retry_at", 0) <= time.time()
    )


def compatibility_mode(provider, exc):
    if exc.response.status_code not in (400, 403, 404, 422):
        return None
    if provider in ("openai", "xai", "deepseek"):
        if exc.response.status_code == 404 or "chat/completions" in exc.response.text.lower():
            return "chat"
    return "plain"


@dataclass
class Decision:
    view: dict = field(default_factory=dict)
    action: object = None
    attempt: int | None = None
    nearby: dict = field(default_factory=dict)
    file_bases: dict = field(default_factory=dict)
    tool_snapshot: dict | None = None
    fault: str | None = None
    status: int | None = None
    offline: bool = False
    key: str | None = field(default=None, repr=False)


def _memory_store(store, run_id: int) -> memory.MemoryStore:
    # Storage initializes the schema once when opening the database.
    return memory.MemoryStore(store.db, run_id)


def log_memory_event(store, run_id: int, agent: str, kind: str, round_num: int | None = None,
                     **details) -> None:
    """Emit a dedicated JSONL lifecycle event for a memory operation.

    Propagate database errors so the worker can roll back and pause.
    Report other failures as events when possible.
    """
    try:
        store.append_event(
            run_id,
            event("memory_" + kind, agent=agent, round=round_num, **details),
        )
    except sqlite3.Error:
        raise
    except Exception:
        try:
            store.append_event(
                run_id,
                event("memory_event_failed", agent=agent, operation=kind, round=round_num,
                      text=f"failed to log memory event {kind}"),
            )
        except sqlite3.Error:
            raise
        except Exception:
            pass


def _recall_view(observation):
    """Keep the inbox intact, but don't search again on read mail or sent copies."""
    if "messages" not in observation:
        return observation
    return {**observation, "messages": [msg for msg in observation["messages"] if msg.get("unread") is not False]}


def _memory_query_text(observation: dict) -> str:
    parts: list[str] = []
    if "location" in observation:
        parts.append(f"location {observation['location'][0]} {observation['location'][1]}")
    if "terrain" in observation:
        parts.append(f"terrain {observation['terrain']}")
    if habitat := observation.get("environment"):
        parts.extend([*habitat["resources"], *habitat["inventory"], habitat.get("structure", "")])
    if "nearby_agents" in observation:
        for na in observation["nearby_agents"]:
            parts.append(f"nearby agent {na.get('id', '?')} at {na['direction']}")
    if "messages" in observation:
        for msg in observation["messages"]:
            parts.append(f"message from {msg.get('from', '?')}: {msg.get('text', '')}")
    if "marks" in observation:
        for mark in observation["marks"]:
            parts.append(f"mark: {mark.get('text', '')}")
    if "memory" in observation:
        for note in observation["memory"]:
            text = note if isinstance(note, str) else note["text"]
            parts.append(f"note: {text}")
    if "signals" in observation:
        for sig in observation["signals"]:
            parts.append(f"signal: {sig.get('text', '')}")
    if "folder" in observation:
        folder = observation["folder"]
        files = folder.get("files", []) if isinstance(folder, dict) else []
        for f in files:
            if isinstance(f, dict):
                parts.append(f"file {f.get('name', '')}: {f.get('text', '')}")
            else:
                parts.append(f"file {f}")
    return " ".join(parts)


def _retrieval_enabled(cfg):
    return (cfg["mode"] not in ("disabled", "original", "history")
            and cfg["retrieval_count"] > 0 and cfg["retrieval_token_budget"] > 0
            and (cfg["mode"] != "working" or cfg["working_token_budget"] > 0))


def _memory_retrieval_policy(mode: str):
    if mode == "working":
        return (memory.WORKING,), False
    if mode == "episodic":
        return (memory.EPISODIC, memory.WORKING), False
    if mode == "semantic":
        return (memory.SEMANTIC, memory.WORKING), True
    return ALL_TYPES_MEM, True


async def _ollama_memory_embeddings(inference, store, snapshot, agent, observation):
    """Return neural vectors when available, otherwise report the local fallback."""
    cfg = memory.memory_config(snapshot)
    if cfg["embedding_backend"] != "ollama":
        return None

    def fallback(reason):
        return {
            "effective_backend": "tfidf",
            "fallback_reason": reason,
            "query": None,
            "memories": {},
        }

    if inference is None:
        return fallback("inference_unavailable")
    if getattr(inference, "engine", None) != "ollama":
        return fallback("engine_mismatch")
    mode = cfg["mode"]
    if not _retrieval_enabled(cfg):
        return fallback("retrieval_mode_disabled")
    person = snapshot["agents"][agent]
    if snapshot["mode"] == "demo" and not person.get("provider"):
        return fallback("demo_agent")
    types, _ = _memory_retrieval_policy(mode)
    query = _memory_query_text(observation)
    mstore = _memory_store(store, snapshot["id"])
    entries = [
        entry for entry in mstore.list_memories(agent)
        if entry.memory_type in types and not entry.archived
    ]
    if not entries:
        return fallback("no_candidates")
    model = cfg["embedding_model"]
    vectors = mstore.cached_neural_embeddings(agent, [e.id for e in entries], model)
    # Discard malformed cached vectors so they cannot silently poison scoring.
    def valid_vector(vector):
        return (
            isinstance(vector, list) and bool(vector)
            and all(type(value) in (int, float) and math.isfinite(value) for value in vector)
        )

    vectors = {
        memory_id: vector for memory_id, vector in vectors.items()
        if valid_vector(vector)
    }
    missing = [e for e in entries if e.id not in vectors]
    inputs = [query, *(entry.content for entry in missing)]
    try:
        generated = await inference.embed(inputs, model)
        if not still_running(store, snapshot):
            return None
        if (
            not isinstance(generated, list)
            or len(generated) != len(inputs)
            or any(not valid_vector(vector) for vector in generated)
            or len({len(vector) for vector in generated}) != 1
        ):
            raise ValueError("Ollama returned invalid memory embedding vectors.")
        query_vector = generated[0]
        new_vectors = {
            entry.id: vector for entry, vector in zip(missing, generated[1:])
        }
        vectors.update(new_vectors)
        if any(len(vector) != len(query_vector) for vector in vectors.values()):
            raise ValueError("Ollama returned memory vectors with inconsistent dimensions.")
        mstore.save_neural_embeddings(agent, model, new_vectors)
        return {
            "effective_backend": "ollama",
            "fallback_reason": None,
            "query": query_vector,
            "memories": vectors,
        }
    except Exception as exc:
        if not still_running(store, snapshot):
            return None
        # Ollama embedding is optional. Record the failure and let retrieval
        # fall back to the configured local feature-hash/TF-IDF index.
        log_memory_event(
            store, snapshot["id"], agent, "embedding_failed",
            round_num=snapshot["round"], model=model,
            text=f"{type(exc).__name__}: {exc}; falling back to local lexical retrieval",
        )
        return fallback("embedding_failed")


def _inject_memories(store, snapshot, agent, observation: dict, neural_embeddings=None):
    """Retrieve relevant memories and inject them into the observation context.

    Returns the retrieved memories (before model_view truncation) so the caller
    can log exactly which memories were retained versus discarded. Returns None
    when automatic retrieval is disabled for this run/mode.
    """
    person = snapshot["agents"][agent]
    # Only model-driven agents use memory; demo agents ignore the view anyway.
    if snapshot["mode"] == "demo" and not person.get("provider"):
        return []
    mem_cfg = memory.memory_config(snapshot)
    mem_mode = mem_cfg["mode"]
    if not _retrieval_enabled(mem_cfg):
        return []
    mstore = _memory_store(store, snapshot["id"])
    query_text = _memory_query_text(observation)
    types, use_semantic = _memory_retrieval_policy(mem_mode)
    requested_backend = mem_cfg["embedding_backend"]
    embedding_status = neural_embeddings or {}
    if requested_backend == "ollama":
        effective_backend = embedding_status.get("effective_backend", "tfidf")
        fallback_reason = embedding_status.get(
            "fallback_reason", "embedding_unavailable"
        )
    else:
        effective_backend = requested_backend
        fallback_reason = None
    try:
        retrieved = mstore.retrieve(
            agent,
            query_text=query_text,
            round=snapshot["round"],
            token_budget=mem_cfg["retrieval_token_budget"],
            max_count=mem_cfg["retrieval_count"],
            use_semantic=use_semantic,
            use_recency=True,
            use_frequency=True,
            use_importance=True,
            types=types,
            diversity_threshold=mem_cfg["retrieval_diversity"],
            use_embeddings=effective_backend == "feature_hash",
            query_embedding=(neural_embeddings or {}).get("query"),
            embedding_vectors=(neural_embeddings or {}).get("memories"),
            type_token_budgets={memory.WORKING: mem_cfg["working_token_budget"]},
            decay_half_life=mem_cfg["decay_half_life"] if memory.cognitive_enabled(mem_cfg) else 0,
        )
    except Exception as exc:  # pragma: no cover - defensive
        # A retrieval failure must never abort a turn. Log it and continue
        # without recalled memories so the agent can still act.
        log_memory_event(
            store, snapshot["id"], agent, "retrieval_failed", round_num=snapshot["round"],
            text=f"Memory retrieval failed: {type(exc).__name__}: {exc}",
        )
        return []
    diagnostics = getattr(mstore, "last_retrieval_diagnostics", [])
    if diagnostics or retrieved:
        log_memory_event(
            store, snapshot["id"], agent, "retrieval_backend",
            round_num=snapshot["round"],
            requested_backend=requested_backend,
            effective_backend=effective_backend,
            fallback=effective_backend != requested_backend,
            fallback_reason=fallback_reason,
            embedding_model=mem_cfg["embedding_model"] if requested_backend == "ollama" else None,
        )
        excluded = []
        for diagnostic in diagnostics:
            reason = diagnostic.get("reason")
            if reason == "selected":
                continue
            item = {
                "memory_id": diagnostic.get("memory_id"),
                "reason": reason or "not_selected",
            }
            if reason in ("max_count", "diversity") and "score" in diagnostic:
                item["score"] = diagnostic["score"]
            if reason == "diversity":
                item["similar_to"] = diagnostic.get("similar_to")
                item["similarity"] = diagnostic.get("similarity")
            if reason in ("token_budget", "type_token_budget"):
                item["token_count"] = diagnostic.get("token_count")
            excluded.append(item)
        log_memory_event(
            store, snapshot["id"], agent, "retrieval_candidates",
            round_num=snapshot["round"],
            candidate_count=len(diagnostics),
            filter_counts=getattr(mstore, "last_retrieval_filter_counts", {}),
            selected=[entry.id for entry, _, _ in retrieved],
            excluded=excluded,
            max_count=mem_cfg["retrieval_count"],
            token_budget=mem_cfg["retrieval_token_budget"],
            diversity_threshold=mem_cfg["retrieval_diversity"],
        )
    if not retrieved:
        return []
    obs_memories = []
    for entry, score, _components in retrieved:
        obs_memories.append({
            "id": entry.id,
            "type": entry.memory_type,
            "content": entry.content,
            "round": entry.round,
            "provenance": entry.provenance,
            "score": round(score, 3),
        })
    observation["recalled_memories"] = obs_memories
    # Return the retrieved entries so the caller can distinguish what the model
    # actually saw after context truncation (retained vs discarded).
    return retrieved


ALL_TYPES_MEM = (memory.WORKING, memory.EPISODIC, memory.SEMANTIC, memory.VOLUNTARY)


def _action_summary(kind, result, person, terrain=None) -> str:
    """Build a meaningful, context-rich description of an action.

    Includes the location, the outcome/result and any environmental change so
    memories are distinguishable instead of hundreds of identical "Did inspect"
    entries. Experimentally neutral: it only describes what the agent did.
    """
    x, y = person["x"], person["y"]
    parts = [f"at [{x},{y}]"]
    if terrain:
        parts.append(f"terrain {terrain}")
    if kind == "move":
        parts.append(f"moved {result.get('direction', '')}")
    elif kind in environment.ACTIONS:
        parts.append(f"{kind} {result.get('material') or result['structure']}")
        parts.append(f"inventory {result['inventory']}")
    elif kind in society.ACTIONS:
        parts.append(kind.replace("_", " "))
        if peer := result.get("to"):
            parts.append(f"with Agent {peer}")
        if result.get("type") == "trade":
            parts.append(f"Agent {result.get('offered_by', result['agent'])} offered {result['give']} for {result['request']}")
        if "store" in result:
            parts.append(f"{result['material']} {result['store']}")
        parts.extend(result[key][:160] for key in ("title", "text") if key in result)
    elif kind == "inspect":
        parts.append("inspected the tile")
        if result.get("workspace_found"):
            parts.append("and discovered the workspace")
        elif result.get("marks"):
            parts.append(f"found {len(result['marks'])} mark(s)")
    elif kind == "meet":
        parts.append(f"met agent {result.get('to', '')} on the same tile")
    elif kind in ("mark", "answer_mark"):
        parts.append(f"left a mark: {result.get('text', '')[:160]}")
    elif result.get("note") and kind in ("remember", "edit_note", "forget_note"):
        # An edited note's old text must not persist in working or episodic recall.
        parts.append(f"{kind} {result['note']}")
    elif kind == "remember":
        parts.append(f"saved a note: {result.get('text', '')[:160]}")
    elif kind in ("direct", "say_nearby", "group_post", "bridge_post", "post_public"):
        target = result.get("to") or result.get("group") or result.get("link", "")
        parts.append(f"sent a message to {target}: {result.get('text', '')[:160]}")
    elif kind in workspace.TOOL_RUNS or kind in workspace.TOOL_HELP:
        parts.append(kind.replace("_", " "))
        parts.extend(result[key] for key in ("file", "revision", "data_key", "input_revision") if key in result)
    elif kind in ("write_file", "append_file", "merge_draft", "make_tool"):
        parts.append(f"worked on file {result.get('file', '')}")
    elif kind in ("create_group", "join_group", "leave_group", "invite"):
        parts.append(f"group action {result.get('group', '')}")
    elif kind in ("propose_work", "volunteer", "request_review", "review_work",
                  "offer_handoff", "accept_handoff", "finish_work"):
        parts.append(f"work task: {result.get('text', '')[:160]}")
    elif kind == "answer_signal":
        parts.append(f"replied to signal: {result.get('quoted', '')[:160]}")
    elif kind == "read_text":
        parts.append(f"read {result.get('ref', '')}")
    else:
        parts.append(kind)
    return " | ".join(parts)


def _record_action_memory(store, run, agent: str, result: dict, person: dict,
                          round_num: int, turn_num: int) -> None:
    """Record memories for an agent's own action, honouring the memory mode.

    Each mode independently selects which memory kinds are accumulated:
      disabled  - nothing
      original  - voluntary notes only (the remember action)
      working   - working-memory scratchpad only
      history   - episodic history + working scratchpad
      episodic  - automatic episodic memory + working scratchpad
      semantic  - semantic discoveries + working scratchpad
      full      - all memory kinds

    Automatic recording honours ``auto_create``. Repetitive automatic memories
    are deduplicated (first occurrence preserved, latest occurrence advanced,
    occurrence count incremented). Significant discoveries are also recorded as
    semantic memories. A bounded working-memory entry is kept for the current
    turn and the working-entry cap is enforced without touching the historical
    archive.
    """
    mem_cfg = memory.memory_config(run)
    if not mem_cfg["auto_create"]:
        return
    mode = mem_cfg["mode"]
    if mode == "disabled":
        return

    mstore = _memory_store(store, run["id"])
    kind = result["kind"]
    x, y = person["x"], person["y"]
    terrain = visible_terrain(run, person)

    content = _action_summary(kind, result, person, terrain=terrain)

    contact_marker = result.get("contact")
    contact_value = (
        contact_marker if isinstance(contact_marker, str)
        else result.get("to") if contact_marker is True
        else None
    )
    contact_id = (
        contact_value
        if isinstance(contact_value, str) and contact_value in run["agents"] and contact_value != agent
        else None
    )
    # `contact` is a Boolean event flag for some actions and `to` carries the
    # actual agent ID. Store only validated identifiers; group/reference IDs
    # are not agent metadata.
    involved = []
    for candidate in (result.get("to"), contact_id):
        if (
            isinstance(candidate, str) and candidate in run["agents"]
            and candidate != agent and candidate not in involved
        ):
            involved.append(candidate)

    provenance = memory.OBSERVATION
    importance = 0.0
    if kind in ("meet", "remember", "inspect", "write_file", "make_tool"):
        importance = 0.5
    if contact_id:
        importance = max(importance, 0.8)

    record_voluntary = kind in ("remember", "edit_note") and mode in ("original", "full")
    record_episodic = mode in ("history", "episodic", "full")
    record_working = mode in ("working", "history", "episodic", "semantic", "full")
    record_semantic = mode in ("semantic", "full")

    # --- Voluntary (remember) memory: the agent chose to preserve this. ---
    if record_voluntary:
        entry = mstore.add(
            agent_id=agent, memory_type=memory.VOLUNTARY, content=result.get("text", ""),
            round=round_num, turn=turn_num, provenance=memory.ASSUMPTION if result.get("note") else memory.OBSERVATION,
            importance=0.7, location_x=x, location_y=y, involved_agents=[],
            event_ref=result.get("note") or result.get("ref"),
        )
        log_memory_event(store, run["id"], agent, "created", round_num=round_num,
                         memory_id=entry.id, type=memory.VOLUNTARY, content=entry.content)

    # --- Episodic memory, deduplicated against identical entries. ---
    if record_episodic:
        duplicate = mstore.find_recent_duplicate(
            agent, memory.EPISODIC, content, x, y,
        )
        if duplicate is not None:
            mstore.increment_occurrence(
                duplicate.id, round=round_num, turn=turn_num,
                event_ref=result.get("ref"),
            )
            log_memory_event(store, run["id"], agent, "deduplicated", round_num=round_num,
                             memory_id=duplicate.id,
                             occurrence_count=duplicate.occurrence_count + 1,
                             content=duplicate.content)
        else:
            entry = mstore.add(
                agent_id=agent, memory_type=memory.EPISODIC, content=content,
                round=round_num, turn=turn_num, provenance=provenance,
                importance=importance, location_x=x, location_y=y,
                involved_agents=involved, event_ref=result.get("ref"),
            )
            log_memory_event(store, run["id"], agent, "created", round_num=round_num,
                             memory_id=entry.id, type=memory.EPISODIC, content=entry.content,
                             importance=entry.importance)

    # --- Working memory: a bounded entry for the current turn. ---
    if record_working:
        working_entry = mstore.add(
            agent_id=agent, memory_type=memory.WORKING, content=content,
            round=round_num, turn=turn_num, provenance=provenance,
            importance=importance, location_x=x, location_y=y,
            involved_agents=involved, event_ref=result.get("ref"),
        )
        log_memory_event(store, run["id"], agent, "created", round_num=round_num,
                         memory_id=working_entry.id, type=memory.WORKING,
                         content=working_entry.content)
        # Enforce the working-memory entry cap without destroying the historical
        # (episodic/semantic) archive.
        max_working = mem_cfg["max_working_entries"]
        if max_working and max_working > 0:
            working = mstore.list_memories(
                agent, memory_type=memory.WORKING,
                order_by="round ASC, turn ASC, id ASC",
            )
            while len(working) > max_working:
                oldest = working.pop(0)
                if mstore.delete(oldest.id):
                    log_memory_event(store, run["id"], agent, "deleted", round_num=round_num,
                                     memory_id=oldest.id, type=memory.WORKING,
                                     reason="working_entry_cap")

    # --- Semantic memories for significant, generalisable discoveries. ---
    if record_semantic:
        created_semantic = memory.record_discovery_semantics(
            mstore, agent,
            round=round_num, turn=turn_num,
            location_x=x, location_y=y,
            involved_agents=involved or None,
            workspace_found=bool(result.get("workspace_found")),
            new_contact=contact_id,
        )
        for entry in created_semantic:
            log_memory_event(store, run["id"], agent, "created", round_num=round_num,
                             memory_id=entry.id, type=memory.SEMANTIC, content=entry.content)


async def select_turn(store, inference, path, keys, snapshot, agent, local_slots):
    if snapshot["agents"][agent]["provider"]:
        return await request_turn(store, inference, path, keys, snapshot, agent)
    async with local_slots:
        return await request_turn(store, inference, path, keys, snapshot, agent)


def record_response(store, run_id, started, identity, **details):
    duration = round((time.monotonic() - started) * 1000)
    store.append_event(run_id, event("model_response", **identity, duration_ms=duration, **details))


def spatial_recall_enabled(run, config):
    return bool(run.get("spatial_memory") and config["auto_create"] and config["mode"] not in ("disabled", "original"))


def _record_recall(store, snapshot, agent, retrieved, retrieved_before, view, mem_cfg):
    retained_ids = {m["id"] for m in view.get("recalled_memories", [])}
    discarded_ids = [mid for mid in retrieved_before if mid not in retained_ids]
    retained_retrievals = [
        item for item in retrieved if item[0].id in retained_ids
    ]
    if retained_retrievals:
        mstore = _memory_store(store, snapshot["id"])
        tokens_used = sum(entry.token_count for entry, _, _ in retained_retrievals)
        try:
            mstore.record_retrieval(
                agent, snapshot["round"], None, retained_retrievals,
                mem_cfg["retrieval_token_budget"], tokens_used,
            )
        except sqlite3.Error:
            raise
        except Exception as exc:
            log_memory_event(
                store, snapshot["id"], agent, "retrieval_record_failed",
                round_num=snapshot["round"],
                text=f"{type(exc).__name__}: {exc}",
            )
    log_memory_event(
        store, snapshot["id"], agent, "retrieved", round_num=snapshot["round"],
        retrieved=retrieved_before, retained=sorted(retained_ids, key=str), discarded=discarded_ids,
    )


async def request_turn(store, inference, path, keys, snapshot, agent):
    person = snapshot["agents"][agent]
    if not available(person, agent, keys):
        return Decision(offline=True)
    system_prompt = person.get("system_prompt", SYSTEM_PROMPT)
    options = choices(snapshot, agent)
    observation = observe(snapshot, agent, options)
    if gained := abilities.unlocked(person, options):
        observation["new_abilities"] = {
            action: {"what": observation["action_help"].pop(action), "why": reason}
            for action, reason in gained.items()
        }
    mem_cfg = memory.memory_config(snapshot)
    agent_model = person.get("model")
    reasoning = (snapshot["reasoning"] and snapshot["mode"] != "demo"
                 and (person["provider"] is not None or agent_model not in snapshot.get("local_no_thinking", [])))
    age_inbox = automatic_context_enabled(snapshot, person)
    recall_view = _recall_view(observation) if age_inbox else observation
    neural_embeddings = await _ollama_memory_embeddings(inference, store, snapshot, agent, recall_view)
    if mem_cfg["embedding_backend"] == "ollama" and not still_running(store, snapshot):
        return None
    retrieved = _inject_memories(
        store, snapshot, agent, recall_view, neural_embeddings=neural_embeddings
    ) or []
    if "recalled_memories" in recall_view:
        observation["recalled_memories"] = recall_view["recalled_memories"]
    if spatial_recall_enabled(snapshot, mem_cfg):
        atlas = store.spatial_memory(snapshot["id"], agent)
        if geography := atlas.context(observation["location"]):
            observation["spatial_memory"] = geography
    if memory.cognitive_enabled(mem_cfg) and _retrieval_enabled(mem_cfg) and snapshot["mode"] != "demo":
        history = store.cognitive_memory(snapshot["id"], agent, mem_cfg)
        if candidates := history.recall(snapshot["round"], recall_view):
            observation.setdefault("recalled_memories", []).extend(candidates[:mem_cfg["retrieval_count"]])
    retrieved_before = [m["id"] for m in observation.get("recalled_memories", [])]
    schema = hosted_schema(options) if person["provider"] else action_schema(options)
    output_reserve = HOSTED_OUTPUT_LIMIT if person["provider"] else 192
    reasoning_reserve = (
        snapshot.get("thinking_tokens", DEFAULT_THINKING_TOKENS)
        if reasoning and not person["provider"] else 0
    )
    try:
        view = model_view(
            observation,
            system_prompt,
            memory_budget=mem_cfg["retrieval_token_budget"],
            memory_count=mem_cfg["retrieval_count"],
            total_context_tokens=mem_cfg["context_window_tokens"],
            schema_tokens=memory.estimate_tokens(encode(schema)),
            output_tokens=output_reserve,
            reasoning_tokens=reasoning_reserve,
        )
    except ContextBudgetError as exc:
        log_memory_event(
            store, snapshot["id"], agent, "context_budget_failed",
            round_num=snapshot["round"], text=str(exc),
        )
        return Decision(fault=f"Model context budget is too small ({exc}).")
    for attempt in range(2):
        run = still_running(store, snapshot)
        if not run or end_reason(run, path):
            return None
        person = run["agents"][agent]
        provider = person["provider"]
        if not available(person, agent, keys):
            return Decision(offline=True)
        key = keys.get(agent) if provider else None
        run["attempts"] += 1
        if provider:
            person["calls"] += 1
        identity = {"agent": agent, "round": run["round"], "attempt": run["attempts"]}
        acknowledge_signals(run, agent, view, identity["attempt"])
        messages.acknowledge(person, view, track_age=age_inbox)
        events = []
        if attempt == 0:
            seen = set(person.get("seen_actions", []))
            unlocked = [{"action": action, **notice}
                        for action, notice in view.get("new_abilities", {}).items() if action not in seen]
            if unlocked:
                events.append(event("ability_unlocked", **identity, abilities=unlocked))
            person["seen_actions"] = sorted(seen | view["actions"].keys())
        wire_mode = person.get("wire_mode", "structured") if provider else None
        output_schema = None
        if wire_mode == "structured":
            output_schema = hosted_schema(view["actions"])
        elif not provider and run["mode"] != "demo":
            output_schema = action_schema(view["actions"])
        events.append(event("observation", **identity,
                            system=system_prompt, view=view, reasoning_requested=reasoning, provider=provider,
                            model=person.get("model"), mode=wire_mode, output_schema=output_schema,
                            prompt_suffix=prompt_suffix(provider, wire_mode)))
        # Count retained memories only when their observation is actually saved.
        with transaction(store.db):
            if attempt == 0 and retrieved_before:
                _record_recall(store, snapshot, agent, retrieved, retrieved_before, view, mem_cfg)
            store.save_many(run, events)
        start = time.monotonic()
        try:
            raw, stats = await select_action(inference, {agent: key} if provider else {}, run, agent, view, reasoning)
            # A provider can return non-text content or malformed Unicode even
            # when the HTTP envelope parses. Keep invalid text out of SQLite.
            if not isinstance(raw, str):
                raise ValueError("Expected model output text.")
            raw.encode("utf-8")
            encode(stats).encode("utf-8")
        except asyncio.CancelledError:
            record_response(store, run["id"], start, identity, outcome="cancelled")
            raise
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            fault = f"Model endpoint returned HTTP {status}."
            record_response(store, run["id"], start, identity, outcome="failed", text=fault, http_status=status)
            recovery = compatibility_mode(provider, exc) if provider and person.get("wire_mode", "structured") == "structured" else None
            current = still_running(store, snapshot)
            if not current:
                return None
            if end_reason(current, path):
                return Decision(fault=fault, attempt=identity["attempt"], status=status, key=key)
            if not provider and reasoning and status == 400 and "think" in exc.response.text.lower():
                models = current.setdefault("local_no_thinking", [])
                if agent_model not in models:
                    models.append(agent_model)
                store.save(current, event("reasoning_unavailable", **identity, model=agent_model,
                                          text="This local model rejected thinking mode. Retrying its action."))
                reasoning = False
                continue
            if recovery and (person["budget"] <= 0 or current["agents"][agent]["calls"] < person["budget"]) and keys.get(agent) == key:
                current["agents"][agent]["wire_mode"] = recovery
                store.save(current, event("compatibility", **identity, text="Retrying this model with a compatible request format."))
                reasoning = False
                continue
            return Decision(fault=fault, attempt=identity["attempt"], status=status, key=key)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, IndexError, RecursionError, AttributeError) as exc:
            fault = f"Model request failed ({type(exc).__name__})."
            record_response(store, run["id"], start, identity, outcome="failed", text=fault)
            return Decision(fault=fault, attempt=identity["attempt"], key=key)

        record_response(store, run["id"], start, identity, outcome="returned", output_json=raw, **stats)
        if not (current := still_running(store, snapshot)):
            return None
        try:
            body = raw.strip()
            if body.startswith("```") and body.endswith("```") and "\n" in body:
                body = body.split("\n", 1)[1][:-3].strip()
            action = json.loads(body)
        except (AttributeError, TypeError, ValueError, RecursionError):
            action = None
        if provider and isinstance(action, dict):
            action = {name: value for name, value in action.items() if value is not None}
        can_retry = not provider or (provider == "deepseek" and keys.get(agent) == key
                                     and available(current["agents"][agent], agent, keys))
        if (reasoning and can_retry and attempt == 0 and action_error(view["actions"], action)
                and not end_reason(current, path)):
            store.save(current, event("reasoning_attempt", **identity,
                                      text="No valid action in the thinking pass. Retrying for an action."))
            reasoning = False
            continue
        return Decision(view=view, action=action, attempt=identity["attempt"], key=key,
                        nearby=nearby_destinations(snapshot, agent), file_bases=workspace.heads(snapshot),
                        tool_snapshot=workspace.tool_snapshot(snapshot, agent))
    return None


def commit_turn(store, run, keys, agent, decision):
    person = run["agents"][agent]
    if decision.offline:
        result = event("skipped", agent=agent, text="Agent has no active model access.")
    elif decision.fault:
        if person["provider"] and keys.get(agent) == decision.key:
            if decision.status == 429:
                person["retry_at"] = time.time() + 30
            else:
                keys.pop(agent, None)
        result = event("error", agent=agent, text=decision.fault)
    else:
        error = action_error(decision.view["actions"], decision.action)
        valid_when_observed = not error
        if valid_when_observed and decision.action["action"] not in workspace.TOOL_HELP and decision.action["action"] not in {
            "say_nearby", "reply_message", "write_file", "append_file", "read_revision", "comment_revision", "merge_draft",
        }:
            error = action_error(choices(run, agent), decision.action)
        result = (event("invalid", agent=agent, text=error) if error else
                  event(**apply(run, agent, decision.action, secrets.token_hex(5), nearby=decision.nearby,
                                file_bases=decision.file_bases, tool_snapshot=decision.tool_snapshot)))
        chosen = decision.action.get("action") if isinstance(decision.action, dict) else None
        if (result["kind"] == "invalid" and run.get("environment")
                and isinstance(chosen, str) and chosen in environment.ACTIONS):
            result["requested"] = chosen
            if valid_when_observed:
                result["text"] = f"Could not {chosen}. Materials, capacity or site unavailable."
            messages.receipt(run, agent, result["text"])
        if (result["kind"] == "invalid" and run.get("society")
                and isinstance(chosen, str) and chosen in society.ACTIONS):
            result["requested"] = chosen
            if valid_when_observed and error:
                result["text"] = f"Could not {chosen.replace('_', ' ')}. Conditions changed."
            messages.receipt(run, agent, result["text"])
        if (result["kind"] == "invalid" and isinstance(chosen, str) and chosen in decision.view["actions"]
                and chosen in messages.MESSAGE_ACTIONS | {"invite", "invite_group", "answer_signal"}):
            messages.receipt(run, agent, result["text"])
        if change := update_board(run):
            result["board_change"] = change
    # Capture the round/turn in which this action occurred before advance()
    # potentially rolls the round over.
    round_num = run["round"]
    turn_num = run["turns"] + 1
    change = advance(run, agent, result["kind"])
    if decision.attempt is not None:
        result["attempt"] = decision.attempt
    # Retiring an old note is part of the action itself. Even a failure in
    # optional summary generation must not put the old version back into recall.
    kind = result["kind"]
    retired = result.get("note") if kind in ("edit_note", "forget_note") else result.get("retired_note")
    if retired:
        for mid in _memory_store(store, run["id"]).archive_note(agent, retired):
            log_memory_event(store, run["id"], agent, "archived", round_num=round_num,
                             memory_id=mid, type=memory.VOLUNTARY, reason=kind, note=retired)

    if not decision.offline and not decision.fault and result["kind"] not in ("invalid", "error", "skipped", "wait"):
        try:
            with transaction(store.db):
                _record_action_memory(store, run, agent, result, person, round_num, turn_num)
        except sqlite3.Error:
            raise
        except Exception as exc:
            log_memory_event(store, run["id"], agent, "recording_failed", round_num=round_num,
                             action=result["kind"], text=f"{type(exc).__name__}: {exc}")
    return {**result, "turn": run["turns"]}, change


def encounter_events(run):
    events = [event(turn=run["turns"], **meeting) for meeting in tile_encounters(run)]
    if events and (change := update_board(run)):
        events[-1]["board_change"] = change
    return events


def due_signals(run):
    if run["cursor"] != 0:
        return []
    pending = run.get("scheduled_signals", {})
    due = sorted((item for item in pending.values() if item["round"] <= run["round"]),
                 key=lambda item: item["round"])
    events = []
    for item in due:
        delivered = send_signal(run, item["text"], item["ref"], item["recipients"], item["thread"])
        events.append(event(**delivered, scheduled_round=item["round"]))
        del pending[item["ref"]]
    return events


async def take_round(store, inference, path, keys, snapshot, agents):
    limits = limits_for(snapshot)
    agents = agents[:max(0, limits["turns"] - snapshot["turns"])]
    if not agents or end_reason(snapshot, path):
        return
    # Record the new roster and deliveries in one checkpoint. An interrupted
    # first turn then resumes with exactly the same identities and order.
    successors, changes = generations.transition(snapshot)
    start_events = [event(**change, turn=snapshot["turns"], round=snapshot["round"]) for change in changes]
    start_events.extend(encounter_events(snapshot))
    start_events.extend(due_signals(snapshot))
    if start_events:
        store.save_many(snapshot, start_events)
    if successors:
        agents = [successors.get(a, a) for a in agents]
        for old, new in successors.items():
            if old in keys:
                keys[new] = keys.pop(old)
    local_slots = asyncio.Semaphore(snapshot.get("local_slots", 1))
    # Each decision can need two requests. If the budget could run out in
    # this round, reserve in seeded order so a slow agent cannot leave a gap
    # ahead of already paid decisions. Everyone still sees the same snapshot.
    cap = call_cap(limits)
    hosted = sum(bool(snapshot["agents"][a]["provider"]) for a in agents)
    if (limits["attempts"] - snapshot["attempts"] < 2 * len(agents)
            or cap is not None and cap - hosted_calls(snapshot) <= 2 * hosted):
        decisions = []
        for agent in agents:
            decision = await select_turn(store, inference, path, keys, snapshot, agent, local_slots)
            if decision is None:
                break
            decisions.append(decision)
    else:
        tasks = [asyncio.create_task(select_turn(store, inference, path, keys, snapshot, agent, local_slots))
                 for agent in agents]
        try:
            decisions = await asyncio.gather(*tasks)
        except sqlite3.Error:
            # gather propagates the first error while leaving sibling requests
            # running. Stop them before recovery can pause or resume the run.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    run = still_running(store, snapshot)
    if not run or time.time() >= run["deadline"]:
        return
    # Attempts are durable before inference. The resulting actions, memory
    # mutations, queue progress and replay frame must then settle together.
    pending_keys = keys.copy()
    with transaction(store.db):
        _settle_turns(store, run, pending_keys, path, agents, decisions)
    keys.clear()
    keys.update(pending_keys)
    if run["errors"] and run["status"] == "running":
        await asyncio.sleep(1)


def _settle_turns(store, run, keys, path, agents, decisions):
    results = []
    local_results = []
    for agent, decision in zip(agents, decisions):
        if decision is None:
            break
        result, change = commit_turn(store, run, keys, agent, decision)
        results.append(result)
        if change:
            results.append(event("environment_change", **change))
        if not run["agents"][agent]["provider"]:
            local_results.append(decision)
    if not results:
        return
    # Resolve movement encounters from the settled round, independent of commit order.
    results.extend(encounter_events(run))
    if limit := end_reason(run, path):
        keys.clear()
        run.update(status="finished", reason=REASONS[limit])
        results.append(event("finished", text=run["reason"]))
    elif local_results:
        failed = all(result.fault for result in local_results)
        run["errors"] = run["errors"] + 1 if failed else 0
        if run["errors"] >= 2:
            run.update(status="paused", reason="Local inference failed twice. Check the model server, then resume.")
            results.append(event("paused", text=run["reason"]))
    # advance() has already moved the cursor past the last committed action.
    round_num = run["round"] - 1 if run["cursor"] == 0 else run["round"]
    try:
        with transaction(store.db):
            _maintain_memories(store, run, round_num)
    except sqlite3.Error:
        raise
    except Exception as exc:
        store.append_event(
            run["id"],
            event("memory_consolidation_failed", round=round_num,
                  text=f"{type(exc).__name__}: {exc}"),
        )
    # Capture the memory changes for this batch before the checkpoint closes.
    store.save_many(run, results)


def _maintain_memories(store, run, round_num):
    """Check caps every batch, consolidating periodically only on completed rounds."""
    mem_cfg = memory.memory_config(run)
    if mem_cfg["mode"] in ("history", "episodic", "semantic", "full"):
        mstore = _memory_store(store, run["id"])
        freq = mem_cfg["consolidation_frequency"]
        due = freq > 0 and run["cursor"] == 0 and round_num % freq == 0
        for agent in run["agents"]:
            summaries = []
            if due and mem_cfg["mode"] in ("history", "episodic", "full"):
                summaries = mstore.consolidate(agent)
            if summaries:
                log_memory_event(store, run["id"], agent, "consolidated", round_num=round_num,
                                 summaries=len(summaries))
            # Count every active episodic item, including summaries.
            # Consolidation archives originals rather than deleting them,
            # so this bounds retrieval without destroying the event archive.
            if (mem_cfg["mode"] in ("history", "episodic", "full")
                    and mem_cfg["max_episodic_entries"] > 0):
                cap = mem_cfg["max_episodic_entries"]
                active = mstore.list_memories(
                    agent, memory_type=memory.EPISODIC, include_summaries=True,
                    order_by="round ASC, turn ASC, id ASC",
                )
                while len(active) > cap:
                    before = len(active)
                    summaries = mstore.consolidate(
                        agent, max_rounds_back=0, max_summaries=5
                    )
                    if summaries:
                        log_memory_event(
                            store, run["id"], agent, "consolidated",
                            round_num=round_num, summaries=len(summaries),
                            reason="episodic_cap",
                        )
                    active = mstore.list_memories(
                        agent, memory_type=memory.EPISODIC, include_summaries=True,
                        order_by="round ASC, turn ASC, id ASC",
                    )
                    if len(active) >= before:
                        # If the active pool consists mostly of summaries
                        # (or a large number of sparse clusters), archive
                        # the oldest excess summaries. Their source_ref
                        # retains their original provenance chain.
                        excess = len(active) - cap
                        candidates = [item for item in active if item.is_summary]
                        if not candidates:
                            candidates = active
                        for item in candidates[:excess]:
                            mstore.db.execute(
                                "UPDATE agent_memories SET archived=1 WHERE id=?",
                                (item.id,),
                            )
                            log_memory_event(
                                store, run["id"], agent, "archived",
                                round_num=round_num, memory_id=item.id,
                                type=memory.EPISODIC, reason="episodic_cap",
                            )
                        active = mstore.list_memories(
                            agent, memory_type=memory.EPISODIC,
                            include_summaries=True,
                            order_by="round ASC, turn ASC, id ASC",
                        )
                        if len(active) >= before:
                            break
            # Enforce the semantic entry limit similarly.
            if (mem_cfg["mode"] in ("semantic", "full")
                    and mem_cfg["max_semantic_entries"] > 0):
                cap = mem_cfg["max_semantic_entries"]
                semantic = mstore.list_memories(agent, memory_type=memory.SEMANTIC,
                                                order_by="round ASC, turn ASC, id ASC")
                if len(semantic) > cap:
                    # Replacing k active records with one summary reduces
                    # the active count by k-1. Include one beyond the
                    # excess to ensure the resulting count is <= cap.
                    oldest = semantic[:min(len(semantic), len(semantic) - cap + 1)]
                    text = " | ".join(f"Round {e.round}: {e.content}" for e in oldest)
                    involved = sorted({a for e in oldest for a in e.involved_agents})
                    source_ids = []
                    for entry in oldest:
                        try:
                            refs = json.loads(entry.source_ref) if entry.source_ref else [entry.id]
                        except (ValueError, TypeError):
                            refs = [entry.id]
                        source_ids.extend(refs)
                    summary = mstore.add(
                        agent_id=agent, memory_type=memory.SEMANTIC, content=text[:2000],
                        round=max((e.round for e in oldest), default=round_num),
                        turn=None, provenance=memory.SUMMARY,
                        involved_agents=involved, is_summary=True,
                        source_ref=json.dumps(list(dict.fromkeys(source_ids))),
                    )
                    log_memory_event(store, run["id"], agent, "consolidated", round_num=round_num,
                                     summaries=1, reason="semantic_cap", memory_id=summary.id)
                    # Archive the originals instead of destroying them so the
                    # provenance chain stays intact.
                    for e in oldest:
                        mstore.db.execute(
                            "UPDATE agent_memories SET archived=1 WHERE id=?",
                            (e.id,),
                        )
                        log_memory_event(store, run["id"], agent, "archived", round_num=round_num,
                                         memory_id=e.id, type=memory.SEMANTIC,
                                         reason="semantic_cap")


async def _pause_after_write_failure(store, snapshot):
    """Retry only the pause if storage is still unavailable. Never reissue inference."""
    while True:
        try:
            run = still_running(store, snapshot)
            if not run:
                return
            run.update(status="paused", epoch=run["epoch"] + 1,
                       reason="Could not save the turn. Check storage before resuming. Recorded attempts still count.")
            store.save(run, event("paused", text=run["reason"]))
            return
        except sqlite3.Error:
            await asyncio.sleep(1)


async def simulate(store, inference, path, keys):
    while True:
        run = store.load()
        if store.queue and (not run or run["status"] == "finished"):
            if run and (batch := run.get("batch")) and batch["position"] == batch["total"]:
                store.queue.credentials.pop(batch["id"], None)
            if store.queue.launch(path, keys):
                continue
        if not run or run["status"] != "running":
            await asyncio.sleep(0.15)
            continue
        if limit := end_reason(run, path):
            keys.clear()
            run.update(status="finished", reason=REASONS[limit])
            store.save(run, event("finished", text=run["reason"]))
            continue
        agents = remaining_agents(run)
        if not any(available(run["agents"][agent], agent, keys) for agent in run["agents"]):
            if any(agent in keys and (person["budget"] <= 0 or person["calls"] < person["budget"]) for agent, person in run["agents"].items()):
                await asyncio.sleep(0.5)
                continue
            run.update(status="paused", reason="No agents have active model access. Reconnect or add an agent to continue.")
            store.save(run, event("paused", text=run["reason"]))
            continue
        try:
            await take_round(store, inference, path, keys, run, agents if run.get("parallel") else agents[:1])
        except sqlite3.Error:
            await _pause_after_write_failure(store, run)
        await asyncio.sleep(0)


def app_for(path, engine="ollama", port=11434, model="qwen3.5:9b", *, local_defaults=None):
    path = Path(path)
    keys = {}
    build = run_setup.build_info()
    warming = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.store = Storage(path)
        app.state.store.queue = experiments.Queue(app.state.store, engine, build)
        app.state.store.queue.recover(app.state.store.load())
        async with httpx.AsyncClient(timeout=httpx.Timeout(55, connect=3), trust_env=False) as http:
            app.state.inference = Inference(http, engine, port, model)
            task = asyncio.create_task(simulate(app.state.store, app.state.inference, path, keys))
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                keys.clear()
                app.state.store.queue.credentials.clear()
                app.state.store.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(RequestValidationError)
    async def bad_input(request, exc):
        return JSONResponse({"detail": "Check the supplied fields and try again."}, status_code=422)

    @app.middleware("http")
    async def local_controls(request: Request, call_next):
        host = request.url.hostname
        origin = request.headers.get("origin")
        if host not in ("127.0.0.1", "localhost"):
            return JSONResponse({"detail": "Use the local console."}, status_code=403)
        if origin and origin != f"http://{request.headers.get('host')}":
            return JSONResponse({"detail": "Open the local console to use its controls."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; style-src 'self' 'unsafe-inline'"
        return response

    def storage():
        return app.state.store

    def active_run(run_id):
        run = storage().load()
        if not run or run["id"] != run_id:
            raise HTTPException(409, "This run is no longer active.")
        return run

    def editable_run(run_id):
        run = active_run(run_id)
        if run["status"] not in ("running", "paused") or run.get("paused_at", time.time()) >= run["deadline"]:
            raise HTTPException(409, "This run is closed.")
        return run

    def public_view(run, *, historical=False):
        state = observer_state(run)
        arrived = set(round_agents(run)) if run else set()
        for agent in state["agents"]:
            agent["entered"] = agent["id"] in arrived
            if agent["provider"] and not historical:
                agent["connected"] = agent["id"] in keys and (agent["budget"] <= 0 or agent["calls"] < agent["budget"])
        return state

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    async def state():
        run = storage().load()
        return {
            "state": public_view(run), "model": model, "engine": engine, "providers": HOSTED_MODELS,
            **({"local_defaults": local_defaults} if local_defaults else {}),
            "events": storage().events(run["id"], last=True, limit=100) if run else [],
        }

    def require_idle():
        previous = storage().load()
        if previous and previous["status"] in ("running", "paused"):
            raise HTTPException(409, "End the current run before starting another.")
        if storage().queue.head():
            raise HTTPException(409, "The experiment queue is occupied. Add a batch or finish the queue first.")
        if warming.locked():
            raise HTTPException(409, "Wait for the local model warm-up to finish.")

    @app.get("/api/runs/{run_id}/replay")
    async def timeline(run_id: int):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        return {"frames": replay.timeline(storage().db, run_id), "branch": run.get("branch"),
                "bytes": run["replay_bytes"]}

    def checkpoint(run_id, frame):
        try:
            return replay.restore(storage().db, run_id, frame)
        except (LookupError, OverflowError):
            raise HTTPException(404, "Checkpoint unavailable for this run.") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/api/runs/{run_id}/replay/{frame}")
    async def play_frame(run_id: int, frame: int):
        run, events = checkpoint(run_id, frame)
        return {"state": public_view(run, historical=True), "events": events}

    @app.post("/api/runs/{run_id}/replay/{frame}/branch")
    async def branch_run(run_id: int, frame: int, data: Branch):
        require_idle()
        run, events = checkpoint(run_id, frame)
        if "round_limit" in data.model_fields_set:
            run["round_limit"] = data.round_limit
        if run.get("round_limit") is not None and run["round_limit"] < run["round"]:
            raise HTTPException(422, f"Choose round {run['round']} or later for the branch.")
        now = time.time()
        source = {"run_id": run_id, "frame": frame, "seq": events[-1]["seq"], "turns": run["turns"]}
        for field_name in ("batch", "paused_at", "saved_at"):
            run.pop(field_name, None)
        run.update(branch=source, started=now, deadline=now + limits_for(run)["minutes"] * 60, epoch=0, errors=0,
                   status="paused", reason=f"Branched from run {run_id} at turn {run['turns']}. Resume when ready.")
        for person in run["agents"].values():
            person.pop("retry_at", None)
        # The new run has its own checkpoints, log and memory rows. Reserve
        # space for the copied history before entering the write transaction.
        required = run["log_bytes"] + run["replay_bytes"] + 64 * 1024 * 1024
        run["replay_bytes"] = 0
        if limit := end_reason(run, path):
            raise HTTPException(409, REASONS[limit])
        if shutil.disk_usage(path.parent).free < required:
            raise HTTPException(409, "Insufficient space to copy this run.")
        try:
            storage().branch(run, event("branched", source=source, text=run["reason"],
                                        round_limit=run.get("round_limit"), build=build),
                             byte_limit=byte_limit(run))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        keys.clear()
        return public_view(run)

    async def prepare(data: Start):
        has_local = data.mode in LOCAL_RUN_MODES
        local_configs = []
        if has_local:
            local_configs = [(entry.model.strip(), entry.prompt()) for entry in data.local for _ in range(entry.count)]
        if data.mode == "model" and not local_configs:
            local_configs = [(model, SYSTEM_PROMPT)] * data.agents
        local_models = [name for name, _ in local_configs]
        if len(local_models) > MAX_LOCAL_AGENTS or any(not name or not name.isprintable() for name in local_models):
            raise HTTPException(422, f"Choose valid model names and up to {MAX_LOCAL_AGENTS} local agents.")

        hosted = data.hosted if data.mode in ("mixed", "api") else []
        if data.mode == "mixed" and (not local_configs or not hosted):
            raise HTTPException(422, "Choose at least one local agent and one hosted agent for a mixed run.")
        if data.mode == "api" and not hosted:
            raise HTTPException(422, f"Start an API-only run with between 1 and {MAX_AGENTS} agents.")
        count = data.agents if data.mode == "demo" else len(local_configs) + sum(entry.count for entry in hosted)
        if count > MAX_AGENTS:
            raise HTTPException(422, f"Choose up to {MAX_AGENTS} agents total.")
        if engine == "llama" and len(set(local_models)) > 1:
            catalog = await local_catalog()
            if not set(local_models) <= set(catalog):
                raise HTTPException(422, "Use model IDs listed by your llama.cpp server in router mode.")
        # Only allow-listed, non-secret profile fields enter a saved template.
        profiles = {f"{n:02}": {"model": name, "system_prompt": prompt}
                    for n, (name, prompt) in enumerate(local_configs, 1)}
        credentials = {}
        for entry in hosted:
            key = entry.key()
            for _ in range(entry.count):
                agent = f"{len(profiles) + 1:02}"
                profiles[agent] = {"provider": entry.provider, "model": entry.model_id(),
                                   "budget": entry.budget, "system_prompt": entry.prompt()}
                credentials[agent] = key
        options = data.model_dump(exclude={"mode", "local", "hosted", "seed", "agents", "limits"})
        config = {"profiles": profiles, "mode": data.mode, "seed": data.seed,
                  "count": count, "engine": engine if has_local else None, "options": options,
                  "limits": data.limits.resolve(data.mode, data.reasoning)}
        try:
            run = run_setup.instantiate(config, data.seed, time.time())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        # Store resolved memory defaults so an upgrade cannot change a waiting run.
        options["memory_config"] = run["memory_config"]
        return run, config, credentials

    @app.post("/api/runs")
    async def start(data: Start):
        require_idle()
        run, _, credentials = await prepare(data)
        require_idle()  # Catalog lookup may have yielded to another launch.
        if shutil.disk_usage(path.parent).free < experiments.RESERVE:
            raise HTTPException(409, REASONS["space"])
        storage().create(run, run_setup.started(run, engine, build))
        keys.clear()
        keys.update(credentials)
        return public_view(run)

    @app.get("/api/runs/{run_id}/usage")
    async def run_usage(run_id: int):
        run = storage().load(run_id) if 0 < run_id < 2**63 else None
        if not run:
            raise HTTPException(404, "Run unavailable.")
        return experiments.usage(run)

    @app.get("/api/batches")
    async def batches():
        run = storage().load()
        return {"batches": storage().queue.overview(), "disk": experiments.disk_status(path),
                "usage": experiments.usage(run) if run else None}

    @app.post("/api/batches")
    async def enqueue(data: Batch):
        if data.setup.seed + (data.count - 1) * data.seed_step > 2147483647:
            raise HTTPException(422, "The final seed must be at most 2147483647.")
        _, config, credentials = await prepare(data.setup)
        if credentials and not call_cap(config["limits"]):
            raise HTTPException(422, "Set a per-run hosted call cap or estimated cost budget for this batch.")
        if warming.locked():
            raise HTTPException(409, "Wait for the local model warm-up to finish.")
        queue = storage().queue
        number = queue.add(config, data.count, data.seed_step, credentials)
        return queue.describe(queue.get(number))

    @app.post("/api/batches/{number}/{command}")
    async def batch_command(number: int, command: Literal["pause", "resume", "cancel"],
                            data: ReconnectBatch | None = None):
        queue = storage().queue
        row = queue.get(number) if 0 < number < 2**63 else None
        if not row:
            raise HTTPException(404, "Batch unavailable.")
        info = queue.describe(row)
        status = info["status"]
        allowed = {"pause": {"queued", "running"}, "resume": {"paused"}, "cancel": {"queued", "running", "paused"}}
        if status not in allowed[command]:
            raise HTTPException(409, "That batch control is unavailable.")
        run = storage().load()
        active = (run and run["status"] != "finished" and run.get("batch", {}).get("id") == number)
        if command == "cancel":
            with queue.db:
                queue.set_status(number, "cancelled", "Cancelled from the console.")
                if active:
                    run.update(status="finished", reason="Batch cancelled.", epoch=run["epoch"] + 1)
                    storage()._write_many(run, [event("finished", text=run["reason"])])
            if active:
                keys.clear()
            queue.credentials.pop(number, None)
        else:
            if command == "resume":
                if info["engine"] and info["engine"] != engine:
                    raise HTTPException(409, "Restart with the batch's original local engine.")
                if shutil.disk_usage(path.parent).free < experiments.RESERVE:
                    raise HTTPException(409, REASONS["space"])
                creds = data.credentials if data else {}
                if {agent: entry.provider for agent, entry in creds.items()} != info["needs_keys"]:
                    raise HTTPException(422, "Reconnect each listed hosted agent to resume the batch.")
                if creds:
                    queue.credentials[number] = {a: item.key() for a, item in creds.items()}
                    if active:
                        for agent, person in run["agents"].items():
                            slot = person.get("slot", agent)
                            if slot in queue.credentials[number]:
                                keys[agent] = queue.credentials[number][slot]
            if active:
                await control(run["id"], command)
            else:
                with queue.db:
                    if command == "pause":
                        queue.set_status(number, "paused", "Paused before launch.")
                    else:
                        queue.set_status(number, "queued")
        return queue.describe(queue.get(number))

    @app.post("/api/runs/{run_id}/{command}")
    async def control(run_id: int, command: str):
        run = active_run(run_id)
        if command == "pause" and run["status"] == "running":
            run.update(status="paused", reason="Paused from the console.")
        elif command == "resume" and run["status"] == "paused":
            if batch := run.get("batch"):
                queue = storage().queue
                info = queue.describe(queue.get(batch["id"]))
                if info["needs_keys"]:
                    raise HTTPException(409, "Open Experiment queue to reconnect this batch.")
                if info["engine"] and info["engine"] != engine:
                    raise HTTPException(409, "Restart with the batch's original local engine.")
                if "paused_at" in run:
                    run["deadline"] += max(0, time.time() - run.pop("paused_at"))
            limit = end_reason(run, path)
            if limit:
                keys.clear()
                run.update(status="finished", reason=REASONS[limit])
            else:
                run.update(status="running", reason="", errors=0)
        elif command == "end" and run["status"] in ("running", "paused"):
            keys.clear()
            run.update(status="finished", reason="Ended from the console.")
        else:
            raise HTTPException(409, "This action is unavailable in the current state.")
        run["epoch"] += 1
        storage().save(run, event(run["status"], text=run["reason"] or "Run resumed."))
        return public_view(run)

    @app.post("/api/signals")
    async def signal(data: Signal):
        run = editable_run(data.run_id)
        message = data.text
        if not message.strip():
            raise HTTPException(422, "Write a message to send.")
        targets = data.recipients
        if data.recipient is not None:
            if targets is not None:
                raise HTTPException(422, "Supply a recipient or a recipient list.")
            targets = [data.recipient]
        if targets is not None:
            targets = list(dict.fromkeys(targets))
            if any(agent not in run["agents"] for agent in targets):
                raise HTTPException(404, "One or more recipients are unavailable.")
        pending = run.get("scheduled_signals", {})
        if run["signal_count"] + len(pending) >= MAX_SIGNALS:
            raise HTTPException(409, "This run has reached its signal limit.")
        if data.at_round is not None and data.at_round <= run["round"]:
            raise HTTPException(422, "Schedule the signal for a future round.")
        if data.at_round is not None and run.get("round_limit") is not None and data.at_round > run["round_limit"]:
            raise HTTPException(422, "Schedule the signal within the run's round limit.")
        delivery_round = data.at_round or run["round"]
        if targets and any(run["agents"][agent]["joined"] > delivery_round for agent in targets):
            raise HTTPException(409, "A recipient has not arrived by the delivery round.")
        if data.thread:
            if not targets or len(targets) != 1:
                raise HTTPException(422, "Choose one recipient for a thread follow-up.")
            if not any(item["thread"] == data.thread for item in run["agents"][targets[0]]["signals"]):
                raise HTTPException(404, "That signal thread is unavailable for this recipient.")
        ref = secrets.token_hex(5)
        if data.at_round is not None:
            item = {"ref": ref, "round": data.at_round, "text": message, "recipients": targets, "thread": data.thread}
            run.setdefault("scheduled_signals", {})[ref] = item
            storage().save(run, event("signal_scheduled", **item))
            return JSONResponse({"scheduled": item}, status_code=202)
        details = send_signal(run, message, ref, targets, data.thread)
        storage().save(run, event(**details))
        return {"recipients": details["recipients"]}

    @app.post("/api/runs/{run_id}/scheduled-signals/{ref}/cancel")
    async def cancel_signal(run_id: int, ref: str):
        run = editable_run(run_id)
        item = run.get("scheduled_signals", {}).pop(ref, None)
        if item is None:
            raise HTTPException(404, "That scheduled signal is no longer pending.")
        storage().save(run, event("signal_cancelled", ref=ref, round=item["round"]))
        return {"cancelled": ref}

    @app.get("/api/runs/{run_id}/signal-threads")
    async def signal_threads(run_id: int, recipient: str | None = None, ref: str | None = None):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        threads = {}
        for agent, person in generations.people(run).items():
            for item in person["signals"]:
                key = (agent, item["thread"])
                thread = threads.setdefault(key, {"agent": agent, "ref": item["thread"], "messages": []})
                thread["messages"].append({
                    "text": item["text"], "ref": item["ref"], "seen": item["seen"],
                    "sent_turn": item.get("sent_turn"), "replies": item.get("replies", []),
                })
        if ref:
            thread = threads.get((recipient, ref))
            if thread is None:
                raise HTTPException(404, "Signal thread unavailable.")
            return {"thread": thread}
        return {"threads": [
            {"agent": thread["agent"], "ref": thread["ref"], "label": thread["messages"][0]["text"][:50]}
            for thread in threads.values()
        ]}

    @app.get("/api/runs/{run_id}/workspace-history")
    async def file_history(run_id: int, file: str):
        run = storage().load(run_id)
        if not run or file not in run.get("files", {}):
            raise HTTPException(404, "File unavailable.")
        return workspace.history(run, file)

    @app.get("/api/runs/{run_id}/tool-runs")
    async def tool_runs(run_id: int):
        if not storage().load(run_id):
            raise HTTPException(404, "Run unavailable.")
        return {"executions": storage().tool_runs(run_id)}

    @app.get("/api/runs/{run_id}/tool-check/{seq}")
    async def tool_check(run_id: int, seq: int):
        run = storage().load(run_id)
        if not 0 < seq < 2**63:
            raise HTTPException(404, "Tool execution unavailable.")
        rows = storage().events(run_id, after=seq - 1, limit=1)
        if not run or not run.get("agent_tools") or not rows or rows[0]["seq"] != seq:
            raise HTTPException(404, "Tool execution unavailable.")
        try:
            execution = rows[0]
            return {**workspace.verify_tool_run(run, execution), "recorded": execution["text"],
                    **{key: execution[key] for key in ("input", "input_file", "input_revision", "data_key", "evaluator")
                       if key in execution}}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/api/runs/{run_id}/workspace-diff")
    async def workspace_diff(run_id: int, file: str, before: str, after: str):
        run = storage().load(run_id)
        result = workspace.revision_comparison(run, file, before, after) if run else None
        if result is None:
            raise HTTPException(404, "Revision unavailable for this file.")
        return result

    @app.get("/api/runs/{run_id}/analysis")
    def run_analysis(run_id: int):
        with closing(Storage(path, read_only=True)) as snapshot:
            run = snapshot.load(run_id) if 0 < run_id < 2**63 else None
            if not run:
                raise HTTPException(404, "Run unavailable.")
            report = analysis.summarize(snapshot.analysis_events(run_id), run=run)
        known = report["behaviour"]["metrics"]["contacts"]["value"]
        possible = report["behaviour"]["possible_pairs"]
        return {**report,
                "rounds_completed": run["round"] - 1, "contact_pairs": {"known": known, "possible": possible}}

    @app.post("/api/runs/{run_id}/events/search")
    def search_events(run_id: int, query: observer.Search):
        with closing(Storage(path, read_only=True)) as snapshot:
            if not 0 < run_id < 2**63 or not snapshot.db.execute(
                    "SELECT 1 FROM runs WHERE id=?", (run_id,)).fetchone():
                raise HTTPException(404, "Run unavailable.")
            return observer.search(snapshot.db, run_id, query)

    @app.get("/api/runs/{run_id}/activity")
    def recent_activity(run_id: int, through: int):
        with closing(Storage(path, read_only=True)) as snapshot:
            run = snapshot.load(run_id) if 0 < run_id < 2**63 else None
            if not run or not 0 < through < 2**63:
                raise HTTPException(404, "Run or event unavailable.")
            return observer.activity(snapshot.db, run, through)

    @app.get("/api/runs/{run_id}/events/{seq}")
    async def event_evidence(run_id: int, seq: int):
        if not (0 < seq < 2**63 and 0 < run_id < 2**63):
            raise HTTPException(404, "Event unavailable for this run.")
        rows = storage().events(run_id, after=seq - 1, limit=1)
        if not rows or rows[0]["seq"] != seq:
            raise HTTPException(404, "Event unavailable for this run.")
        return rows[0]

    @app.get("/api/runs/{run_id}/perspectives")
    async def perspective_agents(run_id: int):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        return {"agents": list(generations.people(run))}

    def cognitive_history(run, agent_id, config, through=None):
        if not memory.cognitive_enabled(config):
            return None
        history = storage().cognitive_memory(run["id"], agent_id, config, through=through)
        number = run["round"]
        if through is not None:
            number = history.number
        elif former := run.get("generations", {}).get("departed", {}).get(agent_id):
            number = former["departed"]
        elif run["status"] == "finished" and not run["cursor"]:
            number = max(1, number - 1)
        return history.inspect(number)

    @app.get("/api/runs/{run_id}/perspective/{agent_id}")
    async def perspective(run_id: int, agent_id: str, attempt: int | None = None):
        run = storage().load(run_id)
        if not run or agent_id not in generations.people(run):
            raise HTTPException(404, "Run or agent unavailable.")
        latest = storage().spatial_memory(run_id, agent_id)
        atlas = latest
        seq = None
        if attempt is not None:
            if attempt not in latest.attempts:
                raise HTTPException(404, "Observation unavailable for this agent.")
            seq, _ = latest.attempts[attempt]
            atlas = storage().spatial_memory(run_id, agent_id, through=seq)
        observation = atlas.observation
        if observation:
            # The compact encoding, including any compatibility instruction, is
            # exactly the user input. Older logs only recorded the observation.
            observation = {**observation, "prompt": encode(observation["view"]) + observation.get("prompt_suffix", "")}
        width, height = dimensions(run)
        # Before the memory rework observations used spawn-relative coordinates.
        # Centre those logs on (0, 0) without looking up the agent's global spawn.
        relative = "memory_config" not in run or "coordinate_hint" in run
        origin = [1 - width, 1 - height] if relative else [0, 0]
        config = memory.memory_config(run)
        cognition = cognitive_history(run, agent_id, config, through=seq)
        return {
            "agent": agent_id, "demo": run["mode"] == "demo", "relative": relative, "origin": origin,
            "width": width - origin[0], "height": height - origin[1],
            "spatial_memory": spatial_recall_enabled(run, config), "cognition": cognition,
            "attempts": [{"attempt": key, "round": number} for key, (_, number) in latest.attempts.items()],
            "observation": observation, "map": atlas.perspective(),
        }

    @app.get("/api/runs/{run_id}/memory")
    async def memory_inspector(run_id: int):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        mstore = _memory_store(storage(), run_id)
        return {
            "agents": mstore.all_agent_stats(),
            "config": memory.memory_config(run),
        }

    @app.get("/api/runs/{run_id}/memory/retrievals")
    async def memory_retrievals(run_id: int, agent_id: str | None = None):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        mstore = _memory_store(storage(), run_id)
        return {"retrievals": mstore.retrieval_history(agent_id=agent_id)}

    @app.get("/api/runs/{run_id}/memory/{agent_id}")
    async def memory_agent(run_id: int, agent_id: str):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        if agent_id not in generations.people(run):
            raise HTTPException(404, "Agent unavailable.")
        mstore = _memory_store(storage(), run_id)
        memories = mstore.list_memories(agent_id)
        config = memory.memory_config(run)
        return {
            "agent_id": agent_id,
            "cognition": cognitive_history(run, agent_id, config),
            "memories": [m.to_dict() for m in memories],
            "stats": mstore.stats(agent_id),
        }

    @app.get("/api/runs/{run_id}/setup")
    async def get_setup(run_id: int):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        started, = storage().events(run_id, limit=1)
        setup = started.get("setup") or run_setup.capture(run, started.get("engine"))
        if run.get("branch"):
            setup["round_limit"] = run.get("round_limit")
        return {"setup": setup,
                "current_build": build, "current_engine": engine}

    async def local_catalog():
        try:
            return await app.state.inference.available_models()
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            raise HTTPException(502, "Could not list local models. Check the inference server.") from None

    @app.get("/api/local-models")
    async def list_local_models():
        return {"models": await local_catalog()}

    @app.post("/api/local-models/warm")
    async def warm_local(data: WarmLocal):
        if engine != "ollama":
            raise HTTPException(409, "Warm-up from the console is available for Ollama.")
        require_idle()
        models = list(dict.fromkeys(name.strip() for name in data.models))
        if any(not name or len(name) > 200 or not name.isprintable() for name in models):
            raise HTTPException(422, "Choose valid local model IDs.")
        started = time.monotonic()
        async with warming:
            try:
                for name in models:
                    await app.state.inference.warm(name)
            except httpx.HTTPError:
                raise HTTPException(502, f"Could not warm {name}. Check Ollama and the installed model ID.") from None
        return {"models": models, "duration_ms": round((time.monotonic() - started) * 1000)}

    @app.post("/api/models")
    async def models(data: ModelAccess):
        key = data.key()
        try:
            choices = await available_models(app.state.inference.http, data.provider, key)
        except httpx.HTTPStatusError as exc:
            raise HTTPException(502, f"The provider returned HTTP {exc.response.status_code}. Check the API key.") from None
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            raise HTTPException(502, "Could not list models from the provider.") from None
        return {"models": choices}

    @app.post("/api/guests")
    async def guest(data: Guest):
        run = editable_run(data.run_id)
        if run["mode"] == "demo":
            raise HTTPException(409, "Hosted agents join model runs.")
        key = data.key()
        if data.reconnect:
            if data.system_prompt is not None:
                raise HTTPException(422, "System prompts can only be set when adding an agent.")
            if data.spawn is not None:
                raise HTTPException(422, "Spawn locations can only be set when adding an agent.")
            agent = data.reconnect
            person = run["agents"].get(agent)
            if not person or person["provider"] != data.provider:
                raise HTTPException(404, "That hosted agent is unavailable.")
            if person["budget"] > 0 and person["calls"] >= person["budget"]:
                raise HTTPException(409, "This agent has reached its call cap.")
            person.pop("retry_at", None)
            person.pop("wire_mode", None)
            key_event = event("reconnected", agent=agent, text="Hosted agent connected.")
        else:
            if run.get("round_limit") is not None and run["round"] >= run["round_limit"]:
                raise HTTPException(409, "A new agent needs another round to enter.")
            if len(run["agents"]) >= MAX_AGENTS:
                raise HTTPException(409, f"The habitat already has {MAX_AGENTS} agents.")
            if not generations.has_free_id(run):
                raise HTTPException(409, "The remaining agent IDs are reserved for future generations.")
            try:
                agent = add_agent(run, data.provider, data.budget, data.model_id(), spawn=data.spawn)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            system_prompt = data.prompt()
            run["agents"][agent]["system_prompt"] = system_prompt
            key_event = event("joined", agent=agent, text="Hosted agent will start next round.",
                              provider=data.provider, model=data.model_id(), budget=data.budget,
                              system_prompt=system_prompt, origin=run["agents"][agent]["origin"])
        storage().save(run, key_event)
        keys[agent] = key
        return public_view(run)

    @app.get("/api/runs/{run_id}/channels")
    async def channels(run_id: int, channel: str = "public", ref: str | None = None):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        if channel == "public" and ref is None:
            kind = "post_public"
        elif channel == "group" and ref in run["groups"]:
            kind = "group_post"
        elif channel == "link" and ref in run.get("group_links", {}):
            kind = "bridge_post"
        else:
            raise HTTPException(404, "Channel unavailable.")
        return {"messages": storage().channel_messages(run_id, kind, ref)}

    @app.get("/api/runs")
    async def runs():
        return {"runs": storage().runs()}

    @app.get("/api/runs/{run_id}/export")
    async def export(run_id: int):
        if not storage().load(run_id):
            raise HTTPException(404, "Run unavailable.")
        cutoff = storage().events(run_id, last=True, limit=1)[0]["seq"]

        async def lines():
            cursor = 0
            while True:
                batch = storage().events(run_id, cursor, limit=100)
                if not batch:
                    break
                for item in batch:
                    if item["seq"] > cutoff:
                        return
                    cursor = item["seq"]
                    yield encode(item) + "\n"
                await asyncio.sleep(0)

        return StreamingResponse(lines(), media_type="application/x-ndjson", headers={
            "Content-Disposition": f'attachment; filename="terrarium-run-{run_id}.jsonl"',
        })

    @app.websocket("/ws")
    async def watch(ws: WebSocket):
        origin = ws.headers.get("origin")
        if ws.url.hostname not in ("127.0.0.1", "localhost") or origin != f"http://{ws.headers.get('host')}":
            await ws.close(code=1008)
            return
        await ws.accept()
        previous = ws.query_params.get("run")
        after = ws.query_params.get("after", "")
        cursor = int(after) if after.isdigit() and len(after) < 12 else 0
        try:
            while True:
                run = storage().load()
                if run and str(run["id"]) != previous:
                    previous = str(run["id"])
                    cursor = 0
                    batch = storage().events(run["id"], limit=100, last=True)
                else:
                    batch = storage().events(run["id"], cursor, limit=200) if run else []
                if batch:
                    cursor = batch[-1]["seq"]
                await ws.send_json({"state": public_view(run), "events": batch})
                with suppress(TimeoutError):
                    await asyncio.wait_for(ws.receive_text(), timeout=0.6)
        except (WebSocketDisconnect, RuntimeError):
            return

    return app


def main():
    engine = os.getenv("TERRARIUM_ENGINE", "ollama")
    if engine not in ("ollama", "llama"):
        raise SystemExit("TERRARIUM_ENGINE must be ollama or llama.")
    port = int(os.getenv("TERRARIUM_MODEL_PORT", "11434" if engine == "ollama" else "8080"))
    path = os.getenv("TERRARIUM_DB", ".terrarium/terrarium.sqlite3")
    model = os.getenv("TERRARIUM_MODEL", "qwen3.5:9b")
    uvicorn.run(app_for(path, engine, port, model), host="127.0.0.1",
                port=int(os.getenv("TERRARIUM_PORT", "8765")))


if __name__ == "__main__":
    main()
