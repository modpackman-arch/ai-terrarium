import asyncio
import json
import os
import secrets
import shutil
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr, StrictInt

from . import abilities, analysis, messages, run_setup, workspace
from .habitat import HEIGHT, MAX_SIDE, MIN_HEIGHT, MIN_WIDTH, WIDTH, dimensions
from .inference import HOSTED_MODELS, Inference, available_models, demo_action, encode, hosted_action, model_view
from .social import update_board
from .storage import MAX_RUN_BYTES, Storage
from .world import (
    DEFAULT_THINKING_TOKENS, LOCAL_RUN_MODES, MAX_AGENTS, MAX_ATTEMPTS, MAX_LOCAL_AGENTS,
    MAX_THINKING_TOKENS, MAX_TURNS, SYSTEM_PROMPT,
    acknowledge_signals, action_error, add_agent, advance, apply, choices, create_run, observe,
    nearby_destinations, observer_state, remaining_agents, round_agents, send_signal, tile_encounters,
)

STATIC = Path(__file__).with_name("static")
MAX_SIGNALS = 500
Spawn = tuple[StrictInt, StrictInt]
REASONS = {
    "time": "Eight-hour limit reached.",
    "rounds": "Configured round limit reached.",
    "turns": "Turn limit reached.",
    "attempts": "Inference attempt limit reached.",
    "disk": "Storage limit reached.",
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
    budget: int = Field(20, ge=1, le=100)

    def model_id(self):
        return self.model or HOSTED_MODELS[self.provider]


class Starter(HostedConfig):
    count: int = Field(1, ge=1, le=MAX_AGENTS)


class LocalStarter(AgentPrompt):
    model: str = Field(min_length=1, max_length=200)
    count: int = Field(1, ge=1, le=MAX_LOCAL_AGENTS)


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
    round_limit: int | None = Field(None, ge=1, le=MAX_TURNS)
    coordinate_hint: bool = True
    thinking_tokens: int = Field(DEFAULT_THINKING_TOKENS, ge=64, le=MAX_THINKING_TOKENS)


class WarmLocal(BaseModel):
    models: list[str] = Field(min_length=1, max_length=MAX_LOCAL_AGENTS)


class Signal(BaseModel):
    run_id: int
    text: str = Field(min_length=1)
    recipient: str | None = None
    recipients: list[str] | None = Field(None, min_length=1, max_length=MAX_AGENTS)
    thread: str | None = Field(None, min_length=1, max_length=32)
    at_round: int | None = Field(None, ge=2, le=MAX_TURNS)


class Guest(HostedConfig):
    run_id: int
    reconnect: str | None = None
    spawn: Spawn | None = None


def event(kind, **details):
    return {"kind": kind, "time": time.time(), **details}


def end_reason(run, path):
    if run.get("round_limit") is not None and run["round"] > run["round_limit"]:
        return "rounds"
    if time.time() >= run["deadline"]:
        return "time"
    if run["turns"] >= MAX_TURNS:
        return "turns"
    attempt_limit = MAX_ATTEMPTS + (MAX_TURNS if run["reasoning"] and run["mode"] in LOCAL_RUN_MODES else 0)
    if run["attempts"] >= attempt_limit:
        return "attempts"
    if run["log_bytes"] >= MAX_RUN_BYTES or shutil.disk_usage(path.parent).free < 64 * 1024 * 1024:
        return "disk"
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
        return encode(demo_action(view, person, *dimensions(run))), {}
    seed = (run["seed"] + ((run["round"] - 1) * MAX_AGENTS) + int(agent)) % 2147483647
    return await inference.act(view, seed, reasoning, person.get("model"), system_prompt=system_prompt,
                               thinking_tokens=run.get("thinking_tokens", DEFAULT_THINKING_TOKENS))


def still_running(store, snapshot):
    run = store.load()
    if run and run["id"] == snapshot["id"] and run["epoch"] == snapshot["epoch"] and run["status"] == "running":
        return run
    return None


def available(person, agent, keys):
    return not person["provider"] or (
        agent in keys and person["calls"] < person["budget"] and person.get("retry_at", 0) <= time.time()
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
    fault: str | None = None
    status: int | None = None
    offline: bool = False
    key: str | None = field(default=None, repr=False)


async def select_turn(store, inference, path, keys, snapshot, agent, local_slots):
    if snapshot["agents"][agent]["provider"]:
        return await request_turn(store, inference, path, keys, snapshot, agent)
    async with local_slots:
        return await request_turn(store, inference, path, keys, snapshot, agent)


def record_response(store, run_id, started, identity, **details):
    duration = round((time.monotonic() - started) * 1000)
    store.append_event(run_id, event("model_response", **identity, duration_ms=duration, **details))


async def request_turn(store, inference, path, keys, snapshot, agent):
    person = snapshot["agents"][agent]
    system_prompt = person.get("system_prompt", SYSTEM_PROMPT)
    options = choices(snapshot, agent)
    observation = observe(snapshot, agent, options)
    if gained := abilities.unlocked(person, options):
        observation["new_abilities"] = {
            action: {"what": observation["action_help"].pop(action), "why": reason}
            for action, reason in gained.items()
        }
    view = model_view(observation, system_prompt)
    agent_model = person.get("model")
    reasoning = (snapshot["reasoning"] and snapshot["mode"] != "demo"
                 and (person["provider"] is not None or agent_model not in snapshot.get("local_no_thinking", [])))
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
        messages.acknowledge(person, view)
        events = []
        if attempt == 0:
            seen = set(person.get("seen_actions", []))
            unlocked = [{"action": action, **notice}
                        for action, notice in view.get("new_abilities", {}).items() if action not in seen]
            if unlocked:
                events.append(event("ability_unlocked", **identity, abilities=unlocked))
            person["seen_actions"] = sorted(seen | view["actions"].keys())
        events.append(event("observation", **identity,
                            system=system_prompt, view=view, reasoning_requested=reasoning, provider=provider,
                            model=person.get("model"), mode=person.get("wire_mode", "structured") if provider else None))
        store.save_many(run, events)
        start = time.monotonic()
        try:
            raw, stats = await select_action(inference, {agent: key} if provider else {}, run, agent, view, reasoning)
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
            if not provider and reasoning and status == 400 and "think" in exc.response.text.lower():
                models = current.setdefault("local_no_thinking", [])
                if agent_model not in models:
                    models.append(agent_model)
                store.save(current, event("reasoning_unavailable", **identity, model=agent_model,
                                          text="This local model rejected thinking mode. Retrying its action."))
                reasoning = False
                continue
            if recovery and current["agents"][agent]["calls"] < person["budget"] and keys.get(agent) == key:
                current["agents"][agent]["wire_mode"] = recovery
                store.save(current, event("compatibility", **identity, text="Retrying this model with a compatible request format."))
                reasoning = False
                continue
            return Decision(fault=fault, attempt=identity["attempt"], status=status, key=key)
        except (httpx.HTTPError, KeyError, TypeError, ValueError, IndexError) as exc:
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
        except (AttributeError, TypeError, ValueError):
            action = None
        if provider and isinstance(action, dict):
            action = {name: value for name, value in action.items() if value is not None}
        can_retry = not provider or (provider == "deepseek" and keys.get(agent) == key
                                     and available(current["agents"][agent], agent, keys))
        if reasoning and can_retry and attempt == 0 and action_error(view["actions"], action):
            store.save(current, event("reasoning_attempt", **identity,
                                      text="No valid action in the thinking pass. Retrying for an action."))
            reasoning = False
            continue
        return Decision(view=view, action=action, attempt=identity["attempt"], key=key,
                        nearby=nearby_destinations(snapshot, agent), file_bases=workspace.heads(snapshot))
    return None


def commit_turn(run, keys, agent, decision):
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
        if not error and decision.action["action"] not in {
            "say_nearby", "reply_message", "write_file", "append_file", "read_revision", "comment_revision", "merge_draft",
        }:
            error = action_error(choices(run, agent), decision.action)
        result = (event("invalid", agent=agent, text=error) if error else
                  event(**apply(run, agent, decision.action, secrets.token_hex(5), nearby=decision.nearby,
                                file_bases=decision.file_bases)))
        chosen = decision.action.get("action") if isinstance(decision.action, dict) else None
        if (result["kind"] == "invalid" and isinstance(chosen, str) and chosen in decision.view["actions"]
                and chosen in messages.MESSAGE_ACTIONS | {"invite", "invite_group", "answer_signal"}):
            messages.receipt(run, agent, result["text"])
        if change := update_board(run):
            result["board_change"] = change
    advance(run, agent, result["kind"])
    if decision.attempt is not None:
        result["attempt"] = decision.attempt
    return {**result, "turn": run["turns"]}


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
    # Catch agents that were already on the same tile in a resumed run.
    start_events = encounter_events(snapshot) + due_signals(snapshot)
    if start_events:
        store.save_many(snapshot, start_events)
    local_slots = asyncio.Semaphore(snapshot.get("local_slots", 1))
    decisions = await asyncio.gather(*(
        select_turn(store, inference, path, keys, snapshot, agent, local_slots) for agent in agents
    ))
    run = still_running(store, snapshot)
    if not run or time.time() >= run["deadline"]:
        return
    results = []
    local_results = []
    for agent, decision in zip(agents, decisions):
        if decision is None:
            break
        results.append(commit_turn(run, keys, agent, decision))
        if not run["agents"][agent]["provider"]:
            local_results.append(decision)
    if not results:
        return
    # Resolve movement encounters from the settled round, independent of commit order.
    results.extend(encounter_events(run))
    if run.get("round_limit") is not None and run["round"] > run["round_limit"]:
        keys.clear()
        run.update(status="finished", reason=REASONS["rounds"])
        results.append(event("finished", text=run["reason"]))
    elif local_results:
        failed = all(result.fault for result in local_results)
        run["errors"] = run["errors"] + 1 if failed else 0
        if run["errors"] >= 2:
            run.update(status="paused", reason="Local inference failed twice. Check the model server, then resume.")
            results.append(event("paused", text=run["reason"]))
    store.save_many(run, results)
    if run["errors"] and run["status"] == "running":
        await asyncio.sleep(1)


async def simulate(store, inference, path, keys):
    while True:
        run = store.load()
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
            if any(agent in keys and person["calls"] < person["budget"] for agent, person in run["agents"].items()):
                await asyncio.sleep(0.5)
                continue
            run.update(status="paused", reason="No agents have active model access. Reconnect or add an agent to continue.")
            store.save(run, event("paused", text=run["reason"]))
            continue
        limit = MAX_TURNS - run["turns"] if run.get("parallel") else 1
        await take_round(store, inference, path, keys, run, agents[:limit])


def app_for(path, engine="ollama", port=11434, model="qwen3.5:9b"):
    path = Path(path)
    keys = {}
    build = run_setup.build_info()
    warming = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.store = Storage(path)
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
        if run["status"] not in ("running", "paused") or time.time() >= run["deadline"]:
            raise HTTPException(409, "This run is closed.")
        return run

    def public_view(run):
        state = observer_state(run)
        arrived = set(round_agents(run)) if run else set()
        for agent in state["agents"]:
            agent["entered"] = agent["id"] in arrived
            if agent["provider"]:
                agent["connected"] = agent["id"] in keys and agent["calls"] < agent["budget"]
        return state

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    async def state():
        run = storage().load()
        return {
            "state": public_view(run), "model": model, "engine": engine, "providers": HOSTED_MODELS,
            "events": storage().events(run["id"], last=True, limit=100) if run else [],
        }

    def require_idle():
        previous = storage().load()
        if previous and previous["status"] in ("running", "paused"):
            raise HTTPException(409, "End the current run before starting another.")
        if warming.locked():
            raise HTTPException(409, "Wait for the local model warm-up to finish.")

    @app.post("/api/runs")
    async def start(data: Start):
        require_idle()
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
            require_idle()

        configs = [(entry.provider, entry.model_id(), entry.budget, entry.key(), entry.prompt())
                   for entry in hosted for _ in range(entry.count)]
        try:
            run = create_run(data.seed, count, data.mode, time.time(), data.reasoning, data.parallel, data.local_slots,
                             width=data.width, height=data.height, spawns=data.spawns, round_limit=data.round_limit,
                             coordinate_hint=data.coordinate_hint, thinking_tokens=data.thinking_tokens,
                             workspace_width=data.workspace_width, workspace_height=data.workspace_height)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        for person, (name, prompt) in zip(run["agents"].values(), local_configs):
            person.update(model=name, system_prompt=prompt)
        new_keys = {}
        hosted_agents = list(run["agents"])[len(local_configs):]
        for agent, (provider, model_id, budget, key, prompt) in zip(hosted_agents, configs):
            run["agents"][agent].update(provider=provider, model=model_id, budget=budget, system_prompt=prompt)
            new_keys[agent] = key
        started_text = {"demo": "Demo run started.", "model": "Model run started.",
                        "mixed": "Mixed run started.", "api": "API-only run started."}
        storage().create(run, event("started", text=started_text[data.mode],
                                    seed=data.seed, width=data.width, height=data.height, vision_radius=run["vision_radius"],
                                    agents=count, local_models=local_models,
                                    reasoning=data.reasoning, parallel=data.parallel, local_slots=data.local_slots,
                                    system_prompts={agent: person["system_prompt"] for agent, person in run["agents"].items()
                                                    if "system_prompt" in person},
                                    hosted=[{"provider": provider, "model": name, "budget": budget}
                                            for provider, name, budget, _, _ in configs],
                                    engine=engine if has_local else None,
                                    setup=run_setup.capture(run, engine, build)))
        keys.clear()
        keys.update(new_keys)
        return public_view(run)

    @app.post("/api/runs/{run_id}/{command}")
    async def control(run_id: int, command: str):
        run = active_run(run_id)
        if command == "pause" and run["status"] == "running":
            run.update(status="paused", reason="Paused from the console.")
        elif command == "resume" and run["status"] == "paused":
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
        for agent, person in run["agents"].items():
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

    @app.get("/api/runs/{run_id}/workspace-diff")
    async def workspace_diff(run_id: int, file: str, before: str, after: str):
        run = storage().load(run_id)
        result = workspace.revision_comparison(run, file, before, after) if run else None
        if result is None:
            raise HTTPException(404, "Revision unavailable for this file.")
        return result

    @app.get("/api/runs/{run_id}/analysis")
    async def run_analysis(run_id: int):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        agents = run["agents"]
        known = sum(len(person["contacts"]) for person in agents.values()) // 2
        possible = len(agents) * (len(agents) - 1) // 2
        return {**analysis.summarize(storage().analysis_events(run_id)),
                "rounds_completed": run["round"] - 1, "contact_pairs": {"known": known, "possible": possible}}

    @app.get("/api/runs/{run_id}/setup")
    async def get_setup(run_id: int):
        run = storage().load(run_id)
        if not run:
            raise HTTPException(404, "Run unavailable.")
        started, = storage().events(run_id, limit=1)
        return {"setup": started.get("setup") or run_setup.capture(run, started.get("engine")),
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
            if person["calls"] >= person["budget"]:
                raise HTTPException(409, "This agent has reached its call cap.")
            person.pop("retry_at", None)
            person.pop("wire_mode", None)
            key_event = event("reconnected", agent=agent, text="Hosted agent connected.")
        else:
            if run.get("round_limit") is not None and run["round"] >= run["round_limit"]:
                raise HTTPException(409, "A new agent needs another round to enter.")
            if len(run["agents"]) >= MAX_AGENTS:
                raise HTTPException(409, f"The habitat already has {MAX_AGENTS} agents.")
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
