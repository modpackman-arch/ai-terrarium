import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

import terrarium.server as server_mod
from terrarium.inference import encode
from terrarium.memory import (
    MemoryEntry, MemoryStore, _TfidfIndex,
    WORKING, EPISODIC, SEMANTIC, VOLUNTARY,
    OBSERVATION, CLAIM, SUMMARY,
    estimate_tokens, memory_config, DEFAULT_MEMORY_MODE,
    DEFAULT_TOKEN_BUDGET, DEFAULT_RETRIEVAL_COUNT,
    record_discovery_semantics, create_semantic_memory,
)
from terrarium.server import app_for, take_round, remaining_agents, _inject_memories
from terrarium.storage import Storage
from terrarium.world import create_run


# ---------------------------------------------------------------------------
# MemoryEntry and TF-IDF index tests
# ---------------------------------------------------------------------------

def test_memory_entry_serialization():
    entry = MemoryEntry(
        id=1, agent_id="01", memory_type=EPISODIC,
        content="Found a shiny object near the marsh.", round=3, turn=7,
        provenance=OBSERVATION, importance=0.5,
        location_x=10, location_y=20,
        involved_agents=["02"], source_ref="ref-abc",
        is_summary=False, retrieval_count=2, token_count=12,
    )
    data = entry.to_dict()
    assert data["agent_id"] == "01"
    assert data["memory_type"] == EPISODIC
    assert data["content"] == "Found a shiny object near the marsh."
    assert data["involved_agents"] == ["02"]
    assert data["is_summary"] is False
    assert data["retrieval_count"] == 2

    restored = MemoryEntry.from_row(data)
    assert restored.id == entry.id
    assert restored.content == entry.content
    assert restored.provenance == entry.provenance
    assert restored.involved_agents == entry.involved_agents


def test_estimate_tokens():
    assert estimate_tokens("") == 1
    assert estimate_tokens("hello world") == 3
    assert estimate_tokens("x" * 100) == 25


def test_tfidf_similarity():
    idx = _TfidfIndex()
    idx.add(1, "the agent found water near the marsh")
    idx.add(2, "there is a mark on the tile")
    idx.add(3, "water and marsh are nearby")

    # Document 1 and 3 share "water" and "marsh" -> higher similarity
    s13 = idx.similarity(1, "water marsh")
    s12 = idx.similarity(1, "mark tile")
    assert s13 > s12, "Shared rare terms should score higher"

    # Unknown document returns 0
    assert idx.similarity(99, "anything") == 0.0


def test_tfidf_reindexing_a_document_preserves_term_weights():
    index = _TfidfIndex()
    index.add(1, "small orchard")
    index.add(2, "orchard")
    score = index.similarity(1, "orchard")
    index.add(2, "orchard")
    assert index.similarity(1, "orchard") == pytest.approx(score)


# ---------------------------------------------------------------------------
# MemoryStore persistence tests
# ---------------------------------------------------------------------------

def test_memory_store_add_and_list(tmp_path):
    path = tmp_path / "memory.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 2, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        e1 = mstore.add(
            agent_id="01", memory_type=EPISODIC, content="Moved east.",
            round=1, turn=1, provenance=OBSERVATION, importance=0.3,
            location_x=1, location_y=0, involved_agents=[],
        )
        e2 = mstore.add(
            agent_id="01", memory_type=VOLUNTARY, content="Remember the marsh.",
            round=1, turn=2, provenance=OBSERVATION, importance=0.8,
            location_x=1, location_y=0, involved_agents=[],
        )
        e3 = mstore.add(
            agent_id="02", memory_type=EPISODIC, content="Moved west.",
            round=1, turn=1, provenance=OBSERVATION, importance=0.3,
            location_x=-1, location_y=0, involved_agents=[],
        )

        memories = mstore.list_memories("01")
        assert len(memories) == 2
        assert {m.id for m in memories} == {e1.id, e2.id}
        assert {m.content for m in memories} == {"Moved east.", "Remember the marsh."}

        # Agent 02 should not see agent 01's memories
        memories_02 = mstore.list_memories("02")
        assert len(memories_02) == 1
        assert memories_02[0].id == e3.id
        assert memories_02[0].content == "Moved west."

    finally:
        store.close()


def test_memory_store_isolation_across_runs(tmp_path):
    path = tmp_path / "isolation.sqlite3"
    store = Storage(path)
    try:
        run1 = store.create(create_run(41, 2, "model", time.time()), {"kind": "started"})
        run2 = store.create(create_run(42, 2, "model", time.time()), {"kind": "started"})

        m1 = MemoryStore(store.db, run1["id"])
        m1.ensure_schema()
        m1.add(agent_id="01", memory_type=EPISODIC, content="Run 1 secret.", round=1, turn=1)

        m2 = MemoryStore(store.db, run2["id"])
        m2.ensure_schema()
        m2.add(agent_id="01", memory_type=EPISODIC, content="Run 2 secret.", round=1, turn=1)

        assert len(m1.list_memories("01")) == 1
        assert m1.list_memories("01")[0].content == "Run 1 secret."
        assert len(m2.list_memories("01")) == 1
        assert m2.list_memories("01")[0].content == "Run 2 secret."
    finally:
        store.close()


def test_memory_store_update_and_delete(tmp_path):
    path = tmp_path / "crud.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        entry = mstore.add(
            agent_id="01", memory_type=VOLUNTARY, content="Original note.",
            round=1, turn=1, provenance=OBSERVATION, importance=0.5,
        )

        # Update
        updated = mstore.update(entry.id, content="Updated note.", importance=0.9)
        assert updated is not None
        assert updated.content == "Updated note."
        assert updated.importance == 0.9

        # Delete
        assert mstore.delete(entry.id) is True
        assert mstore.get(entry.id) is None
        assert len(mstore.list_memories("01")) == 0
        # Deleting again returns False
        assert mstore.delete(entry.id) is False
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Retrieval tests
# ---------------------------------------------------------------------------

def test_retrieval_semantic_similarity(tmp_path):
    path = tmp_path / "retrieve.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        mstore.add(agent_id="01", memory_type=EPISODIC, content="Found water near the marsh.", round=1, turn=1)
        mstore.add(agent_id="01", memory_type=EPISODIC, content="Ate berries from the bush.", round=2, turn=2)
        mstore.add(agent_id="01", memory_type=EPISODIC, content="Built a shelter by the river.", round=3, turn=3)

        results = mstore.retrieve(
            agent_id="01", query_text="water marsh river", round=5,
            token_budget=1000, max_count=10, use_semantic=True, use_recency=True,
            use_frequency=True, use_importance=True,
        )
        assert len(results) > 0
        # Most relevant (water + marsh) should be first
        assert results[0][0].content.startswith("Found water")
        assert results[0][1] > 0  # score > 0
    finally:
        store.close()


def test_retrieval_token_budget(tmp_path):
    path = tmp_path / "budget.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        long_text = "x" * 500  # ~125 tokens
        for i in range(5):
            mstore.add(agent_id="01", memory_type=EPISODIC, content=f"Memory {i}: " + long_text, round=1, turn=i + 1)

        results = mstore.retrieve(
            agent_id="01", query_text="memory", round=2,
            token_budget=100, max_count=10, use_semantic=True, use_recency=True,
            use_frequency=True, use_importance=True,
        )
        assert not results

        small = mstore.add(agent_id="01", memory_type=WORKING, content="East", round=1)
        mstore.add(agent_id="01", memory_type=WORKING, content=long_text, round=2, importance=1.0)
        for budget in (0, 1):
            expected = [small.id] if budget else []
            results = mstore.retrieve("01", query_text=long_text, round=3, token_budget=budget)
            assert [e.id for e, _, _ in results] == expected
            assert [e.id for e in mstore.get_working_memory("01", budget)] == expected
    finally:
        store.close()


def test_retrieval_increments_counter(tmp_path):
    path = tmp_path / "counter.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        entry = mstore.add(agent_id="01", memory_type=EPISODIC, content="Test memory.", round=1, turn=1)
        assert entry.retrieval_count == 0

        mstore.retrieve(
            agent_id="01", query_text="test", round=2,
            token_budget=1000, max_count=10, use_semantic=True, use_recency=True,
            use_frequency=True, use_importance=True,
        )
        mstore.record_retrieval(
            agent_id="01", round_num=2, turn=None,
            entries=[(entry, 0.5, {})], token_budget=1000, tokens_used=10,
        )
        updated = mstore.get(entry.id)
        assert updated.retrieval_count == 1
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Consolidation tests
# ---------------------------------------------------------------------------

def test_consolidation_creates_summary(tmp_path):
    path = tmp_path / "consolidate.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        for r in range(1, 9):
            mstore.add(
                agent_id="01", memory_type=EPISODIC,
                content=f"Round {r}: explored the area and found something interesting.",
                round=r, turn=r, provenance=OBSERVATION, importance=0.3,
            )

        assert len(mstore.list_memories("01", memory_type=EPISODIC)) == 8

        summaries = mstore.consolidate("01", max_rounds_back=4)
        # Should create at least one summary for rounds 1-4
        assert len(summaries) >= 1
        summary = summaries[0]
        assert summary.is_summary is True
        assert summary.memory_type == EPISODIC
        assert summary.provenance == SUMMARY

        # Original events are preserved (consolidated ones archived, recent ones active).
        originals = mstore.list_memories("01", memory_type=EPISODIC,
                                         include_summaries=False, include_archived=True)
        assert len(originals) == 8
        # At least the older consolidated ones are archived; recent ones stay active.
        assert any(o.archived for o in originals)
        assert any(not o.archived for o in originals)
    finally:
        store.close()


def test_consolidation_does_not_resummarize(tmp_path):
    path = tmp_path / "noresum.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        mstore.add(agent_id="01", memory_type=EPISODIC, content="Round 1 event.", round=1, turn=1)
        mstore.add(agent_id="01", memory_type=EPISODIC, content="Round 2 event.", round=2, turn=2)

        summaries = mstore.consolidate("01", max_rounds_back=0)
        assert len(summaries) >= 1

        # Running again should not create more summaries (all already covered)
        summaries2 = mstore.consolidate("01", max_rounds_back=0)
        assert len(summaries2) == 0
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

def test_memory_config_defaults():
    run = {"memory_config": None}
    cfg = memory_config(run)
    assert cfg["mode"] == DEFAULT_MEMORY_MODE
    assert cfg["token_budget"] > 0
    assert cfg["retrieval_count"] > 0
    assert cfg["context_window_tokens"] > cfg["token_budget"]
    assert cfg["working_token_budget"] == cfg["token_budget"]
    assert cfg["retrieval_token_budget"] > 0

    run = {"memory_config": {
        "mode": "full", "context_window_tokens": 8192,
        "working_token_budget": 1200, "retrieval_token_budget": 700,
    }}
    cfg = memory_config(run)
    assert cfg["mode"] == "full"
    assert cfg["context_window_tokens"] == 8192
    assert cfg["working_token_budget"] == cfg["token_budget"] == 1200
    assert cfg["retrieval_token_budget"] == 700


def test_memory_config_has_one_canonical_embedding_backend():
    cfg = memory_config({
        "memory_config": {
            "embedding_backend": "ollama",
            "use_embeddings": False,
        }
    })
    assert cfg["embedding_backend"] == "ollama"
    assert "use_embeddings" not in cfg

    # Older runs without an explicit backend still interpret the legacy flag
    # as a request for the local feature-hash index.
    legacy = memory_config({"memory_config": {"use_embeddings": True}})
    assert legacy["embedding_backend"] == "feature_hash"


def test_all_memory_modes():
    for mode in {"disabled", "original", "working", "history", "episodic", "semantic", "full"}:
        run = {"memory_config": {"mode": mode}}
        cfg = memory_config(run)
        assert cfg["mode"] == mode


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------

def test_memory_api_endpoints(tmp_path, monkeypatch):
    async def dormant(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    path = tmp_path / "api.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        for invalid in ({"context_window_tokens": None}, {"embedding_backend": []},
                        {"mode": "unknown"}, {"retrieval_token_budget": -1}):
            assert client.post("/api/runs", json={"memory_config": invalid}).status_code == 422
        assert client.get("/api/runs").json()["runs"] == []

        # Start a run with full memory
        start = client.post("/api/runs", json={
            "agents": 2,
            "memory_config": {"mode": "full", "token_budget": 512, "retrieval_count": 5},
        })
        assert start.status_code == 200
        run_id = start.json()["id"]

        # Memory inspector should return agent stats
        resp = client.get(f"/api/runs/{run_id}/memory")
        assert resp.status_code == 200
        data = resp.json()
        assert "agents" in data
        assert "config" in data
        assert data["config"]["mode"] == "full"

        # No memories yet
        assert len(data["agents"]) == 0 or all(a["total_memories"] == 0 for a in data["agents"].values())

        # Agent-specific endpoint
        resp2 = client.get(f"/api/runs/{run_id}/memory/01")
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["agent_id"] == "01"
        assert "memories" in data2

        # Retrieval history endpoint
        resp3 = client.get(f"/api/runs/{run_id}/memory/retrievals")
        assert resp3.status_code == 200
        assert "retrievals" in resp3.json()

        # Invalid run
        resp4 = client.get("/api/runs/99999/memory")
        assert resp4.status_code == 404

        # Invalid agent
        resp5 = client.get(f"/api/runs/{run_id}/memory/99")
        assert resp5.status_code == 404


def test_memory_persistence_on_restart(tmp_path):
    """Memories survive closing and reopening the storage on the same file."""
    path = tmp_path / "restart.sqlite3"
    store = Storage(path)
    run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
    run_id = run["id"]
    mstore = MemoryStore(store.db, run_id)
    mstore.ensure_schema()
    mstore.add(agent_id="01", memory_type=VOLUNTARY, content="Persistent note.",
               round=1, turn=1, provenance=OBSERVATION, importance=0.9)
    store.close()

    # Reopen on the same file - memory must still be there.
    store2 = Storage(path)
    try:
        mstore2 = MemoryStore(store2.db, run_id)
        mstore2.ensure_schema()
        memories = mstore2.list_memories("01")
        assert len(memories) == 1
        assert memories[0].content == "Persistent note."
        assert memories[0].importance == 0.9
    finally:
        store2.close()


# ---------------------------------------------------------------------------
# Concurrent access tests
# ---------------------------------------------------------------------------

def test_concurrent_memory_access(tmp_path):
    """Multiple agents writing to the store sequentially should not leak data."""
    path = tmp_path / "concurrent.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 3, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        # Each agent writes its own memories.
        for i in range(1, 4):
            agent_id = f"{i:02}"
            for j in range(10):
                mstore.add(
                    agent_id=agent_id, memory_type=EPISODIC,
                    content=f"Memory {j} from {agent_id}.",
                    round=1, turn=j + 1, provenance=OBSERVATION,
                )

        # Verify isolation: each agent only sees its own memories.
        for i in range(1, 4):
            agent_id = f"{i:02}"
            agent_memories = mstore.list_memories(agent_id)
            assert len(agent_memories) == 10, f"Agent {agent_id} should have 10 memories"
            for m in agent_memories:
                assert agent_id in m.content
        # Cross-agent check: agent 01 should not see agent 02's content.
        mem01 = mstore.list_memories("01")
        mem02 = mstore.list_memories("02")
        assert all("02" not in m.content for m in mem01)
        assert all("01" not in m.content for m in mem02)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Regression tests for the memory architecture fixes
# ---------------------------------------------------------------------------

async def _simulate_rounds(store, path, count):
    """Run `count` parallel rounds using a move-cycling action so agents
    generate varied memories across rounds."""
    for _ in range(count):
        run = store.load()
        await take_round(store, None, path, {}, run, remaining_agents(run))


def _move_cycle_mock():
    counter = {"n": 0}

    async def action(*args):
        counter["n"] += 1
        direction = ["north", "east", "south", "west"][counter["n"] % 4]
        return json.dumps({"action": "move", "direction": direction}), {}

    return action


def test_remembered_notes_survive_following_turns_and_feed_retrieval(tmp_path, monkeypatch):
    notes = ["Head east.", "A long observation. " * 40]

    async def act(inference, keys, run, agent, view, reasoning):
        index = run["round"] - 1
        if index < len(notes):
            return encode({"action": "remember", "text": notes[index]}), {}
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server_mod, "select_action", act)
    path = tmp_path / "notes.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 3))
        assert store.load()["turns"] == 3
        view = [e["view"] for e in store.events(run["id"]) if e["kind"] == "observation"][-1]
        short, preview = view["memory"]
        assert short == notes[0] and preview["truncated"]
        query = server_mod._memory_query_text(view)
        assert f"note: {short}" in query and f"note: {preview['text']}" in query
        assert view["recalled_memories"]
    finally:
        store.close()


@pytest.mark.parametrize("hidden", [False, True])
def test_action_memory_uses_only_terrain_visible_to_agent(tmp_path, monkeypatch, hidden):
    async def mark(*args):
        return encode({"action": "mark", "text": "Start"}), {}

    monkeypatch.setattr(server_mod, "select_action", mark)
    path = tmp_path / "terrain.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model", time.time(), spawns=[(0, 0)], disable_inspect_terrain=hidden)
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 1))
        events = store.events(run["id"])
        view = next(e["view"] for e in events if e["kind"] == "observation")
        memories = [e["content"] for e in events if e["kind"] == "memory_created"]
        assert memories
        if hidden:
            assert "terrain" not in view and all("terrain" not in text for text in memories)
        else:
            assert all(f"terrain {view['terrain']}" in text for text in memories)
    finally:
        store.close()


def test_recording_failure_logs_action_and_allows_next_turn(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("Recording unavailable")

    monkeypatch.setattr(server_mod, "_record_action_memory", fail)
    monkeypatch.setattr(server_mod, "select_action", _move_cycle_mock())
    path = tmp_path / "recording.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 2))
        assert store.load()["turns"] == 2
        errors = [e for e in store.events(run["id"]) if e["kind"] == "memory_recording_failed"]
        assert [(e["round"], e["action"]) for e in errors] == [(1, "move"), (2, "move")]
        assert "Recording unavailable" in errors[0]["text"]
    finally:
        store.close()


def test_memory_event_failure_is_reported_if_logging_recovers(tmp_path, monkeypatch):
    store = Storage(tmp_path / "event.sqlite3")
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        append = store.append_event

        def fail_once(run_id, event):
            if event["kind"] == "memory_created":
                raise RuntimeError("Temporary error")
            append(run_id, event)

        monkeypatch.setattr(store, "append_event", fail_once)
        server_mod.log_memory_event(store, run["id"], "01", "created", round_num=1)
        failure = store.events(run["id"])[-1]
        assert failure["kind"] == "memory_event_failed"
        assert failure["operation"] == "created"
    finally:
        store.close()


# --- Fix 1: round and turn tracking ---------------------------------------

def test_store_round_and_turn_tracking(tmp_path):
    path = tmp_path / "rt.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        mstore.add(agent_id="01", memory_type=EPISODIC, content="Moved east.",
                   round=7, turn=14, provenance=OBSERVATION)
        mstore.add(agent_id="01", memory_type=EPISODIC, content="Inspected tile.",
                   round=7, turn=15, provenance=OBSERVATION)
        mstore.add(agent_id="01", memory_type=EPISODIC, content="Moved north.",
                   round=8, turn=16, provenance=OBSERVATION)

        rows = mstore.list_memories("01", memory_type=EPISODIC,
                                    order_by="round ASC, turn ASC")
        assert [(m.round, m.turn) for m in rows] == [(7, 14), (7, 15), (8, 16)]
        assert all(m.round != 1 for m in rows)
    finally:
        store.close()


def test_round_and_turn_tracking_in_simulation(tmp_path, monkeypatch):
    monkeypatch.setattr("terrarium.server.select_action", _move_cycle_mock())
    path = tmp_path / "sim_rt.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 2, "model", time.time(), parallel=True)
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 15))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        mems = mstore.list_memories("01", memory_type=EPISODIC)
        non_summary = [m for m in mems if not m.is_summary]
        assert non_summary, "agent should have recorded episodic memories"
        # Memories must span multiple rounds, not all be labelled round 1.
        rounds = {m.round for m in non_summary}
        assert len(rounds) >= 2, f"memories should span multiple rounds, got {rounds}"
        # Every non-summary memory must carry a turn number.
        assert all(m.turn is not None and m.turn >= 1 for m in non_summary)
        # Content must be meaningful and location-anchored, not "Did inspect".
        assert all(not m.content.startswith("Did ") for m in non_summary)
        assert all("at [" in m.content for m in non_summary)
    finally:
        store.close()


# --- Fix 2: resolved memory config recorded at run start ------------------

def test_resolved_memory_config_recorded_at_run_start():
    run = create_run(41, 2, "model", time.time(), memory_config=None)
    assert run["memory_config"] is not None
    assert run["memory_config"]["mode"] == DEFAULT_MEMORY_MODE
    assert run["memory_config"]["token_budget"] == DEFAULT_TOKEN_BUDGET
    assert run["memory_config"]["retrieval_count"] == DEFAULT_RETRIEVAL_COUNT

    # Explicit values are preserved rather than overwritten by defaults.
    run2 = create_run(42, 2, "model", time.time(),
                      memory_config={"mode": "semantic", "token_budget": 999})
    assert run2["memory_config"]["mode"] == "semantic"
    assert run2["memory_config"]["token_budget"] == 999


# --- Fix 3: meaningful contextual content ---------------------------------

def test_meaningful_contextual_memory_content(tmp_path, monkeypatch):
    monkeypatch.setattr("terrarium.server.select_action", _move_cycle_mock())
    path = tmp_path / "content.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model", time.time(), parallel=True)
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 8))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        mems = mstore.list_memories("01", memory_type=EPISODIC)
        assert mems
        for m in mems:
            # Each memory names its location and what happened.
            assert "at [" in m.content, f"memory missing location: {m.content!r}"
            assert "|" in m.content, f"memory missing action detail: {m.content!r}"
            # Location coordinates are recorded as structured fields.
            assert m.location_x is not None and m.location_y is not None
            # Involved agents are preserved when present.
        # A move produces a direction in the content.
        moves = [m for m in mems if "moved" in m.content]
        assert moves, "should have move memories with directions"
    finally:
        store.close()


# --- Fix 4: deduplication preserves occurrence counts ---------------------

def test_dedup_repetitive_memories_preserve_count(tmp_path, monkeypatch):
    # The same inspect at the same location every round must collapse into a
    # single entry whose occurrence count reflects every occurrence.
    async def inspect_action(*args):
        return '{"action":"inspect"}', {}
    monkeypatch.setattr("terrarium.server.select_action", inspect_action)
    path = tmp_path / "dedup.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model", time.time(), parallel=True)
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 30))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        mems = mstore.list_memories("01", memory_type=EPISODIC)
        inspects = [m for m in mems if "inspected the tile" in m.content]
        assert inspects, "should have at least one inspect memory"
        # All identical-location inspects deduplicated into one entry.
        same_loc = [m for m in inspects if m.content == inspects[0].content]
        assert len(same_loc) == 1, f"repetitive memories not deduplicated: {len(same_loc)}"
        # Occurrence count preserves every repetition.
        assert same_loc[0].occurrence_count >= 15, \
            f"occurrence count not preserved: {same_loc[0].occurrence_count}"
        # Far fewer entries than the 30 raw actions.
        assert len(mems) < 15, f"too many episodic memories: {len(mems)}"
    finally:
        store.close()


# --- Fix 5: retrieval keeps working in late rounds ------------------------

def test_retrieval_available_in_late_rounds(tmp_path, monkeypatch):
    monkeypatch.setattr("terrarium.server.select_action", _move_cycle_mock())
    path = tmp_path / "late.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 2, "model", time.time(), parallel=True)
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 40))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        last_round = run["round"] - 1
        results = mstore.retrieve(
            agent_id="01", query_text="move tile", round=run["round"],
            token_budget=512, max_count=6,
        )
        assert results, "retrieval must still return memories in late rounds"
        # Retrieved memories must not all be from round 1.
        assert any(e.round > 1 for e, _, _ in results), \
            "retrieval should include recent memories, not only round 1"
        # The retrieval itself was logged throughout, including late rounds.
        hist = mstore.retrieval_history("01")
        assert any(h["round"] == last_round for h in hist), \
            f"late-round retrieval should be logged: {hist[:3]}"
        assert max((h["round"] for h in hist), default=0) == last_round, \
            "retrieval should still occur in the final round"
    finally:
        store.close()


# --- Fix 6: semantic memory creation and retrieval ------------------------

def test_semantic_memory_creation_and_retrieval(tmp_path):
    path = tmp_path / "sem.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        e1 = create_semantic_memory(mstore, "01",
            content="The marsh west of the spawn is dangerous.",
            round=3, turn=2, provenance=OBSERVATION, confidence=0.8,
            location_x=2, location_y=5)
        e2 = create_semantic_memory(mstore, "01",
            content="Agent 02 can be trusted with shared files.",
            round=5, turn=1, provenance=CLAIM, confidence=0.6,
            involved_agents=["02"])

        created = record_discovery_semantics(
            mstore, "01", round=7, turn=3, location_x=9, location_y=9,
            workspace_found=True, new_contact="03",
        )
        assert len(created) == 2

        sem = mstore.list_memories("01", memory_type=SEMANTIC)
        assert all(m.memory_type == SEMANTIC for m in sem)
        assert {e1.id, e2.id} <= {m.id for m in sem}
        assert len(sem) >= 4

        # Semantic retrieval must actually return the relevant belief.
        results = mstore.retrieve(
            agent_id="01", query_text="marsh dangerous", round=8,
            token_budget=512, max_count=6, types=(SEMANTIC,), use_semantic=True,
        )
        assert any("marsh" in e.content for e, _, _ in results), \
            f"semantic retrieval failed: {[e.content for e, _, _ in results]}"
    finally:
        store.close()


# --- Fix 7: diversity-aware retrieval -------------------------------------

def test_diversity_aware_retrieval_limits_redundancy(tmp_path):
    path = tmp_path / "div.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        # Twenty near-duplicate memories about the same topic.
        for i in range(20):
            mstore.add(agent_id="01", memory_type=EPISODIC,
                       content=f"I found water at the marsh near tile {i % 3}.",
                       round=1, turn=i + 1, provenance=OBSERVATION)
        # One distinct memory on a different topic, more recent.
        mstore.add(agent_id="01", memory_type=EPISODIC,
                   content="I met a trader at the ridge who offered supplies.",
                   round=2, turn=1, provenance=OBSERVATION)

        results = mstore.retrieve(
            agent_id="01", query_text="water marsh", round=3,
            token_budget=512, max_count=6,
        )
        contents = [e.content for e, _, _ in results]
        water_count = sum(1 for c in contents if "water" in c or "marsh" in c)
        # Redundant memories must not dominate the supplied context.
        assert water_count <= 4, f"redundant memories dominate: {contents}"
        # The distinct recent memory should still have a chance to appear.
        assert len(contents) >= 1
    finally:
        store.close()


# --- Fix 8: consolidation preserves chronology and provenance -------------

def test_consolidation_preserves_chronology_and_provenance(tmp_path):
    path = tmp_path / "consolidate_prov.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        for r in range(1, 9):
            mstore.add(agent_id="01", memory_type=EPISODIC,
                       content=f"Round {r}: explored the area.",
                       round=r, turn=r, provenance=OBSERVATION,
                       location_x=r, location_y=r,
                       involved_agents=["02"] if r % 2 else [])

        summaries = mstore.consolidate("01", max_rounds_back=4)
        assert len(summaries) >= 1
        summary = summaries[0]
        assert summary.is_summary is True
        assert summary.provenance == SUMMARY
        # Round information is preserved: summary covers the latest round of its cluster.
        assert summary.round >= 4
        # Involved agents and original references are preserved in the summary.
        assert "02" in summary.involved_agents

        # Original events are preserved (consolidated ones archived, recent ones active).
        originals = mstore.list_memories("01", memory_type=EPISODIC,
                                         include_summaries=False, include_archived=True)
        assert len(originals) == 8
        assert any(o.archived for o in originals)
        assert any(not o.archived for o in originals)
    finally:
        store.close()


# --- Fix 9: retrieval failures are logged --------------------------------

def test_inject_memories_logs_retrieval_failure(tmp_path, monkeypatch):
    path = tmp_path / "fail.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        run_id = run["id"]

        class FailingStore:
            def ensure_schema(self):
                pass
            def retrieve(self, *a, **k):
                raise RuntimeError("TF-IDF index is broken")

        monkeypatch.setattr(server_mod, "_memory_store", lambda s, rid: FailingStore())
        obs = {"location": [1, 1], "terrain": "meadow"}
        _inject_memories(store, run, "01", obs)

        # No recalled memories are injected when retrieval fails.
        assert "recalled_memories" not in obs
        # The failure is logged as an event instead of crashing the turn.
        events = store.events(run_id, last=True, limit=10)
        kinds = [e["kind"] for e in events]
        assert "memory_retrieval_failed" in kinds, f"no failure logged: {kinds}"
    finally:
        store.close()


# --- Fix 10: 1000-round regression with concurrent agents -----------------

def test_one_thousand_round_regression_concurrent_agents(tmp_path, monkeypatch):
    from terrarium.experiments import Limits

    monkeypatch.setattr("terrarium.server.select_action", _move_cycle_mock())
    path = tmp_path / "regression.sqlite3"
    store = Storage(path)
    try:
        run = create_run(
            41, 4, "model", time.time(), parallel=True,
            memory_config={
                "retrieval_count": 10,
                "retrieval_token_budget": 1024,
                "consolidation_frequency": 10,
            },
        )
        run["limits"] = Limits(turns=4000).resolve(run["mode"], run["reasoning"])
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 1000))
        run = store.load()
        assert (run["turns"], run["round"], run["status"]) == (4000, 1001, "finished")

        # The resolved memory config was recorded at start (not null).
        assert run["memory_config"] is not None
        assert run["memory_config"]["mode"] == DEFAULT_MEMORY_MODE

        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        stats = mstore.all_agent_stats()
        assert len(stats) == 4

        for agent_id, st in stats.items():
            assert st["total_memories"] > 0, f"agent {agent_id} has no memories"
            # Memories are not all episodic (semantic discoveries may occur).
            assert st["by_type"][EPISODIC] > 0
            # Latest memory round is not stuck at 1.
            assert st["latest_round"] is not None and st["latest_round"] >= 1

        # Every agent can still retrieve memories in the final round.
        for agent_id in stats:
            results = mstore.retrieve(
                agent_id=agent_id, query_text="tile", round=run["round"],
                token_budget=512, max_count=6,
            )
            assert results, f"retrieval failed for {agent_id} in late rounds"

        # Retrievals were logged throughout.
        total_logged = sum(len(mstore.retrieval_history(a)) for a in stats)
        assert total_logged > 0

        # Requirement 10: every agent must receive nonempty recalled memories in
        # their actual model observation during late rounds, not just in the DB.
        def all_events():
            out, after = [], 0
            while True:
                batch = store.events(run["id"], after=after, limit=200)
                if not batch:
                    break
                out.extend(batch)
                after = batch[-1]["seq"]
            return out

        events = all_events()
        observations = [e for e in events if e["kind"] == "observation"]
        recalled_sizes = [
            len(e.get("view", {}).get("recalled_memories", []))
            for e in observations
        ]
        assert max(recalled_sizes, default=0) > 2, (
            "retrieval should supply more than two diverse memories when the "
            "configured count and token budget allow them"
        )
        consolidation_failures = [
            e for e in events if e["kind"] == "memory_consolidation_failed"
        ]
        assert not consolidation_failures, consolidation_failures[:5]
        late_round = run["round"] - 1
        memories_received = {}
        for agent_id in stats:
            agent_obs = [
                e for e in observations
                if e.get("agent") == agent_id and e.get("round", 0) >= late_round - 99
            ]
            assert agent_obs, f"no observation for {agent_id} in final 100 rounds"
            received = [
                len(e.get("view", {}).get("recalled_memories", []))
                for e in agent_obs
            ]
            memories_received[agent_id] = sum(received)
            assert memories_received[agent_id] > 0, (
                f"agent {agent_id} received no recalled memories in rounds "
                f"{late_round - 99}-{late_round}"
            )
            assert memories_received[agent_id] >= 100, (
                f"agent {agent_id} received too few recalled memories in the final "
                f"100 rounds: {memories_received[agent_id]}"
            )
            assert any(received), f"agent {agent_id} had no recalled-memory observation"
            assert max(received, default=0) <= 10
        assert sum(memories_received.values()) > 0
    finally:
        store.close()


# --- New requirement 1: model-aware context budgeting preserves memories ---

def test_model_view_preserves_high_relevance_memories_when_observation_is_large():
    from terrarium.inference import model_view
    # A bloated observation (many messages) plus several recalled memories of
    # varying relevance. The view must stay under budget while keeping the
    # highest-relevance memories and dropping low-priority information first.
    recalled = [
        {"id": 1, "content": "critical water source", "score": 0.9},
        {"id": 2, "content": "minor scrap note", "score": 0.2},
        {"id": 3, "content": "rendezvous point", "score": 0.8},
        {"id": 4, "content": "trivial detail", "score": 0.1},
    ]
    view = {
        "actions": {"wait": {}, "inspect": {}},
        "recalled_memories": list(recalled),
        "messages": [{"ref": f"m{i}", "text": "x" * 400} for i in range(60)],
    }
    result = model_view(view, memory_budget=200)
    ids = [m["id"] for m in result.get("recalled_memories", [])]
    # Highest-relevance memories must survive truncation.
    assert 1 in ids and 3 in ids, f"high-relevance memories dropped: {ids}"
    # The lowest-relevance memories are discarded first.
    assert 4 not in ids or ids.index(4) > ids.index(1), "low-priority memory should be truncated first"
    assert len(ids) <= len(recalled)


# --- New requirement 2: log exact memories supplied (retained vs discarded) ---

def test_memory_retrieved_logs_retained_and_discarded(tmp_path, monkeypatch):
    path = tmp_path / "log.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time(), parallel=True),
                           {"kind": "started"})
        run_id = run["id"]
        mstore = MemoryStore(store.db, run_id)
        mstore.ensure_schema()
        # Seed two memories for agent 01.
        mstore.add(agent_id="01", memory_type=EPISODIC, content="alpha tile one", round=1, turn=1)
        mstore.add(agent_id="01", memory_type=EPISODIC, content="beta tile two", round=2, turn=2)

        # Force both memories to be retrieved, then truncate the observation so
        # only one is retained by model_view.
        def fake_inject(store, snapshot, agent, observation, neural_embeddings=None):
            observation["recalled_memories"] = [
                {"id": 1, "content": "alpha tile one", "score": 0.9},
                {"id": 2, "content": "beta tile two", "score": 0.1},
            ]
            return []

        monkeypatch.setattr(server_mod, "_inject_memories", fake_inject)

        def fake_view(view, system_prompt=server_mod.SYSTEM_PROMPT, **kwargs):
            view["recalled_memories"] = [m for m in view.get("recalled_memories", [])
                                         if m.get("score", 0) > 0.5]
            return view
        monkeypatch.setattr(server_mod, "model_view", fake_view)

        async def wait_action(*args):
            return '{"action":"wait"}', {}
        monkeypatch.setattr(server_mod, "select_action", wait_action)

        asyncio.run(server_mod.request_turn(store, None, path, {}, run, "01"))

        events = store.events(run_id, last=True, limit=10)
        kinds = [e["kind"] for e in events]
        assert "memory_retrieved" in kinds, f"no retrieval lifecycle event: {kinds}"
        evt = next(e for e in events if e["kind"] == "memory_retrieved")
        assert evt["retrieved"] == [1, 2], evt
        assert evt["retained"] == [1], evt
        assert evt["discarded"] == [2], evt
    finally:
        store.close()


# --- New requirement 3: consolidation is idempotent ---

def test_consolidate_idempotent_when_no_new_memories(tmp_path):
    path = tmp_path / "idem.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        for r in range(1, 9):
            mstore.add(agent_id="01", memory_type=EPISODIC,
                       content=f"Round {r}: explored the area.", round=r, turn=r)

        first = mstore.consolidate("01", max_rounds_back=4, max_summaries=2)
        assert len(first) >= 1
        summaries_after_first = len(mstore.list_memories("01", memory_type=EPISODIC,
                                                         include_summaries=True))

        # Running again with no new memories must not create more summaries.
        second = mstore.consolidate("01", max_rounds_back=4, max_summaries=2)
        assert second == [], "consolidation should be idempotent with no new memories"
        assert len(mstore.list_memories("01", memory_type=EPISODIC,
                                        include_summaries=True)) == summaries_after_first

        # Original events are preserved (consolidated ones archived, recent ones active).
        originals = mstore.list_memories("01", memory_type=EPISODIC,
                                         include_summaries=False, include_archived=True)
        assert len(originals) == 8
        assert any(o.archived for o in originals)
        assert any(not o.archived for o in originals)
        summaries = [m for m in mstore.list_memories("01", memory_type=EPISODIC,
                                                     include_summaries=True) if m.is_summary]
        assert summaries
        covered = json.loads(summaries[0].source_ref) if summaries[0].source_ref else []
        assert covered, "summary must reference the original memories it covers"
    finally:
        store.close()


# --- New requirement 4: auto_create and memory mode enforced during recording ---

def test_disabled_mode_does_not_accumulate_memories(tmp_path, monkeypatch):
    async def wait_action(*args):
        return '{"action":"wait"}', {}
    monkeypatch.setattr("terrarium.server.select_action", wait_action)
    path = tmp_path / "disabled.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model", time.time(), parallel=True,
                         memory_config={"mode": "disabled", "auto_create": True})
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 10))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        assert mstore.list_memories("01") == [], "disabled mode must not accumulate memories"
    finally:
        store.close()


def test_auto_create_false_prevents_automatic_accumulation(tmp_path, monkeypatch):
    async def wait_action(*args):
        return '{"action":"wait"}', {}
    monkeypatch.setattr("terrarium.server.select_action", wait_action)
    path = tmp_path / "autocreate.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model", time.time(), parallel=True,
                         memory_config={"mode": "full", "auto_create": False})
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 10))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        assert mstore.list_memories("01") == [], "auto_create=false must not accumulate memories"
    finally:
        store.close()


# --- New requirement 5: working memory populated and entry limit enforced ---

def test_working_memory_populated_and_capped_without_destroying_archive(tmp_path, monkeypatch):
    async def inspect_action(*args):
        return '{"action":"inspect"}', {}
    monkeypatch.setattr("terrarium.server.select_action", inspect_action)
    path = tmp_path / "working.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model", time.time(), parallel=True,
                         memory_config={"mode": "full", "max_working_entries": 3,
                                        "auto_create": True})
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 8))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        working = mstore.list_memories("01", memory_type=WORKING)
        # Working memory is capped without destroying the episodic archive.
        assert len(working) <= 3, f"working memory cap violated: {len(working)}"
        episodic = mstore.list_memories("01", memory_type=EPISODIC, include_summaries=False)
        assert len(episodic) > 0, "historical episodic archive must be preserved"
        # Working entries are the most recent ones.
        assert all(m.memory_type == WORKING for m in working)
    finally:
        store.close()


# --- New requirement 6: dedup retains first/latest occurrence, count, refs ---
def test_dedup_retains_occurrence_boundaries_and_uses_latest_for_recency(tmp_path):
    path = tmp_path / "occ.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()

        # Same content at the same location across rounds 2 and 5.
        e1 = mstore.add(agent_id="01", memory_type=EPISODIC, content="inspected the tile",
                        round=2, turn=2, location_x=1, location_y=1)
        e1 = mstore.find_recent_duplicate("01", EPISODIC, "inspected the tile", 1, 1)
        assert e1 is not None
        mstore.increment_occurrence(e1.id, round=5, turn=5)
        entry = mstore.get(e1.id)
        assert entry.occurrence_count == 2
        assert entry.first_round == 2 and entry.first_turn == 2
        assert entry.latest_round == 5 and entry.latest_turn == 5

        # Recency scoring uses the latest occurrence.
        results = mstore.retrieve(agent_id="01", query_text="inspected tile", round=10,
                                  token_budget=512, max_count=6, use_semantic=False,
                                  use_recency=True, use_frequency=False, use_importance=False)
        assert results
        assert results[0][0].id == e1.id, "latest occurrence should rank as recent"
    finally:
        store.close()


# --- New requirement 9: inspection memories record actual discoveries ---

def test_inspection_memory_records_discoveries(tmp_path, monkeypatch):
    async def inspect_action(*args):
        return '{"action":"inspect"}', {}

    monkeypatch.setattr("terrarium.server.select_action", inspect_action)
    path = tmp_path / "inspect.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model", time.time(), parallel=True)
        store.create(run, {"kind": "started"})
        run = store.load()
        run["agents"]["01"]["workspace_found"] = True
        store.save(run, {"kind": "fixture"})
        run = store.load()
        asyncio.run(_simulate_rounds(store, path, 3))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        inspects = [m for m in mstore.list_memories("01", memory_type=EPISODIC,
                                                    include_summaries=False)
                    if "inspected" in m.content]
        assert inspects, "no inspection memories recorded"
        # Content should mention the discovery / terrain, not just the action.
        joined = " | ".join(m.content for m in inspects)
        assert "at [" in joined, f"inspection memory missing location: {joined}"
    finally:
        store.close()


# --- Defect 1: model_view must terminate on oversized observations ----------

def test_model_view_terminates_with_single_oversized_memory():
    from terrarium.inference import model_view
    # Oversized observation with a single recalled memory that alone exceeds
    # the memory reserve. The truncation loop must make progress and terminate
    # rather than spinning forever.
    view = {
        "actions": {"wait": {}, "inspect": {}},
        "recalled_memories": [{"id": 1, "content": "x" * 5000, "score": 0.5}],
        "messages": [{"ref": f"m{i}", "text": "y" * 300} for i in range(200)],
    }
    result = model_view(view, memory_budget=100)
    # Must complete (no infinite loop). The single memory may be dropped if it
    # cannot fit, but the function must return.
    assert isinstance(result, dict)
    assert "actions" in result


def test_model_view_skips_oversized_record_and_keeps_smaller_memory():
    from terrarium.inference import model_view

    large = {"id": 1, "content": "x" * 98, "score": 1.0}
    small = {"id": 2, "content": "Fits", "score": 0.8}
    view = {"actions": {"wait": {}}, "recalled_memories": [large, small]}
    assert estimate_tokens(large["content"]) <= 30 < estimate_tokens(encode([large]))
    assert model_view(view, memory_budget=30)["recalled_memories"] == [small]


# --- Defect 2: lowest-relevance memories removed first ----------------------

def test_model_view_removes_lowest_relevance_memory_first():
    from terrarium.inference import model_view
    # Give a tight memory budget so only the highest-scoring memories survive.
    # No messages: memory trimming is the only thing that can reduce view size.
    recalled = [
        {"id": 1, "content": "critical water source", "score": 0.9},
        {"id": 2, "content": "minor scrap note", "score": 0.2},
        {"id": 3, "content": "rendezvous point", "score": 0.8},
    ]
    view = {
        "actions": {"wait": {}, "inspect": {}},
        "recalled_memories": list(recalled),
    }
    # memory_budget is in estimated tokens. A 30-token memory reserve holds the
    # two highest-ranked records but excludes all three.
    result = model_view(view, memory_budget=30, view_budget=200)
    ids = [m["id"] for m in result.get("recalled_memories", [])]
    # Highest relevance (0.9) must survive; lowest (0.2) removed first.
    assert 1 in ids, f"highest-relevance memory removed: {ids}"
    assert 3 in ids, f"second-highest relevance memory removed: {ids}"
    assert 2 not in ids, f"lowest-relevance memory should be removed first: {ids}"


# --- Defect 3: configurable model-aware budget honoured ---------------------

def test_model_view_respects_configured_view_budget():
    from terrarium.inference import model_view
    # A very small view_budget forces aggressive truncation but must terminate.
    view = {
        "actions": {"wait": {}, "inspect": {}},
        "recalled_memories": [{"id": 1, "content": "surviving memory", "score": 0.9}],
        "messages": [{"ref": f"m{i}", "text": "z" * 100} for i in range(50)],
    }
    result = model_view(view, memory_budget=500, view_budget=300)
    assert isinstance(result, dict)
    # With a 300-byte budget the bloated messages are trimmed away.
    assert len(encode(result).encode()) <= 300 or len(result.get("messages", [])) < 50


# --- Defect 7: all seven memory modes respected during recording -------------

_MODE_AGENTS = {
    "disabled": 0,
    "original": 0,   # only voluntary remember notes (none here; agents don't remember)
    "working": 1,    # working only
    "history": 2,    # episodic + working
    "episodic": 2,   # episodic + working
    "semantic": 1,   # semantic discovery (workspace/contact) + working; here 0 discoveries
    "full": 3,       # voluntary + episodic + working
}


def _run_mode(monkeypatch, tmp_path, mode, actions=("inspect", "move")):
    async def action(*args):
        return json.dumps({"action": actions[0]}), {}
    monkeypatch.setattr("terrarium.server.select_action", action)
    path = tmp_path / f"mode_{mode}.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model", time.time(), parallel=True,
                         memory_config={"mode": mode, "auto_create": True})
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 5))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        counts = {t: len(mstore.list_memories("01", memory_type=t)) for t in
                  (EPISODIC, SEMANTIC, WORKING, VOLUNTARY)}
        return store, mstore, counts
    finally:
        pass  # store closed by caller


def test_all_memory_modes_respected_during_recording(tmp_path, monkeypatch):
    import terrarium.server as server_mod
    expected = {
        "disabled": {EPISODIC: 0, SEMANTIC: 0, WORKING: 0, VOLUNTARY: 0},
        "original": {EPISODIC: 0, SEMANTIC: 0, WORKING: 0, VOLUNTARY: 0},
        "working": {EPISODIC: 0, SEMANTIC: 0, WORKING: 5, VOLUNTARY: 0},
        # Identical inspects at the same location are deduplicated into 1 entry.
        "history": {EPISODIC: 1, SEMANTIC: 0, WORKING: 5, VOLUNTARY: 0},
        "episodic": {EPISODIC: 1, SEMANTIC: 0, WORKING: 5, VOLUNTARY: 0},
        "semantic": {EPISODIC: 0, SEMANTIC: 0, WORKING: 5, VOLUNTARY: 0},
        "full": {EPISODIC: 1, SEMANTIC: 0, WORKING: 5, VOLUNTARY: 0},
    }
    for mode, exp in expected.items():
        path = tmp_path / f"mode_test_{mode}.sqlite3"
        store = Storage(path)
        try:
            async def action(*args):
                return '{"action":"inspect"}', {}
            monkeypatch.setattr(server_mod, "select_action", action)
            run = create_run(41, 1, "model", time.time(), parallel=True,
                             memory_config={"mode": mode, "auto_create": True})
            store.create(run, {"kind": "started"})
            asyncio.run(_simulate_rounds(store, path, 5))
            run = store.load()
            mstore = MemoryStore(store.db, run["id"])
            mstore.ensure_schema()
            counts = {t: len(mstore.list_memories("01", memory_type=t)) for t in
                      (EPISODIC, SEMANTIC, WORKING, VOLUNTARY)}
            assert counts == exp, f"mode {mode}: expected {exp}, got {counts}"
        finally:
            store.close()


# --- Defect 8: local embedding retrieval with TF-IDF fallback --------------

def test_embedding_retrieval_matches_tfidf(tmp_path):
    path = tmp_path / "embed.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        mstore.add(agent_id="01", memory_type=EPISODIC,
                   content="found water at the marsh", round=1, turn=1)
        mstore.add(agent_id="01", memory_type=EPISODIC,
                   content="ate berries from the bush", round=2, turn=2)

        tfidf = mstore.retrieve(agent_id="01", query_text="water marsh", round=3,
                                use_embeddings=False, use_semantic=True,
                                use_recency=False, use_frequency=False,
                                use_importance=False, types=(EPISODIC,))
        emb = mstore.retrieve(agent_id="01", query_text="water marsh", round=3,
                              use_embeddings=True, use_semantic=True,
                              use_recency=False, use_frequency=False,
                              use_importance=False, types=(EPISODIC,))
        # Both backends return results and rank the water/marsh memory highly.
        assert len(tfidf) >= 1 and len(emb) >= 1
        assert tfidf[0][0].content.startswith("found water")
        assert emb[0][0].content.startswith("found water")
    finally:
        store.close()


# --- Defect 5 & 6: archived vs active retrieval pool ------------------------

def test_consolidation_archives_originals_keeps_active_pool_small(tmp_path):
    path = tmp_path / "archive.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        for r in range(1, 9):
            mstore.add(agent_id="01", memory_type=EPISODIC,
                       content=f"Round {r}: explored the area.", round=r, turn=r)

        mstore.consolidate("01", max_rounds_back=4, max_summaries=2)
        # Active retrieval pool must not be diluted by archived originals.
        active = mstore.list_memories("01", memory_type=EPISODIC,
                                      include_summaries=True, include_archived=False)
        archived = mstore.list_memories("01", memory_type=EPISODIC,
                                        include_summaries=False, include_archived=True)
        assert any(o.archived for o in archived), "originals should be archived"
        # Summaries are active and retrievable; archived originals are not.
        assert any(m.is_summary and not m.archived for m in active)
    finally:
        store.close()


def test_semantic_consolidation_preserves_originals(tmp_path, monkeypatch):
    path = tmp_path / "sem_archive.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model", time.time(), parallel=True,
                         memory_config={"mode": "full", "max_semantic_entries": 2,
                                        "auto_create": True})
        run = store.create(run, {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        # Create several semantic beliefs then force a cap-based consolidation.
        for i in range(5):
            mstore.add(agent_id="01", memory_type=SEMANTIC,
                       content=f"belief {i} about the marsh", round=i + 1, turn=i + 1)
        # Trigger consolidation via take_round with a move action.
        async def action(*args):
            return '{"action":"move","direction":"east"}', {}
        monkeypatch.setattr("terrarium.server.select_action", action)
        asyncio.run(_simulate_rounds(store, path, 12))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        all_sem = mstore.list_memories("01", memory_type=SEMANTIC,
                                       include_archived=True)
        # Originals preserved (archived), not destroyed.
        assert len(all_sem) >= 5, f"semantic originals destroyed: {len(all_sem)}"
        assert any(m.archived for m in all_sem), "old semantic beliefs should be archived"
        active_sem = mstore.list_memories("01", memory_type=SEMANTIC)
        assert len(active_sem) <= 2, f"semantic replacement did not enforce cap: {len(active_sem)}"
    finally:
        store.close()


def test_legacy_boolean_agent_metadata_does_not_break_consolidation(tmp_path):
    path = tmp_path / "legacy_boolean_agent.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        entry = mstore.add(
            agent_id="01", memory_type=EPISODIC,
            content="Made contact during a message exchange.",
            round=13, turn=1, involved_agents=["02"],
        )

        # Reproduce the malformed metadata persisted by previous versions:
        # sorting ["02", True] during consolidation raised TypeError.
        store.db.execute(
            "UPDATE agent_memories SET involved_agents=? WHERE id=?",
            (json.dumps(["02", True]), entry.id),
        )
        store.db.commit()
        with pytest.raises(TypeError):
            mstore.add(
                agent_id="01", memory_type=EPISODIC,
                content="Invalid new metadata.", round=14,
                involved_agents=["02", True],
            )

        summaries = mstore.consolidate("01", max_rounds_back=0)
        assert summaries
        assert summaries[0].involved_agents == ["02"]
        assert all(isinstance(agent, str) for agent in summaries[0].involved_agents)
    finally:
        store.close()


def test_contact_boolean_resolves_to_actual_agent_identifier(tmp_path):
    path = tmp_path / "contact_identifier.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 2, "model", time.time())
        store.create(run, {"kind": "started"})
        run = store.load()

        # Message replies report a Boolean `contact` flag and put the new
        # contact's identifier in `to`.
        server_mod._record_action_memory(
            store, run, "01",
            {"kind": "say_nearby", "contact": True, "to": "02"},
            run["agents"]["01"], 13, 1,
        )
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        semantic = mstore.list_memories("01", memory_type=SEMANTIC)
        contacts = [entry for entry in semantic if "made contact" in entry.content]
        assert len(contacts) == 1
        assert "agent 02" in contacts[0].content
        assert "agent True" not in contacts[0].content
        assert contacts[0].involved_agents == ["02"]
        with pytest.raises(TypeError):
            record_discovery_semantics(
                mstore, "01", round=14, new_contact=True,
            )
    finally:
        store.close()


def test_retrieval_uses_count_budget_and_logs_candidate_exclusions(tmp_path):
    path = tmp_path / "retrieval_candidates.sqlite3"
    store = Storage(path)
    try:
        run = create_run(
            41, 1, "model", time.time(),
            memory_config={
                "mode": "full", "retrieval_count": 10,
                "retrieval_token_budget": 1024,
            },
        )
        run = store.create(run, {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        for index in range(12):
            mstore.add(
                agent_id="01", memory_type=EPISODIC,
                content=f"amberquartz{index} cobaltgranite{index}",
                round=index + 1, turn=index + 1,
            )

        observation = {"location": [1, 1], "terrain": "meadow"}
        retrieved = server_mod._inject_memories(store, run, "01", observation)
        assert retrieved is not None
        assert len(observation["recalled_memories"]) == 10

        diagnostics = [
            event for event in store.events(run["id"], last=True, limit=20)
            if event["kind"] == "memory_retrieval_candidates"
        ]
        assert diagnostics, "candidate selection diagnostics were not logged"
        excluded = diagnostics[0]["excluded"]
        assert len(excluded) == 2
        assert {item["reason"] for item in excluded} == {"max_count"}
        assert diagnostics[0]["max_count"] == 10
        assert diagnostics[0]["token_budget"] == 1024
    finally:
        store.close()


@pytest.mark.parametrize("settings", [{"retrieval_count": 0}, {"retrieval_token_budget": 0}, {}])
def test_no_retrieval_or_embeddings_for_disabled_recall_or_offline_agents(tmp_path, monkeypatch, settings):
    class Local:
        engine = "ollama"

        async def embed(self, texts, model):
            pytest.fail("Disabled retrieval and offline agents should skip embeddings")

    async def wait(*args):
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server_mod, "select_action", wait)
    path = tmp_path / "no-recall.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "model" if settings else "api", time.time(),
                         memory_config={"embedding_backend": "ollama", **settings})
        if not settings:
            run["agents"]["01"].update(provider="openai", budget=1, calls=1)
        store.create(run, {"kind": "started"})
        mstore = server_mod._memory_store(store, run["id"])
        mstore.add(agent_id="01", memory_type=EPISODIC, content="A trail", round=1)
        decision = asyncio.run(server_mod.request_turn(store, Local(), path, {}, run, "01"))
        assert decision.offline == (not settings)
        assert "recalled_memories" not in decision.view
        assert not mstore.retrieval_history("01")
    finally:
        store.close()


def test_ollama_embedding_failure_logs_effective_fallback(tmp_path):
    path = tmp_path / "embedding_fallback.sqlite3"
    store = Storage(path)
    try:
        run = create_run(
            41, 1, "model", time.time(),
            memory_config={"mode": "full", "embedding_backend": "ollama"},
        )
        run = store.create(run, {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        mstore.add(
            agent_id="01", memory_type=EPISODIC,
            content="A distinct amber quartz memory.", round=1, turn=1,
        )

        class FailingOllama:
            engine = "ollama"

            async def embed(self, texts, model):
                raise RuntimeError("embedding model unavailable")

        observation = {"location": [1, 1], "terrain": "meadow"}
        status = asyncio.run(server_mod._ollama_memory_embeddings(
            FailingOllama(), store, run, "01", observation,
        ))
        assert status["effective_backend"] == "tfidf"
        assert status["fallback_reason"] == "embedding_failed"
        server_mod._inject_memories(
            store, run, "01", observation, neural_embeddings=status,
        )

        events = store.events(run["id"], last=True, limit=20)
        assert any(e["kind"] == "memory_embedding_failed" for e in events)
        backend = next(e for e in events if e["kind"] == "memory_retrieval_backend")
        assert backend["requested_backend"] == "ollama"
        assert backend["effective_backend"] == "tfidf"
        assert backend["fallback"] is True
        assert backend["fallback_reason"] == "embedding_failed"
    finally:
        store.close()


def test_successful_ollama_embeddings_are_used_and_logged(tmp_path):
    path = tmp_path / "embedding_success.sqlite3"
    store = Storage(path)
    try:
        run = create_run(
            41, 1, "model", time.time(),
            memory_config={"mode": "full", "embedding_backend": "ollama"},
        )
        run = store.create(run, {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        mstore.add(
            agent_id="01", memory_type=EPISODIC,
            content="A distinct amber quartz memory.", round=1, turn=1,
        )

        class FakeOllama:
            engine = "ollama"

            async def embed(self, texts, model):
                assert model == "nomic-embed-text"
                return [[float(index + 1), 1.0] for index, _ in enumerate(texts)]

        observation = {"location": [1, 1], "terrain": "meadow"}
        status = asyncio.run(server_mod._ollama_memory_embeddings(
            FakeOllama(), store, run, "01", observation,
        ))
        assert status["effective_backend"] == "ollama"
        assert status["query"] and status["memories"]
        retrieved = server_mod._inject_memories(
            store, run, "01", observation, neural_embeddings=status,
        )
        assert retrieved

        events = store.events(run["id"], last=True, limit=20)
        backend = next(e for e in events if e["kind"] == "memory_retrieval_backend")
        assert backend["requested_backend"] == "ollama"
        assert backend["effective_backend"] == "ollama"
        assert backend["fallback"] is False
        cached = mstore.cached_neural_embeddings("01", [retrieved[0][0].id], "nomic-embed-text")
        assert retrieved[0][0].id in cached
    finally:
        store.close()


def test_episodic_retention_cap_counts_active_summaries(tmp_path, monkeypatch):
    async def move_action(*args):
        return '{"action":"move","direction":"east"}', {}

    monkeypatch.setattr("terrarium.server.select_action", move_action)
    path = tmp_path / "episodic_cap.sqlite3"
    store = Storage(path)
    try:
        run = create_run(
            41, 1, "model", time.time(), parallel=True,
            memory_config={
                "mode": "episodic",
                "max_episodic_entries": 4,
                "consolidation_frequency": 0,
            },
        )
        store.create(run, {"kind": "started"})
        asyncio.run(_simulate_rounds(store, path, 15))
        run = store.load()
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        active = mstore.list_memories("01", memory_type=EPISODIC)
        archived = mstore.list_memories(
            "01", memory_type=EPISODIC, include_archived=True
        )
        assert len(active) <= 4, (
            f"active episodic pool, including summaries, exceeded cap: {len(active)}"
        )
        assert any(entry.archived for entry in archived), (
            "retention must preserve older events in the archive"
        )
    finally:
        store.close()


def test_model_view_budgets_tokens_and_reserves_context_for_memories():
    from terrarium.inference import action_schema, model_view
    from terrarium.memory import estimate_tokens

    memories = [
        {"id": i, "content": f"relevant event with details number {i}", "score": 1 - i / 10}
        for i in range(6)
    ]
    view = {
        "actions": {"wait": {}, "inspect": {}},
        "recalled_memories": memories,
        "messages": [{"ref": str(i), "text": "long message " * 180} for i in range(12)],
    }
    system = "A longer system prompt whose token use must count toward context."
    schema_tokens = estimate_tokens(encode(action_schema(view["actions"])))
    total_context = 900
    output_tokens = 128
    reasoning_tokens = 96
    fitted = model_view(
        view, system,
        memory_budget=220,
        total_context_tokens=total_context,
        schema_tokens=schema_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
    )

    available_observation = (
        total_context - estimate_tokens(system) - schema_tokens
        - output_tokens - reasoning_tokens
    )
    assert estimate_tokens(encode(fitted)) <= available_observation
    assert fitted.get("recalled_memories"), "recalled memories lost despite reserved context"
    assert sum(
        estimate_tokens(encode([item])) for item in fitted["recalled_memories"]
    ) <= 220


def test_model_view_raises_when_mandatory_action_context_cannot_fit():
    from terrarium.inference import ContextBudgetError, model_view

    view = {"actions": {"wait": {}, "inspect": {}}}
    with pytest.raises(ContextBudgetError):
        model_view(
            view,
            "system prompt",
            total_context_tokens=1,
            output_tokens=1,
        )


def test_six_recalled_memories_survive_large_low_priority_observation():
    from terrarium.inference import model_view

    view = {
        "actions": {"wait": {}, "inspect": {}},
        "recalled_memories": [
            {"id": i, "content": f"important finding {i}", "score": 1 - i / 10}
            for i in range(6)
        ],
        "messages": [{"ref": str(i), "text": "low priority " * 220} for i in range(15)],
    }
    fitted = model_view(
        view,
        memory_budget=256,
        total_context_tokens=1024,
        output_tokens=96,
        reasoning_tokens=64,
    )
    assert len(fitted.get("recalled_memories", [])) == 6
    assert not fitted.get("messages") or len(fitted["messages"]) < 15


def test_neural_embedding_vectors_can_drive_local_retrieval(tmp_path):
    path = tmp_path / "neural_vectors.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = MemoryStore(store.db, run["id"])
        mstore.ensure_schema()
        relevant = mstore.add(
            agent_id="01", memory_type=EPISODIC,
            content="water marsh discovery", round=1, turn=1,
        )
        unrelated = mstore.add(
            agent_id="01", memory_type=EPISODIC,
            content="ridge berries", round=2, turn=2,
        )
        results = mstore.retrieve(
            agent_id="01", query_text="query", round=3,
            types=(EPISODIC,), use_semantic=True,
            use_recency=False, use_frequency=False, use_importance=False,
            query_embedding=[1.0, 0.0],
            embedding_vectors={relevant.id: [1.0, 0.0], unrelated.id: [0.0, 1.0]},
        )
        assert results[0][0].id == relevant.id
        assert results[0][2]["semantic"] == pytest.approx(1.0)
    finally:
        store.close()


def test_ollama_embedding_client_uses_local_endpoint():
    from terrarium.inference import Inference

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[0.25, 0.75], [1.0, 0.0]]}

    class FakeHttp:
        async def post(self, url, *, json):
            assert url == "http://127.0.0.1:11434/api/embed"
            assert json == {"model": "nomic-embed-text", "input": ["query", "memory"]}
            return FakeResponse()

    inference = Inference(FakeHttp(), "ollama", 11434, "local-model")
    vectors = asyncio.run(inference.embed(["query", "memory"], "nomic-embed-text"))
    assert vectors == [[0.25, 0.75], [1.0, 0.0]]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
