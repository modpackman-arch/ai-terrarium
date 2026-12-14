"""Regression checks across scheduling, memory, inference and replay."""

import asyncio
import sqlite3
import time
from contextlib import closing, suppress

import pytest

from terrarium import analysis, experiments, memory, observer, replay, server, workspace, world
from terrarium.inference import encode
from terrarium.storage import Storage


@pytest.fixture
def lab(tmp_path, monkeypatch):
    async def mark(inference, keys, run, agent, view, reasoning):
        return encode({"action": "mark", "text": f"round {run['round']}"}), {}

    monkeypatch.setattr(server, "select_action", mark)
    path = tmp_path / "audit.db"
    with closing(Storage(path)) as store:
        yield store, path


def step(store, path):
    run = store.load()
    active = world.remaining_agents(run)
    asyncio.run(server.take_round(store, None, path, {}, run, active if run["parallel"] else active[:1]))


def test_failed_checkpoint_leaves_only_the_paid_attempt(lab, monkeypatch):
    store, path = lab

    async def remember(*args):
        return encode({"action": "remember", "text": "private note"}), {}

    monkeypatch.setattr(server, "select_action", remember)
    store.create(world.create_run(41, 1, "model", time.time()), server.event("started"))
    store.db.execute("""CREATE TEMP TRIGGER interrupt_frame BEFORE INSERT ON checkpoints
                        BEGIN SELECT RAISE(ABORT, 'checkpoint failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="checkpoint failed"):
        step(store, path)
    assert store.load()["turns"] == 0 and store.load()["attempts"] == 1
    assert not memory.MemoryStore(store.db, 1).list_memories("01")
    assert not store.db.execute("SELECT * FROM replay_dirty").fetchall()
    kinds = [e["kind"] for e in store.events(1)]
    assert "observation" in kinds and "model_response" in kinds
    assert "memory_created" not in kinds and "remember" not in kinds

    store.db.execute("DROP TRIGGER interrupt_frame")
    step(store, path)
    assert store.load()["agents"]["01"]["notes"] == ["private note"]
    assert len(memory.MemoryStore(store.db, 1).list_memories("01", memory_type=memory.VOLUNTARY)) == 1
    assert len(replay.timeline(store.db, 1)) == 2


def test_worker_pauses_on_failed_write_and_resumes_without_repeating_calls(lab):
    store, path = lab
    store.create(world.create_run(41, 1, "model", time.time(), round_limit=1), server.event("started"))
    store.db.execute("""CREATE TEMP TRIGGER interrupt_frame BEFORE INSERT ON checkpoints
                        WHEN NEW.kind = 'mark' BEGIN SELECT RAISE(ABORT, 'failed'); END""")

    async def run():
        worker = asyncio.create_task(server.simulate(store, None, path, {}))
        try:
            async with asyncio.timeout(5):
                while store.load()["status"] == "running":
                    assert not worker.done()
                    await asyncio.sleep(0.01)
                paused = store.load()
                assert paused["status"] == "paused" and "storage" in paused["reason"].lower()
                assert paused["turns"] == 0 and paused["attempts"] == 1
                store.db.execute("DROP TRIGGER interrupt_frame")
                paused.update(status="running", reason="", epoch=paused["epoch"] + 1)
                store.save(paused, server.event("running"))
                while store.load()["status"] == "running":
                    await asyncio.sleep(0.01)
                assert store.load()["turns"] == 1 and store.load()["attempts"] == 2
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker

    asyncio.run(run())


@pytest.mark.parametrize("action", [{"action": "forget_note"}, {"action": "edit_note", "text": "new note"}])
def test_note_retirement_stays_in_sync_with_recall(lab, monkeypatch, action):
    store, path = lab
    store.create(world.create_run(41, 1, "model", time.time()), server.event("started"))

    async def respond(inference, keys, run, agent, view, reasoning):
        if run["round"] == 1:
            return encode({"action": "remember", "text": "old note"}), {}
        if run["round"] == 2:
            return encode({**action, "note": "note:1"}), {}
        assert "old note" not in encode(view)
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server, "select_action", respond)
    step(store, path)
    store.db.execute("""CREATE TEMP TRIGGER interrupt_archive BEFORE UPDATE OF archived ON agent_memories
                        BEGIN SELECT RAISE(ABORT, 'archive failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="archive failed"):
        step(store, path)
    assert store.load()["agents"]["01"]["notes"] == ["old note"]
    assert store.load()["turns"] == 1
    store.db.execute("DROP TRIGGER interrupt_archive")
    step(store, path)
    expected = [action["text"]] if "text" in action else []
    assert store.load()["agents"]["01"]["notes"] == expected
    active = memory.MemoryStore(store.db, 1).list_memories("01", memory_type=memory.VOLUNTARY)
    assert [entry.content for entry in active] == expected
    step(store, path)
    assert store.load()["turns"] == 3


def test_failed_parallel_observation_stops_inflight_siblings(lab, monkeypatch):
    store, path = lab
    store.create(world.create_run(41, 2, "model", time.time(), parallel=True), server.event("started"))
    store.db.execute("""CREATE TEMP TRIGGER interrupt_second BEFORE INSERT ON events
                        WHEN json_extract(NEW.event, '$.kind') = 'observation'
                        AND json_extract(NEW.event, '$.attempt') = 2
                        BEGIN SELECT RAISE(ABORT, 'observation failed'); END""")
    cancelled = []

    async def block(inference, keys, run, agent, view, reasoning):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(agent)

    async def run():
        snapshot = store.load()
        order = world.remaining_agents(snapshot)
        with pytest.raises(sqlite3.IntegrityError, match="observation failed"):
            await asyncio.wait_for(server.take_round(store, None, path, {}, snapshot, order), 5)
        assert cancelled == order[:1]
        assert store.load()["turns"] == 0 and store.load()["attempts"] == 1
        assert store.events(1)[-1]["outcome"] == "cancelled"

    monkeypatch.setattr(server, "select_action", block)
    asyncio.run(run())


def test_recall_counts_and_vectors_are_scoped_to_active_owner(lab):
    store, path = lab
    first, second = memory.MemoryStore(store.db, 1), memory.MemoryStore(store.db, 2)
    for _ in range(2):
        store.create(world.create_run(41, 2, "model", time.time()), server.event("started"))
    mine = first.add(agent_id="01", memory_type=memory.VOLUNTARY, content="mine", round=1)
    for source, agent in [(first, "02"), (second, "01")]:
        other = source.add(agent_id=agent, memory_type=memory.VOLUNTARY, content="other", round=1)
        with pytest.raises(ValueError, match="unavailable"):
            first.record_retrieval("01", 2, 1, [(mine, 1, {}), (other, 1, {})], 500, 12)
        assert source.get(other.id).retrieval_count == first.get(mine.id).retrieval_count == 0
        assert first.retrieval_history() == []
        first.save_neural_embeddings("01", "sample", {other.id: [1.0]})
        assert first.cached_neural_embeddings("01", [other.id], "sample") == {}
    first.increment_occurrence(other.id, round=2)
    assert second.get(other.id).occurrence_count == 1


@pytest.mark.parametrize("parallel", [True, False])
def test_consolidate_only_after_the_configured_round(lab, parallel):
    store, path = lab
    run = world.create_run(41, 2, "model", time.time(), parallel=parallel,
                           memory_config={"consolidation_frequency": 3})
    store.create(run, server.event("started"))
    while store.load()["turns"] < 6:
        assert not any(e["kind"] == "memory_consolidated" for e in store.events(1))
        step(store, path)
    events = [e for e in store.events(1) if e["kind"] == "memory_consolidated"]
    assert sorted((e["agent"], e["round"]) for e in events) == [("01", 3), ("02", 3)]
    for agent in run["agents"]:
        entries = memory.MemoryStore(store.db, 1).list_memories(agent, memory_type=memory.EPISODIC)
        assert sorted((e.round, e.is_summary) for e in entries) == [(2, True), (3, False)]


def test_paused_while_embedding_does_not_count_an_unseen_memory(lab, monkeypatch):
    store, path = lab
    run = world.create_run(41, 1, "model", time.time(), memory_config={"embedding_backend": "ollama"})
    store.create(run, server.event("started"))
    step(store, path)

    async def pause(*args):
        current = store.load()
        current.update(status="paused", epoch=current["epoch"] + 1)
        store.save(current, server.event("paused"))

    monkeypatch.setattr(server, "_ollama_memory_embeddings", pause)
    step(store, path)
    assert store.load()["attempts"] == 1
    assert store.events(1)[-1]["kind"] == "paused"
    assert not memory.MemoryStore(store.db, 1).retrieval_history()


def test_failed_observation_rolls_back_retrieval(lab):
    store, path = lab
    store.create(world.create_run(41, 1, "model", time.time()), server.event("started"))
    step(store, path)
    store.db.execute("""CREATE TEMP TRIGGER interrupt_view BEFORE INSERT ON events
                        WHEN json_extract(NEW.event, '$.kind') = 'observation'
                        BEGIN SELECT RAISE(ABORT, 'observation failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="observation failed"):
        step(store, path)
    assert store.load()["attempts"] == 1
    mstore = memory.MemoryStore(store.db, 1)
    assert not mstore.retrieval_history()
    assert not any(m.retrieval_count for m in mstore.list_memories("01"))
    assert all(e["kind"] != "memory_retrieved" for e in store.events(1))
    store.db.execute("DROP TRIGGER interrupt_view")
    step(store, path)
    assert len(mstore.retrieval_history()) == 1


def test_archived_experience_can_be_learned_again(lab):
    store, path = lab
    store.create(world.create_run(41, 1, "model", time.time()), server.event("started"))
    step(store, path)
    mstore = memory.MemoryStore(store.db, 1)
    original, = mstore.list_memories("01", memory_type=memory.EPISODIC)
    mstore.consolidate("01", max_rounds_back=0)
    assert mstore.find_recent_duplicate("01", memory.EPISODIC, original.content,
                                        original.location_x, original.location_y) is None


@pytest.mark.parametrize("raw", [r'{"action":"mark","text":"\ud800"}', "[" * 10000 + "]" * 10000],
                         ids=["unpaired-surrogate", "deeply-nested"])
def test_unreadable_model_output_does_not_stop_the_next_turn(lab, monkeypatch, raw):
    store, path = lab
    store.create(world.create_run(41, 1, "model", time.time(), reasoning=False), server.event("started"))

    async def respond(*args):
        return raw, {}

    with monkeypatch.context() as patch:
        patch.setattr(server, "select_action", respond)
        step(store, path)
    step(store, path)
    assert [e["kind"] for e in store.events(1) if e.get("turn")] == ["invalid", "mark"]
    assert store.load()["turns"] == 2


def test_non_utf8_provider_text_is_recorded_as_a_failed_attempt(lab, monkeypatch):
    store, path = lab
    store.create(world.create_run(41, 1, "model", time.time(), round_limit=1), server.event("started"))

    async def respond(*args):
        return "\ud800", {}

    monkeypatch.setattr(server, "select_action", respond)
    step(store, path)
    response, = [e for e in store.events(1) if e["kind"] == "model_response"]
    assert response["outcome"] == "failed"
    assert store.load()["attempts"] == store.load()["turns"] == 1
    assert store.load()["status"] == "finished"


@pytest.mark.parametrize("parallel", [False, True])
def test_queued_generations_to_search_replay_and_branch(lab, monkeypatch, parallel):
    store, path = lab
    queue = store.queue = experiments.Queue(store, "ollama", {})
    options = dict(
        parallel=parallel, reasoning=False, round_limit=10, spawns=[[3, 3], [3, 3]],
        width=8, height=8, workspace_width=8, workspace_height=8, disable_inspect_terrain=True,
        societies=True, agent_tools=True,
        environment_config={"wood_percent": 100, "stock": 10, "day_length": 4, "regrow_every": 3},
        generation_config={"interval": 6, "replace": 2, "workspace": True, "inventory": True, "messages": True},
        memory_config={"consolidation_frequency": 3, "max_working_entries": 3, "decay_half_life": 5},
    )
    setup = dict(mode="model", engine="ollama", seed=41, count=2, profiles={}, options=options,
                 limits=experiments.Limits(turns=20).resolve("model", False))
    number = queue.add(setup, 1, 1, {})
    assert queue.launch(path, {})
    plans = {
        "01": [
            dict(action="make_tool", name="total.tool", text="sum(data)"),
            dict(action="store_data", scope="private", name="secret", text="[9999]"),
            dict(action="remember", text="private observation"),
            dict(action="gather", material="wood"),
            dict(action="post_sign", text="Meeting point"),
            dict(action="leave_legacy", text="samples = shared"),
        ],
        "02": [
            dict(action="store_data", scope="shared", name="samples", text="[2,3,5]"),
            dict(action="gather", material="wood"),
            dict(action="deposit", store="public", material="wood"),
            dict(action="publish_entry", title="Survey", text="Counting samples"),
            dict(action="gather", material="wood"),
            dict(action="gather", material="wood"),
        ],
        "03": [
            dict(action="remember", text="samples = shared"),
            dict(action="run_tool_on_data", name="total.tool", data_key="shared/samples"),
            dict(action="move", direction="north"),
            dict(action="wait"),
        ],
        "04": [
            dict(action="build", structure="lookout"),
            dict(action="wait"),
            dict(action="move", direction="east"),
            dict(action="wait"),
        ],
    }

    async def scripted(inference, keys, run, agent, view, reasoning):
        action = plans[agent][run["agents"][agent]["turns"]]
        assert world.action_error(view["actions"], action) is None
        if agent in ("03", "04"):
            assert "private/secret" not in encode(view) and "private observation" not in encode(view)
        if agent == "03" and run["round"] == 7:
            assert view["inheritance"][0]["text"] == "samples = shared"
        return encode(action), {}

    monkeypatch.setattr(server, "select_action", scripted)
    for _ in range(10 if parallel else 20):
        step(store, path)
    parent = store.load()
    assert parent["turns"] == parent["attempts"] == 20
    assert queue.get(number)["status"] == parent["status"] == "finished"
    assert not [e for e in store.events(1, limit=500) if e["kind"].endswith("_failed")]
    report = analysis.summarize(store.analysis_events(1), run=parent)
    assert report["decisions"]["valid"] == 20
    for row in report["behaviour"]["materials"].values():
        assert row["initial"] + row["regrown"] == sum(row[k] for k in ("available", "carried", "built", "stored"))
    hit, = observer.search(store.db, 1, observer.Search(kind="run_tool_on_data"))["matches"]
    frame = hit["frame"]["id"]
    child, events = replay.restore(store.db, 1, frame)
    execution, = [e for e in events if e["seq"] == hit["seq"]]
    assert workspace.verify_tool_run(child, execution)["matches"] and execution["text"] == "10"
    expected = 16 if parallel else execution["turn"]
    assert observer.activity(store.db, child, events[-1]["seq"])["attempts"] == child["attempts"] == expected
    child.pop("batch")
    child.update(branch={"frame": frame, "seq": events[-1]["seq"], "run_id": 1}, status="paused")
    store.branch(child, server.event("branched"))
    assert store.load(1) == parent
    assert store.load(2)["turns"] == expected
    assert workspace.verify_tool_run(store.load(2), execution)["matches"]
    assert store.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
