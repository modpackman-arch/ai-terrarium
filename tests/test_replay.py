import asyncio
import json
import sqlite3
import time
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from terrarium import memory, replay, server, world
from terrarium.inference import encode
from terrarium.storage import Storage


async def dormant(*args):
    await asyncio.Event().wait()


def observer(path, monkeypatch):
    monkeypatch.setattr(server, "simulate", dormant)
    return TestClient(server.app_for(path), base_url="http://127.0.0.1")


def advance(store, path, count):
    async def play():
        for _ in range(count):
            snapshot = store.load()
            agents = world.remaining_agents(snapshot)
            await server.take_round(store, None, path, {}, snapshot, agents if snapshot["parallel"] else agents[:1])
    asyncio.run(play())


def frame_url(run_id, frame):
    return f"/api/runs/{run_id}/replay/{frame}"


def fork(client, frame, source=1, **settings):
    return client.post(frame_url(source, frame) + "/branch", json=settings)


@pytest.mark.parametrize("parallel", [True, False])
def test_reconstruction_matches_each_commit_after_restart_without_inference(tmp_path, monkeypatch, parallel):
    path = tmp_path / "world.db"
    async def decide(inference, keys, run, agent, view, reasoning):
        kind = ["gather", "post_sign", "mark"][run["round"] - 1]
        action = {"action": kind}
        action.update({"material": "wood"} if kind == "gather" else {"text": f"Round {run['round']} {agent}"})
        return encode(action), {}

    monkeypatch.setattr(server, "select_action", decide)
    with closing(Storage(path)) as store:
        run = world.create_run(41, 2, "model", time.time(), width=1, height=1, parallel=parallel,
                               reasoning=False, round_limit=3, societies=True, agent_tools=True,
                               environment_config={"wood_percent": 100, "stock": 3, "day_length": 1})
        store.create(run, {"kind": "started"})
        saved = [store.load()]
        for _ in range(3 if parallel else 6):
            advance(store, path, 1)
            saved.append(store.load())
        assert saved[-1]["status"] == "finished"
        assert len(saved[-1]["marks"]) == 2
        assert len(world.observer_state(saved[-1])["society"]["signs"]) == 2
        assert not any(e["kind"] == "invalid" for e in store.events(1, limit=1000))

    async def forbidden(*args):
        pytest.fail("Replay must not invoke a model or embedding service.")

    monkeypatch.setattr(server, "select_action", forbidden)
    monkeypatch.setattr(server, "_ollama_memory_embeddings", forbidden)
    with observer(path, monkeypatch) as client:
        timeline = client.get("/api/runs/1/replay").json()
        assert timeline["bytes"] > 0
        frames = timeline["frames"]
        assert all(f["kind"] != "observation" for f in frames)
        assert [f["turns"] for f in frames if f["turns"]] == [s["turns"] for s in saved[1:]]
        before = client.get("/api/runs/1/export").content
        for expected in reversed(saved):
            f = next(f for f in frames if f["turns"] == expected["turns"])
            payload = client.get(frame_url(1, f["id"])).json()
            view = world.observer_state(expected)
            for person in view["agents"]:
                person["entered"] = True
            assert payload["state"] == view
            assert payload["events"][-1]["seq"] == f["seq"]
            assert all(e["kind"] not in ("model_response", "observation") for e in payload["events"])
        assert before == client.get("/api/runs/1/export").content
    with closing(Storage(path)) as store:
        for expected in saved:
            f = next(f for f in frames if f["turns"] == expected["turns"])
            actual, _ = replay.restore(store.db, 1, f["id"])
            assert actual == expected
        assert store.load() == saved[-1]


@pytest.mark.parametrize("parallel", [True, False])
def test_branch_preserves_turn_order_scheduled_signals_and_agent_histories(tmp_path, monkeypatch, parallel):
    path = tmp_path / "branch.db"
    async def mark(inference, keys, run, agent, view, reasoning):
        return encode({"action": "mark", "text": f"run {run['id']} · {run['turns']}"}), {}
    monkeypatch.setattr(server, "select_action", mark)
    with observer(path, monkeypatch) as client:
        client.post("/api/runs", json={"agents": 2, "parallel": parallel, "round_limit": 3})
        assert client.post("/api/signals", json={"run_id": 1, "at_round": 2, "text": "planned", "recipient": "01"}).is_success
    with closing(Storage(path)) as store:
        advance(store, path, 1)
        original = store.load()
        first = replay.timeline(store.db, 1)[-1]
        saved_history = store.spatial_memory(1, "01", through=first["seq"]).perspective()
        assert original["cursor"] == (0 if parallel else 1)
        advance(store, path, 2 if parallel else 5)
        parent = store.load()
        original_log = store.events(1, limit=1000)
        assert parent["signal_count"] == 1 and len(parent["marks"]) == 6
    with observer(path, monkeypatch) as client:
        response = fork(client, first["id"], round_limit=4)
        assert response.is_success, response.text
        child = response.json()
        assert child["status"] == "paused" and child["id"] == 2
        assert child["branch"] == {"run_id": 1, "frame": first["id"], "turns": original["turns"], "seq": first["seq"]}
        assert client.get("/api/runs/2/setup").json()["setup"]["round_limit"] == 4
        assert client.get("/api/runs/2/perspective/01").json()["map"] == saved_history
        assert client.get("/api/runs").json()["runs"][0]["parent"] == 1
        assert client.get("/api/runs/2/replay").json()["branch"] == child["branch"]
        assert fork(client, first["id"]).status_code == 409
        assert client.post("/api/runs/1/resume", json={}).status_code == 409
        assert client.post("/api/signals", json={"run_id": 2, "text": "new signal"}).is_success
        assert client.post("/api/runs/2/resume", json={}).json()["status"] == "running"
    with closing(Storage(path)) as store:
        child = store.load()
        assert world.remaining_agents(child) == world.remaining_agents(original)
        assert child["agents"]["01"]["turns"] == original["agents"]["01"]["turns"]
        assert child["marks"] == original["marks"]
        assert child["attempts"] == original["attempts"]
        assert child["scheduled_signals"] == original["scheduled_signals"]
        assert child["signal_count"] == 1
        advance(store, path, 3 if parallel else 7)
        assert store.load()["status"] == "finished"
        assert len(store.load()["marks"]) == 8 and store.load()["signal_count"] == 2
        assert store.load(1) == parent and store.events(1, limit=1000) == original_log
        events = store.events(2, limit=1000)
        assert [e["kind"] for e in events].count("branched") == 1
        assert sum(e["kind"] == "signal" and e["text"] == "planned" for e in events) == 1
        assert store.load()["log_bytes"] == sum(len(encode({k: v for k, v in e.items() if k != "seq"}).encode())
                                                for e in events)


def test_memory_changes_are_historical_and_remapped_across_two_generations(tmp_path, monkeypatch):
    path = tmp_path / "history.db"
    with closing(Storage(path)) as store:
        run = store.create(world.create_run(41, 1, "model", time.time()), {"kind": "started"})
        m = memory.MemoryStore(store.db, 1)
        entry = m.add(agent_id="01", memory_type=memory.VOLUNTARY, content="old", round=1, event_ref="original")
        m.save_neural_embeddings("01", "sample", {entry.id: [0.1, 0.2]})
        m.record_retrieval("01", 1, None, [(entry, 0.6, {})], 80, 2)
        m.add(agent_id="01", memory_type=memory.EPISODIC, content="summary", round=1,
              is_summary=True, source_ref=json.dumps([entry.id]))
        store.save(run, {"kind": "paused"})
        with_note = replay.timeline(store.db, 1)[-1]["id"]
        m.archive_note("01", "original")
        store.save(run, {"kind": "running"})
        archived = replay.timeline(store.db, 1)[-1]["id"]
        m.add(agent_id="01", memory_type=memory.WORKING, content="future", round=2)
        run["status"] = "finished"
        store.save(run, {"kind": "finished"})
        assert replay.memory_at(store.db, 1, archived)["agent_memories"][entry.id][0]["archived"]
        assert not replay.memory_at(store.db, 1, archived)["memory_embeddings"]
    with observer(path, monkeypatch) as client:
        assert fork(client, with_note).is_success
        assert client.post("/api/runs/2/end", json={}).is_success
        start = client.get("/api/runs/2/replay").json()["frames"][0]
        assert fork(client, start["id"], source=2).is_success
    with closing(Storage(path)) as store:
        inherited = []
        for number in [2, 3]:
            m = memory.MemoryStore(store.db, number)
            rows = list(store.db.execute("SELECT * FROM agent_memories WHERE run_id=? ORDER BY id", (number,)))
            assert [r["content"] for r in rows] == ["old", "summary"]
            ref = rows[0]["id"]
            assert ref != entry.id and ref not in inherited
            inherited.append(ref)
            assert not rows[0]["archived"] and rows[0]["retrieval_count"] == 1
            assert json.loads(rows[1]["source_ref"]) == [ref]
            assert m.retrieval_history()[0]["memory_ids"] == [ref]
            assert m.cached_neural_embeddings("01", [ref], "sample") == {ref: [0.1, 0.2]}
        assert memory.MemoryStore(store.db, 3).update(inherited[-1], content="branch only")
        assert memory.MemoryStore(store.db, 2).get(inherited[0]).content == "old"
        assert memory.MemoryStore(store.db, 1).get(entry.id).content == "old"


def test_tools_are_reproducible_only_through_branch_cutoff(tmp_path, monkeypatch):
    path = tmp_path / "tools.db"
    async def scripted(inference, keys, run, agent, view, reasoning):
        return encode(server.demo_action(view, run["agents"][agent], 1, 1, agent=agent)), {}
    monkeypatch.setattr(server, "select_action", scripted)
    with closing(Storage(path)) as store:
        run = world.create_run(41, 1, "demo", time.time(), width=1, height=1, parallel=True,
                               round_limit=12, agent_tools=True, disable_inspect_terrain=True)
        store.create(run, {"kind": "started"})
        advance(store, path, 12)
        frame = next(f for f in replay.timeline(store.db, 1) if f["turns"] == 7)
    with observer(path, monkeypatch) as client:
        child = fork(client, frame["id"]).json()
        assert len(child["workspace"]["data"]) == 2
        execution, = client.get("/api/runs/2/tool-runs").json()["executions"]
        checked = client.get("/api/runs/2/tool-check/" + str(execution["seq"])).json()
        assert checked["matches"] and checked["text"] == "20"
        assert len(client.get("/api/runs/1/tool-runs").json()["executions"]) == 4
        assert not client.get("/api/runs/2/perspective/01?attempt=8").is_success
        assert "data * 3" not in client.get("/api/runs/2/export").text


def test_hosted_keys_are_never_replayed_or_inherited(tmp_path, monkeypatch):
    path = tmp_path / "hosted.db"
    secret = "sample-only-abcdef"
    with observer(path, monkeypatch) as client:
        response = client.post("/api/runs", json={"mode": "api", "hosted": [{"provider": "openai", "api_key": secret}]})
        assert response.json()["agents"][0]["connected"]
        start = client.get("/api/runs/1/replay").json()["frames"][0]["id"]
        replayed = client.get(frame_url(1, start))
        assert secret not in replayed.text and "connected" not in replayed.json()["state"]["agents"][0]
        assert fork(client, start).status_code == 409
        client.post("/api/runs/1/end", json={})
        child = fork(client, start).json()
        assert not child["agents"][0]["connected"] and child["status"] == "paused"
        assert secret not in client.get("/api/runs/2/export").text


def test_invalid_checkpoints_limit_and_atomic_rollback(tmp_path, monkeypatch):
    path = tmp_path / "invalid.db"
    with closing(Storage(path)) as store:
        for seed in [41, 42]:
            run = world.create_run(seed, 1, "demo", time.time(), round_limit=1)
            run.update(status="finished", round=2, turns=1)
            store.create(run, {"kind": "finished"})
        f = replay.timeline(store.db, 1)[0]["id"]
    with observer(path, monkeypatch) as client:
        assert client.get("/api/runs/33/replay").status_code == 404
        assert client.get(frame_url(2, f)).status_code == 404
        assert fork(client, f, source=2).status_code == 404
        assert fork(client, f).status_code == 422
        assert fork(client, f, round_limit=1).status_code == 422
        assert fork(client, f, round_limit=True).status_code == 422
        assert fork(client, f, round_limit=2, seed=1).status_code == 422
    with closing(Storage(path)) as store:
        with store.db:
            store.db.execute("UPDATE checkpoints SET changes=? WHERE id=?", (b"broken", f))
    with observer(path, monkeypatch) as client:
        assert fork(client, f, round_limit=2).status_code == 422
        assert len(client.get("/api/runs").json()["runs"]) == 2
    with closing(Storage(path)) as store:
        assert not store.events(3)
        assert not replay.timeline(store.db, 3)


def test_legacy_runs_are_not_fabricated_and_record_from_next_save(tmp_path, monkeypatch):
    path = tmp_path / "legacy.db"
    earlier = world.create_run(41, 1, "demo", time.time())
    earlier.update(status="finished", turns=20)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE runs(id INTEGER PRIMARY KEY, state TEXT NOT NULL, log_bytes INTEGER NOT NULL DEFAULT 0)")
        db.execute("INSERT INTO runs(state) VALUES (?)", (encode(earlier),))
    with observer(path, monkeypatch) as client:
        assert client.get("/api/runs/1/replay").json()["frames"] == []
        assert fork(client, 1).status_code == 404
    with closing(Storage(path)) as store:
        run = store.load()
        store.save(run, {"kind": "finished"})
        only, = replay.timeline(store.db, 1)
        assert only["turns"] == 20
        assert replay.restore(store.db, 1, only["id"])[0] == run


def test_same_turn_signals_keep_separate_cutoffs_beyond_the_console_buffer(tmp_path, monkeypatch):
    path = tmp_path / "signals.db"
    with observer(path, monkeypatch) as client:
        client.post("/api/runs", json={"mode": "demo", "agents": 1})
        client.post("/api/signals", json={"run_id": 1, "text": "first", "at_round": 3})
        client.post("/api/signals", json={"run_id": 1, "text": "second"})
        client.post("/api/runs/1/end", json={})
        frames = client.get("/api/runs/1/replay").json()["frames"]
        assert [f["kind"] for f in frames] == ["started", "signal_scheduled", "signal", "finished"]
        assert {f["turns"] for f in frames} == {0}
    with closing(Storage(path)) as store:
        store.save_many(store.load(), [{"kind": "extra", "index": n} for n in range(1250)])
    with observer(path, monkeypatch) as client:
        first = client.get(frame_url(1, frames[1]["id"])).json()
        assert first["state"]["signals"] == 0
        assert first["state"]["scheduled_signals"][0]["text"] == "first"
        response = fork(client, frames[1]["id"])
        assert response.is_success
        assert response.json()["signals"] == 0
        events = [json.loads(row) for row in client.get("/api/runs/2/export").text.splitlines()]
        assert [row["kind"] for row in events] == ["started", "signal_scheduled", "branched"]
        first_child, = client.get("/api/runs/2/replay").json()["frames"]
        assert len(client.get(frame_url(2, first_child["id"])).json()["events"]) == 1


def test_checkpoint_cost_and_exhausted_branch_limits(tmp_path, monkeypatch):
    path = tmp_path / "limits.db"
    with closing(Storage(path)) as store:
        run = world.create_run(41, 1, "demo", time.time())
        store.create(run, {"kind": "started"})
        run.update(status="finished", turns=world.MAX_TURNS)
        store.save(run, {"kind": "finished"})
        first, final = replay.timeline(store.db, 1)
        size = store.db.execute("SELECT sum(length(state)+length(changes)) FROM checkpoints").fetchone()[0]
        assert run["replay_bytes"] == size
    with observer(path, monkeypatch) as client:
        assert fork(client, final["id"]).status_code == 409
        monkeypatch.setattr(server, "MAX_RUN_BYTES", run["log_bytes"] + 5)
        assert server.end_reason({**run, "turns": 1}, path) == "disk"
        assert fork(client, first["id"]).status_code == 422
        assert len(client.get("/api/runs").json()["runs"]) == 1
    with closing(Storage(path)) as store:
        assert store.load(1) == run
        assert not store.events(2)
        assert not replay.timeline(store.db, 2)
