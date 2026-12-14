import asyncio
import json
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from terrarium import experiments, server, world
from terrarium.storage import Storage


def console(path, **kwargs):
    return TestClient(server.app_for(path, **kwargs), base_url="http://127.0.0.1")


async def dormant(*args):
    await asyncio.Event().wait()


async def wait_action(*args):
    return '{"action":"wait"}', {}


def poll(client, predicate, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        info = client.get("/api/batches").json()
        if predicate(info):
            return info
        time.sleep(.04)
    pytest.fail(f"Queue did not settle: {info}")


def demo(**more):
    return {"mode": "demo", "agents": 2, "round_limit": 2, **more}


def hosted(**limits):
    return {"mode": "api", "reasoning": False, "limits": limits,
            "hosted": [{"provider": "deepseek", "api_key": "first-secret-key", "budget": 0, "count": 3}]}


def test_setup_validation_defaults_and_usage(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "simulate", dormant)
    with console(tmp_path / "limits.db") as client:
        for bad in ({"turns": 0}, {"turns": True}, {"attempts": 0}, {"storage_mib": 0}, {"minutes": -2},
                    {"hosted_calls": 0}, {"budget_cents": 4}, {"budget_cents": 2, "cents_per_call": 3},
                    {"hosted_call": 3}, {"turns": 1_000_001}):
            assert client.post("/api/runs", json={"limits": bad}).status_code == 422
        for batch in ({"count": 0}, {"count": 101}, {"seed_step": -1}, {"count": 2, "seed_step": 2147483647}):
            assert client.post("/api/batches", json={"setup": demo(), **batch}).status_code == 422
        assert client.post("/api/batches", json={"setup": hosted()}).status_code == 422
        assert not client.get("/api/batches").json()["batches"]
        assert client.get("/api/runs/123/usage").status_code == 404
        initial = client.post("/api/runs", json={}).json()
        assert initial["limits"] == {"minutes": 480, "turns": 2400, "attempts": 4900, "storage_mib": 256}
        client.post("/api/runs/1/end")
        limits = {"minutes": 1800, "turns": 50_000, "storage_mib": 512, "hosted_calls": 9}
        run = client.post("/api/runs", json=demo(limits=limits, round_limit=4100)).json()
        assert run["deadline"] - run["started"] == 1800 * 60
        assert run["limits"] == {**limits, "attempts": 50_100}
        assert client.get("/api/runs/2/setup").json()["setup"]["limits"] == run["limits"]
        assert client.post("/api/signals", json={"run_id": 2, "text": "Later", "at_round": 4000}).is_success
        data = client.get("/api/batches").json()
        u = data["usage"]
        assert u["storage_bytes"] == u["replay_bytes"] + u["log_bytes"] > 0
        assert data["disk"]["database_bytes"] and data["disk"]["reserve_bytes"] == 64 * experiments.MIB
        assert client.get("/api/runs/2/usage").json()["log_bytes"] == u["log_bytes"]


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("limit", ["turns", "attempts"])
def test_exact_limits_part_way_through_round(tmp_path, monkeypatch, parallel, limit):
    monkeypatch.setattr(server, "select_action", wait_action)
    with console(tmp_path / "partial.db") as client:
        run = demo(agents=4, parallel=parallel, limits={limit: 5})
        assert client.post("/api/runs", json=run).is_success
        u = poll(client, lambda s: s["usage"]["status"] == "finished")["usage"]
        assert u["turns"] == u["attempts"] == 5
        assert u["reason"] == server.REASONS[limit]
        assert client.get("/api/state").json()["state"]["round"] == 2


def test_cost_caps_include_failed_and_retried_requests(tmp_path, monkeypatch):
    calls = []
    async def decide(inference, keys, run, agent, view, reasoning):
        calls.append((agent, reasoning))
        if len(calls) == 1:
            return "invalid", {}
        if len(calls) == 3:
            raise ValueError("unavailable")
        return await wait_action()

    monkeypatch.setattr(server, "select_action", decide)
    with console(tmp_path / "calls.db") as client:
        setup = hosted(hosted_calls=12, budget_cents=17, cents_per_call=5)
        setup["reasoning"] = True
        assert client.post("/api/runs", json=setup).is_success
        usage = poll(client, lambda s: s["usage"]["status"] == "finished")["usage"]
        assert usage["hosted_calls"] == usage["attempts"] == usage["call_cap"] == len(calls) == 3
        assert usage["estimated_cents"] == 15 and usage["reason"] == server.REASONS["cost"]
        assert calls[:2] == [(calls[0][0], True), (calls[0][0], False)]
        assert usage["turns"] == 2


def test_batch_order_seed_steps_and_isolated_branches(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "select_action", wait_action)
    path = tmp_path / "experiments.db"
    with console(path) as client:
        first = demo(width=3, height=2, spawns=[[1, 0], None], societies=True,
                     environment_config={"wood_percent": 70}, limits={"turns": 3600, "minutes": 70})
        assert client.post("/api/batches", json={"setup": first, "count": 3, "seed_step": 7}).is_success
        assert client.post("/api/batches", json={"setup": demo(seed=5), "count": 2, "seed_step": 0}).is_success
        data = poll(client, lambda s: len(s["batches"]) == 2 and all(b["status"] == "finished" for b in s["batches"]))
        assert [b["runs"] for b in data["batches"]] == [[1, 2, 3], [4, 5]]
        for i, seed in enumerate([41, 48, 55, 5, 5], 1):
            setup = client.get(f"/api/runs/{i}/setup").json()["setup"]
            assert setup["seed"] == seed
            if i <= 3:
                assert setup["spawns"] == [[1, 0], None] and setup["societies"]
                assert setup["environment_config"]["wood_percent"] == 70
            assert client.get(f"/api/runs/{i}/usage").json()["turns"] == 4
        frame = client.get("/api/runs/2/replay").json()["frames"][0]
        child = client.post(f"/api/runs/2/replay/{frame['id']}/branch", json={}).json()
        assert "batch" not in child and child["limits"]["turns"] == 3600
        assert child["deadline"] - child["started"] == 70 * 60
        assert client.get("/api/batches").json()["batches"] == data["batches"]


def test_pending_pause_cancel_and_low_space(tmp_path, monkeypatch):
    path = tmp_path / "pending.db"
    monkeypatch.setattr(server, "select_action", wait_action)
    with console(path) as client:
        with monkeypatch.context() as patch:
            patch.setattr(experiments.shutil, "disk_usage", lambda p: SimpleNamespace(free=experiments.RESERVE - 1))
            assert client.post("/api/runs", json=demo()).status_code == 409
            assert client.post("/api/batches", json={"setup": demo()}).is_success
            data = poll(client, lambda s: s["batches"][0]["status"] == "paused")
            assert not data["usage"] and "disk" in data["batches"][0]["reason"]
            assert client.post("/api/batches/1/resume").status_code == 409
        assert client.post("/api/batches", json={"setup": demo()}).is_success
        assert client.post("/api/batches/2/pause").is_success
        assert client.post("/api/batches/2/cancel").is_success
        assert client.post("/api/batches/2/resume").status_code == 409
        assert client.post("/api/batches/999/resume").status_code == 404
        assert client.post("/api/runs", json=demo()).status_code == 409
        assert client.post("/api/batches/1/resume").is_success
        info = poll(client, lambda s: all(b["status"] in {"finished", "cancelled"} for b in s["batches"]))
        assert [b["runs"] for b in info["batches"]] == [[1], []]


def test_pause_and_cancel_live_batch_preserve_history(tmp_path, monkeypatch):
    dispatched = threading.Event()
    async def slow(*args):
        dispatched.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "select_action", slow)
    path = tmp_path / "cancel.db"
    with console(path) as client:
        assert client.post("/api/batches", json={"setup": demo(), "count": 2}).is_success
        assert dispatched.wait(3)
        assert client.post("/api/batches/1/pause").json()["status"] == "paused"
        assert client.post("/api/batches/1/resume").json()["status"] == "running"
        assert client.post("/api/batches/1/cancel").json()["status"] == "cancelled"
        assert client.get("/api/state").json()["state"]["status"] == "finished"
    with console(path) as client:
        assert client.get("/api/batches").json()["batches"][0]["status"] == "cancelled"
        assert len(client.get("/api/runs").json()["runs"]) == 1
        assert "Batch cancelled" in client.get("/api/runs/1/export").text


def test_hosted_restart_keeps_debit_and_requires_fresh_keys(tmp_path, monkeypatch):
    path = tmp_path / "private.db"
    dispatched = threading.Event()
    calls = []
    async def decide(inference, keys, run, agent, view, reasoning):
        calls.append((run["id"], keys[agent]))
        if len(calls) == 2:
            dispatched.set()
            await asyncio.Event().wait()
        return await wait_action()

    monkeypatch.setattr(server, "select_action", decide)
    with console(path) as client:
        setup = hosted(hosted_calls=4, cents_per_call=7)
        setup["parallel"] = False
        assert client.post("/api/batches", json={"setup": setup, "count": 2}).is_success
        assert dispatched.wait(3)
    with console(path) as client:
        data = client.get("/api/batches").json()
        batch = data["batches"][0]
        assert batch["status"] == "paused" and batch["runs"] == [1]
        assert len(batch["needs_keys"]) == 3 and len(calls) == 2
        assert data["usage"]["turns"] == 1 and data["usage"]["hosted_calls"] == 2
        assert client.post("/api/runs/1/resume").status_code == 409
        assert client.post("/api/batches/1/resume", json={}).status_code == 422
        keys = {a: {"provider": provider, "api_key": "reconnected-secret"} for a, provider in batch["needs_keys"].items()}
        assert client.post("/api/batches/1/resume", json={"credentials": keys}).is_success
        info = poll(client, lambda s: s["batches"][0]["status"] == "finished")
        assert info["batches"][0]["runs"] == [1, 2]
        assert calls == [(1, "first-secret-key")] * 2 + [(1, "reconnected-secret")] * 2 + [(2, "reconnected-secret")] * 4
        for i, turns in [(1, 3), (2, 4)]:
            usage = client.get(f"/api/runs/{i}/usage").json()
            assert usage["hosted_calls"] == 4 and usage["turns"] == turns and usage["estimated_cents"] == 28
            events = client.get(f"/api/runs/{i}/export").text
            assert "secret" not in events + json.dumps(info)
    assert b"first-secret-key" not in path.read_bytes() and b"reconnected-secret" not in path.read_bytes()


def test_queue_claim_rolls_back_with_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "rollback.db"
    monkeypatch.setattr(server, "simulate", dormant)
    with console(path) as client:
        assert client.post("/api/batches", json={"setup": demo()}).is_success
    with closing(Storage(path)) as store:
        queue = experiments.Queue(store, "ollama", {})
        with monkeypatch.context() as patch:
            patch.setattr(server.replay, "record", lambda *a: pytest.fail("broken checkpoint"))
            with pytest.raises(pytest.fail.Exception):
                queue.launch(path, {})
        assert store.load() is None and queue.describe(queue.head())["runs"] == []
        assert queue.launch(path, {}) and not queue.launch(path, {})
        assert store.load()["id"] == 1


def test_storage_limit_counts_compressed_replay_and_events(tmp_path):
    path = tmp_path / "size.db"
    with closing(Storage(path)) as store:
        run = world.create_run(41, 1, "demo", time.time())
        run["limits"] = experiments.Limits(storage_mib=1).resolve("demo", False)
        store.create(run, {"kind": "started"})
        store.append_event(1, {"kind": "extra", "text": "a" * (experiments.MIB - 180)})
        saved = store.load()
        assert saved["log_bytes"] < experiments.MIB < experiments.usage(saved)["storage_bytes"]
        assert server.end_reason(saved, path) == "disk"


def test_batch_advances_when_every_individual_cap_is_spent(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "select_action", wait_action)
    with console(tmp_path / "individual.db") as client:
        setup = hosted(hosted_calls=100)
        setup["hosted"][0]["budget"] = 1
        assert client.post("/api/batches", json={"setup": setup, "count": 2}).is_success
        info = poll(client, lambda s: s["batches"][0]["status"] == "finished")
        assert info["batches"][0]["runs"] == [1, 2]
        for i in (1, 2):
            usage = client.get(f"/api/runs/{i}/usage").json()
            assert usage["hosted_calls"] == 3 and usage["reason"] == server.REASONS["agents"]


def test_last_attempt_cannot_schedule_an_unfunded_retry(tmp_path, monkeypatch):
    async def invalid(*args):
        return "invalid", {}

    monkeypatch.setattr(server, "select_action", invalid)
    with console(tmp_path / "retry.db") as client:
        assert client.post("/api/runs", json={**hosted(hosted_calls=1), "reasoning": True}).is_success
        usage = poll(client, lambda s: s["usage"]["status"] == "finished")["usage"]
        assert usage["turns"] == usage["hosted_calls"] == usage["attempts"] == 1
        log = [json.loads(e)["kind"] for e in client.get("/api/runs/1/export").text.splitlines()]
        assert "invalid" in log and "reasoning_attempt" not in log


def test_batch_deadline_freezes_during_pause(tmp_path, monkeypatch):
    path = tmp_path / "deadline.db"
    monkeypatch.setattr(server, "simulate", dormant)
    with console(path) as client:
        assert client.post("/api/batches", json={"setup": demo(limits={"minutes": 1})}).is_success
        with closing(Storage(path)) as store:
            assert experiments.Queue(store, "ollama", {}).launch(path, {})
        assert client.post("/api/batches/1/pause").is_success
        with closing(Storage(path)) as store:
            run = store.load()
            run["deadline"] -= 3600
            run["paused_at"] -= 3600
            store.save(run, {"kind": "paused"})
        assert client.post("/api/batches/1/resume").json()["status"] == "running"
        assert 55 <= client.get("/api/runs/1/usage").json()["remaining_seconds"] <= 60
        with closing(Storage(path)) as store:
            run = store.load()
            run["deadline"] = time.time() - 1
            assert server.end_reason(run, path) == "time"


def test_five_thousand_turns_across_three_interruptions(tmp_path, monkeypatch):
    path = tmp_path / "long.db"
    previous_stop = 0
    for stage, stop in enumerate((700, 1650, 2450, None)):
        interrupted = threading.Event()

        async def decide(inference, keys, run, agent, view, reasoning):
            if run["turns"] == stop and run["id"] == 1:
                interrupted.set()
                await asyncio.Event().wait()
            return await wait_action()

        monkeypatch.setattr(server, "select_action", decide)
        with console(path) as client:
            if stage == 0:
                setup = demo(agents=5, local_slots=5, limits={"turns": 2500, "attempts": 2600},
                             memory_config={"mode": "disabled"}, round_limit=None)
                assert client.post("/api/batches", json={"setup": setup, "count": 2}).is_success
            else:
                pending = client.get("/api/batches").json()
                assert pending["batches"][0]["status"] == "paused"
                assert pending["usage"]["turns"] == previous_stop
                assert client.post("/api/batches/1/resume").is_success
            if stop:
                assert interrupted.wait(90)
                previous_stop = stop
            else:
                result = poll(client, lambda s: s["batches"][0]["status"] == "finished", seconds=120)
                assert result["batches"][0]["runs"] == [1, 2]
    with closing(Storage(path)) as store:
        for number, attempts in [(1, 2515), (2, 2500)]:
            run = store.load(number)
            assert (run["turns"], run["round"], run["cursor"], run["attempts"]) == (2500, 501, 0, attempts)
            assert [a["turns"] for a in run["agents"].values()] == [500] * 5
            rows = list(store.analysis_events(number))
            assert [e["turn"] for e in rows if e["kind"] == "wait"] == list(range(1, 2501))
            assert [e["attempt"] for e in rows if e["kind"] == "observation"] == list(range(1, attempts + 1))
