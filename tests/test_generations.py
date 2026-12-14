import asyncio
import json
import threading
import time
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from terrarium import analysis, environment, generations, server, world
from terrarium.inference import encode, model_view
from terrarium.storage import Storage


def experiment(count=1, **options):
    settings = {"interval": 1, **options.pop("generation_config", {})}
    return world.create_run(41, count, "model", time.time(), generation_config=settings, **options)


def observation(run, agent):
    return world.observe(run, agent, world.choices(run, agent))


def act(run, agent, kind, ref="ref", **fields):
    action = {"action": kind, **fields}
    assert not world.action_error(world.choices(run, agent), action)
    result = world.apply(run, agent, action, ref)
    assert result["kind"] == kind, result
    return result


def change(run):
    for agent in world.remaining_agents(run):
        world.advance(run, agent, "wait")
    return generations.transition(run)


def console(path):
    return TestClient(server.app_for(path), base_url="http://127.0.0.1")


async def dormant(*args):
    await asyncio.Event().wait()


async def play(store, path, rounds, keys=None):
    until = store.load()["round"] + rounds
    while (run := store.load())["round"] < until:
        assert run["status"] == "running"
        agents = world.remaining_agents(run)
        await server.take_round(store, None, path, keys if keys is not None else {}, run,
                                agents if run["parallel"] else agents[:1])
        assert store.load()["turns"] > run["turns"]


def test_opt_in_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "simulate", dormant)
    with console(tmp_path / "setup.db") as client:
        for bad in ({"interval": 0}, {"cycles": 0}, {"replace": 2}, {"cycles": 99}, {"workspace": 1},
                    {"inventory": True}, {"messages": "yes"}, {"notes": True}, {"replace": -1}):
            response = client.post("/api/runs", json={"agents": 1, "generation_config": bad})
            assert response.status_code == 422
        response = client.post("/api/runs", json={"agents": 2, "generation_config": {"cycles": 49, "replace": 2}})
        assert response.status_code == 422
        basic = client.post("/api/runs", json={"agents": 1}).json()
        assert "generations" not in basic
        assert "generation_config" not in client.get("/api/runs/1/setup").json()["setup"]
        assert client.post("/api/runs/1/end").is_success
        payload = {"agents": 1, "generation_config": {"cycles": 98}}
        assert client.post("/api/runs", json=payload).is_success
        guest = {"run_id": 2, "api_key": "mock-private-key", "provider": "openai"}
        assert client.post("/api/guests", json=guest).status_code == 409
    run = world.create_run(41, 1, "demo", time.time())
    assert change(run) == ({}, [])
    assert "leave_legacy" not in world.choices(run, "01")


def test_no_private_state_or_inherited_access_by_default():
    run = experiment(2, spawns=[(0, 0), (40, 30)], agent_tools=True, societies=True)
    old = run["agents"]["01"]
    old.update(workspace_found=True, notes=["hidden notes"], sight=["lost"], reading={"text": "hidden reading"},
               workspace_result={"text": "hidden file"}, private_data={"private/secret": {"text": "hidden", "owner": "01"}},
               text_page={"ref": "private/secret", "text": "hidden"}, watching=["secret.tool"])
    world.contact(run, "01", "02")
    world.send_signal(run, "hidden signal", "sig", "01")
    act(run, "02", "direct", "msg", to="01", text="hidden direct message")
    act(run, "01", "create_group", "group", text="hidden group")
    assert "leave_legacy" not in world.choices(run, "01")
    assert world.apply(run, "01", {"action": "leave_legacy", "text": "hidden"}, "no")["kind"] == "invalid"
    mapping, events = change(run)
    assert mapping == {"01": "03"} and [e["kind"] for e in events] == ["departure", "arrival"]
    new = run["agents"]["03"]
    assert new["origin"] == [0, 0] and new["turns"] == 0 and new["generation"] == 2
    assert new["notes"] == new["contacts"] == new["signals"] == new["inbox"] == []
    view = observation(run, "03")
    assert not {"inheritance", "folder", "memory", "spatial_memory", "recalled_memories", "text_page"} & view.keys()
    assert "hidden" not in encode(view) and "hidden" not in encode(new)
    assert "direct" not in view["actions"] and not run["groups"]
    assert "01" not in run["agents"]["02"]["contacts"]
    assert generations.transition(run) == ({}, [])


def test_legacy_is_voluntary_replaceable_and_withdrawable():
    run = experiment(generation_config={"messages": True})
    for text in ("   ", "x" * 201):
        assert world.apply(run, "01", {"action": "leave_legacy", "text": text}, "bad")["kind"] == "invalid"
    act(run, "01", "leave_legacy", "a", text="old")
    act(run, "01", "leave_legacy", "b", text="new")
    assert act(run, "01", "clear_legacy")["ref"] == "b"
    assert "clear_legacy" not in world.choices(run, "01")
    change(run)
    assert "inheritance" not in observation(run, "02")
    assert "leave_legacy" not in world.choices(run, "02")


def test_inherited_access_keeps_private_data_and_map_separate(tmp_path):
    run = experiment(generation_config={"messages": True, "workspace": True}, agent_tools=True, spawns=[(0, 0)])
    person = run["agents"]["01"]
    person["workspace_found"] = True
    act(run, "01", "store_data", "private", name="key", scope="private", text='"secret"')
    act(run, "01", "store_data", "shared", name="list", scope="shared", text="[1]")
    act(run, "01", "make_tool", "version", name="test.tool", text="sum(data)")
    act(run, "01", "leave_legacy", "a", text="old")
    act(run, "01", "leave_legacy", "b", text="Water = (2, 3)")
    _, events = change(run)
    assert events[-1]["message_ref"] == "b"
    view = observation(run, "02")
    assert view["inheritance"] == [{"ref": "b", "text": "Water = (2, 3)"}]
    assert view["folder"]["inherited"] and "result" not in view["folder"]
    assert view["folder"]["tools"] == ["test.tool"]
    assert view["actions"]["read_data"]["data_key"] == ["shared/list"]
    assert "delete_data" not in view["actions"] and "secret" not in encode(view)
    with closing(Storage(tmp_path / "map.db")) as store:
        store.create(run, {"kind": "started"})
        store.append_event(1, {"kind": "observation", "agent": "02", "attempt": 1, "round": 2, "view": view})
        atlas = store.spatial_memory(1, "02").perspective()
        assert atlas["workspace"] is None
        assert atlas["reports"][0]["channel"] == "inheritance" and len(atlas["tiles"]) == 1
    world.advance(run, "02", "wait")
    assert "inheritance" not in observation(run, "02")


@pytest.mark.parametrize("inherit", [False, True])
def test_stores_structures_and_inventory_survive_departure(inherit):
    run = experiment(2, width=1, height=1, societies=True, generation_config={"inventory": inherit},
                     environment_config={"wood_percent": 100, "stone_percent": 0, "stock": 6})
    world.tile_encounters(run)
    act(run, "01", "create_group", "g", text="Store")
    for _ in range(5):
        act(run, "01", "gather", material="wood")
    act(run, "01", "build", structure="lookout")
    act(run, "01", "deposit", material="wood", store="public")
    act(run, "01", "deposit", material="wood", store="g")
    act(run, "01", "offer_trade", "gift", to="02", give="wood", request="nothing")
    _, events = change(run)
    assert any(e.get("released") == 1 for e in events)
    assert not run["society"]["proposals"]
    assert run["agents"]["03"]["inventory"] == ({"wood": 1} if inherit else {})
    totals = environment.observer_view(run)["totals"]["wood"]
    assert (totals["stored"], totals["built"], totals["available"], totals["carried"]) == (1, 2, 3 - inherit, int(inherit))
    assert observation(run, "03")["environment"]["structure"] == "lookout"
    assert "dismantle" not in world.choices(run, "03")


def test_departed_authors_remain_readable_without_live_permissions():
    run = experiment(2, societies=True, width=1, height=1, disable_inspect_terrain=True)
    world.tile_encounters(run)
    act(run, "01", "mark", "m", text="Public mark")
    act(run, "01", "publish_entry", "book", title="Where", text="Answer = east")
    act(run, "01", "post_sign", "sign", text="Public sign")
    act(run, "01", "direct", "private", to="02", text="Only for you")
    act(run, "01", "propose_agreement", "pledge", to="02", text="A private agreement")
    act(run, "02", "accept_proposal", proposal="pledge")
    act(run, "01", "create_group", "group", text="Club")
    act(run, "01", "invite", group="group", to="02")
    change(run)
    view = observation(run, "03")
    assert "Only for you" not in encode(view) and "A private agreement" not in encode(view)
    assert "Answer = east" not in encode(view)
    assert view["marks"][0]["text"] == "Public mark"
    assert view["society"]["signs"][0]["text"] == "Public sign"
    assert not run["society"]["agreements"]
    for agent in ["02", "03"]:
        assert not {"direct", "reply_message", "answer_mark", "join_group", "remove_entry", "remove_sign"} & world.choices(run, agent).keys()
    act(run, "03", "read_entry", entry="book")
    assert observation(run, "03")["society"]["reading"]["text"] == "Answer = east"


def test_turnover_preserves_slot_order_and_reserves_future_ids():
    run = experiment(3, generation_config={"cycles": 3, "replace": 2})
    run["round"] = 2
    before = world.remaining_agents(run)
    run["cursor"] = 1
    assert generations.transition(run) == ({}, [])
    run["cursor"] = 0
    mapping, _ = generations.transition(run)
    assert mapping == {"01": "04", "02": "05"}
    assert world.remaining_agents(run) == [mapping.get(a, a) for a in before]
    assert world.add_agent(run, "openai", 8) == "06"
    assert change(run)[0] == {"03": "07", "04": "08"}
    assert change(run)[0] == {"05": "09", "06": "10"}
    assert list(generations.people(run)) == [f"{i:02}" for i in range(1, 11)]
    assert change(run) == ({}, [])


def test_guest_arriving_at_turnover_meets_only_the_new_resident():
    run = experiment(width=1, height=1)
    assert world.add_agent(run, "openai", 3, spawn=(0, 0)) == "02"
    world.advance(run, "01", "wait")
    assert world.tile_encounters(run) == []
    assert generations.transition(run)[0] == {"01": "03"}
    assert run["agents"]["02"]["generation"] == 2
    assert run["generations"]["departed"]["01"]["contacts"] == []
    assert len(world.tile_encounters(run)) == 1
    assert run["agents"]["02"]["contacts"] == ["03"]
    assert run["agents"]["03"]["contacts"] == ["02"]


def test_full_schedule_never_recycles_an_identity():
    run = experiment(generation_config={"cycles": 98})
    for i in range(1, 99):
        assert not generations.has_free_id(run)
        assert change(run)[0] == {f"{i:02}": f"{i + 1:02}"}
    assert list(run["agents"]) == ["99"]
    assert len(generations.people(run)) == 99
    assert not generations.has_free_id(run)
    assert change(run) == ({}, [])


def test_fitted_context_required_for_intergenerational_transfer():
    run = experiment(generation_config={"messages": True})
    event = act(run, "01", "leave_legacy", "r", text="Location = west")
    _, changes = change(run)
    view = {"actions": {}, "location": [1, 1], "inheritance": [run["agents"]["02"]["inheritance"]]}
    reduced = model_view(view, view_budget=16)
    assert "inheritance" not in reduced
    events = [dict(event, turn=1), *(dict(e, turn=1, round=2) for e in changes),
              {"kind": "observation", "agent": "02", "attempt": 1, "round": 2, "view": reduced},
              {"kind": "remember", "agent": "02", "turn": 2, "text": "Location = west"}]
    data = analysis.summarize((dict(e, seq=i) for i, e in enumerate(events, 1)), run=run)["behaviour"]["metrics"]
    assert data["legacies"]["value"] == data["arrivals"]["value"] == 1
    assert data["inherited_messages"]["value"] == data["generation_matches"]["value"] == 0


@pytest.mark.parametrize("parallel", [False, True])
def test_full_handoff_and_branch_at_the_arrival_checkpoint(tmp_path, monkeypatch, parallel):
    path = tmp_path / "archive.db"
    async def decide(inference, keys, run, agent, view, reasoning):
        return encode(server.demo_action(view, run["agents"][agent], 1, 1, agent=agent)), {}

    monkeypatch.setattr(server, "select_action", decide)
    monkeypatch.setattr(server, "simulate", dormant)
    settings = {"interval": 2, "cycles": 1, "replace": 2, "messages": True,
                "inventory": False, "workspace": False}
    with console(path) as client:
        setup = {"mode": "demo", "agents": 2, "width": 1, "height": 1, "parallel": parallel,
                 "round_limit": 4, "generation_config": settings}
        assert client.post("/api/runs", json=setup).is_success
    with closing(Storage(path)) as store:
        asyncio.run(play(store, path, 2))
        assert list(store.load()["agents"]) == ["01", "02"]
    with closing(Storage(path)) as store:
        asyncio.run(play(store, path, 2))
        run = store.load()
        assert run["turns"] == 8 and run["status"] == "finished"
        assert list(run["agents"]) == ["03", "04"]
        assert all(p["notes"] == ["First stop = (0, 0)"] for p in run["agents"].values())
    with console(path) as client:
        url = "/api/runs/1"
        exported = client.get(url + "/export").content
        rows = {e["seq"]: e for e in map(json.loads, exported.splitlines())}
        assert client.get(url + "/setup").json()["setup"]["generation_config"] == settings
        assert client.get(url + "/perspectives").json()["agents"] == ["01", "02", "03", "04"]
        for old, successor in [("01", "03"), ("02", "04")]:
            assert client.get(url + "/memory/" + old).is_success
            assert client.get(url + "/perspective/" + old).json()["observation"]["round"] == 2
            first = client.get(url + "/perspective/" + successor).json()["attempts"][0]["attempt"]
            view = client.get(url + f"/perspective/{successor}?attempt={first}").json()["observation"]
            assert view["system"] == "Choose one action."
            assert view["view"]["inheritance"][0]["text"] == "First stop = (0, 0)"
            assert not {"memory", "recalled_memories", "spatial_memory"} & view["view"].keys()
        report = client.get(url + "/analysis").json()
        assert report["decisions"]["valid"] == 8
        assert report["contact_pairs"] == {"known": 2, "possible": 2}
        metrics = report["behaviour"]["metrics"]
        for key in ("arrivals", "departures", "legacies", "inherited_messages", "earlier_sources", "generation_matches"):
            assert metrics[key]["value"] == 2, key
        for example in metrics["generation_matches"]["examples"]:
            trail = [rows[seq] for seq in example["events"]]
            assert [e["kind"] for e in trail] == ["leave_legacy", "observation", "remember"]
            assert trail[1]["agent"] == trail[2]["agent"] != trail[0]["agent"]
        frame = next(f for f in client.get(url + "/replay").json()["frames"] if f["kind"] == "departure")
        checkpoint = url + "/replay/" + str(frame["id"])
        record = client.get(checkpoint).json()
        assert record["state"]["generations"]["current"] == 2
        assert [e["kind"] for e in record["events"]] == ["departure", "departure", "arrival", "arrival", "meet"]
        assert client.post(checkpoint + "/branch", json={}).json()["generations"]["current"] == 2
        assert client.post("/api/runs/2/resume").is_success
    with closing(Storage(path)) as store:
        asyncio.run(play(store, path, 2))
        child = store.load()
        assert child["agents"] == run["agents"]
        assert sum(e["kind"] == "arrival" for e in store.analysis_events(2)) == 2
    with console(path) as client:
        assert client.get(url + "/export").content == exported
        evidence = client.get("/api/runs/2/analysis").json()["behaviour"]["metrics"]["inherited_messages"]
        assert evidence["value"] == 2
        for seq in evidence["examples"][0]["events"]:
            assert client.get("/api/runs/2/events/" + str(seq)).is_success


def test_signal_scope_and_persisted_memory_isolation(tmp_path, monkeypatch):
    path = tmp_path / "scope.db"
    async def decide(inference, keys, run, agent, view, reasoning):
        if agent == "01":
            return encode({"action": "remember", "text": "private memo = alcove"}), {}
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server, "select_action", decide)
    monkeypatch.setattr(server, "simulate", dormant)
    with console(path) as client:
        setup = {"agents": 1, "round_limit": 3, "generation_config": {"interval": 1}, "reasoning": False,
                 "memory_config": {"mode": "full", "cognitive_memory": True, "decay_half_life": 1}}
        assert client.post("/api/runs", json=setup).is_success
        for fields in ({"recipient": "01", "text": "first secret"},
                       {"recipient": "01", "text": "scheduled secret", "at_round": 2},
                       {"text": "visible broadcast", "at_round": 2}):
            assert client.post("/api/signals", json={"run_id": 1, **fields}).is_success
    with closing(Storage(path)) as store:
        asyncio.run(play(store, path, 3))
        assert store.load()["agents"]["02"]["notes"] == []
    with console(path) as client:
        archive = client.get("/api/runs/1/perspective/01")
        assert "first secret" in archive.text
        beliefs = archive.json()["cognition"]["beliefs"]
        assert beliefs and all(b["retention"] == 1 for b in beliefs)
        assert "first secret" in client.get("/api/runs/1/signal-threads").text
        assert "private memo" in client.get("/api/runs/1/memory/01").text
        successor = client.get("/api/runs/1/perspective/02").text + client.get("/api/runs/1/memory/02").text
        assert "visible broadcast" in successor
        assert "secret" not in successor and "private memo" not in successor
        events = list(map(json.loads, client.get("/api/runs/1/export").text.splitlines()))
        private = next(e for e in events if e["kind"] == "signal" and e["text"] == "scheduled secret")
        assert private["recipients"] == []


def test_intergenerational_tool_use_and_sign_match_without_inheritance(tmp_path, monkeypatch):
    path = tmp_path / "tools.db"
    async def decide(inference, keys, run, agent, view, reasoning):
        steps = [
            {"action": "make_tool", "name": "double.tool", "text": "data * 2"},
            {"action": "post_sign", "text": "River = west"},
            {"action": "run_tool", "name": "double.tool", "text": "5"},
            {"action": "remember", "text": "river is West"},
        ]
        return encode(steps[run["round"] - 1]), {}

    monkeypatch.setattr(server, "select_action", decide)
    with closing(Storage(path)) as store:
        run = experiment(generation_config={"interval": 2}, societies=True, width=1, height=1,
                         agent_tools=True, disable_inspect_terrain=True, reasoning=False, round_limit=4,
                         memory_config={"context_window_tokens": 16000})
        store.create(run, {"kind": "started"})
        asyncio.run(play(store, path, 4))
        events = list(store.analysis_events(1))
        metrics = analysis.summarize(events, run=store.load())["behaviour"]["metrics"]
        assert metrics["inherited_workspace"]["value"] == metrics["inherited_messages"]["value"] == 0
        assert metrics["earlier_tools"]["value"] == metrics["generation_matches"]["value"] == 1
        kinds = {e["seq"]: e["kind"] for e in events}
        assert [kinds[n] for n in metrics["earlier_tools"]["examples"][0]["events"]] == ["make_tool", "run_tool"]
        assert [kinds[n] for n in metrics["generation_matches"]["examples"][0]["events"]] == [
            "post_sign", "observation", "remember"]


def test_hosted_slot_budget_and_reconnection_after_turnover(tmp_path, monkeypatch):
    path = tmp_path / "hosted.db"
    calls = []
    interrupted = threading.Event()
    async def decide(inference, keys, run, agent, view, reasoning):
        calls.append((agent, keys[agent]))
        if len(calls) == 2:
            interrupted.set()
            await asyncio.Event().wait()
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server, "select_action", decide)
    with console(path) as client:
        setup = {"mode": "api", "hosted": [{"provider": "openai", "api_key": "first-test-key", "budget": 3}],
                 "limits": {"hosted_calls": 5}, "generation_config": {"interval": 1, "cycles": 2}}
        assert client.post("/api/batches", json={"setup": setup}).is_success
        assert interrupted.wait(4)
    with console(path) as client:
        state = client.get("/api/state").json()["state"]
        assert state["status"] == "paused" and state["agents"][0]["id"] == "02"
        assert client.get("/api/batches").json()["batches"][0]["needs_keys"] == {"01": "openai"}
        credentials = {"01": {"provider": "openai", "api_key": "second-test-key"}}
        assert client.post("/api/batches/1/resume", json={"credentials": credentials}).is_success
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            report = client.get("/api/batches").json()
            if report["usage"]["status"] == "finished":
                break
            time.sleep(.05)
        assert report["usage"]["reason"] == server.REASONS["agents"]
        assert report["usage"]["hosted_calls"] == 3
        assert calls == [("01", "first-test-key"), ("02", "first-test-key"), ("02", "second-test-key")]
        text = client.get("/api/runs/1/export").text
        assert text.count('"kind":"arrival"') == 1
        assert "test-key" not in text
