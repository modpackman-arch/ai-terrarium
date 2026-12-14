import asyncio
import random
import time
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from terrarium import environment as env
from terrarium import server
from terrarium.inference import encode
from terrarium.storage import Storage
from terrarium.world import (
    action_error, add_agent, advance, apply, choices, create_run, observe, observer_state, remaining_agents,
)


GATHER = {"action": "gather", "material": "wood"}
STONE = {"action": "gather", "material": "stone"}
BUILD = {"action": "build", "structure": "lookout"}
CAIRN = {"action": "build", "structure": "cairn"}
DISMANTLE = {"action": "dismantle", "structure": "lookout"}
DROP = {"action": "drop", "material": "wood"}
WAIT = {"action": "wait"}


def habitat(*, spawns=((0, 0),), parallel=False, hidden=False, **config):
    return create_run(41, len(spawns), "model", time.time(), width=8, height=4, spawns=spawns,
                      parallel=parallel, disable_inspect_terrain=hidden,
                      environment_config={"wood_percent": 100, "stone_percent": 0, **config})


def view(run, agent="01"):
    return observe(run, agent, choices(run, agent))


def perform(run, action, agent="01"):
    return apply(run, agent, action, "test")


def check_balance(run):
    totals = env.observer_view(run)["totals"]
    for amounts in totals.values():
        assert amounts["initial"] + amounts["regrown"] == amounts["available"] + amounts["carried"] + amounts["built"]
        assert min(amounts.values()) >= 0
    for person in run["agents"].values():
        assert all(value > 0 for value in person["inventory"].values())
        assert sum(person["inventory"].values()) <= run["environment"]["config"]["capacity"]
    for tile in run["environment"]["tiles"].values():
        assert all(0 < value <= run["environment"]["config"]["stock"] for value in tile["stock"].values())
        assert all(value > 0 for value in tile["loose"].values())


def simulate(store, path, rounds):
    async def run():
        for _ in range(rounds):
            number = store.load()["round"]
            while (snapshot := store.load())["round"] == number:
                active = remaining_agents(snapshot)
                await server.take_round(store, None, path, {}, snapshot, active if snapshot["parallel"] else active[:1])
                assert store.load()["turns"] > snapshot["turns"]
                check_balance(store.load())
    asyncio.run(run())


async def dormant(*args):
    await asyncio.Event().wait()


def test_seeded_layout_does_not_change_placement_order_or_other_materials():
    base = create_run(41, 4, "model", 0)
    first = create_run(41, 4, "model", 0, environment_config={})
    second = create_run(41, 4, "model", 0, environment_config={})
    different = create_run(42, 4, "model", 0, environment_config={})
    stone_only = create_run(41, 4, "model", 0, environment_config={"wood_percent": 0})
    assert env.layout(first) == env.layout(second) != env.layout(different)
    assert set(env.layout(first)) == set("0123")
    assert all(int(a) & 2 == int(b) for a, b in zip(env.layout(first), env.layout(stone_only)))
    assert remaining_agents(first) == remaining_agents(base)
    assert [p["origin"] for p in first["agents"].values()] == [p["origin"] for p in base["agents"].values()]
    assert not first["environment"]["tiles"]
    assert not env.ACTIONS.intersection(choices(base, "01"))
    assert "environment" not in view(base)
    assert perform(base, GATHER)["kind"] == "invalid"
    assert "inventory" not in base["agents"]["01"]
    assert env.layout(create_run(41, 1, "demo", 0, width=256, height=256,
                                 environment_config={"wood_percent": 0, "stone_percent": 0})) == "0" * 65536


def test_capacity_drops_construction_recovery_and_access():
    run = habitat(spawns=((0, 0), (0, 0)), capacity=2, stock=3)
    assert choices(run, "01")["gather"] == {"material": ["wood"]}
    assert perform(run, STONE)["kind"] == "invalid"
    perform(run, GATHER)
    assert "build" not in choices(run, "01")
    perform(run, GATHER)
    assert "gather" not in choices(run, "01")
    assert perform(run, GATHER)["kind"] == "invalid"
    assert "wood" not in view(run, "02")["environment"]["inventory"]
    assert perform(run, DROP)["kind"] == "drop"
    assert perform(run, GATHER)["source"] == "loose"
    assert perform(run, BUILD)["materials"] == {"wood": 2}
    assert "build" not in choices(run, "02") and "dismantle" not in choices(run, "02")
    assert perform(run, DISMANTLE, "02")["kind"] == "invalid"
    assert view(run, "02")["environment"]["structure"] == "lookout"
    assert "owner" not in encode(view(run, "02")["environment"])
    check_balance(run)
    assert perform(run, DISMANTLE)["inventory"] == {}
    assert "structure" not in view(run, "01")["environment"]
    assert view(run)["environment"]["resources"] == {"wood": 3}
    assert perform(run, GATHER, "02")["source"] == "loose"
    assert perform(run, DISMANTLE)["kind"] == "invalid"
    check_balance(run)


def test_no_construction_and_no_replenishment_when_disabled():
    run = habitat(stock=2, construction=False)
    for _ in range(2):
        perform(run, GATHER)
    for _ in range(20):
        assert advance(run, "01", "wait") is None
    assert not {"build", "gather", "dismantle"}.intersection(choices(run, "01"))
    assert not {"light", "recipes", "structure"}.intersection(view(run)["environment"])
    assert perform(run, BUILD)["kind"] == "invalid"
    assert run["environment"]["regrown"] == 0
    check_balance(run)


def test_malformed_transfer_does_not_change_stock_or_report_a_conflict(tmp_path, monkeypatch):
    path = tmp_path / "malformed.sqlite3"
    malformed = {**GATHER, "amount": "2"}

    async def act(*args):
        return encode(malformed), {}

    monkeypatch.setattr(server, "select_action", act)
    with closing(Storage(path)) as store:
        run = habitat()
        assert perform(run, malformed)["kind"] == "invalid"
        store.create(run, {"kind": "started"})
        simulate(store, path, 1)
        end = store.load()
        assert not end["environment"]["tiles"]
        assert end["agents"]["01"]["receipts"] == ["Unexpected action fields."]
        assert not end["agents"]["01"]["inventory"]


def test_scripted_demo_discoveries_and_dated_resource_counts(tmp_path):
    path = tmp_path / "demo.sqlite3"
    with closing(Storage(path)) as store:
        run = create_run(41, 1, "demo", time.time(), width=32, height=20, parallel=True, round_limit=6,
                         environment_config={"wood_percent": 100, "stone_percent": 0,
                                             "day_length": 3, "regrow_every": 4})
        store.create(run, {"kind": "started"})
        simulate(store, path, 6)
        end = store.load()
        assert end["status"] == "finished"
        assert env.light(end) == "day"
        assert env.observer_view(end)["totals"]["wood"] == {
            "initial": 1920, "regrown": 1, "carried": 2, "built": 2, "available": 1917,
        }
        atlas = store.spatial_memory(1, "01")
        assert atlas.light == "night"
        assert atlas.tiles[12, 17]["resources"] == {"wood": 1}
        assert env.available(end["environment"]["tiles"]["12,17"]) == {"wood": 2}
        assert atlas.structures[12, 17]["name"] == "lookout"
        discoveries = [item["action"] for event in store.events(1, limit=500)
                       for item in event.get("abilities", []) if item["action"] in env.ACTIONS]
        assert sorted(discoveries) == sorted(env.ACTIONS)


def test_regrowth_never_multiplies_dropped_wood_or_replaces_stone():
    run = habitat(stock=1, regrow_every=2, stone_percent=100)
    perform(run, GATHER)
    perform(run, DROP)
    perform(run, STONE)
    assert advance(run, "01", "wait") is None
    assert advance(run, "01", "wait") == {"round": 2, "regrown": 1}
    assert view(run)["environment"]["resources"] == {"wood": 2}
    for _ in range(10):
        advance(run, "01", "wait")
    assert run["environment"]["regrown"] == 1
    assert perform(run, GATHER)["source"] == "loose"
    check_balance(run)


def test_day_night_and_lookout_change_only_local_sight_and_speech():
    run = habitat(spawns=((0, 0), (1, 0), (2, 0)), day_length=1)
    assert len(view(run)["nearby_agents"]) == 1
    perform(run, GATHER)
    perform(run, GATHER)
    perform(run, BUILD)
    assert len(view(run)["nearby_agents"]) == 2
    assert len(view(run, "03")["nearby_agents"]) == 1
    order = remaining_agents(run)
    for agent in order[:-1]:
        assert advance(run, agent, "wait") is None
        assert env.light(run) == "day"
    assert advance(run, order[-1], "wait") == {"round": 1, "light": "night"}
    assert "say_nearby" not in choices(run, "02")
    assert len(view(run)["nearby_agents"]) == 1
    assert "say_nearby" in choices(run, "01")
    assert all("id" not in item for item in view(run)["nearby_agents"])
    for agent in remaining_agents(run):
        advance(run, agent, "wait")
    assert env.light(run) == "day"


@pytest.mark.parametrize("build", [False, True])
def test_simultaneous_contention_spends_once_and_preserves_common_observation(tmp_path, monkeypatch, build):
    path = tmp_path / "race.sqlite3"
    seen = {}

    async def act(inference, keys, run, agent, observation, reasoning):
        seen[agent] = observation
        return encode(BUILD if build and run["round"] == 3 else GATHER), {}

    monkeypatch.setattr(server, "select_action", act)
    with closing(Storage(path)) as store:
        run = habitat(spawns=((0, 0), (0, 0)), parallel=True, stock=4 if build else 1)
        store.create(run, {"kind": "started"})
        if build:
            simulate(store, path, 2)
        winner, loser = remaining_agents(store.load())
        simulate(store, path, 1)
        end = store.load()
        assert end["agents"][winner]["last"] == ("build" if build else "gather")
        assert end["agents"][loser]["last"] == "invalid"
        assert "unavailable" in end["agents"][loser]["receipts"][-1]
        assert seen["01"]["environment"] == seen["02"]["environment"]
        assert end["agents"][loser]["inventory"] == ({"wood": 2} if build else {})
        if build:
            assert end["environment"]["tiles"]["0,0"]["owner"] == winner
            assert store.spatial_memory(1, winner).structures[0, 0]["name"] == "lookout"
            assert not store.spatial_memory(1, loser).structures
        else:
            assert store.spatial_memory(1, loser).tiles[0, 0]["resources"] == {"wood": 1}
            assert not store.spatial_memory(1, winner).tiles[0, 0]["resources"]


@pytest.mark.parametrize("parallel", [False, True])
def test_round_boundary_restart_and_agent_history(tmp_path, monkeypatch, parallel):
    path = tmp_path / "recovery.sqlite3"

    async def act(inference, keys, run, agent, observation, reasoning):
        return encode(GATHER if run["round"] <= 2 and agent == "01" else WAIT), {}

    monkeypatch.setattr(server, "select_action", act)
    with closing(Storage(path)) as store:
        run = habitat(parallel=parallel, spawns=((0, 0), (7, 3)), stock=2, regrow_every=2, day_length=2)
        store.create(run, {"kind": "started"})
        simulate(store, path, 2)
        current = store.load()
        assert current["environment"]["regrown"] == 1
        assert env.light(current) == "night"
        assert current["agents"]["01"]["inventory"] == {"wood": 2}
        atlas = store.spatial_memory(1, "01").perspective()
        assert atlas["inventory"] == {"wood": 2}
        assert atlas["tiles"][0]["resources"] == {} and atlas["tiles"][0]["estimated"]
        assert atlas["light"] == "day"
    with closing(Storage(path)) as store:
        assert store.spatial_memory(1, "01").perspective() == atlas
        assert observer_state(store.load())["environment"] == env.observer_view(current)
        simulate(store, path, 1)
        atlas = store.spatial_memory(1, "01")
        assert atlas.light == "night" and atlas.tiles[0, 0]["resources"] == {"wood": 1}
        assert [row["kind"] for row in atlas.changes][-2:] == ["resources", "light"]
        assert "build" in atlas.observation["view"]["actions"]
        assert len([e for e in store.events(1, limit=500) if e["kind"] == "environment_change"]) == 1
        assert store.spatial_memory(1, "02").tiles[7, 3]["resources"] == {"wood": 2}
        assert "environment" not in encode(store.spatial_memory(1, "02").perspective())


def test_cairn_is_a_dated_landmark_without_extra_visits_or_terrain(tmp_path, monkeypatch):
    path = tmp_path / "landmark.sqlite3"

    async def act(inference, keys, run, agent, observation, reasoning):
        actions = [STONE, STONE, CAIRN, {"action": "dismantle", "structure": "cairn"}, WAIT]
        return encode(actions[run["round"] - 1] if agent == "01" else WAIT), {}

    monkeypatch.setattr(server, "select_action", act)
    monkeypatch.setattr(server, "simulate", dormant)
    with closing(Storage(path)) as store:
        run = habitat(parallel=True, spawns=((0, 0), (3, 0), (4, 0)), hidden=True, wood_percent=0, stone_percent=100)
        store.create(run, {"kind": "started"})
        simulate(store, path, 5)
        assert env.tile_at(store.load(), run["agents"]["01"])["loose"] == {"stone": 2}
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        url = "/api/runs/1/perspective/"
        latest = client.get(url + "02").json()
        middle = client.get(url + "02?attempt=" + str(latest["attempts"][3]["attempt"])).json()
        assert middle["map"]["structures"] == [{"name": "cairn", "round": 4, "location": [0, 0]}]
        assert middle["map"]["trail"] == [[3, 0]]
        assert "terrain" not in middle["map"]["tiles"][0]
        assert "layout" not in encode(middle) and "owner" not in encode(middle)
        assert latest["map"]["structures"] == []
        assert latest["map"]["changes"][-1]["before"] == "cairn"
        assert "last_seen_structure" in encode(latest["observation"]["view"]["spatial_memory"])
        distant = client.get(url + "03").json()["map"]
        assert distant["structures"] == []
        assert all(change["kind"] != "structure" for change in distant["changes"])
        first = client.get(url + "01").json()
        before = client.get(url + "01?attempt=" + str(first["attempts"][2]["attempt"])).json()
        assert before["map"]["inventory"] == {"stone": 2} and before["map"]["structures"] == []


def test_start_validation_setup_late_joiners_and_legacy_compatibility(tmp_path, monkeypatch):
    path = tmp_path / "options.sqlite3"
    monkeypatch.setattr(server, "simulate", dormant)
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        for bad in ({"wood_percent": -1}, {"stone_percent": 101}, {"capacity": 0}, {"stock": True},
                    {"day_length": -1}, {"regrow_every": 2401}, {"mistake": 4}):
            assert client.post("/api/runs", json={"environment_config": bad}).status_code == 422
        config = {"wood_percent": 93, "stone_percent": 17, "construction": False, "day_length": 4,
                  "regrow_every": 6, "capacity": 4, "stock": 2}
        response = client.post("/api/runs", json={"mode": "demo", "agents": 1, "environment_config": config})
        assert response.status_code == 200
        state = response.json()
        assert state["environment"]["config"] == config
        assert client.get("/api/runs/1/setup").json()["setup"]["environment_config"] == config
        assert client.post("/api/runs/1/end").status_code == 200
        copied = client.post("/api/runs", json={"mode": "demo", "environment_config": config})
        assert copied.json()["environment"]["layout"] == state["environment"]["layout"]
        assert client.post("/api/runs/2/end").status_code == 200
        assert "environment" not in client.post("/api/runs", json={"mode": "demo"}).json()
    run = habitat()
    new = add_agent(run, "openai", 1)
    assert view(run, new)["environment"]["inventory"] == {}
    assert view(run, new)["environment"]["capacity"] == 6


def test_randomized_conservation_and_legal_actions():
    rng = random.Random(12)
    run = habitat(spawns=((1, 1), (1, 1), (2, 1)), stone_percent=100, regrow_every=4, day_length=5)
    actions = set()
    for _ in range(200):
        for agent in remaining_agents(run):
            options = choices(run, agent)
            kind = rng.choice(sorted((env.ACTIONS | {"move"}) & options.keys()))
            action = {"action": kind, **{k: rng.choice(v) for k, v in options[kind].items()}}
            assert not action_error(options, action)
            actions.add(kind)
            assert perform(run, action, agent)["kind"] == kind
            advance(run, agent, kind)
            check_balance(run)
    assert env.ACTIONS <= actions
