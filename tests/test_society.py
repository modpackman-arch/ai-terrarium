import asyncio
import time
from contextlib import closing
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from terrarium import environment, server, society, world
from terrarium.inference import demo_action, encode, model_view
from terrarium.memory import estimate_tokens
from terrarium.storage import Storage


def community(*, materials=True, capacity=6, parallel=True):
    config = {"wood_percent": 100, "stone_percent": 100, "capacity": capacity} if materials else None
    run = world.create_run(41, 3, "model", time.time(), width=8, height=4, parallel=parallel,
                           spawns=[(0, 0), (0, 0), (7, 3)], environment_config=config, societies=True)
    world.tile_encounters(run)
    return run


def observe(run, agent):
    return world.observe(run, agent, world.choices(run, agent))


def act(run, agent, kind, ref="record", **fields):
    result = world.apply(run, agent, {"action": kind, **fields}, ref)
    assert result["kind"] == kind, result
    return result


def reject(run, agent, kind, **fields):
    before = deepcopy(run)
    result = world.apply(run, agent, {"action": kind, **fields}, "unused")
    assert result["kind"] == "invalid"
    assert run == before


def check_balance(run):
    for row in environment.observer_view(run)["totals"].values():
        assert min(row.values()) >= 0
        assert row["initial"] + row["regrown"] == sum(row[k] for k in ("available", "carried", "stored", "built"))
    for person in run["agents"].values():
        assert sum(person["inventory"].values()) <= run["environment"]["config"]["capacity"]
        assert all(n > 0 for n in person["inventory"].values())


def test_opt_in_and_cultural_actions_without_resources():
    run = world.create_run(41, 1, "demo", time.time())
    assert "society" not in run and "society" not in observe(run, "01")
    assert not society.ACTIONS.intersection(world.choices(run, "01"))
    reject(run, "01", "post_sign", text="hello")
    run = community(materials=False)
    view = observe(run, "01")
    assert {"post_sign", "publish_entry", "propose_agreement"} <= view["actions"].keys()
    assert not {"deposit", "withdraw", "offer_trade"} & view["actions"].keys()
    assert "inventory" not in run["agents"]["01"]
    assert view["society"] == {}
    assert world.SYSTEM_PROMPT == "Choose one action."
    act(run, "01", "wait")
    assert run["society"] == society.start()


def test_agreements_are_private_consent_based_and_revocable():
    run = community(materials=False)
    reject(run, "01", "propose_agreement", to="03", text="Remote")
    act(run, "01", "propose_agreement", "contract", to="02", text="Meet at dawn")
    assert not run["society"]["agreements"]
    assert "Meet at dawn" in encode(observe(run, "02"))
    assert "contract" not in encode(observe(run, "03"))
    reject(run, "03", "accept_proposal", proposal="contract")
    reject(run, "01", "accept_proposal", proposal="contract")
    reject(run, "02", "cancel_proposal", proposal="contract")
    act(run, "02", "decline_proposal", proposal="contract")
    reject(run, "02", "accept_proposal", proposal="contract")
    act(run, "02", "move", direction="east")
    act(run, "01", "propose_agreement", "new", to="02", text="A different time")
    act(run, "02", "accept_proposal", proposal="new")
    assert "A different time" in encode(observe(run, "01"))
    assert "A different time" not in encode(observe(run, "03"))
    assert all("end_agreement" in world.choices(run, agent) for agent in ("01", "02"))
    reject(run, "03", "end_agreement", agreement="new")
    act(run, "01", "end_agreement", agreement="new")
    assert not run["society"]["agreements"] and not run["society"]["proposals"]


def test_full_inventories_can_swap_but_not_receive_gifts():
    run = community(capacity=1)
    act(run, "01", "gather", material="wood")
    act(run, "02", "gather", material="stone")
    act(run, "01", "offer_trade", "gift", to="02", give="wood", request="nothing")
    reject(run, "02", "accept_proposal", proposal="gift")
    act(run, "01", "cancel_proposal", proposal="gift")
    reject(run, "01", "offer_trade", to="02", give="wood", request="wood")
    act(run, "01", "offer_trade", "trade", to="02", give="wood", request="stone")
    assert run["agents"]["01"]["inventory"] == {"wood": 1}
    assert "trade" not in encode(observe(run, "03"))
    reject(run, "03", "accept_proposal", proposal="trade")
    act(run, "02", "accept_proposal", proposal="trade")
    assert run["agents"]["01"]["inventory"] == {"stone": 1}
    assert run["agents"]["02"]["inventory"] == {"wood": 1}
    reject(run, "02", "accept_proposal", proposal="trade")
    check_balance(run)


def test_trade_rechecks_location_and_material_without_exposing_other_inventory():
    run = community()
    act(run, "01", "gather", material="wood")
    act(run, "01", "offer_trade", "gift", to="02", give="wood", request="nothing")
    act(run, "02", "move", direction="east")
    reject(run, "02", "accept_proposal", proposal="gift")
    reject(run, "01", "offer_trade", to="02", give="wood", request="nothing")
    act(run, "02", "move", direction="west")
    act(run, "01", "drop", material="wood")
    assert "accept_proposal" in world.choices(run, "02")
    reject(run, "02", "accept_proposal", proposal="gift")
    assert run["agents"]["02"]["inventory"] == {}
    act(run, "01", "gather", material="wood")
    act(run, "02", "accept_proposal", proposal="gift")
    assert run["agents"]["02"]["inventory"] == {"wood": 1}
    check_balance(run)


def test_stores_require_location_membership_and_voluntary_deposit():
    run = community()
    act(run, "01", "create_group", "crew", text="Travellers")
    act(run, "01", "invite", group="crew", to="02")
    act(run, "01", "gather", material="wood")
    act(run, "01", "deposit", store="crew", material="wood")
    assert "stores" not in observe(run, "02")["society"]
    reject(run, "02", "withdraw", unit="crew/wood")
    act(run, "02", "join_group", group="crew")
    assert observe(run, "02")["society"]["stores"] == [{"store": "crew", "stock": {"wood": 1}}]
    act(run, "02", "withdraw", unit="crew/wood")
    act(run, "02", "deposit", store="public", material="wood")
    act(run, "01", "gather", material="stone")
    act(run, "01", "deposit", store="crew", material="stone")
    act(run, "02", "leave_group", group="crew")
    assert world.choices(run, "02")["withdraw"]["unit"] == ["public/wood"]
    reject(run, "02", "withdraw", unit="crew/stone")
    act(run, "02", "move", direction="east")
    reject(run, "02", "withdraw", unit="public/wood")
    assert "stores" not in observe(run, "02")["society"]
    act(run, "01", "move", direction="south")
    assert act(run, "01", "leave_group", group="crew")["released"] == 1
    assert run["environment"]["tiles"]["0,0"]["loose"] == {"stone": 1}
    assert society.observer_view(run)["stores"] == [{"location": [0, 0], "store": "public", "stock": {"wood": 1}}]
    check_balance(run)


def test_authorship_survives_departure_and_reading_requires_local_access():
    run = community(materials=False)
    act(run, "01", "post_sign", "s1", text="Beacon = north")
    act(run, "01", "post_sign", "s2", text="Beacon = west")
    act(run, "01", "publish_entry", "book", title="Atlas", text="Hidden page (3, 2)")
    act(run, "01", "move", direction="east")
    assert "signs" not in observe(run, "01")["society"]
    reject(run, "01", "remove_entry", entry="book")
    local = observe(run, "02")["society"]
    assert len(local["signs"]) == 1 and local["signs"][0]["from"] == "01"
    assert local["signs"][0]["text"] == "Beacon = west"
    assert "Hidden page" not in encode(local) and "Atlas" in encode(local)
    assert "Atlas" not in encode(observe(run, "03"))
    reject(run, "03", "read_entry", entry="book")
    reject(run, "02", "remove_entry", entry="book")
    reject(run, "02", "remove_sign")
    act(run, "02", "read_entry", entry="book")
    act(run, "02", "move", direction="south")
    new = world.add_agent(run, "openai", 1, spawn=(0, 0))
    run["round"] += 1
    stranger = observe(run, new)["society"]
    assert "from" not in stranger["signs"][0] and "author" not in encode(stranger)
    assert not run["agents"][new]["contacts"]
    act(run, "01", "move", direction="west")
    act(run, "01", "remove_sign")
    act(run, "01", "remove_entry", entry="book")
    assert observe(run, new)["society"] == {}
    assert observe(run, "02")["society"]["reading"]["text"] == "Hidden page (3, 2)"


def test_bounds_and_malformed_requests():
    run = community()
    reject(run, "01", "post_sign", text=" ")
    reject(run, "01", "post_sign", text="x" + " " * 120)
    reject(run, "01", "propose_agreement", to="02", text="a" * 161)
    reject(run, "01", "publish_entry", title="t" * 41, text="A")
    reject(run, "01", "publish_entry", title="Title", text="a" * 321)
    for i in range(society.MAX_ENTRIES):
        act(run, "01", "publish_entry", f"book{i}", title="Title", text="A")
    reject(run, "02", "publish_entry", title="Title", text="A")
    act(run, "01", "remove_entry", entry="book2")
    act(run, "02", "publish_entry", "another", title="Title", text="Other")
    for i in range(society.MAX_PENDING):
        act(run, "01", "propose_agreement", f"p{i}", to="02", text=f"Proposal {i}")
    reject(run, "01", "propose_agreement", to="02", text="Overflow")
    assert "cancel_proposal" in world.choices(run, "01")


def test_context_trimming_never_offers_blind_acceptance():
    run = community()
    for i in range(3):
        act(run, "01", "propose_agreement", f"term{i}", to="02", text=str(i) * 160)
    act(run, "01", "publish_entry", "book", title="Title", text="Book")
    act(run, "02", "post_sign", "s", text="Sign")
    view = observe(run, "02")
    budget = estimate_tokens(encode(view)) - 185
    fitted = model_view(view, view_budget=budget)
    assert fitted["society"]["partial"] and "remove_sign" not in fitted["actions"]
    assert "read_entry" not in fitted["actions"]
    included = [row["ref"] for row in fitted["society"].get("proposals", [])]
    assert 0 < len(included) < 3
    for kind in ("accept_proposal", "decline_proposal"):
        assert fitted["actions"][kind]["proposal"] == included
    assert len(observe(run, "02")["society"]["proposals"]) == 3


def simulate(store, path, count):
    async def play():
        for _ in range(count):
            number = store.load()["round"]
            while (run := store.load())["round"] == number:
                active = world.remaining_agents(run)
                await server.take_round(store, None, path, {}, run, active if run["parallel"] else active[:1])
                current = store.load()
                assert current["turns"] > run["turns"]
                check_balance(current)
    asyncio.run(play())


@pytest.mark.parametrize("trade", [True, False])
def test_simultaneous_claims_on_the_same_unit(tmp_path, monkeypatch, trade):
    path = tmp_path / "race.db"
    run = community()
    run["agents"]["03"].update(x=0, y=0)
    world.tile_encounters(run)
    act(run, "01", "gather", material="wood")
    if trade:
        for recipient in ("02", "03"):
            act(run, "01", "offer_trade", "p" + recipient, to=recipient, give="wood", request="nothing")
    else:
        act(run, "01", "deposit", store="public", material="wood")
    winner, loser = [a for a in world.remaining_agents(run) if a != "01"]

    async def choose(inference, keys, snapshot, agent, view, reasoning):
        if agent == "01":
            return encode({"action": "wait"}), {}
        if trade:
            assert view["actions"]["accept_proposal"]["proposal"] == ["p" + agent]
            return encode({"action": "accept_proposal", "proposal": "p" + agent}), {}
        assert view["society"]["stores"][0]["stock"] == {"wood": 1}
        return encode({"action": "withdraw", "unit": "public/wood"}), {}

    monkeypatch.setattr(server, "select_action", choose)
    with closing(Storage(path)) as store:
        store.create(run, {"kind": "started"})
        simulate(store, path, 1)
        end = store.load()
        assert end["agents"][winner]["inventory"] == {"wood": 1}
        assert end["agents"][loser]["last"] == "invalid"
        assert end["agents"][loser]["receipts"]
        assert store.spatial_memory(1, winner).inventory == {"wood": 1}
        assert store.spatial_memory(1, loser).inventory == {}
        assert not end["agents"]["01"]["inventory"]
        assert not society.observer_view(end)["stores"]
        assert len(end["society"]["proposals"]) == int(trade)


async def dormant(*args):
    await asyncio.Event().wait()


@pytest.mark.parametrize("parallel", [False, True])
def test_restart_visibility_and_pinned_history(tmp_path, monkeypatch, parallel):
    path = tmp_path / "society.db"

    async def choose(inference, keys, run, agent, view, reasoning):
        if agent == "01":
            actions = {
                1: {"action": "propose_agreement", "to": "02", "text": "Private route"},
                2: {"action": "post_sign", "text": "Beacon = west"},
                3: {"action": "publish_entry", "title": "Routes", "text": "Port = south\nHarbour (5, 1)"},
                4: {"action": "gather", "material": "wood"},
                5: {"action": "deposit", "store": "public", "material": "wood"},
                6: {"action": "move", "direction": "east"},
            }
            if run["round"] == 7:
                assert view["spatial_memory"][0]["visited"]["community"]["library"] == 1
            if run["round"] in actions:
                return encode(actions[run["round"]]), {}
        if agent == "02" and run["round"] == 2:
            return encode({"action": "accept_proposal", "proposal": view["society"]["proposals"][0]["ref"]}), {}
        if agent == "02" and run["round"] == 4:
            assert "Port = south" not in encode(view)
            return encode({"action": "read_entry", "entry": view["society"]["library"][0]["ref"]}), {}
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server, "select_action", choose)
    monkeypatch.setattr(server, "simulate", dormant)
    with closing(Storage(path)) as store:
        store.create(community(parallel=parallel), {"kind": "started"})
        simulate(store, path, 5)
        before = world.observer_state(store.load())["society"]
        assert before["agreements"][0]["text"] == "Private route"
        assert before["stores"][0]["stock"] == {"wood": 1}
        assert store.spatial_memory(1, "01").inventory == {}
        assert len(store.spatial_memory(1, "02").reports) == 1
        assert "society" in store.spatial_memory(1, "03").observation["view"]
    with closing(Storage(path)) as store:
        assert world.observer_state(store.load())["society"] == before
        simulate(store, path, 2)
        assert not any(event["kind"] in ("invalid", "error") for event in store.events(1, limit=500))
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        url = "/api/runs/1/perspective/"
        peer = client.get(url + "02").json()
        assert peer["map"]["tiles"][0]["community"] == {"signs": 1, "library": 1, "stores": 1, "round": 7}
        assert peer["map"]["reports"][0]["channel"] == "library"
        assert peer["map"]["reports"][0]["location"] == [5, 1]
        assert "Private route" in peer["observation"]["prompt"]
        assert {"beacon", "port"} <= {row["topic"] for row in peer["cognition"]["beliefs"]}
        prior = client.get(url + "02?attempt=" + str(peer["attempts"][3]["attempt"])).json()
        assert "Routes" in encode(prior) and "Port = south" not in encode(prior)
        assert not prior["map"]["reports"]
        distant = client.get(url + "03").json()
        for text in ("Private route", "Beacon", "Port = south", "Routes", "community"):
            assert text not in encode(distant)


def test_api_setup_copy_validation_and_clean_new_run(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "simulate", dormant)
    with TestClient(server.app_for(tmp_path / "runs.db"), base_url="http://127.0.0.1") as client:
        assert client.post("/api/runs", json={"societies": "false"}).status_code == 422
        response = client.post("/api/runs", json={"mode": "demo", "societies": True})
        assert response.status_code == 200 and "society" in response.json()
        assert "environment" not in response.json()
        assert client.get("/api/runs/1/setup").json()["setup"]["societies"] is True
        assert client.post("/api/runs/1/end").status_code == 200
        legacy = client.post("/api/runs", json={"mode": "demo", "environment_config": {}}).json()
        assert "society" not in legacy
        assert client.get("/api/runs/2/setup").json()["setup"]["societies"] is False


def test_two_agent_scripted_demo(tmp_path):
    path = tmp_path / "demo.db"
    with closing(Storage(path)) as store:
        run = world.create_run(41, 2, "demo", time.time(), width=1, height=1, parallel=True,
                               societies=True, round_limit=10,
                               environment_config={"wood_percent": 100, "stone_percent": 0})
        store.create(run, {"kind": "started"})
        simulate(store, path, 10)
        end = store.load()
        assert end["status"] == "finished"
        records = world.observer_state(end)["society"]
        assert len(records["library"]) == len(records["agreements"]) == len(records["signs"]) == 2
        assert records["stores"][0]["stock"] == {"wood": 2}
        assert end["agents"]["01"]["reading"]["from"] == "02"
        assert end["agents"]["02"]["reading"]["from"] == "01"
        actions = [e["kind"] for e in store.events(1, limit=500) if "turn" in e]
        assert actions.count("accept_proposal") == 4
        assert "invalid" not in actions and "error" not in actions


def test_crowded_tile_distributes_offers_and_respects_library_capacity(tmp_path, monkeypatch):
    path = tmp_path / "crowded.db"

    async def choose(inference, keys, run, agent, view, reasoning):
        return encode(demo_action(view, run["agents"][agent], 1, 1, agent=agent)), {}

    monkeypatch.setattr(server, "select_action", choose)
    with closing(Storage(path)) as store:
        run = world.create_run(41, 10, "model", time.time(), width=1, height=1, parallel=True,
                               societies=True, round_limit=12,
                               environment_config={"wood_percent": 100, "stone_percent": 100,
                                                   "stock": 12, "regrow_every": 2, "day_length": 4})
        store.create(run, {"kind": "started"})
        simulate(store, path, 12)
        end = store.load()
        records = society.observer_view(end)
        assert len(records["agreements"]) == 10 and not records["proposals"]
        assert len(records["library"]) == society.MAX_ENTRIES
        assert not records["stores"]
        assert all(person["inventory"] == {"wood": 1} for person in end["agents"].values())
        events = store.events(1, limit=5000)
        assert sum(e["kind"] == "accept_proposal" for e in events) == 20
        failures = [e.get("requested") for e in events if e["kind"] in ("invalid", "error")]
        assert failures == ["publish_entry"] * (10 - society.MAX_ENTRIES)
