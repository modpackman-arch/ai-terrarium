import asyncio
import time
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from terrarium import memory, server
from terrarium.cognition import CognitiveMemory
from terrarium.text import statements
from terrarium.inference import encode, model_view
from terrarium.storage import Storage
from terrarium.world import MAX_NOTES, action_error, apply, choices, contact, create_run, observe, remaining_agents


async def dormant(*args):
    await asyncio.Event().wait()


def simulate(store, path, rounds):
    async def run():
        for _ in range(rounds):
            number = store.load()["round"]
            while (snapshot := store.load())["round"] == number:
                active = remaining_agents(snapshot)
                await server.take_round(store, None, path, {}, snapshot, active if snapshot["parallel"] else active[:1])
                assert store.load()["turns"] > snapshot["turns"]

    asyncio.run(run())


def cognitive(config=None):
    return CognitiveMemory("01", memory.memory_config({"memory_config": config}))


def experience(history, number, **view):
    history.record(number, {"kind": "observation", "agent": "01", "round": number, "attempt": number,
                            "view": {"location": [1, 2], **view}})


def topic(data, name):
    return next(item for item in data["beliefs"] if item["topic"] == name)


@pytest.mark.parametrize("parallel", [False, True])
def test_contested_claim_correction_reflection_and_replay(tmp_path, monkeypatch, parallel):
    path = tmp_path / "contest.sqlite3"
    seen = {}

    async def act(inference, keys, run, agent, view, reasoning):
        number = run["round"]
        seen[agent, number] = view
        message = {("02", 1): "Beacon = north", ("03", 1): "beacon is south",
                   ("02", 3): "Beacon = south"}.get((agent, number))
        if message:
            return encode({"action": "direct", "to": "01", "text": message}), {}
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server, "select_action", act)
    monkeypatch.setattr(server, "simulate", dormant)
    with closing(Storage(path)) as store:
        run = create_run(41, 4, "model", time.time(), parallel=parallel, memory_config={"reflection_interval": 2})
        contact(run, "01", "02")
        contact(run, "01", "03")
        store.create(run, {"kind": "started"})
        simulate(store, path, 2)
        before = store.cognitive_memory(1, "01", run["memory_config"]).inspect(2)
        assert topic(before, "beacon")["status"] == "contested"
        assert before["reflections"][-1]["status"] == "contested"
        assert not before["sent_claims"]
    with closing(Storage(path)) as store:
        assert store.cognitive_memory(1, "01", run["memory_config"]).inspect(2) == before
        simulate(store, path, 3)
        memories = seen["01", 3]["recalled_memories"]
        contested = next(row for row in memories if row["type"] == "belief")
        assert contested["status"] == "contested"
        assert {e["from"] for e in contested["evidence"]} == {"02", "03"}
        assert any(row["type"] == "reflection" for row in memories)
        assert "beacon" not in encode(seen["04", 5]).lower()
        assert "corroborated" in encode(seen["01", 5]["recalled_memories"])
        assert "Current accounts disagree." not in encode(seen["01", 5])
        other = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        assert not store.cognitive_memory(other["id"], "01", other["memory_config"]).beliefs

    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        url = "/api/runs/1/perspective/"
        latest = client.get(url + "01").json()
        data = latest["cognition"]
        assert data == client.get("/api/runs/1/memory/01").json()["cognition"]
        belief = topic(data, "beacon")
        assert belief["status"] == "corroborated" and len(belief["history"]) == 3
        assert len(belief["current"]) == 2
        earlier = next(row for row in belief["history"] if row["from"] == "02")
        assert belief["history"][-1]["supersedes"] == earlier["revision"]
        assert "Earlier accounts disagreed" in data["reflections"][-1]["text"]
        assert {peer["agent"]: peer["received"] for peer in data["relationships"]} == {"02": 2, "03": 1}
        sender = client.get(url + "02").json()["cognition"]
        assert [item["ref"] for item in sender["sent_claims"]] == [
            item["ref"] for item in belief["history"] if item["from"] == "02"
        ]
        assert sender["relationships"][0]["sent"] == 2
        assert not any(b["topic"] == "beacon" for b in sender["beliefs"])
        cutoff = latest["attempts"][1]["attempt"]
        pinned = client.get(url + f"01?attempt={cutoff}").json()["cognition"]
        assert topic(pinned, "beacon")["status"] == "contested"
        assert not pinned["reflections"] and "corroborated" not in encode(pinned)
        assert "beacon" not in encode(client.get(url + "04").json()).lower()


def test_anonymous_sources_truncation_and_no_global_ground_truth():
    history = cognitive()
    message = {"via": "say_nearby", "text": "terrain (1,2) = marsh", "ref": "a"}
    for attempt in (1, 2):
        experience(history, attempt, messages=[message, {"ref": "b", "text": "hidden = red", "truncated": True}],
                   signals=[{"ref": "s", "text": "marsh at (1, 2)"}],
                   nearby_agents=[{"offset_from_you": [0, 1]}])
    data = history.inspect(2)
    assert not data["relationships"] and not data["reflections"]
    belief, = data["beliefs"]
    assert belief["status"] == "reported" and len(belief["history"]) == 2
    assert all(item["from"] is None for item in belief["history"])
    experience(history, 3, terrain="meadow", messages=[{**message, "from": "02"}])
    checked = topic(history.inspect(3), "terrain (1, 2)")
    assert checked["status"] == "contested" and checked["history"][0]["from"] is None
    assert len(checked["history"]) == 3
    assert not list(statements("Could this be a marsh?"))
    assert not list(statements("unrelated prose"))


def test_relationships_only_compare_named_reports_to_visible_evidence():
    history = cognitive()
    post = {"ref": "p", "from": "02", "text": "(1, 2) is marsh"}
    for attempt in (1, 2):
        experience(history, attempt, terrain="meadow", messages=[post], public_board=[post],
                   nearby_agents=[{"id": "02", "offset_from_you": [0, 1]}])
    peer, = history.inspect(2)["relationships"]
    assert peer["received"] == 1 and peer["sightings"] == 2
    assert peer["conflicts"] == 1 and peer["matches"] == 0
    experience(history, 3, messages=[{**post, "ref": "q", "text": "terrain at (1, 2) is meadow"}])
    peer, = history.inspect(3)["relationships"]
    assert peer["matches"] == 1 and peer["conflicts"] == 0
    assert topic(history.inspect(3), "terrain (1, 2)")["status"] == "observed"
    history.record(5, {"kind": "observation", "agent": "02", "view": {"terrain": "ridge"}})
    assert "ridge" not in encode(history.inspect(3))


def test_truncated_claim_is_indexed_only_when_read_and_never_counted_twice():
    history = cognitive()
    preview = {"ref": "r", "from": "02", "text": "beacon = north\nroute = east", "truncated": True}
    experience(history, 1, messages=[preview])
    assert set(history.beliefs) == {"beacon"}
    for n in (2, 3):
        experience(history, n, messages=[preview], text_page={
            "ref": "r", "page": 2, "pages": 3, "text": "cut = start\nroute = east by river\ncut = end",
        })
    assert set(history.beliefs) == {"beacon", "route"}
    evidence, = history.beliefs["route"]["history"]
    assert evidence["value"] == "east by river" and evidence["round"] == 2
    assert history.relationships["02"]["received"] == 1


def test_semantic_stats_distinguish_conflicts_from_related_discoveries(tmp_path):
    with closing(Storage(tmp_path / "topics.sqlite3")) as store:
        store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = memory.MemoryStore(store.db, 1)
        mstore.ensure_schema()
        for peer in ("02", "03"):
            memory.record_discovery_semantics(mstore, "01", round=1, new_contact=peer)
        assert not mstore.stats("01")["contradictions"]
        for text in ("Beacon = north", "beacon is south"):
            memory.create_semantic_memory(mstore, "01", text, round=2, provenance=memory.CLAIM)
        pair, = mstore.stats("01")["contradictions"]
        assert {item["content"] for item in pair.values()} == {"Beacon = north", "beacon is south"}


def test_voluntary_edit_and_withdrawal_archive_old_text_and_keep_history(tmp_path, monkeypatch):
    path = tmp_path / "notes.sqlite3"
    seen = {}
    actions = [
        {"action": "remember", "text": "destination = secretwest"},
        {"action": "edit_note", "note": "note:1", "text": "destination = secreteast"},
        {"action": "forget_note", "note": "note:1"},
        {"action": "wait"},
    ]

    async def act(inference, keys, run, agent, view, reasoning):
        seen[run["round"]] = view
        return encode(actions[run["round"] - 1]), {}

    monkeypatch.setattr(server, "select_action", act)
    with closing(Storage(path)) as store:
        run = create_run(41, 1, "model", time.time(), memory_config={"reflection_interval": 1})
        store.create(run, {"kind": "started"})
        simulate(store, path, 4)
        assert seen[2]["memory_refs"] == ["note:1"] and "secretwest" in encode(seen[2])
        assert "secretwest" not in encode(seen[3]) and "secreteast" in encode(seen[3])
        assert not store.load()["agents"]["01"]["notes"]
        assert "forget_note" not in seen[4]["actions"] and "memory_refs" not in seen[4]
        assert "secretwest" not in encode(seen[4]) and "secreteast" not in encode(seen[4])
        assert "destination" not in encode(seen[4])
        mstore = memory.MemoryStore(store.db, 1)
        assert not mstore.list_memories("01", memory_type=memory.VOLUNTARY)
        old = mstore.list_memories("01", memory_type=memory.VOLUNTARY, include_archived=True)
        assert len(old) == 2 and all(entry.archived for entry in old)
        history = store.cognitive_memory(1, "01", run["memory_config"]).inspect(4)
        assert [row["kind"] for row in history["notes"][0]["history"]] == ["remember", "edit_note", "forget_note"]
        claim = topic(history, "destination")
        assert claim["status"] == "withdrawn" and claim["current"] == []
        assert claim["retention"] is None
        assert [item["status"] for item in claim["history"]] == ["assumption", "assumption", "withdrawn"]


def test_note_ids_survive_removal_rollover_and_trimming():
    run = create_run(41, 2, "model", time.time())
    agent = run["agents"]["01"]
    for n in range(MAX_NOTES + 1):
        result = apply(run, "01", {"action": "remember", "text": str(n) * 400}, "ref")
    assert result["retired_note"] == "note:1"
    assert not choices(run, "02").get("edit_note")
    assert action_error(choices(run, "01"), {"action": "forget_note", "note": "note:1"})
    apply(run, "01", {"action": "read_text", "ref": "note:24", "page": "2"}, "page")
    assert agent["text_page"]["ref"] == "note:24"
    apply(run, "01", {"action": "edit_note", "note": "note:24", "text": "new"}, "edit")
    assert "text_page" not in agent
    apply(run, "01", {"action": "forget_note", "note": "note:23"}, "forget")
    apply(run, "01", {"action": "remember", "text": "latest"}, "latest")
    raw = observe(run, "01", choices(run, "01"))
    assert raw["memory_refs"][-3:] == ["note:24", "note:25", "note:26"]
    view = model_view(raw, view_budget=340)
    assert len(view.get("memory_refs", [])) < 6
    assert view.get("memory_refs", []) == view["actions"].get("edit_note", {}).get("note", [])
    assert view.get("memory_refs", []) == view["actions"].get("forget_note", {}).get("note", [])
    assert "note:21" not in encode(view)


@pytest.mark.parametrize("settings", [
    {"mode": "disabled"}, {"mode": "original"}, {"mode": "history"}, {"mode": "working"}, {"mode": "episodic"},
    {"auto_create": False}, {"cognitive_memory": False},
])
def test_non_cognitive_modes_do_not_add_state_or_actions(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "simulate", dormant)
    path = tmp_path / "off.sqlite3"
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        response = client.post("/api/runs", json={"agents": 1, "memory_config": {
            "reflection_interval": 1, "decay_half_life": 1, **settings,
        }})
        assert response.status_code == 200
        with closing(Storage(path)) as store:
            run = store.load()
            run["agents"]["01"]["notes"] = ["topic = private"]
            options = choices(run, "01")
            view = observe(run, "01", options)
            assert not ({"edit_note", "forget_note"} & options.keys())
            if settings.get("mode") == "disabled":
                assert "remember" not in options and "memory" not in view
            assert not memory.cognitive_enabled(run["memory_config"])
        assert client.get("/api/runs/1/perspective/01").json()["cognition"] is None
        assert client.get("/api/runs/1/memory/01").json()["cognition"] is None


def test_decay_weights_rankings_without_removing_evidence(tmp_path):
    history = cognitive({"decay_half_life": 4})
    experience(history, 1, messages=[{"ref": "r", "from": "02", "text": "direction = west"}])
    old = history.inspect(5)
    assert old["beliefs"][0]["retention"] == old["relationships"][0]["retention"] == .5
    assert history.recall(9, {"location": [0, 0]})[0]["score"] == pytest.approx(.42 * .25)
    with closing(Storage(tmp_path / "decay.sqlite3")) as store:
        store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        mstore = memory.MemoryStore(store.db, 1)
        mstore.ensure_schema()
        entry = mstore.add(agent_id="01", memory_type="semantic", content="beacon", round=1)
        active = mstore.retrieve("01", query_text="beacon", round=5)
        faded = mstore.retrieve("01", query_text="beacon", round=5, decay_half_life=4)
        assert faded[0][1] == pytest.approx(active[0][1] / 2)
        assert mstore.get(entry.id).content == "beacon"


@pytest.mark.parametrize("count,budget", [(0, 500), (5, 0), (1, 150), (3, 110)])
def test_shared_count_and_token_budgets(tmp_path, monkeypatch, count, budget):
    async def act(inference, keys, run, agent, view, reasoning):
        if run["round"] == 1:
            return encode({"action": "remember", "text": "beacon = west"}), {}
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server, "select_action", act)
    path = tmp_path / "budget.sqlite3"
    with closing(Storage(path)) as store:
        run = create_run(41, 1, "model", time.time(), memory_config={
            "mode": "semantic", "retrieval_count": count, "retrieval_token_budget": budget, "reflection_interval": 1,
        })
        store.create(run, {"kind": "started"})
        simulate(store, path, 2)
        view = store.spatial_memory(1, "01").observation["view"]
        records = view.get("recalled_memories", [])
        assert len(records) <= count
        if count and budget:
            assert records and memory.estimate_tokens(encode(records)) <= budget
        else:
            assert not records


def test_api_persists_controls_and_preserves_legacy_runs(tmp_path, monkeypatch):
    path = tmp_path / "controls.sqlite3"
    monkeypatch.setattr(server, "simulate", dormant)
    with closing(Storage(path)) as store:
        run = create_run(41, 1, "model", time.time())
        del run["memory_config"]["cognitive_memory"]
        run["status"] = "finished"
        store.create(run, {"kind": "started"})
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        assert client.get("/api/runs/1/perspective/01").json()["cognition"] is None
        for key in ("reflection_interval", "decay_half_life"):
            assert client.post("/api/runs", json={"memory_config": {key: -1}}).status_code == 422
        settings = {"cognitive_memory": True, "reflection_interval": 4, "decay_half_life": 8}
        assert client.post("/api/runs", json={"memory_config": settings}).status_code == 200
        saved = client.get("/api/runs/2/setup").json()["setup"]["memory_config"]
        assert all(saved[key] == value for key, value in settings.items())
