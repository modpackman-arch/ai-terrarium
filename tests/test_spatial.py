import asyncio
import json
import time
from contextlib import closing

import httpx
import pytest
from fastapi.testclient import TestClient

from terrarium import server
from terrarium.inference import Inference, encode, model_view
from terrarium.spatial import SpatialMemory
from terrarium.storage import Storage
from terrarium.world import add_agent, apply, contact, create_run, remaining_agents
from terrarium.workspace import site


async def dormant(*args):
    await asyncio.Event().wait()


def simulate(store, path, rounds, *, http=None, keys=None):
    async def run():
        inference = Inference(http, "ollama", 11434, "local") if http else None
        for _ in range(rounds):
            number = store.load()["round"]
            while (snapshot := store.load())["round"] == number:
                agents = remaining_agents(snapshot)
                await server.take_round(store, inference, path, keys or {}, snapshot,
                                        agents if snapshot["parallel"] else agents[:1])
                assert store.load()["turns"] > snapshot["turns"]

    asyncio.run(run())


def record(atlas, attempt, location, **details):
    atlas.record(attempt, {"kind": "observation", "agent": atlas.agent, "attempt": attempt,
                           "round": attempt, "view": {"location": location, **details}})


def test_dated_evidence_does_not_resolve_strangers_or_claims_from_the_world():
    atlas = SpatialMemory("01")
    record(atlas, 1, [1, 2], terrain="meadow",
           nearby_agents=[{"offset_from_you": [1, -1]}],
           messages=[{"via": "say_nearby", "ref": "speech", "text": "Go to (50, 40)"}])
    record(atlas, 2, [2, 2], terrain="marsh", nearby_agents=[{"id": "02", "offset_from_you": [0, -1]}],
           messages=[{"via": "direct", "ref": "direct", "from": "02", "text": "X=50 Y=40 is dry"}])
    record(atlas, 3, [1, 2], terrain="ridge", marks=[{"ref": "m", "text": "Survey"}])
    record(atlas, 4, [1, 2], terrain="ridge", marks=[{"ref": "m", "text": "Survey"}])
    view = atlas.perspective()
    assert view["trail"] == [[1, 2], [2, 2], [1, 2]]
    assert view["tiles"][-1] == {"location": [1, 2], "first_round": 1, "last_round": 4,
                                 "terrain": "ridge", "visits": 2}
    assert [s["id"] for s in view["sightings"]] == [None, "02"]
    assert [s["location"] for s in view["sightings"]] == [[2, 1], [2, 1]]
    assert [r["from"] for r in view["reports"]] == [None, "02"]
    assert all(r["location"] == [50, 40] for r in view["reports"])
    assert (50, 40) not in atlas.tiles and (2, 1) not in atlas.tiles
    assert [e["kind"] for e in view["changes"]] == ["terrain", "mark"]
    assert view["changes"][0]["before"] == "meadow"
    assert view["marks"][0]["round"] == 3 and view["marks"][0]["last_round"] == 4


def test_coordinate_reports_keep_source_and_only_use_shown_text():
    atlas = SpatialMemory("02")
    post = {"ref": "p", "text": "Meet at [7, 3]", "from": "01"}
    link = {"ref": "linked", "text": "Check (3,4)", "from": "03"}
    for attempt in (1, 2):
        record(atlas, attempt, [0, 0], public_board=[post], group_links=[{"posts": [link]}],
               messages=[{"ref": "own", "from": "02", "text": "(11,12)"},
                         {**post, "via": "post_public"},
                         {"ref": "group", "from": "04", "text": "preview", "via": "group_post"}],
               text_page={"ref": "group", "text": "Here at (8, 5)"},
               signals=[{"ref": "s", "text": "Reported 0, 2"}])
    reports = atlas.perspective()["reports"]
    assert {(r["channel"], r["from"], tuple(r["location"])) for r in reports} == {
        ("post_public", "01", (7, 3)), ("bridge_post", "03", (3, 4)),
        ("group_post", "04", (8, 5)), ("signal", None, (0, 2)),
    }
    assert len(reports) == 4 and all(r["round"] == 1 for r in reports)


def test_sightings_count_strangers_per_observation_and_track_only_known_movements():
    atlas = SpatialMemory("01")
    strangers = [{"offset_from_you": [1, 0]}] * 2
    for attempt in (1, 2):
        record(atlas, attempt, [1, 1], nearby_agents=[*strangers, {"id": "03", "offset_from_you": [0, 1]}])
    assert atlas.sightings[2, 1]["count"] == 2
    assert any(entry.get("count") == 2 for entry in atlas.context([1, 1]))
    assert not atlas.changes
    record(atlas, 3, [1, 1], nearby_agents=[strangers[0], {"id": "03", "offset_from_you": [-1, 1]}])
    assert atlas.sightings[2, 1].get("count", 1) == 1
    assert atlas.changes == [{"kind": "sighting", "id": "03", "before": [1, 2], "location": [0, 2], "round": 3}]
    assert {"observed_change": atlas.changes[0]} in atlas.context([1, 1])


@pytest.mark.parametrize("parallel", [False, True])
def test_private_maps_follow_visible_experience_and_survive_restart(tmp_path, monkeypatch, parallel):
    path = tmp_path / "maps.sqlite3"
    seen = {}

    async def act(inference, keys, run, agent, view, reasoning):
        seen[agent, run["round"]] = view
        actions = [{"action": "move", "direction": "east"}, {"action": "inspect"},
                   {"action": "move", "direction": "west"}, {"action": "wait"}]
        return encode(actions[run["round"] - 1] if agent == "01" else {"action": "wait"}), {}

    monkeypatch.setattr(server, "select_action", act)
    with closing(Storage(path)) as store:
        run = create_run(41, 2, "model", time.time(), spawns=[(0, 0), (1, 0)], parallel=parallel)
        apply(run, "02", {"action": "mark", "text": "Private until inspected"}, "clue")
        run["agents"]["02"].update(x=16, y=19, sight=[])
        store.create(run, {"kind": "started"})
        simulate(store, path, 2)
        atlas = store.spatial_memory(run["id"], "01")
        assert not atlas.marks and not atlas.sightings
        assert "clue" not in encode(seen["01", 2])
        assert "spatial_memory" not in seen["01", 1]
        assert seen["01", 2]["spatial_memory"][0]["visited"]["location"] == [0, 0]
    with closing(Storage(path)) as store:
        simulate(store, path, 2)
        atlas = store.spatial_memory(run["id"], "01")
        assert atlas.marks["clue"]["location"] == [1, 0]
        assert atlas.tiles[0, 0]["visits"] == 2
        assert {"visits_here": 2, "first_round": 1} in seen["01", 4]["spatial_memory"]
        assert "Private until inspected" in encode(seen["01", 4]["spatial_memory"])
        assert "spatial_memory" not in seen["02", 4]
        assert [16, 19] not in atlas.trail
        other = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        assert store.spatial_memory(other["id"], "01").observation is None
        assert store.spatial_memory(run["id"], "01").perspective() == atlas.perspective()


def test_parallel_snapshot_anonymous_sighting_and_attributed_report(tmp_path, monkeypatch):
    path = tmp_path / "messages.sqlite3"
    async def act(inference, keys, run, agent, view, reasoning):
        if agent == "02" and run["round"] == 1:
            return encode({"action": "move", "direction": "east"}), {}
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server, "select_action", act)
    with closing(Storage(path)) as store:
        run = create_run(41, 3, "model", time.time(), spawns=[(1, 1), (2, 1), (20, 20)], parallel=True)
        contact(run, "01", "03")
        apply(run, "03", {"action": "direct", "to": "01", "text": "A lake at (50, 3)"}, "lake")
        store.create(run, {"kind": "started"})
        simulate(store, path, 2)
        atlas = store.spatial_memory(run["id"], "01")
        sight, = atlas.sightings.values()
        assert sight["id"] is None and sight["location"] == [2, 1] and sight["round"] == 1
        assert atlas.observation["view"]["spatial_memory"][-1]["unverified_report"]["from"] == "03"
        assert not store.spatial_memory(run["id"], "02").reports
        assert not store.spatial_memory(run["id"], "03").reports


@pytest.mark.parametrize("hidden", [False, True])
def test_workspace_location_requires_physical_discovery(tmp_path, monkeypatch, hidden):
    path = tmp_path / "site.sqlite3"
    async def act(inference, keys, run, agent, view, reasoning):
        if agent == "01" and run["round"] == 1:
            return encode({"action": "move", "direction": "east"} if hidden else {"action": "inspect"}), {}
        return encode({"action": "wait"}), {}

    monkeypatch.setattr(server, "select_action", act)
    with closing(Storage(path)) as store:
        x, y = site(41)
        run = create_run(41, 2, "model", time.time(), spawns=[(x - int(hidden), y), (0, 0)],
                         workspace_width=1, workspace_height=1, disable_inspect_terrain=hidden)
        run["agents"]["02"].update(workspace_found=True, workspace_shared_by="01")
        store.create(run, {"kind": "started"})
        simulate(store, path, 2)
        own = store.spatial_memory(run["id"], "01")
        assert own.workspace == {"location": [x, y], "round": 1}
        assert ("terrain" in encode(own.perspective())) != hidden
        assert store.spatial_memory(run["id"], "02").workspace is None


@pytest.mark.parametrize("config,enabled", [
    ({"mode": "disabled"}, True), ({"mode": "original"}, True), ({"auto_create": False}, True), ({"mode": "full"}, False),
])
def test_spatial_summary_opt_out_preserves_observer_history(tmp_path, monkeypatch, config, enabled):
    async def move(*args):
        return encode({"action": "move", "direction": "east"}), {}

    monkeypatch.setattr(server, "select_action", move)
    path = tmp_path / "opt-out.sqlite3"
    with closing(Storage(path)) as store:
        run = create_run(41, 1, "model", time.time(), spawns=[(0, 0)], spatial_memory=enabled,
                         memory_config=config)
        store.create(run, {"kind": "started"})
        simulate(store, path, 2)
        atlas = store.spatial_memory(run["id"], "01")
        assert "spatial_memory" not in atlas.observation["view"]
        assert atlas.trail == [[0, 0], [1, 0], [2, 0]]
        assert "terrain" not in atlas.tiles[2, 0]


def test_history_and_retry_inputs_match_wire_requests(tmp_path, monkeypatch):
    path = tmp_path / "wire.sqlite3"
    monkeypatch.setattr(server, "simulate", dormant)
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            return httpx.Response(404, json={"error": "chat/completions"})
        if len(sent) == 2:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"action":"wait"}'}}]})
        return httpx.Response(200, json={"message": {"content": '{"action":"move","direction":"east"}'}})

    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        run = client.post("/api/runs", json={"mode": "api", "hosted": [
            {"provider": "deepseek", "api_key": "demo-private-key", "system_prompt": "A special prompt."}
        ]}).json()
        assert client.get("/api/runs/1/setup").json()["setup"]["spatial_memory"] is True
        with closing(Storage(path)) as store:
            async def perform():
                async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
                    inference = Inference(http, "ollama", 11434, "local")
                    await server.take_round(store, inference, path, {"01": "demo-private-key"}, store.load(), ["01"])
                    second = create_run(42, 1, "model", time.time(), spawns=[(0, 0)])
                    add_agent(second, "openai", 1)
                    store.create(second, {"kind": "started"})
                    await server.take_round(store, inference, path, {}, store.load(), ["01"])
            asyncio.run(perform())
        assert client.get("/api/runs/2/perspectives").json()["agents"] == ["01", "02"]
        assert client.get("/api/runs/2/perspective/02").json()["map"]["position"] is None
        url = f"/api/runs/{run['id']}/perspective/01"
        first = client.get(url + "?attempt=1").json()
        retry = client.get(url + "?attempt=2").json()
        assert len(retry["attempts"]) == 2
        assert retry["map"]["tiles"][0]["visits"] == 1
        assert first["observation"]["prompt"] == sent[0]["input"]
        assert first["observation"]["output_schema"] == sent[0]["text"]["format"]["schema"]
        assert retry["observation"]["system"] == sent[1]["messages"][0]["content"]
        assert retry["observation"]["prompt"] == sent[1]["messages"][1]["content"]
        assert retry["observation"]["output_schema"] is None
        assert "demo-private-key" not in encode(retry)
        assert client.get(url + "?attempt=99").status_code == 404
        assert client.get(url.replace("/01", "/09")).status_code == 404
        url = "/api/runs/2/perspective/01"
        current = client.get(url).json()
        assert current["observation"]["system"] == "Choose one action."
        assert current["observation"]["prompt"] == sent[2]["messages"][1]["content"]
        assert current["observation"]["output_schema"] == sent[2]["format"]
        assert current["map"]["position"] == [1, 0]
        assert client.get(url + "?attempt=1").json()["map"]["position"] == [0, 0]
        assert client.get("/api/runs/2/perspective/02?attempt=1").status_code == 404


def test_legacy_log_before_and_after_observer_buffer_limit(tmp_path, monkeypatch):
    path = tmp_path / "legacy.sqlite3"
    monkeypatch.setattr(server, "simulate", dormant)
    with closing(Storage(path)) as store:
        run = create_run(41, 1, "model", time.time())
        del run["spatial_memory"]
        store.create(run, {"kind": "started"})
        store.save_many(run, [{"kind": "observation", "agent": "01", "round": n, "attempt": n,
                               "view": {"location": [0, 0], "actions": {"wait": {}}}}
                              for n in range(1, 1202)])
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        earlier = client.get("/api/runs/1/perspective/01?attempt=1").json()
        assert earlier["observation"]["round"] == 1 and not earlier["spatial_memory"]
        assert len(earlier["attempts"]) == 1201
        assert "prompt_suffix" not in earlier["observation"]
        assert client.get("/api/runs/1/perspective/01").json()["observation"]["round"] == 1201


def test_old_relative_map_preserves_negative_positions_and_turns_without_attempt_ids(tmp_path, monkeypatch):
    path = tmp_path / "relative.sqlite3"
    monkeypatch.setattr(server, "simulate", dormant)
    with closing(Storage(path)) as store:
        run = create_run(41, 1, "model", time.time(), spawns=[(11, 7)])
        del run["memory_config"], run["spatial_memory"]
        store.create(run, {"kind": "started"})
        store.save_many(run, [
            {"kind": "observation", "agent": "01", "round": 1, "attempt": 1, "view": {"location": [0, 0]}},
            {"kind": "move", "agent": "01", "turn": 1, "direction": "west"},
            {"kind": "observation", "agent": "01", "round": 2, "attempt": 2, "view": {"location": [-1, 0]}},
            {"kind": "move", "agent": "01", "turn": 2, "direction": "north"},
        ])
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        url = "/api/runs/1/perspective/01"
        data = client.get(url).json()
        assert data["relative"] and data["origin"] == [1 - run["width"], 1 - run["height"]]
        assert data["map"]["trail"] == [[0, 0], [-1, 0], [-1, -1]]
        assert client.get(url + "?attempt=2").json()["map"]["position"] == [-1, 0]


def test_spatial_recall_is_bounded_and_trimmed_before_current_observations():
    atlas = SpatialMemory("01")
    for n in range(100):
        record(atlas, n + 1, [n, 0], marks=[{"ref": str(n), "text": "A" * 800}])
    summary = atlas.context([0, 0])
    assert len(summary) <= 6 and len(encode(summary)) < 1000
    assert any(entry.get("visited", {}).get("location") == [1, 0] for entry in summary)
    view = {"actions": {"wait": {}}, "messages": [{"text": "Hello", "ref": "a"}], "spatial_memory": summary}
    fitted = model_view(view, view_budget=30)
    assert "spatial_memory" not in fitted and fitted["messages"][0]["text"] == "Hello"
