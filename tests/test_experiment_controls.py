import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from terrarium.analysis import summarize
from terrarium.inference import model_view
from terrarium.server import app_for, take_round
from terrarium.social import update_board
from terrarium.storage import Storage
from terrarium.world import add_agent, apply, choices, contact, create_run, observe, remaining_agents, tile_encounters


async def dormant(*args):
    await asyncio.Event().wait()


async def complete_round(store, path, keys=None):
    number = store.load()["round"]
    while (run := store.load())["round"] == number:
        agents = remaining_agents(run)
        await take_round(store, None, path, keys or {}, run, agents if run["parallel"] else agents[:1])


def view(run, agent):
    return model_view(observe(run, agent, choices(run, agent)))


def test_measurements_use_recipient_exposures_and_track_opportunities():
    observations = [
        {"kind": "observation", "agent": "02", "round": 8, "attempt": 1, "view": {
            "signals": [{"ref": "s"}], "messages": [{"ref": "m"}],
            "actions": {"answer_signal": {"to": ["s"]}, "reply_message": {"reply_to": ["m"]},
                        "say_nearby": {}, "post_public": {}, "direct": {}},
        }},
        {"kind": "observation", "agent": "02", "round": 8, "attempt": 2, "view": {
            "signals": [{"ref": "s"}], "messages": [{"ref": "m"}],
            "actions": {"answer_signal": {"to": ["s"]}, "reply_message": {"reply_to": ["m"]},
                        "say_nearby": {}, "post_public": {}, "direct": {}},
        }},
    ]
    stats = summarize([
        {"kind": "direct", "ref": "m", "agent": "01", "turn": 1},
        {"kind": "signal", "deliveries": {"02": "s", "03": "unseen"}, "recipients": ["02", "03"], "turn": 7},
        {"kind": "meet", "turn": 11},
        *observations,
        {"kind": "say_nearby", "agent": "02", "attempt": 2, "turn": 30, "ref": "speech"},
        {"kind": "observation", "agent": "02", "round": 13, "attempt": 3, "view": {
            "signals": [{"ref": "s"}], "actions": {"answer_signal": {"to": ["s"]}}, "folder": {"files": []},
        }},
        {"kind": "answer_signal", "agent": "02", "turn": 80, "attempt": 3, "reply_to": "s", "board_change": "opened"},
    ])
    assert stats["first_replies"]["signal"] == {"count": 1, "median_turns": 2}
    assert stats["signal_outcomes"] == {"unseen": 1, "unanswered": 0, "other_action_on_first_exposure": 1}
    assert stats["reply_opportunities"]["direct"]["unanswered"] == 1
    assert stats["opportunities"]["nearby"] == {"eligible": 1, "spoken": 1}
    assert stats["opportunities"]["workspace"] == {"eligible": 1, "used": 0}
    assert stats["discovery"] == {"first_contact_turn": 11, "forum_open_turn": 80}


@pytest.mark.parametrize("parallel", [True, False])
def test_scheduled_signal_arrives_at_start_of_round_once(tmp_path, monkeypatch, parallel):
    async def wait_action(*args):
        return '{"action":"wait"}', {}

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    monkeypatch.setattr("terrarium.server.select_action", wait_action)
    path = tmp_path / "schedule.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        run_id = client.post("/api/runs", json={"agents": 3, "parallel": parallel}).json()["id"]
        call = {"run_id": run_id, "recipients": ["01", "03"], "text": "Scheduled question", "at_round": 2}
        expected = client.post("/api/signals", json=call)
        assert expected.status_code == 202
        cancelled = client.post("/api/signals", json={**call, "text": "Cancelled"}).json()["scheduled"]["ref"]
        assert client.post(f"/api/runs/{run_id}/scheduled-signals/{cancelled}/cancel").is_success
        assert client.get("/api/state").json()["state"]["signals"] == 0
    store = Storage(path)
    try:
        asyncio.run(complete_round(store, path))
        assert store.load()["signal_count"] == 0
        asyncio.run(complete_round(store, path))
        asyncio.run(complete_round(store, path))
        events = store.events(run_id)
        delivered, = [entry for entry in events if entry["kind"] == "signal"]
        assert delivered["round"] == delivered["scheduled_round"] == 2
        assert delivered["recipients"] == ["01", "03"]
        round_two = [entry for entry in events if entry["kind"] == "observation" and entry["round"] == 2]
        assert delivered["seq"] < min(entry["seq"] for entry in round_two)
        assert {entry["agent"] for entry in round_two if entry["view"].get("signals")} == {"01", "03"}
        assert not store.load()["scheduled_signals"]
    finally:
        store.close()


def test_late_arrival_starts_clean_and_gains_access_through_discovery(tmp_path, monkeypatch):
    async def wait_action(*args):
        return '{"action":"wait"}', {}

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    monkeypatch.setattr("terrarium.server.select_action", wait_action)
    path = tmp_path / "arrival.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        run_id = client.post("/api/runs", json={"agents": 2}).json()["id"]
        store = Storage(path)
        try:
            run = store.load()
            contact(run, "01", "02")
            run["groups"]["private"] = {"name": "Private group", "members": ["01", "02"], "invited": []}
            update_board(run)
            apply(run, "01", {"action": "post_public", "text": "Earlier forum message"}, "earlier-forum")
            apply(run, "01", {"action": "group_post", "group": "private", "text": "Earlier private message"}, "earlier-private")
            run["agents"]["01"]["workspace_found"] = True
            apply(run, "01", {"action": "write_file", "name": "notes.txt", "text": "Old workspace notes"}, "notes")
            store.save(run, {"kind": "fixture"})
        finally:
            store.close()
        signal = {"run_id": run_id, "text": "Anonymous signal before arrival"}
        assert client.post("/api/signals", json=signal).status_code == 200
        guest = {"run_id": run_id, "provider": "openrouter", "model": "example/arrival", "api_key": "test-arrival-key"}
        state = client.post("/api/guests", json=guest).json()
        joined = state["agents"][-1]
        assert joined["joined"] == 2 and not joined["entered"]
        assert state["board"] == {"open": True, "members": ["01", "02"]}
        assert client.post("/api/signals", json=signal).json()["recipients"] == ["01", "02"]
        assert client.post("/api/signals", json={**signal, "recipient": "03"}).status_code == 409
        setup = client.get(f"/api/runs/{run_id}/setup").json()
        assert setup["setup"]["agents"] == 2
        assert len(setup["setup"]["build"]["fingerprint"]) == 16
        assert "example/arrival" not in json.dumps(setup)

    store = Storage(path)
    try:
        keys = {"03": "test-arrival-key"}
        asyncio.run(complete_round(store, path, keys))
        asyncio.run(complete_round(store, path, keys))
        initial, = [entry for entry in store.events(run_id) if entry["kind"] == "observation"
                    and entry["agent"] == "03"]
        assert initial["system"] == "Choose one action."
        assert set(initial["view"]) == {"location", "terrain", "actions", "action_help"}
        assert set(initial["view"]["actions"]) == {"wait", "inspect", "move", "mark", "remember"}
        run = store.load()
        run["agents"]["03"].update(x=run["agents"]["01"]["x"], y=run["agents"]["01"]["y"])
        tile_encounters(run)
        assert update_board(run) is None
        assert "post_public" in view(run, "02")["actions"]
        assert "groups" not in view(run, "03") and "folder" not in view(run, "03")
        assert "post_public" not in view(run, "03")["actions"]
        apply(run, "01", {"action": "invite", "group": "private", "to": "03"}, "invite")
        assert "group_post" not in view(run, "03")["actions"]
        apply(run, "03", {"action": "join_group", "group": "private"}, "join")
        assert update_board(run) == "expanded"
        assert "post_public" in view(run, "03")["actions"]
        apply(run, "01", {"action": "share_workspace", "to": "03"}, "share")
        assert view(run, "03")["folder"]["files"] == ["notes.txt"]
    finally:
        store.close()


def test_a_pending_arrival_counts_toward_opening_a_closed_forum():
    run = create_run(41, 2, "model", 0)
    assert add_agent(run, "openrouter", 20, "example/arrival") == "03"
    contact(run, "01", "02")
    assert run["agents"]["03"]["joined"] > run["round"]
    assert update_board(run) is None
    assert "post_public" not in view(run, "01")["actions"]
    run["round"] += 1
    contact(run, "01", "03")
    assert update_board(run) is None
    contact(run, "02", "03")
    assert update_board(run) == "opened"
    assert run["board"]["members"] == ["01", "02", "03"]


def test_workspace_diff_shows_provenance_and_earlier_file_review(tmp_path, monkeypatch):
    monkeypatch.setattr("terrarium.server.simulate", dormant)
    path = tmp_path / "diff.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        run_id = client.post("/api/runs", json={"agents": 2}).json()["id"]
        store = Storage(path)
        try:
            run = store.load()
            for person in run["agents"].values():
                person["workspace_found"] = True
            apply(run, "01", {"action": "write_file", "name": "notes.txt", "text": "Old line\n"}, "old")
            review = apply(run, "02", {"action": "comment_revision", "revision": "old", "text": "Clarify"}, "comment")
            store.save(run, {**review, "turn": 1})
            observation = view(run, "01")
            assert set(observation["folder"]["revisions"][0]["comment"]) == {"from", "text"}
            store.save(run, {"kind": "observation", "agent": "01", "round": 2, "attempt": 1, "view": observation})
            edit = apply(run, "01", {"action": "write_file", "name": "notes.txt", "text": "New line\n"}, "new")
            store.save(run, {**edit, "turn": 2, "attempt": 1})
        finally:
            store.close()
        diff_url = f"/api/runs/{run_id}/workspace-diff"
        payload = client.get(diff_url, params={"file": "notes.txt", "before": "old", "after": "new"}).json()
        assert "-Old line\n+New line" in payload["diff"]
        assert payload["earlier_comments"][0]["text"] == "Clarify"
        assert client.get(diff_url, params={"file": "wrong.txt", "before": "old", "after": "new"}).status_code == 404
        evidence, = client.get(f"/api/runs/{run_id}/analysis").json()["edits_after_review"]
        assert evidence == {"file": "notes.txt", "revision": "new", "reviewed_revision": "old",
                            "reviewers": ["02"], "review_visible": True}


def test_run_setup_preserves_hosted_configuration_without_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr("terrarium.server.simulate", dormant)
    path = tmp_path / "setup.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        run = client.post("/api/runs", json={
            "mode": "api", "seed": 19, "width": 64, "height": 50, "parallel": False, "reasoning": False,
            "disable_inspect_terrain": True, "show_wait_count": False, "show_tile_count": False,
            "hosted": [{"provider": "openrouter", "model": "example/original", "api_key": "test-hosted-key",
                        "system_prompt": "Choose carefully.", "count": 2, "budget": 12}],
        }).json()
        assert run["disable_inspect_terrain"]
        bundle = client.get(f"/api/runs/{run['id']}/setup").json()
        setup = bundle["setup"]
        assert setup["build"] == bundle["current_build"]
        assert (setup["seed"], setup["height"], setup["parallel"], setup["reasoning"]) == (19, 50, False, False)
        assert setup["disable_inspect_terrain"] is True
        assert run["show_wait_count"] is setup["show_wait_count"] is False
        assert run["show_tile_count"] is setup["show_tile_count"] is False
        assert setup["hosted"] == [{"provider": "openrouter", "model": "example/original",
                                     "system_prompt": "Choose carefully.", "count": 2, "budget": 12}]
        assert "test-hosted-key" not in json.dumps(bundle)


def test_mixed_run_starts_both_lineups_and_copies_them_without_keys(tmp_path, monkeypatch):
    monkeypatch.setattr("terrarium.server.simulate", dormant)
    key = "test-mixed-hosted-key"
    local = {"model": "qwen3.5:9b-q4_K_M", "count": 4, "system_prompt": "Choose one action."}
    hosted = {"provider": "deepseek", "model": "deepseek-flash", "count": 2, "budget": 10,
              "system_prompt": "Choose carefully."}
    payload = {"mode": "mixed", "local": [local], "hosted": [{**hosted, "api_key": key}], "local_slots": 4}
    with TestClient(app_for(tmp_path / "mixed.sqlite3"), base_url="http://127.0.0.1") as client:
        for overrides in (
            {"local": []}, {"hosted": []}, {"local": [{**local, "count": 10}], "hosted": [{**hosted, "api_key": key, "count": 3}]},
            {"local": [{**local, "count": 10}, {**local, "count": 1}]},
        ):
            assert client.post("/api/runs", json={**payload, **overrides}).status_code == 422
        result = client.post("/api/runs", json=payload)
        assert result.status_code == 200
        run = result.json()
        assert run["mode"] == "mixed" and run["parallel"] and run["local_slots"] == 4
        assert not run["board"]["open"]
        assert [(agent["model"], agent["provider"]) for agent in run["agents"]] == (
            [(local["model"], None)] * 4 + [(hosted["model"], hosted["provider"])] * 2
        )
        assert all(agent["entered"] and agent["joined"] == 1 and not agent["contacts"] for agent in run["agents"])
        assert all(agent["connected"] for agent in run["agents"][4:])
        run_url = f"/api/runs/{run['id']}"
        saved = client.get(run_url + "/setup")
        setup = saved.json()["setup"]
        assert (setup["mode"], setup["agents"], setup["engine"], setup["local_slots"]) == ("mixed", 6, "ollama", 4)
        assert setup["local"] == [local] and setup["hosted"] == [hosted]
        assert run["show_wait_count"] is setup["show_wait_count"] is True
        assert run["show_tile_count"] is setup["show_tile_count"] is True
        assert key not in result.text + saved.text + client.get(run_url + "/export").text


def test_custom_spawns_follow_lineup_order_and_guests_keep_their_arrival_gate(tmp_path, monkeypatch):
    monkeypatch.setattr("terrarium.server.simulate", dormant)
    path = tmp_path / "spawns.sqlite3"
    qwen = "qwen3.5:9b-q4_K_M"
    hosted = {"provider": "deepseek", "model": "deepseek-flash", "api_key": "mock-spawn-key"}
    spawns = [[0, 0], [1, 0], [31, 23], [16, 22], [23, 23]]
    payload = {"mode": "mixed", "width": 32, "height": 24, "local": [{"model": qwen, "count": 4}],
               "hosted": [hosted], "spawns": spawns}
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        for invalid in ([[0, 0]], [[0, 0]] * 4 + [[32, 0]], [[0, 0]] * 4 + [[0, 23.5]]):
            assert client.post("/api/runs", json={**payload, "spawns": invalid}).status_code == 422
        created = client.post("/api/runs", json=payload)
        assert created.status_code == 200
        initial = created.json()
        assert [person["origin"] for person in initial["agents"]] == spawns
        assert [person["model"] for person in initial["agents"]] == [qwen] * 4 + [hosted["model"]]
        run_id = initial["id"]
        setup = client.get(f"/api/runs/{run_id}/setup").json()["setup"]
        assert setup["spawns"] == spawns
        assert setup["local"][0]["count"] == 4
        guest = {**hosted, "run_id": run_id}
        assert client.post("/api/guests", json={**guest, "spawn": [0, 24]}).status_code == 422
        assert client.post("/api/guests", json={**guest, "spawn": [2, 2], "reconnect": "05"}).status_code == 422
        joined = client.post("/api/guests", json={**guest, "spawn": [0, 0]})
        assert joined.status_code == 200
        newcomer = joined.json()["agents"][-1]
        assert newcomer["origin"] == [0, 0] and newcomer["joined"] == 2
        assert not newcomer["entered"] and not newcomer["contacts"]
        store = Storage(path)
        try:
            run = store.load()
            assert view(run, "01")["nearby_agents"] == [{"offset_from_you": [1, 0], "direction": "east"}]
            assert not tile_encounters(run)
            run["round"] = 2
            meeting, = tile_encounters(run)
            assert (meeting["agent"], meeting["to"], meeting["location"]) == ("01", "06", [0, 0])
            observation = view(run, "06")
            assert observation["location"] == [0, 0] and "origin" not in observation
            assert "folder" not in observation and "post_public" not in observation["actions"]
        finally:
            store.close()


def test_automatic_starting_tiles_avoid_sight_of_custom_spawns():
    from terrarium.world import MAX_AGENTS, spawn_sites

    width, height = 32, 24
    sites = spawn_sites(width, height)
    spawns = [sites[0], sites[0], (sites[2][0] + 1, sites[2][1] + 1)] + [None] * (MAX_AGENTS - 3)
    run = create_run(41, MAX_AGENTS, "api", 0, width=width, height=height, spawns=spawns)
    assert len(run["agents"]) == MAX_AGENTS
    automatic = [person["origin"] for person in list(run["agents"].values())[3:]]
    assert len(set(map(tuple, automatic))) == len(automatic)
    assert all(max(abs(x - a), abs(y - b)) > 1 for x, y in automatic for a, b in spawns[:3])
    assert add_agent(run, "deepseek", 10, spawn=(0, 0)) is None


@pytest.mark.parametrize("parallel", [True, False])
def test_experiment_stops_at_the_end_of_the_configured_round(tmp_path, monkeypatch, parallel):
    async def wait_action(*args):
        return '{"action":"wait"}', {}

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    monkeypatch.setattr("terrarium.server.select_action", wait_action)
    path = tmp_path / "round-limit.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        start = client.post("/api/runs", json={"agents": 4, "round_limit": 2, "parallel": parallel,
                                               "thinking_tokens": 2048}).json()
        run_id = start["id"]
        setup = client.get(f"/api/runs/{run_id}/setup").json()["setup"]
        assert (setup["round_limit"], setup["thinking_tokens"]) == (2, 2048)
        assert client.post("/api/signals", json={"run_id": run_id, "at_round": 3, "text": "Too late"}).status_code == 422
        store = Storage(path)
        try:
            asyncio.run(complete_round(store, path))
            asyncio.run(complete_round(store, path))
            final = store.load()
            assert final["turns"] == 8 and final["round"] == 3 and final["status"] == "finished"
            assert all(person["turns"] == 2 for person in final["agents"].values())
            attempts = [event for event in store.events(run_id) if event["kind"] == "observation"]
            assert all("location_reference" not in attempt["view"] for attempt in attempts)
            assert store.events(run_id, last=True, limit=1)[0]["text"] == "Configured round limit reached."
        finally:
            store.close()
        summary = client.get(f"/api/runs/{run_id}/analysis").json()
        assert summary["rounds_completed"] == 2
        assert summary["contact_pairs"] == {"known": 0, "possible": 6}
        assert summary["inference"]["thinking_passes"] == 8


def test_single_tile_run_with_full_lineup_and_configurable_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr("terrarium.server.simulate", dormant)
    path = tmp_path / "tiny.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        result = client.post("/api/runs", json={"width": 1, "height": 1, "workspace_width": 2,
                                               "workspace_height": 7, "agents": 10})
        assert result.status_code == 200
        state = result.json()
        assert len(state["agents"]) == 10
        assert all(agent["origin"] == [0, 0] and not agent["contacts"] for agent in state["agents"])
        assert state["workspace"]["bounds"] == {"left": 0, "top": 0, "width": 1, "height": 1}
        run_id = state["id"]
        guest = client.post("/api/guests", json={"run_id": run_id, "provider": "openrouter",
                                               "api_key": "mock-tiny-key"})
        assert guest.status_code == 200
        assert guest.json()["agents"][-1]["origin"] == [0, 0]
        assert not guest.json()["agents"][-1]["entered"]
        setup = client.get(f"/api/runs/{run_id}/setup").json()["setup"]
        assert (setup["workspace_width"], setup["workspace_height"]) == (2, 7)
        store = Storage(path)
        try:
            run = store.load()
            assert "move" not in view(run, "01")["actions"]
            assert "folder" not in view(run, "01")
            assert len(tile_encounters(run)) == 45
            assert "11" not in run["agents"]["01"]["contacts"]
            assert apply(run, "01", {"action": "inspect"}, "inspect")["workspace_found"]
        finally:
            store.close()


def test_new_ability_notices_show_explanations_once_and_respect_visibility(tmp_path, monkeypatch):
    import time
    from terrarium.workspace import site
    from terrarium.world import send_signal

    async def wait_action(*args):
        return '{"action":"wait"}', {}

    monkeypatch.setattr("terrarium.server.select_action", wait_action)
    path = tmp_path / "abilities.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 3, "model", time.time(), parallel=True, spawns=[(0, 0), (0, 0), (10, 10)])
        store.create(run, {"kind": "started"})
        asyncio.run(complete_round(store, path))
        run = store.load()
        run["agents"]["01"]["x"], run["agents"]["01"]["y"] = site(run["seed"])
        assert apply(run, "01", {"action": "inspect"}, "inspect")["workspace_found"]
        assert apply(run, "01", {"action": "share_workspace", "to": "02"}, "share")["kind"] == "share_workspace"
        assert apply(run, "01", {"action": "make_tool", "name": "total.tool", "text": "sum(data)"}, "tool")["kind"] == "make_tool"
        send_signal(run, "A short sound.", "signal", "02")
        store.save(run, {"kind": "fixtures"})
        asyncio.run(complete_round(store, path))
        asyncio.run(complete_round(store, path))

        log = store.events(run["id"])
        observations = {(entry["agent"], entry["round"]): entry["view"]
                        for entry in log if entry["kind"] == "observation"}
        first = observations["02", 1]["new_abilities"]
        assert first["direct"] == {"what": "Send a private message to a contact.",
                                   "why": "You met a contact on the same tile."}
        assert "write_file" not in first and "answer_signal" not in first
        second = observations["02", 2]["new_abilities"]
        assert second["make_tool"]["why"] == "A contact shared the workspace with you."
        assert second["run_tool"]["what"] == "Run a saved tool with JSON input supplied as text."
        assert second["answer_signal"]["why"] == "You received a signal you can reply to."
        assert observations["01", 2]["new_abilities"]["make_tool"]["why"] == (
            "You discovered the workspace by inspecting a tile."
        )
        assert all("new_abilities" not in observations["03", round_] for round_ in (1, 2, 3))
        assert "new_abilities" not in observations["02", 3]
        assert observations["02", 3]["action_help"]["direct"] == first["direct"]["what"]
        notices = [entry for entry in log if entry["kind"] == "ability_unlocked"]
        assert len(notices) == 4
        for notice in notices:
            actual = observations[notice["agent"], notice["round"]]["new_abilities"]
            assert {item["action"]: {"what": item["what"], "why": item["why"]}
                    for item in notice["abilities"]} == actual
    finally:
        store.close()
