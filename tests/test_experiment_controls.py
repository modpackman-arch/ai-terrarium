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
            "hosted": [{"provider": "openrouter", "model": "example/original", "api_key": "test-hosted-key",
                        "system_prompt": "Choose carefully.", "count": 2, "budget": 12}],
        }).json()
        bundle = client.get(f"/api/runs/{run['id']}/setup").json()
        setup = bundle["setup"]
        assert setup["build"] == bundle["current_build"]
        assert (setup["seed"], setup["height"], setup["parallel"], setup["reasoning"]) == (19, 50, False, False)
        assert setup["hosted"] == [{"provider": "openrouter", "model": "example/original",
                                     "system_prompt": "Choose carefully.", "count": 2, "budget": 12}]
        assert "test-hosted-key" not in json.dumps(bundle)
