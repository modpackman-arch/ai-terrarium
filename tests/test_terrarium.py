import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from terrarium.inference import hosted_action, hosted_schema, model_view
from terrarium.server import app_for
from terrarium.world import (
    SYSTEM_PROMPT, acknowledge_signals, action_error, add_agent, advance, apply, choices,
    create_run, next_agent, observe, send_signal,
)


def get_view(run, agent):
    return model_view(observe(run, agent, choices(run, agent)))


def test_equal_isolated_initial_observations_and_rounds():
    run = create_run(41, 10, "model", 0)
    initial = get_view(run, "01")
    for person in run["agents"]:
        assert get_view(run, person) == initial
    locations = [person["origin"] for person in run["agents"].values()]
    assert min(abs(a - x) + abs(b - y) for a, b in locations for x, y in locations if [a, b] != [x, y]) >= 14
    assert dict.fromkeys(["answer_signal", "direct", "create_group"]).keys().isdisjoint(initial["actions"])
    assert SYSTEM_PROMPT == "Choose one action."
    assert "group" not in hosted_schema(initial["actions"])["properties"]
    for _ in range(3 * len(locations)):
        advance(run, next_agent(run), "wait")
    assert {person["turns"] for person in run["agents"].values()} == {3}


def test_private_and_broadcast_delivery_keeps_source_and_scope_out_of_view():
    run = create_run(41, 3, "model", 0)
    original = get_view(run, "02")
    send_signal(run, "Only agent one receives this.", "observer-private-ref", "01")
    assert get_view(run, "02") == original
    send_signal(run, "A second trace.", "observer-broadcast-ref")
    views = {agent: get_view(run, agent) for agent in run["agents"]}
    assert "Only agent one" not in json.dumps(views["02"])
    assert views["01"]["signals"][0]["text"].startswith("Only agent one")
    assert views["02"]["signals"][0]["text"] == views["03"]["signals"][0]["text"]
    assert views["02"]["signals"][0]["ref"] != views["03"]["signals"][0]["ref"]
    for view in views.values():
        assert set(view["signals"][0]) == {"text", "ref"}
        assert "observer-" not in json.dumps(view)
    first = views["01"]["signals"][0]["ref"]
    assert action_error(views["02"]["actions"], {"action": "answer_signal", "to": first, "text": "hi"})
    reply = apply(run, "01", {"action": "answer_signal", "to": first, "text": "What is this?"}, "unused")
    assert reply["ref"] == "observer-private-ref"
    acknowledge_signals(run, "01", views["01"])
    assert [item["text"] for item in get_view(run, "01")["signals"]] == [
        "Only agent one receives this.", "A second trace.",
    ]
    assert "What is this?" not in json.dumps(get_view(run, "02"))


def test_guest_enters_next_round_with_no_history_or_provider_clues():
    run = create_run(5, 3, "model", 0)
    send_signal(run, "Before the new arrival", "ref")
    guest = add_agent(run, "anthropic", 20)
    assert guest == "04"
    assert "signals" not in get_view(run, guest)
    peer = create_run(5, 3, "model", 0)
    assert get_view(run, guest) == get_view(peer, "01")
    round_one = []
    for _ in range(3):
        agent = next_agent(run)
        round_one.append(agent)
        advance(run, agent, "wait")
    assert guest not in round_one
    round_two = []
    for _ in range(4):
        agent = next_agent(run)
        round_two.append(agent)
        advance(run, agent, "wait")
    assert guest in round_two


def test_marks_reveal_contacts_and_private_groups_are_scoped():
    run = create_run(45, 3, "model", 0)
    x, y = run["agents"]["01"]["origin"]
    run["agents"]["02"].update(x=x, y=y)
    apply(run, "01", {"action": "mark", "text": "Some trace"}, "mark-id")
    assert "marks" not in get_view(run, "02")
    apply(run, "02", {"action": "inspect"}, "unused")
    assert get_view(run, "02")["marks"] == [{"ref": "mark-id", "text": "Some trace"}]
    assert "direct" not in get_view(run, "02")["actions"]
    message = {"action": "answer_mark", "to": "mark-id", "text": "Who was here?"}
    assert apply(run, "02", message, "reply-id")["contact"]
    assert get_view(run, "01")["actions"]["direct"]["to"] == ["02"]
    apply(run, "01", {"action": "direct", "to": "02", "text": "Private phrase"}, "unused")
    assert "Private phrase" in json.dumps(get_view(run, "02"))
    assert "Private phrase" not in json.dumps(get_view(run, "03"))
    apply(run, "01", {"action": "create_group", "text": "Circle"}, "group-id")
    apply(run, "01", {"action": "invite", "group": "group-id", "to": "02"}, "unused")
    apply(run, "01", {"action": "group_post", "group": "group-id", "text": "Before joining"}, "unused")
    assert "Before joining" not in json.dumps(get_view(run, "02"))
    apply(run, "02", {"action": "join_group", "group": "group-id"}, "unused")
    apply(run, "01", {"action": "group_post", "group": "group-id", "text": "Group phrase"}, "unused")
    assert "Group phrase" in json.dumps(get_view(run, "02"))
    assert "Group phrase" not in json.dumps(get_view(run, "03"))
    apply(run, "02", {"action": "leave_group", "group": "group-id"}, "unused")
    assert "Group phrase" not in json.dumps(get_view(run, "02"))


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_provider_requests_and_reasoning_parser(provider):
    def respond(request):
        data = json.loads(request.content)
        assert request.url.host in ("api.openai.com", "api.anthropic.com")
        if provider == "openai":
            assert request.headers["authorization"] == "Bearer test-key"
            assert data["instructions"] == SYSTEM_PROMPT
            assert data["store"] is False
            assert "answer_signal" not in data["input"]
            return httpx.Response(200, json={
                "usage": {"input_tokens": 55, "output_tokens": 32},
                "output": [
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "A summary."}]},
                    {"type": "message", "content": [{"type": "output_text", "text": '{"action":"wait"}'}]},
                ],
            })
        assert request.headers["x-api-key"] == "test-key"
        assert data["system"] == SYSTEM_PROMPT
        assert "answer_signal" not in data["messages"][0]["content"]
        return httpx.Response(200, json={
            "usage": {"input_tokens": 55, "output_tokens": 32},
            "content": [{"type": "thinking", "thinking": "A summary."}, {"type": "text", "text": '{"action":"wait"}'}],
        })

    async def check():
        view = get_view(create_run(6, 1, "model", 0), "01")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            raw, stats = await hosted_action(http, provider, "test-key", view, True)
        assert json.loads(raw) == {"action": "wait"}
        assert stats["reasoning"] == "A summary."

    asyncio.run(check())


def test_observer_api_hides_keys_and_persists_signals_on_restart(tmp_path, monkeypatch):
    async def dormant(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    path = tmp_path / "system.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        state = client.post("/api/runs", json={"agents": 2}).json()
        run_id = state["id"]
        issued = client.post("/api/signals", json={"run_id": run_id, "recipient": "01", "text": "First trace"})
        assert issued.json() == {"recipients": ["01"]}
        added = client.post("/api/guests", json={"run_id": run_id, "provider": "openai", "api_key": "sk-test-abcdef", "budget": 2})
        assert added.status_code == 200
        assert added.json()["agents"][-1]["connected"]
        assert "sk-test-abcdef" not in client.get(f"/api/runs/{run_id}/export").text
        assert "sk-test-abcdef" not in client.get("/api/state").text
        denied = client.post("/api/signals", json={"run_id": run_id, "text": "invalid"},
                             headers={"Origin": "https://untrusted.example"})
        assert denied.status_code == 403

    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        data = client.get("/api/state").json()
        assert data["state"]["signals"] == 1
        assert not data["state"]["agents"][-1]["connected"]
        assert data["state"]["deadline"] > time.time()


def test_local_reasoning_fallback_counts_both_attempts_and_commits_once(tmp_path, monkeypatch):
    from terrarium.server import take_turn
    from terrarium.storage import Storage

    calls = []

    async def act(inference, keys, run, agent, view, reasoning):
        calls.append((agent, reasoning))
        assert "signals" not in view
        return ("", {"reasoning": "Observed reasoning."}) if reasoning else ('{"action":"wait"}', {})

    monkeypatch.setattr("terrarium.server.select_action", act)
    path = tmp_path / "run.sqlite3"
    store = Storage(path)
    try:
        run = store.create(create_run(41, 1, "model", time.time()), {"kind": "started"})
        asyncio.run(take_turn(store, None, path, {}, run, "01", None))
        recorded = store.load()
        assert calls == [("01", True), ("01", False)]
        assert recorded["attempts"] == 2
        assert recorded["turns"] == 1
        log = store.events(run["id"])
        assert [entry["kind"] for entry in log] == ["started", "observation", "reasoning_attempt", "observation", "wait"]
        assert "Observed reasoning." not in json.dumps(log[-2]["view"])
    finally:
        store.close()


def test_workspace_unlocks_only_on_individual_inspection_and_shares_files(tmp_path):
    from terrarium.storage import Storage
    from terrarium.workspace import site

    run = create_run(41, 2, "model", time.time())
    del run["files"]  # Runs saved before the workspace feature have no file storage yet.
    x, y = site(run["seed"])
    write = {"action": "write_file", "name": "notes.txt", "text": "first line\n"}

    def inspect(agent):
        return apply(run, agent, {"action": "inspect"}, "unused")

    def check_hidden(agent):
        view = get_view(run, agent)
        assert "folder" not in view
        assert "write_file" not in hosted_schema(view["actions"])["properties"]["action"]["enum"]
        assert action_error(view["actions"], write) == "Action unavailable."

    check_hidden("01")
    assert not inspect("01").get("workspace_found")
    run["agents"]["01"].update(x=x, y=y)
    check_hidden("01")
    assert apply(run, "01", write, "unused")["kind"] == "invalid"
    assert inspect("01")["workspace_found"]
    assert not inspect("01").get("workspace_found")
    assert get_view(run, "01")["folder"]["files"] == []
    assert apply(run, "01", {**write, "name": "../notes.txt"}, "unused")["kind"] == "invalid"
    assert action_error(get_view(run, "01")["actions"], write) is None
    assert apply(run, "01", write, "unused")["kind"] == "write_file"
    assert apply(run, "01", {"action": "append_file", "name": "notes.txt", "text": "B" * 200}, "unused")["kind"] == "append_file"
    apply(run, "01", {"action": "move", "direction": "north"}, "unused")
    assert "write_file" in get_view(run, "01")["actions"]
    run["agents"]["02"].update(x=x, y=y)
    check_hidden("02")
    assert inspect("02")["workspace_found"]
    assert get_view(run, "02")["folder"]["files"] == ["notes.txt"]
    assert "result" not in get_view(run, "02")["folder"]
    read = {"action": "read_file", "name": "notes.txt", "page": "2"}
    assert action_error(get_view(run, "02")["actions"], read) is None
    apply(run, "02", read, "unused")
    assert get_view(run, "02")["folder"]["result"]["text"] == "B" * 51

    path = tmp_path / "workspace.sqlite3"
    store = Storage(path)
    store.create(run, {"kind": "started"})
    store.close()
    store = Storage(path)
    try:
        saved = store.load()
        assert saved["files"]["notes.txt"]["text"] == "first line\n" + "B" * 200
        assert get_view(saved, "02")["folder"]["result"]["page"] == 2
    finally:
        store.close()
