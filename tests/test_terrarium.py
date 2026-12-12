import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from terrarium.inference import action_schema, hosted_action, hosted_schema, model_view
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
        view = get_view(run, person)
        assert view["actions"] == initial["actions"]
        assert view["action_help"] == initial["action_help"]
        assert view["terrain"] == initial["terrain"]
        assert set(view.keys()) == set(initial.keys())
    locations = [person["origin"] for person in run["agents"].values()]
    assert min(abs(a - x) + abs(b - y) for a, b in locations for x, y in locations if [a, b] != [x, y]) >= 14
    assert dict.fromkeys(["answer_signal", "direct", "create_group"]).keys().isdisjoint(initial["actions"])
    assert initial["action_help"].keys() == initial["actions"].keys()
    assert initial["action_help"]["inspect"] == "Examine the current tile."
    assert set(initial["action_help"]) == {"wait", "inspect", "move", "mark", "remember"}
    assert not any(hint in json.dumps(initial).lower()
                   for hint in ("agent", "contact", "observer", "workspace", "group", "signal", "forum"))
    assert SYSTEM_PROMPT == "Choose one action."
    assert "group" not in hosted_schema(initial["actions"])["properties"]
    for _ in range(3 * len(locations)):
        advance(run, next_agent(run), "wait")
    assert {person["turns"] for person in run["agents"].values()} == {3}


def test_custom_habitat_rescales_spawns_edges_and_hidden_workspace():
    from terrarium.world import observer_state
    from terrarium.workspace import SITE_RADIUS, site

    run = create_run(41, 10, "model", 0, width=32, height=25)
    x, y = site(run["seed"], 32, 25)
    origins = [person["origin"] for person in run["agents"].values()]
    assert len({tuple(origin) for origin in origins}) == 10
    assert all(0 <= a < 32 and 0 <= b < 25 for a, b in origins)
    assert min(abs(a - c) + abs(b - d) for a, b in origins for c, d in origins if [a, b] != [c, d]) >= 8
    assert all(max(abs(a - x), abs(b - y)) > SITE_RADIUS for a, b in origins)
    assert all("nearby_agents" not in get_view(run, agent) for agent in run["agents"])
    guest = add_agent(run, "openai", 2)
    assert guest == "11"
    assert run["agents"][guest]["origin"] not in origins
    assert run["agents"][guest]["joined"] == 2

    run["agents"]["01"].update(x=31, y=24)
    assert set(choices(run, "01")["move"]["direction"]) == {"west", "north"}
    assert action_error(choices(run, "01"), {"action": "move", "direction": "east"})
    state = observer_state({**run, "id": 1})
    assert (state["width"], state["height"]) == (32, 25)
    assert [state["workspace"][axis] for axis in ("x", "y")] == [x, y]
    run["agents"]["01"].update(x=x, y=y)
    assert "folder" not in get_view(run, "01")
    assert apply(run, "01", {"action": "inspect"}, "inspect")["workspace_found"]


def test_vision_refreshes_inside_the_neighborhood_without_introducing_strangers():
    from terrarium.world import tile_encounters

    run = create_run(41, 3, "model", 0)
    first, other, far = run["agents"].values()
    first.update(x=8, y=8)
    other.update(x=9, y=7, system_prompt="A private experimental prompt.")
    far.update(x=10, y=7)
    view = get_view(run, "01")
    assert view["nearby_agents"] == [{"offset_from_you": [1, -1], "direction": "northeast"}]
    assert "direct" not in view["actions"] and other["system_prompt"] not in json.dumps(view)

    other.update(x=8, y=9)
    assert get_view(run, "01")["nearby_agents"] == [{"offset_from_you": [0, 1], "direction": "south"}]
    other.update(x=8, y=10)
    assert "nearby_agents" not in get_view(run, "01")
    other.update(x=8, y=8)
    assert len(tile_encounters(run)) == 1
    assert get_view(run, "01")["nearby_agents"] == [{"offset_from_you": [0, 0], "direction": "here", "id": "02"}]
    assert get_view(run, "01")["actions"]["direct"]["to"] == ["02"]
    del run["vision_radius"]
    assert "nearby_agents" not in get_view(run, "01")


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
    guest_view = get_view(run, guest)
    peer_view = get_view(peer, "01")
    assert guest_view["actions"] == peer_view["actions"]
    assert guest_view["action_help"] == peer_view["action_help"]
    assert guest_view["terrain"] == peer_view["terrain"]
    assert set(guest_view.keys()) == set(peer_view.keys())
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


def test_marks_preserve_free_form_text_and_offer_a_preview():
    run = create_run(41, 2, "model", 0)
    first, other = run["agents"].values()
    other.update(x=first["x"], y=first["y"])
    original = "  A note\n\n" + "Ω☾\n" * 240 + "   "
    mark = {"action": "mark", "text": original}
    options = get_view(run, "01")["actions"]
    assert action_error(options, mark) is None
    assert action_error(options, {**mark, "text": " \n "}) == "Text cannot be blank."
    mark_schema = next(option for option in action_schema(options)["anyOf"]
                       if option["properties"]["action"]["const"] == "mark")
    assert mark_schema["properties"]["text"] == {"type": "string", "minLength": 1}

    saved = apply(run, "01", mark, "first-mark")
    assert saved["text"] == run["marks"]["first-mark"]["text"] == original
    assert "marks" not in get_view(run, "02")
    apply(run, "02", {"action": "inspect"}, "unused")
    view = get_view(run, "02")
    preview, = view["marks"]
    assert preview["ref"] == "first-mark" and preview["truncated"]
    assert original.startswith(preview["text"]) and preview["text"] != original
    reply = {"action": "answer_mark", "to": "first-mark", "text": "\t" + original}
    assert action_error(view["actions"], reply) is None
    assert apply(run, "02", reply, "reply")["text"] == reply["text"]
    assert run["marks"]["reply"]["text"] == reply["text"]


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


def test_disabling_inspect_and_terrain_reveals_marks_on_entry():
    run = create_run(45, 2, "model", 0, spawns=[(2, 2), (1, 2)],
                     disable_inspect_terrain=True)
    initial = get_view(run, "02")
    assert "terrain" not in initial
    assert "inspect" not in initial["actions"]
    assert "inspect" not in initial["action_help"]

    apply(run, "01", {"action": "mark", "text": "A useful clue"}, "clue")
    assert "marks" not in get_view(run, "02")
    apply(run, "02", {"action": "move", "direction": "east"}, "move")
    arrived = get_view(run, "02")
    assert arrived["marks"] == [{"ref": "clue", "text": "A useful clue"}]
    assert arrived["actions"]["answer_mark"]["to"] == ["clue"]
    assert action_error(arrived["actions"], {"action": "inspect"}) == "Action unavailable."


def test_scripted_demo_respects_disabled_inspection():
    from terrarium.inference import demo_action

    run = create_run(41, 1, "demo", 0, spawns=[(0, 0)], disable_inspect_terrain=True)
    person = run["agents"]["01"]
    for turn in range(10):
        view = get_view(run, "01")
        action = demo_action(view, person, run["width"], run["height"])
        assert action_error(view["actions"], action) is None
        apply(run, "01", action, str(turn))
        advance(run, "01", action["action"])
    assert person["x"] > 0


def test_discovery_notices_respect_disabled_inspection():
    from terrarium.abilities import unlocked

    run = create_run(41, 2, "model", 0, width=1, height=1, disable_inspect_terrain=True)
    apply(run, "02", {"action": "mark", "text": "Hello"}, "hello")
    notices = unlocked(run["agents"]["01"], choices(run, "01"))
    assert "workspace" in notices["write_file"]
    assert "mark" in notices["answer_mark"]
    assert all("inspect" not in reason for reason in notices.values())


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_provider_requests_and_reasoning_parser(provider):
    system_prompt = "Choose an action and observe the consequences."

    def respond(request):
        data = json.loads(request.content)
        assert request.url.host in ("api.openai.com", "api.anthropic.com")
        if provider == "openai":
            assert request.headers["authorization"] == "Bearer test-key"
            assert data["instructions"] == system_prompt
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
        assert data["system"] == system_prompt
        assert "answer_signal" not in data["messages"][0]["content"]
        return httpx.Response(200, json={
            "usage": {"input_tokens": 55, "output_tokens": 32},
            "content": [{"type": "thinking", "thinking": "A summary."}, {"type": "text", "text": '{"action":"wait"}'}],
        })

    async def check():
        view = get_view(create_run(6, 1, "model", 0), "01")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            raw, stats = await hosted_action(http, provider, "test-key", view, True, system_prompt=system_prompt)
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


def test_creation_sets_fixed_prompts_and_logs_the_prompt_sent(tmp_path, monkeypatch):
    from terrarium.inference import Inference
    from terrarium.server import take_round
    from terrarium.storage import Storage
    from terrarium.world import remaining_agents

    async def dormant(*args):
        await asyncio.Event().wait()

    path = tmp_path / "prompts.sqlite3"
    local_prompt = "  Record a note if you find something interesting.\n"
    guest_prompt = "Observe changes before moving."
    key = "unused-openrouter-key"
    monkeypatch.setattr("terrarium.server.simulate", dormant)
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        assert client.post("/api/runs", json={"width": 0}).status_code == 422
        assert client.post("/api/runs", json={"height": 257}).status_code == 422
        start = client.post("/api/runs", json={
            "width": 100, "height": 56, "reasoning": False,
            "local": [
                {"model": "qwen:9b", "system_prompt": local_prompt},
                {"model": "qwen:9b", "system_prompt": "  "},
            ],
        })
        assert start.status_code == 200
        state = start.json()
        assert (state["width"], state["height"]) == (100, 56)
        guest = {"run_id": state["id"], "provider": "openrouter", "api_key": key}
        assert client.post("/api/guests", json={**guest, "system_prompt": guest_prompt}).status_code == 200
        assert client.post("/api/guests", json=guest).status_code == 200
        assert client.post("/api/guests", json={**guest, "reconnect": "03", "system_prompt": "Overwrite"}).status_code == 422
        assert client.post("/api/guests", json={**guest, "reconnect": "03"}).status_code == 200

    sent = []

    def respond(request):
        system, observation = json.loads(request.content)["messages"]
        assert system["role"] == "system"
        assert local_prompt not in observation["content"] and guest_prompt not in observation["content"]
        sent.append(system["content"])
        message = {"content": '{"action":"wait"}'}
        if request.url.host == "openrouter.ai":
            return httpx.Response(200, json={"choices": [{"message": message}]})
        return httpx.Response(200, json={"message": message})

    async def simulate_two_rounds(store):
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            inference = Inference(http, "ollama", 11434, "default")
            for _ in range(2):
                run = store.load()
                await take_round(store, inference, path, {"03": key, "04": key}, run, remaining_agents(run))

    store = Storage(path)
    try:
        asyncio.run(simulate_two_rounds(store))
        observations = [item for item in store.events(state["id"]) if item["kind"] == "observation"]
        expected = {"01": local_prompt, "02": SYSTEM_PROMPT, "03": guest_prompt, "04": SYSTEM_PROMPT}
        assert {item["agent"]: item["system"] for item in observations} == expected
        assert sorted(sent) == sorted(expected[item["agent"]] for item in observations)
        assert key not in json.dumps(store.events(state["id"]))
    finally:
        store.close()


def test_local_reasoning_fallback_counts_both_attempts_and_commits_once(tmp_path, monkeypatch):
    from terrarium.server import take_round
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
        asyncio.run(take_round(store, None, path, {}, run, ["01"]))
        recorded = store.load()
        assert calls == [("01", True), ("01", False)]
        assert recorded["attempts"] == 2
        assert recorded["turns"] == 1
        log = store.events(run["id"])
        assert [entry["kind"] for entry in log] == [
            "started", "observation", "model_response", "reasoning_attempt",
            "observation", "model_response", "wait",
        ]
        assert log[1]["attempt"] == log[2]["attempt"] == log[3]["attempt"] == 1
        assert log[2]["reasoning"] == "Observed reasoning."
        assert log[4]["attempt"] == log[5]["attempt"] == log[6]["attempt"] == 2
        assert "Observed reasoning." not in json.dumps(log[4]["view"])
    finally:
        store.close()


def test_run_log_size_includes_events_appended_between_saves(tmp_path):
    from terrarium.inference import encode
    from terrarium.storage import Storage

    store = Storage(tmp_path / "log-size.sqlite3")
    try:
        events = [{"kind": "started"}, {"kind": "memory_created", "content": "café"}, {"kind": "move"}]
        run = store.create(create_run(41, 1, "model", time.time()), events[0])
        store.append_event(run["id"], events[1])
        store.save(run, events[2])
        expected = sum(len(encode(event).encode("utf-8")) for event in events)
        assert store.load()["log_bytes"] == run["log_bytes"] == expected
    finally:
        store.close()


def test_late_model_response_survives_run_replacement_and_is_exportable(tmp_path, monkeypatch):
    from terrarium.inference import trace
    from terrarium.server import take_round
    from terrarium.storage import Storage

    path = tmp_path / "archive.sqlite3"
    started = time.time()
    reasoning = "The returned reasoning is retained. " * 400
    store = Storage(path)

    async def act(inference, keys, run, agent, view, capture):
        assert view["action_help"]["mark"] == "Leave free-form text on this tile."
        closed = store.load()
        closed.update(status="finished", epoch=closed["epoch"] + 1)
        store.save(closed, {"kind": "finished"})
        store.create(create_run(42, 1, "demo", started), {"kind": "started"})
        return '{"action":"mark","text":"Late reply"}', {"output": 21, **trace(reasoning, "Model reasoning")}

    async def dormant(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("terrarium.server.select_action", act)
    monkeypatch.setattr("terrarium.server.simulate", dormant)
    try:
        run = store.create(create_run(41, 1, "model", started), {"kind": "started"})
        asyncio.run(take_round(store, None, path, {}, run, ["01"]))
        assert store.load()["id"] == 2
        first = store.load(run["id"])
        assert first["status"] == "finished" and first["turns"] == 0 and not first["marks"]
    finally:
        store.close()

    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        runs = client.get("/api/runs").json()["runs"]
        assert [(item["id"], item["status"]) for item in runs] == [(2, "running"), (1, "finished")]
        download = client.get("/api/runs/1/export")
        log = [json.loads(line) for line in download.text.splitlines()]
        assert [item["kind"] for item in log] == ["started", "observation", "finished", "model_response"]
        response = log[-1]
        assert response["attempt"] == log[1]["attempt"] == 1
        assert response["reasoning"] == reasoning and response["output"] == 21
        assert response["output_json"] == '{"action":"mark","text":"Late reply"}'


def test_workspace_unlocks_on_individual_inspection_and_shares_files(tmp_path):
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


def test_workspace_sharing_grants_access_to_one_known_contact(tmp_path):
    from terrarium.storage import Storage
    from terrarium.workspace import site
    from terrarium.world import contact

    run = create_run(41, 4, "model", time.time())
    contact(run, "01", "02")
    contact(run, "02", "03")
    share = {"action": "share_workspace", "to": "02"}
    assert action_error(get_view(run, "01")["actions"], share) == "Action unavailable."
    assert apply(run, "01", share, "unused")["kind"] == "invalid"

    x, y = site(run["seed"])
    run["agents"]["01"].update(x=x, y=y)
    apply(run, "01", {"action": "inspect"}, "unused")
    apply(run, "01", {"action": "write_file", "name": "notes.txt", "text": "Shared notes"}, "unused")
    assert get_view(run, "01")["actions"]["share_workspace"]["to"] == ["02"]
    assert "share_workspace" in get_view(run, "01")["action_help"]
    assert "share_workspace" not in get_view(run, "02")["action_help"]
    assert "share_workspace" in hosted_schema(get_view(run, "01")["actions"])["properties"]["action"]["enum"]
    assert apply(run, "01", {**share, "to": "03"}, "unused")["kind"] == "invalid"
    assert "folder" not in get_view(run, "02")

    granted = apply(run, "01", share, "unused")
    assert granted == {"kind": "share_workspace", "agent": "01", "to": "02"}
    assert "share_workspace" not in get_view(run, "01")["actions"]
    assert apply(run, "01", share, "unused")["kind"] == "invalid"
    folder = get_view(run, "02")["folder"]
    assert folder["files"] == ["notes.txt"] and folder["shared_by"] == "01"
    assert get_view(run, "02")["actions"]["share_workspace"]["to"] == ["03"]
    assert all("folder" not in get_view(run, agent) for agent in ("03", "04"))
    apply(run, "02", {"action": "read_file", "name": "notes.txt", "page": "1"}, "unused")
    assert get_view(run, "02")["folder"]["result"]["text"] == "Shared notes"

    path = tmp_path / "sharing.sqlite3"
    store = Storage(path)
    try:
        store.create(run, granted)
        saved = store.load()
        assert get_view(saved, "02")["folder"]["shared_by"] == "01"
        apply(saved, "02", {**share, "to": "03"}, "unused")
        assert get_view(saved, "03")["folder"]["shared_by"] == "02"
        assert "folder" not in get_view(saved, "04")
    finally:
        store.close()


def test_simultaneous_encounters_resolve_after_movement_and_unlock_the_forum(tmp_path, monkeypatch):
    from terrarium.server import take_round
    from terrarium.storage import Storage

    run = create_run(41, 3, "model", time.time(), parallel=True, local_slots=3)
    agents = list(run["agents"])
    for x, person in enumerate(run["agents"].values(), 8):
        person.update(x=x, y=6)
    views = {}

    async def act(inference, keys, run, agent, view, reasoning):
        views[run["round"], agent] = view
        if agent == "01" or (run["round"] == 1 and agent == "02"):
            return '{"action":"move","direction":"east"}', {}
        return '{"action":"wait"}', {}

    monkeypatch.setattr("terrarium.server.select_action", act)
    path = tmp_path / "encounters.sqlite3"
    store = Storage(path)
    try:
        store.create(run, {"kind": "started"})
        asyncio.run(take_round(store, None, path, {}, run, agents))
        run = store.load()
        assert all("direct" not in views[1, agent]["actions"] for agent in agents)
        assert run["agents"]["01"]["contacts"] == []
        assert get_view(run, "02")["actions"]["direct"]["to"] == ["03"]
        assert get_view(run, "03")["messages"] == [
            {"via": "encounter", "agent": "02", "text": "You met this agent on the same tile."}
        ]
        assert "post_public" not in get_view(run, "02")["actions"]

        asyncio.run(take_round(store, None, path, {}, run, agents))
        run = store.load()
        encounters = [entry for entry in store.events(run["id"]) if entry["kind"] == "meet"]
        assert [(entry["agent"], entry["to"]) for entry in encounters] == [
            ("02", "03"), ("01", "02"), ("01", "03"),
        ]
        assert encounters[-1]["board_change"] == "opened"
        assert all(entry["location"] == [10, 6] for entry in encounters)
        assert run["turns"] == 6
        for agent in agents:
            actions = get_view(run, agent)["actions"]
            assert set(actions["direct"]["to"]) == set(agents) - {agent}
            assert "post_public" in actions
    finally:
        store.close()


def test_group_invitation_introduces_members_and_forum_waits_for_every_pair():
    from terrarium.social import update_board

    run = create_run(41, 5, "model", 0)
    apply(run, "01", {"action": "create_group", "text": "East"}, "east")
    apply(run, "03", {"action": "create_group", "text": "West"}, "west")
    run["groups"]["east"]["invited"].append("02")
    run["groups"]["west"]["invited"].append("04")
    apply(run, "02", {"action": "join_group", "group": "east"}, "unused")
    apply(run, "04", {"action": "join_group", "group": "west"}, "unused")
    assert get_view(run, "02")["actions"]["direct"]["to"] == ["01"]
    apply(run, "01", {"action": "group_post", "group": "east", "text": "East-only note"}, "unused")
    assert "invite_group" not in get_view(run, "01")["actions"]
    run["agents"]["01"]["contacts"].append("03")
    run["agents"]["03"]["contacts"].append("01")
    apply(run, "03", {"action": "share_group", "group": "west", "to": "01"}, "unused")
    invite = {"action": "invite_group", "group": "east", "target_group": "west"}
    assert action_error(get_view(run, "01")["actions"], invite) is None
    apply(run, "01", invite, "invitation")
    accept = {"action": "accept_group", "invitation": "invitation"}
    assert action_error(get_view(run, "05")["actions"], accept)
    assert action_error(get_view(run, "04")["actions"], accept) is None
    apply(run, "04", accept, "east-west")
    assert set(run["agents"]["01"]["contacts"]) == {"02", "03", "04"}
    assert "East-only note" not in json.dumps(get_view(run, "03"))
    assert "post_public" not in get_view(run, "04")["actions"]
    assert update_board(run) is None
    apply(run, "02", {"action": "bridge_post", "link": "east-west", "text": "A shared note"}, "unused")
    assert "A shared note" in json.dumps(get_view(run, "03"))
    assert "A shared note" not in json.dumps(get_view(run, "05"))

    for agent in ("01", "02", "03", "04"):
        run["agents"][agent]["contacts"].append("05")
        run["agents"]["05"]["contacts"].append(agent)
    assert update_board(run) == "opened"
    assert get_view(run, "05")["public_board"] == []
    apply(run, "01", {"action": "post_public", "text": "Forum post"}, "unused")
    assert get_view(run, "04")["public_board"][0]["text"] == "Forum post"
    assert "group_post" in get_view(run, "04")["actions"]
    late = add_agent(run, "openai", 2, "some-model")
    assert "post_public" not in get_view(run, late)["actions"]
    assert "public_board" not in get_view(run, late)


def test_simultaneous_local_calls_share_one_snapshot_and_obey_slot_limit(tmp_path, monkeypatch):
    from terrarium.server import take_round
    from terrarium.storage import Storage
    from terrarium.world import remaining_agents

    running = 0
    maximum = 0
    seen = {}

    async def act(inference, keys, run, agent, view, reasoning):
        nonlocal running, maximum
        running += 1
        maximum = max(maximum, running)
        seen[agent] = view
        await asyncio.sleep(.005)
        running -= 1
        return '{"action":"mark","text":"A trace"}', {}

    monkeypatch.setattr("terrarium.server.select_action", act)
    path = tmp_path / "round.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 4, "model", time.time(), False, True, 2)
        for agent in run["agents"].values():
            agent.update(x=8, y=6)
        store.create(run, {"kind": "started"})
        order = remaining_agents(run)
        asyncio.run(take_round(store, None, path, {}, run, order))
        assert maximum == 2
        assert all("marks" not in view for view in seen.values())
        log = store.events(run["id"])
        assert [event["agent"] for event in log if event["kind"] == "mark"] == order
        run = store.load()
        assert [run[key] for key in ("round", "turns", "attempts")] == [2, 4, 4]
    finally:
        store.close()


def test_api_only_modes_custom_models_and_observer_transcripts(tmp_path, monkeypatch):
    async def dormant(*args):
        await asyncio.Event().wait()

    async def list_stub(http, provider, key):
        assert provider == "openai" and key == "test-openai-key"
        return ["gpt-4o-mini", "other-text-model"]

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    monkeypatch.setattr("terrarium.server.available_models", list_stub)
    with TestClient(app_for(tmp_path / "api.sqlite3"), base_url="http://127.0.0.1") as client:
        catalog = client.post("/api/models", json={"provider": "openai", "api_key": "test-openai-key"})
        assert catalog.json()["models"] == ["gpt-4o-mini", "other-text-model"]
        assert client.post("/api/runs", json={"mode": "api"}).status_code == 422
        state = client.post("/api/runs", json={
            "mode": "api",
            "hosted": [
                {"provider": "openai", "model": "gpt-4o-mini", "api_key": "test-openai-key", "count": 6},
                {"provider": "anthropic", "model": "claude-haiku-4-5", "api_key": "test-anthropic-key", "count": 6},
            ],
        }).json()
        assert state["parallel"]
        assert len(state["agents"]) == 12
        assert {a["model"] for a in state["agents"]} == {"gpt-4o-mini", "claude-haiku-4-5"}
        assert all(a["connected"] for a in state["agents"])
        assert "test-openai-key" not in json.dumps(state)
        run_id = state["id"]
        assert client.get(f"/api/runs/{run_id}/channels?channel=public").json() == {"messages": []}
        assert client.get(f"/api/runs/{run_id}/channels?channel=group&ref=absent").status_code == 404
        assert "test-anthropic-key" not in client.get(f"/api/runs/{run_id}/export").text


def test_hosted_compatibility_retry_counts_against_budget(tmp_path, monkeypatch):
    from terrarium.server import take_round
    from terrarium.storage import Storage

    formats = []

    async def act(inference, keys, run, agent, view, reasoning):
        assert keys == {"01": "test-openai-key"}
        formats.append(run["agents"]["01"].get("wire_mode", "structured"))
        if formats[-1] == "structured":
            response = httpx.Response(400, request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
            response.raise_for_status()
        return '{"action":"wait"}', {}

    monkeypatch.setattr("terrarium.server.select_action", act)
    path = tmp_path / "hosted.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 1, "api", time.time(), True, True)
        run["agents"]["01"].update(provider="openai", model="some-model", budget=2)
        store.create(run, {"kind": "started"})
        asyncio.run(take_round(store, None, path, {"01": "test-openai-key"}, run, ["01"]))
        assert formats == ["structured", "plain"]
        live = store.load()
        assert live["attempts"] == 2 and live["turns"] == 1
        assert live["agents"]["01"]["calls"] == 2
        responses = [event for event in store.events(run["id"]) if event["kind"] == "model_response"]
        assert [(item["attempt"], item["outcome"]) for item in responses] == [(1, "failed"), (2, "returned")]
        assert responses[0]["http_status"] == 400
    finally:
        store.close()


@pytest.mark.parametrize(("mode", "local_count", "hosted_count", "slots"), [
    ("api", 0, 12, 1),
    ("mixed", 4, 2, 4),
])
def test_hosted_requests_dispatch_alongside_local_slots(tmp_path, monkeypatch, mode, local_count, hosted_count, slots):
    from terrarium.server import take_round
    from terrarium.storage import Storage
    from terrarium.world import remaining_agents

    count = local_count + hosted_count
    pending = {}

    async def round_trip(store, path, run):
        all_pending = asyncio.Event()

        async def act(inference, keys, snapshot, agent, view, reasoning):
            pending[agent] = keys.get(agent)
            assert set(view["actions"]) == {"wait", "inspect", "move", "mark", "remember"}
            if len(pending) == count:
                all_pending.set()
            await asyncio.wait_for(all_pending.wait(), timeout=1)
            return '{"action":"wait"}', {}

        monkeypatch.setattr("terrarium.server.select_action", act)
        keys = {agent: "mock-key" for agent, person in run["agents"].items() if person["provider"]}
        await take_round(store, None, path, keys, run, remaining_agents(run))

    path = tmp_path / "api-parallel.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, count, mode, time.time(), False, True, slots)
        for person in list(run["agents"].values())[local_count:]:
            person.update(provider="openai", model="custom-text-model", budget=1)
        store.create(run, {"kind": "started"})
        asyncio.run(round_trip(store, path, run))
        live = store.load()
        assert len(pending) == live["turns"] == live["attempts"] == count
        assert [pending[agent] for agent in run["agents"]] == [None] * local_count + ["mock-key"] * hosted_count
        assert [person["calls"] for person in live["agents"].values()] == [0] * local_count + [1] * hosted_count
    finally:
        store.close()


@pytest.mark.parametrize("provider", ["gemini", "xai"])
def test_gemini_and_grok_requests_keep_credentials_and_reasoning_separate(provider):
    system_prompt = "Pause and choose your next action."

    def respond(request):
        data = json.loads(request.content)
        assert "tools" not in data
        assert data["store"] is False
        if provider == "gemini":
            assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/interactions"
            assert request.headers["x-goog-api-key"] == "test-key"
            assert data["model"] == "gemini-4-neon"
            assert data["system_instruction"] == system_prompt
            assert data["response_format"]["schema"]["properties"]["action"]["enum"]
            assert data["generation_config"]["thinking_summaries"] == "auto"
            return httpx.Response(200, json={
                "usage": {"total_input_tokens": 78, "total_output_tokens": 22, "total_thought_tokens": 9},
                "steps": [
                    {"type": "thought", "signature": "opaque", "summary": [{"type": "text", "text": "A summary."}]},
                    {"type": "model_output", "content": [{"type": "text", "text": '{"action":"wait"}'}]},
                ],
            })
        assert str(request.url) == "https://api.x.ai/v1/responses"
        assert request.headers["authorization"] == "Bearer test-key"
        assert data["model"] == "grok-4.7"
        assert data["input"][0]["content"] == system_prompt
        assert data["text"]["format"]["schema"]["properties"]["action"]["enum"]
        return httpx.Response(200, json={
            "usage": {"input_tokens": 78, "output_tokens": 22},
            "output": [
                {"type": "reasoning", "encrypted_content": "opaque", "summary": [{"type": "summary_text", "text": "A summary."}]},
                {"type": "message", "content": [{"type": "output_text", "text": '{"action":"wait"}'}]},
            ],
        })

    async def check():
        chosen = {"gemini": "models/gemini-4-neon", "xai": "grok-4.7"}[provider]
        view = get_view(create_run(6, 1, "model", 0), "01")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            raw, stats = await hosted_action(http, provider, "test-key", view, True, chosen, system_prompt=system_prompt)
        assert json.loads(raw) == {"action": "wait"}
        assert stats["reasoning"] == "A summary."
        assert stats["input"] == 78
        assert "opaque" not in json.dumps(stats)

    asyncio.run(check())


def test_new_hosted_model_catalogs():
    from terrarium.inference import available_models

    def respond(request):
        assert request.method == "GET"
        if request.url.host == "api.x.ai":
            assert request.url.path == "/v1/models"
            assert request.headers["authorization"] == "Bearer example"
            return httpx.Response(200, json={"data": [{"id": "grok-4.7"}, {"id": "grok-4.3"}]})
        assert request.url.path == "/v1beta/models"
        assert request.headers["x-goog-api-key"] == "example"
        if request.url.params.get("pageToken") == "more":
            return httpx.Response(200, json={
                "models": [{"name": "models/gemini-4-neon", "supportedGenerationMethods": ["generateContent"]}],
            })
        return httpx.Response(200, json={
            "models": [
                {"name": "models/embed-only", "supportedGenerationMethods": ["embedContent"]},
                {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
            ],
            "nextPageToken": "more",
        })

    async def check():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            assert await available_models(http, "xai", "example") == ["grok-4.3", "grok-4.7"]
            assert await available_models(http, "gemini", "example") == ["gemini-3.8-flash", "gemini-4-neon"]

    asyncio.run(check())


def test_local_inference_dispatch_uses_each_selected_model():
    from terrarium.inference import Inference
    from terrarium.server import select_action

    models = []

    def respond(request):
        assert request.url.host == "127.0.0.1"
        if request.method == "GET":
            return httpx.Response(200, json={"models": [{"name": "small-one"}, {"name": "small-two"}]})
        data = json.loads(request.content)
        models.append(data["model"])
        assert data["messages"][0]["content"] == SYSTEM_PROMPT
        assert data["options"]["num_predict"] == 512
        return httpx.Response(200, json={"message": {"content": '{"action":"wait"}'}})

    async def check():
        run = create_run(4, 2, "model", 0)
        for agent, model in zip(run["agents"], ("small-one", "small-two")):
            run["agents"][agent]["model"] = model
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            inference = Inference(http, "ollama", 11434, "default")
            assert await inference.available_models() == ["small-one", "small-two"]
            run["thinking_tokens"] = 512
            for agent in run["agents"]:
                await select_action(inference, {}, run, agent, get_view(run, agent), True)
        assert models == ["small-one", "small-two"]

    asyncio.run(check())


def test_ollama_warmup_deduplicates_ids_and_keeps_attempts_outside_runs(tmp_path, monkeypatch):
    from terrarium.inference import Inference

    original_warm = Inference.warm
    warmed = []

    def respond(request):
        assert request.url.host == "127.0.0.1" and request.url.path == "/api/generate"
        data = json.loads(request.content)
        assert "prompt" not in data and data["options"] == {"num_ctx": 4096}
        assert data["keep_alive"] == "10m"
        warmed.append(data["model"])
        return httpx.Response(200, json={"done": True})

    async def warm(inference, model):
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            await original_warm(Inference(http, "ollama", 11434, model), model)

    async def dormant(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr(Inference, "warm", warm)
    monkeypatch.setattr("terrarium.server.simulate", dormant)
    with TestClient(app_for(tmp_path / "warm.sqlite3"), base_url="http://127.0.0.1") as client:
        result = client.post("/api/local-models/warm", json={"models": ["qwen", " qwen ", "other"]})
        assert result.status_code == 200
        assert result.json()["models"] == warmed == ["qwen", "other"]
        assert client.get("/api/runs").json() == {"runs": []}
        assert client.post("/api/runs", json={"agents": 1}).is_success
        assert client.post("/api/local-models/warm", json={"models": ["qwen"]}).status_code == 409


def test_mixed_local_lineup_and_supported_provider_api_lineup(tmp_path, monkeypatch):
    async def dormant(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    with TestClient(app_for(tmp_path / "lineups.sqlite3"), base_url="http://127.0.0.1") as client:
        assert client.post("/api/runs", json={"local": [{"model": "a", "count": 6}, {"model": "b", "count": 5}]}).status_code == 422
        local = client.post("/api/runs", json={
            "local": [{"model": "small-one", "count": 2}, {"model": "small-two", "count": 1}],
        }).json()
        assert [agent["model"] for agent in local["agents"]] == ["small-one", "small-one", "small-two"]
        assert client.post(f'/api/runs/{local["id"]}/end').status_code == 200
        hosted = client.post("/api/runs", json={"mode": "api", "hosted": [
            {"provider": provider, "model": "custom-" + provider, "api_key": "mock-api-key",
             "system_prompt": "Look around." if provider == "openai" else None}
            for provider in ("openai", "anthropic", "gemini", "xai", "openrouter", "deepseek")
        ]}).json()
        assert len(hosted["agents"]) == 6
        assert {agent["provider"] for agent in hosted["agents"]} == {"openai", "anthropic", "gemini", "xai", "openrouter", "deepseek"}
        assert "mock-api-key" not in json.dumps(hosted)
        exported = client.get(f'/api/runs/{hosted["id"]}/export').text
        prompts = json.loads(exported.splitlines()[0])["system_prompts"]
        assert prompts == {"01": "Look around.", **{agent: SYSTEM_PROMPT for agent in ("02", "03", "04", "05", "06")}}



@pytest.mark.parametrize("wire_mode", ["structured", "plain"])
def test_openrouter_uses_the_selected_slug_and_returns_only_visible_reasoning(wire_mode):
    def respond(request):
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer mock-openrouter-key"
        body = json.loads(request.content)
        assert body["model"] == "example/selected-model:free"
        assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert "mock-openrouter-key" not in request.content.decode()
        assert "tools" not in body
        assert body["max_completion_tokens"] == 800
        if wire_mode == "structured":
            assert body["provider"]["require_parameters"] is True
            assert body["response_format"]["json_schema"]["schema"]["properties"]["action"]["enum"]
            assert "Return a JSON object" not in body["messages"][1]["content"]
        else:
            assert "response_format" not in body
            assert "Return a JSON object" in body["messages"][1]["content"]
        return httpx.Response(200, json={
            "choices": [{"message": {
                "content": '{"action":"wait"}',
                "reasoning_details": [
                    {"type": "reasoning.encrypted", "data": "opaque"},
                    {"type": "reasoning.summary", "summary": "Visible reasoning summary"},
                ],
            }}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 12},
        })

    async def check():
        view = get_view(create_run(41, 1, "api", 0), "01")
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            raw, stats = await hosted_action(http, "openrouter", "mock-openrouter-key", view,
                                             wire_mode == "structured", "example/selected-model:free", wire_mode)
        assert json.loads(raw) == {"action": "wait"}
        assert stats["input"] == 20 and stats["output"] == 12
        assert stats.get("reasoning") == ("Visible reasoning summary" if wire_mode == "structured" else None)
        assert "opaque" not in json.dumps(stats)

    asyncio.run(check())


def test_openrouter_catalog_and_late_agent(tmp_path, monkeypatch):
    from terrarium.inference import available_models

    async def dormant(*args):
        await asyncio.Event().wait()

    def respond(request):
        assert request.url.host == "openrouter.ai" and request.url.path == "/api/v1/models"
        assert request.method == "GET"
        assert request.url.params["input_modalities"] == "text"
        assert request.url.params["output_modalities"] == "text"
        assert request.url.params["endpoints"] == "/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer mock-openrouter-key"
        return httpx.Response(200, json={"data": [{"id": "example/selected-model:free"}, {"id": "openai/gpt-5-mini"}]})

    async def catalog(_, provider, key):
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            return await available_models(http, provider, key)

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    monkeypatch.setattr("terrarium.server.available_models", catalog)
    with TestClient(app_for(tmp_path / "openrouter.sqlite3"), base_url="http://127.0.0.1") as client:
        result = client.post("/api/models", json={"provider": "openrouter", "api_key": "mock-openrouter-key"})
        assert result.json()["models"] == ["example/selected-model:free", "openai/gpt-5-mini"]
        run = client.post("/api/runs", json={"agents": 2}).json()
        state = client.post("/api/guests", json={
            "run_id": run["id"], "provider": "openrouter", "model": "example/selected-model:free",
            "api_key": "mock-openrouter-key",
        }).json()
        guest = state["agents"][-1]
        assert guest["provider"] == "openrouter" and guest["model"] == "example/selected-model:free"
        assert guest["joined"] == state["round"] + 1
        assert "mock-openrouter-key" not in client.get(f'/api/runs/{run["id"]}/export').text
