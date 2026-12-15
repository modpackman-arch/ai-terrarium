import asyncio
import json
import time

from fastapi.testclient import TestClient

from terrarium.analysis import summarize
from terrarium.inference import model_view
from terrarium.server import app_for, take_round
from terrarium.storage import Storage
from terrarium.world import action_error, apply, choices, contact, create_run, observe


def view(run, agent):
    return model_view(observe(run, agent, choices(run, agent)))


def test_local_speech_uses_the_shared_snapshot_and_contact_requires_a_reply(tmp_path, monkeypatch):
    async def act(_, keys, run, agent, observation, reasoning):
        if agent == "02":
            return '{"action":"move","direction":"east"}', {}
        return '{"action":"say_nearby","direction":"east","text":"Is anyone there?"}', {}

    path = tmp_path / "speech.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 3, "model", time.time(), reasoning=False, parallel=True)
        assert "say_nearby" not in view(run, "01")["actions"]
        assert "propose_work" not in view(run, "01")["actions"]
        for x, person in zip((10, 11, 13), run["agents"].values()):
            person.update(x=x, y=10)
        store.create(run, {"kind": "started"})
        monkeypatch.setattr("terrarium.server.select_action", act)
        asyncio.run(take_round(store, None, path, {}, run, ["02", "01"]))
        run = store.load()
        event = next(item for item in store.events(run["id"]) if item["kind"] == "say_nearby")
        assert event["recipients"] == ["02"]
        assert view(run, "01")["receipts"] == ["Message delivered."]
        heard = view(run, "02")["messages"][0]
        assert heard["text"] == "Is anyone there?" and heard["unread"]
        assert "from" not in heard
        assert "messages" not in view(run, "03")
        assert "direct" not in view(run, "02")["actions"]
        answer = {"action": "reply_message", "reply_to": heard["ref"], "text": "I am here."}
        assert "reply_message" not in view(run, "02")["actions"]
        assert apply(run, "02", answer, "too-far")["text"] == "The speaker is out of range."
        run["agents"]["02"]["x"] = 11
        assert not action_error(view(run, "02")["actions"], answer)
        response = apply(run, "02", answer, "nearby-reply")
        assert response["contact"] and response["reply_to"] == heard["ref"]
        assert view(run, "01")["actions"]["direct"]["to"] == ["02"]
    finally:
        store.close()


def test_unanswered_messages_survive_a_busy_inbox_and_group_replies_stay_private():
    run = create_run(41, 3, "model", 0)
    contact(run, "01", "02")
    run["groups"]["discussion"] = {"name": "Discussion", "members": ["01", "02"], "invited": []}
    first = {"action": "group_post", "group": "discussion", "text": "What did you find?"}
    apply(run, "01", first, "first-question")
    for number in range(40):
        apply(run, "01", {"action": "direct", "to": "02", "text": "A newer message"}, "new-" + str(number))
    observation = view(run, "02")
    assert any(item["ref"] == "first-question" and item["unread"] for item in observation["messages"])
    reply = {"action": "reply_message", "reply_to": "first-question", "text": "A meadow"}
    assert action_error(view(run, "03")["actions"], reply)
    assert not action_error(observation["actions"], reply)
    result = apply(run, "02", reply, "answer")
    assert result["kind"] == "group_post" and result["group"] == "discussion"
    assert result["recipients"] == ["01"]
    assert "A meadow" not in json.dumps(view(run, "03"))


def test_anonymous_followups_track_delivery_and_analysis(tmp_path, monkeypatch):
    async def dormant(*args):
        await asyncio.Event().wait()

    async def act(_, keys, run, agent, observation, reasoning):
        if answer := observation["actions"].get("answer_signal"):
            result = {"action": "answer_signal", "to": answer["to"][-1], "text": "A reply"}
        else:
            result = {"action": "wait"}
        return json.dumps(result), {}

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    monkeypatch.setattr("terrarium.server.select_action", act)
    path = tmp_path / "threads.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        run_id = client.post("/api/runs", json={"agents": 2}).json()["id"]
        assert client.post("/api/signals", json={"run_id": run_id, "recipient": "01", "text": "What did you see?"}).is_success
        url = f"/api/runs/{run_id}/signal-threads"
        thread, = client.get(url).json()["threads"]
        ref = thread["ref"]
        assert client.post("/api/signals", json={"run_id": run_id, "recipient": "02", "thread": ref, "text": "Wrong agent"}).status_code == 404
        delivery = client.get(url, params={"recipient": "01", "ref": ref}).json()["thread"]["messages"][0]
        assert not delivery["seen"] and not delivery["replies"]

        store = Storage(path)
        try:
            run = store.load()
            asyncio.run(take_round(store, None, path, {}, run, ["01", "02"]))
        finally:
            store.close()
        response = client.get(url, params={"recipient": "01", "ref": ref}).json()["thread"]["messages"][0]
        assert response["seen"] and response["replies"][0]["text"] == "A reply"
        store = Storage(path)
        try:
            answered_view = view(store.load(), "01")
            assert answered_view["signals"][0]["replied"]
            assert "answer_signal" not in answered_view["actions"]
        finally:
            store.close()
        assert client.post("/api/signals", json={
            "run_id": run_id, "recipient": "01", "thread": ref, "text": "Describe it.",
        }).is_success

        store = Storage(path)
        try:
            run = store.load()
            followup = view(run, "01")["signals"][-1]
            assert followup["text"] == "Describe it."
            assert followup["context"] == {"earlier": "What did you see?", "your_reply": "A reply"}
            assert ref not in json.dumps(followup)
            assert "signals" not in view(run, "02")
            asyncio.run(take_round(store, None, path, {}, run, ["01", "02"]))
        finally:
            store.close()
        stats = client.get(f"/api/runs/{run_id}/analysis").json()
        assert stats["signals"] == {"delivered": 2, "observed": 2, "replied": 2, "followed_by_action": 2}
        assert stats["first_replies"]["signal"] == {"count": 2, "median_turns": 1}
        assert stats["repeat_signal_replies"] == 0


def test_selected_recipients_receive_separate_anonymous_deliveries(tmp_path, monkeypatch):
    async def dormant(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    path = tmp_path / "selected-signals.sqlite3"
    with TestClient(app_for(path), base_url="http://127.0.0.1") as client:
        run_id = client.post("/api/runs", json={"agents": 4}).json()["id"]
        signal = {"run_id": run_id, "text": "What have you noticed?"}
        assert client.post("/api/signals", json={**signal, "recipients": []}).status_code == 422
        assert client.post("/api/signals", json={**signal, "recipients": ["01", "99"]}).status_code == 404
        assert client.post("/api/signals", json={**signal, "recipient": "02", "recipients": ["01", "03"]}).status_code == 422
        assert client.get("/api/state").json()["state"]["signals"] == 0
        response = client.post("/api/signals", json={**signal, "recipients": ["01", "03", "01"]})
        assert response.json() == {"recipients": ["01", "03"]}

        threads = client.get(f"/api/runs/{run_id}/signal-threads").json()["threads"]
        assert [thread["agent"] for thread in threads] == ["01", "03"]
        thread = threads[0]["ref"]
        assert client.post("/api/signals", json={**signal, "thread": thread, "recipients": ["01", "03"]}).status_code == 422
        assert client.post("/api/signals", json={**signal, "thread": thread, "recipient": "02"}).status_code == 404
        assert client.post("/api/signals", json={**signal, "thread": thread, "recipient": "03", "text": "A follow-up"}).is_success

    store = Storage(path)
    try:
        run = store.load()
        assert "signals" not in view(run, "02") and "signals" not in view(run, "04")
        first, = view(run, "01")["signals"]
        third, = view(run, "03")["signals"]
        for delivery in (first, third):
            assert set(delivery) == {"text", "ref"}
            assert delivery["text"] == signal["text"]
            assert delivery["ref"] != thread
        assert first["ref"] != third["ref"]
        assert len(run["agents"]["01"]["signals"]) == 1 and len(run["agents"]["03"]["signals"]) == 2
        log = [event for event in store.events(run_id) if event["kind"] == "signal"]
        assert [event["scope"] for event in log] == ["selected", "private"]
        assert [event["recipients"] for event in log] == [["01", "03"], ["03"]]
    finally:
        store.close()


def test_parallel_workspace_writes_preserve_drafts_and_workspace_tools_stay_scoped(tmp_path, monkeypatch):
    from terrarium.workspace import history

    async def act(_, keys, run, agent, observation, reasoning):
        return json.dumps({"action": "append_file", "name": "notes.txt", "text": agent + "\n"}), {}

    monkeypatch.setattr("terrarium.server.select_action", act)
    path = tmp_path / "versions.sqlite3"
    store = Storage(path)
    try:
        run = create_run(41, 3, "model", time.time(), reasoning=False, parallel=True)
        for agent in ("01", "02"):
            run["agents"][agent]["workspace_found"] = True
        contact(run, "01", "02")
        apply(run, "01", {"action": "write_file", "name": "notes.txt", "text": "Base\n"}, "base")
        apply(run, "02", {"action": "watch_file", "name": "notes.txt"}, "watch")
        store.create(run, {"kind": "started"})
        asyncio.run(take_round(store, None, path, {}, run, ["01", "02"]))
        run = store.load()
        assert run["files"]["notes.txt"]["text"] == "Base\n01\n"
        revisions = history(run, "notes.txt")["revisions"]
        draft, = [revision for revision in revisions if revision["draft"]]
        assert draft["text"] == "Base\n02\n" and draft["parent"] == "base"
        assert view(run, "02")["folder"]["watched_updates"]
        assert "folder" not in view(run, "03") and "propose_work" not in view(run, "03")["actions"]
        apply(run, "01", {"action": "comment_revision", "revision": draft["ref"], "text": "Combine the notes"}, "review")
        merge = {"action": "merge_draft", "revision": draft["ref"], "text": "Base\n01\n02\n"}
        assert not action_error(view(run, "01")["actions"], merge)
        merged = apply(run, "01", merge, "merged")
        assert merged["merged_writer"] == "02"
        store.save(run, {**merged, "turn": run["turns"] + 1})
        assert summarize(store.analysis_events(run["id"]))["collaborative_files"] == {"notes.txt": ["01", "02"]}
        assert run["files"]["notes.txt"]["text"] == merge["text"]
        assert history(run, "notes.txt")["revisions"][-2]["comments"][0]["text"] == "Combine the notes"
        for i in range(7):
            apply(run, "02", {"action": "append_file", "name": "notes.txt", "text": str(i)}, "revision-" + str(i))
        browse = {"action": "list_revisions", "name": "notes.txt", "page": "3"}
        assert not action_error(view(run, "01")["actions"], browse)
        apply(run, "01", browse, "browse")
        assert view(run, "01")["folder"]["history"]["page"] == 3
        assert "base" in view(run, "01")["actions"]["read_revision"]["revision"]

        for agent, action in (
            ("01", {"action": "propose_work", "text": "Make a shared map"}),
            ("01", {"action": "volunteer", "task": "task"}),
            ("02", {"action": "volunteer", "task": "task"}),
            ("01", {"action": "request_review", "task": "task", "text": "Check these notes"}),
            ("02", {"action": "review_work", "task": "task", "text": "Direction looks correct"}),
            ("01", {"action": "offer_handoff", "task": "task", "to": "02"}),
            ("02", {"action": "decline_handoff", "task": "task"}),
            ("01", {"action": "offer_handoff", "task": "task", "to": "02"}),
            ("02", {"action": "accept_handoff", "task": "task"}),
            ("02", {"action": "finish_work", "task": "task"}),
        ):
            assert not action_error(view(run, agent)["actions"], action)
            apply(run, agent, action, "task")
        task, = view(run, "01")["folder"]["work"]
        assert task["lead"] == "02" and task["state"] == "finished"
    finally:
        store.close()
