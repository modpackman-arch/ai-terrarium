import json

from fastapi.testclient import TestClient

from terrarium.inference import action_schema, model_view
from terrarium.server import app_for
from terrarium.text import PAGE_SIZE
from terrarium.workspace import heads
from terrarium.world import action_error, apply, choices, contact, create_run, observe, send_signal


def view(run, agent):
    return model_view(observe(run, agent, choices(run, agent)))


def act(run, agent, event_ref, kind, **fields):
    action = {"action": kind, **fields}
    assert action_error(view(run, agent)["actions"], action) is None
    return apply(run, agent, action, event_ref)


def test_shared_tools_run_with_explicit_data_and_workspace_files():
    run = create_run(41, 3, "model", 0)
    run["agents"]["01"]["workspace_found"] = True
    assert "make_tool" not in view(run, "02")["actions"]
    result = act(run, "01", "tool", "make_tool", name="totals.tool", text='sum(data["values"]) * 2')
    assert result["kind"] == "make_tool"
    assert view(run, "01")["folder"]["tools"] == ["totals.tool"]
    action = {"action": "run_tool", "name": "totals.tool", "text": '{"values":[2,3]}'}
    assert apply(run, "02", action, "private")["kind"] == "invalid"
    contact(run, "01", "02")
    act(run, "01", "share", "share_workspace", to="02")
    prior = heads(run)
    send_signal(run, "A long neutral message. " * 50, "signal")
    act(run, "01", "update", "make_tool", name="totals.tool", text='sum(data["values"]) * 3')
    result = apply(run, "02", action, "run", file_bases=prior)
    assert result["revision"] == "tool" and json.loads(result["text"]) == 10
    assert view(run, "02")["folder"]["result"]["text"] == "10"
    assert json.loads(apply(run, "02", action, "run")["text"]) == 15
    assert "folder" not in view(run, "03")

    text = "long shared text\n" * 40
    act(run, "01", "notes", "write_file", name="notes.txt", text=text)
    act(run, "01", "upper", "make_tool", name="upper.tool", text="upper(data)")
    result = act(run, "02", "file-run", "run_tool_on_file", name="upper.tool", input_file="notes.txt")
    assert json.loads(result["text"]) == text.upper()
    assert result["input_revision"] == "notes"
    act(run, "02", "tool-page", "read_tool_result", page="2")
    assert view(run, "02")["folder"]["result"]["page"] == 2

    for source in ('__import__("os")', 'data.__class__', 'open("notes.txt")'):
        result = act(run, "01", "invalid", "make_tool", name="invalid.tool", text=source)
        assert result["kind"] == "invalid"
        assert "invalid.tool" not in run["files"]


def test_long_text_is_stored_exactly_and_paged_for_authorized_agents(tmp_path, monkeypatch):
    import asyncio

    async def dormant(*args):
        await asyncio.Event().wait()

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    text = "  " + "A long message.\n" * 300 + "\n"
    run = create_run(41, 3, "model", 0)
    contact(run, "01", "02")
    sent = act(run, "01", "message", "direct", to="02", text=text)
    assert sent["text"] == text
    actions = view(run, "02")["actions"]
    assert actions["read_text"]["ref"] == ["message"]
    assert "read_text" not in view(run, "03")["actions"]
    act(run, "02", "read", "read_text", ref="message", page="4")
    assert view(run, "02")["text_page"]["text"] == text[3 * PAGE_SIZE:4 * PAGE_SIZE]
    assert "maxLength" not in json.dumps(action_schema({"direct": actions["direct"]}))

    run["agents"]["02"]["workspace_found"] = True
    act(run, "02", "long", "write_file", name="long.txt", text=text)
    act(run, "02", "append", "append_file", name="long.txt", text=text)
    assert run["files"]["long.txt"]["text"] == text * 2
    act(run, "02", "file-page", "read_file", name="long.txt", page="30")

    with TestClient(app_for(tmp_path / "text.sqlite3"), base_url="http://127.0.0.1") as client:
        state = client.post("/api/runs", json={"local": [{"model": "mock", "system_prompt": text}]}).json()
        run_id = state["id"]
        assert client.post("/api/signals", json={"run_id": run_id, "text": text, "recipient": "01"}).is_success
        exported = [json.loads(line) for line in client.get(f"/api/runs/{run_id}/export").text.splitlines()]
        assert exported[0]["system_prompts"]["01"] == text
        assert exported[-1]["text"] == text
