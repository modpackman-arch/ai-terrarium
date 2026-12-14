import asyncio
import json
import time
from contextlib import closing
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from terrarium import server, tool_data, workspace, workspace_tools, world
from terrarium.inference import action_schema, encode, model_view
from terrarium.memory import estimate_tokens
from terrarium.storage import Storage
from terrarium.text import PAGE_SIZE


def experiment(enabled=True, parallel=True):
    run = world.create_run(41, 3, "model", time.time(), agent_tools=enabled, parallel=parallel)
    for agent in ("01", "02"):
        run["agents"][agent]["workspace_found"] = True
    return run


def observe(run, agent="01"):
    return world.observe(run, agent, world.choices(run, agent))


def act(run, kind, ref, agent="01", **fields):
    action = {"action": kind, **fields}
    assert world.action_error(world.choices(run, agent), action) is None
    result = world.apply(run, agent, action, ref)
    assert result["kind"] == kind, result
    return result


def reject(run, kind, agent="01", **fields):
    files = deepcopy(run["files"])
    data = deepcopy(tool_data.snapshot(run, agent))
    result = world.apply(run, agent, {"action": kind, **fields}, "rejected")
    assert result["kind"] == "invalid", result
    assert run["files"] == files
    assert tool_data.snapshot(run, agent) == data
    return result


def pipeline(run):
    act(run, "make_tool", "total", name="total.tool", text="sum(data)")
    act(run, "make_tool", "double", name="scale.tool", text="data * 2")
    act(run, "make_tool", "score", name="score.tool", text='pipe("total.tool", "scale.tool")')


def test_original_tools_continue_when_disabled_or_missing():
    run = experiment(False)
    assert not workspace.TOOL_HELP.keys() & world.choices(run, "01").keys()
    assert "data" not in observe(run)["folder"]
    assert "data" not in workspace.observer_view(run)
    act(run, "make_tool", "total", name="total.tool", text="sum(data)")
    assert act(run, "run_tool", "execute", name="total.tool", text="[2,3]")["text"] == "5"
    reject(run, "make_tool", name="test.tool", text='pipe("total.tool", "total.tool")')
    reject(run, "store_data", scope="private", name="hidden", text="1")
    reject(run, "run_tool_version", revision="total", text="[]")


def test_saved_single_expressions_keep_their_original_value_rules():
    run = experiment(False)
    run.pop("agent_tools", None)
    act(run, "make_tool", "lookup", name="lookup.tool", text="{1: len(data)}[1]")
    nested = "[" * 34 + "1" + "]" * 34
    result = act(run, "run_tool", "old", name="lookup.tool", text=nested)
    assert result["text"] == "1" and result["input"] == nested
    assert "evaluator" not in result
    with pytest.raises(ValueError, match="keys must be strings"):
        workspace_tools.run("{1: len(data)}[1]", "[]")
    with pytest.raises(ValueError, match="bounded JSON"):
        workspace_tools.run("len(data)", nested)


def test_private_shared_ownership_paging_and_workspace_access():
    run = experiment()
    act(run, "make_tool", "count", name="count.tool", text="len(data)")
    raw = json.dumps("a" * (PAGE_SIZE + 25))
    act(run, "store_data", "private", scope="private", name="notes", text=raw)
    act(run, "store_data", "shared", scope="shared", name="samples", text="[2, 3]")
    assert "private/notes" not in encode(observe(run, "02"))
    assert "folder" not in observe(run, "03")
    assert not workspace.TOOL_HELP.keys() & world.choices(run, "03").keys()
    reject(run, "read_data", "03", data_key="shared/samples", page="1")
    reject(run, "store_data", "03", scope="shared", name="other", text="1")
    reject(run, "run_tool_on_data", "02", name="count.tool", data_key="private/notes")
    reject(run, "delete_data", "02", data_key="shared/samples")
    reject(run, "store_data", "02", scope="shared", name="samples", text="[4]")
    act(run, "store_data", "sibling", "02", scope="private", name="notes", text="false")
    act(run, "read_data", "read", "02", data_key="private/notes", page="1")
    assert observe(run, "02")["folder"]["result"]["text"] == "false"
    act(run, "read_data", "page", data_key="private/notes", page="2")
    assert observe(run)["folder"]["result"]["text"] == raw[PAGE_SIZE:]
    reject(run, "read_data", data_key="private/notes", page="3")
    result = act(run, "run_tool_on_data", "call", "02", name="count.tool", data_key="shared/samples")
    assert result["text"] == "2" and result["input_revision"] == "shared"
    act(run, "save_tool_result", "save", "02", scope="private", name="count", result="call")
    assert tool_data.snapshot(run, "02")["private/count"]["text"] == "2"
    reject(run, "save_tool_result", scope="shared", name="share", result="call")
    act(run, "delete_data", "deleted", data_key="shared/samples")
    assert "shared/samples" not in world.choices(run, "02")["read_data"]["data_key"]
    assert "private/count" not in encode(observe(run, "01"))
    world.contact(run, "01", "03")
    act(run, "share_workspace", "access", to="03")
    assert observe(run, "03")["folder"]["data"] == []
    assert observe(run, "03")["folder"]["tools"] == ["count.tool"]
    assert not tool_data.snapshot(experiment(), "01")


@pytest.mark.parametrize("scope", ["private", "shared"])
def test_slot_quota_overwrite_and_release(scope):
    run = experiment()
    count = tool_data.LIMITS[scope]
    for n in range(count):
        act(run, "store_data", str(n), scope=scope, name=f"slot{n}", text="null")
    reject(run, "store_data", scope=scope, name="overflow", text="1")
    reject(run, "store_data", scope=scope, name="../bad", text="1")
    act(run, "store_data", "changed", scope=scope, name="slot0", text='{"ok":true}')
    assert tool_data.snapshot(run, "01")[scope + "/slot0"]["ref"] == "changed"
    act(run, "delete_data", "del", data_key=scope + "/slot0")
    act(run, "store_data", "replacement", scope=scope, name="new", text="true")
    assert len(tool_data.snapshot(run, "01")) == count


def test_untrusted_json_and_programs_remain_bounded():
    run = experiment()
    act(run, "make_tool", "echo", name="echo.tool", text="data")
    for raw in ("NaN", "not JSON", "[1e1000]", '{"n":' + str(2 ** 129) + '}', "[" * 34 + "1" + "]" * 34,
                '"\\ud800"', '"' + "x" * workspace_tools.BYTE_LIMIT + '"'):
        reject(run, "store_data", scope="private", name="bad", text=raw)
        reject(run, "run_tool", name="echo.tool", text=raw)
    for source in ("data.value", "getattr(data,'name')", "globals()", "lambda: 1", "open('test')",
                   "1e999", "'\\ud800'", "b'bytes'", "1+" * 50 + "1", "data " * 2000):
        reject(run, "write_file", name="bad.tool", text=source)
    for source, raw in [("data * data", str(2**100)), ("data + data", json.dumps("a" * 5000)),
                        ("data[12]", "[1]"), ("1/data", "0"), ("data['private/x']", "{}")]:
        with pytest.raises(ValueError):
            workspace_tools.run(source, raw)


def test_pinned_pipes_republish_and_run_an_exact_revision():
    run = experiment()
    pipeline(run)
    first = act(run, "run_tool", "run1", "02", name="score.tool", text="[2,3]")
    assert first["text"] == "10" and [s["revision"] for s in first["steps"]] == ["total", "double"]
    act(run, "write_file", "triple", name="scale.tool", text="data * 3")
    assert act(run, "run_tool", "run2", name="score.tool", text="[2,3]")["text"] == "10"
    act(run, "make_tool", "score2", name="score.tool", text='pipe("total.tool", "scale.tool")')
    assert act(run, "run_tool", "run3", name="score.tool", text="[2,3]")["text"] == "15"
    result = act(run, "run_tool_version", "run4", "02", revision="score", text="[2,3]")
    assert result["text"] == "10"
    assert workspace.verify_tool_run(run, first)["matches"]
    assert not workspace.verify_tool_run(run, {**first, "text": "12"})["matches"]
    assert not workspace.verify_tool_run(run, {**first, "steps": []})["matches"]
    history = workspace.history(run, "score.tool")
    assert history["revisions"][1]["pipeline"][-1] == {"file": "scale.tool", "revision": "triple"}
    assert history["revisions"][0]["steps"] == ["total", "double"]
    reject(run, "run_tool_version", "03", revision="score", text="[2,3]")


def test_nested_pipes_use_published_heads_and_enforce_total_steps_and_intermediates():
    run = experiment()
    pipeline(run)
    act(run, "make_tool", "four", name="four.tool", text='pipe("score.tool", "scale.tool", "scale.tool")')
    result = act(run, "run_tool", "ok", name="four.tool", text="[1,2]")
    assert result["text"] == "24" and len(result["steps"]) == 4
    act(run, "write_file", "plain", name="note.txt", text="data")
    for source in ('pipe("four.tool","scale.tool")', 'pipe("note.txt","scale.tool")', 'pipe(data,"scale.tool")',
                   'pipe("missing.tool","scale.tool")', 'pipe("bad.tool","scale.tool")', 'pipe("score.tool")',
                   'pipe("scale.tool","scale.tool") + 1'):
        reject(run, "make_tool", name="bad.tool", text=source)
    act(run, "make_tool", "grow", name="grow.tool", text="data + data")
    act(run, "make_tool", "size", name="size.tool", text="len(data)")
    act(run, "make_tool", "big", name="big.tool", text='pipe("grow.tool","size.tool")')
    assert "Step 1" in reject(run, "run_tool", name="big.tool", text=json.dumps("a" * 5000))["text"]
    assert run["agents"]["01"]["tool_result"]["ref"] == "ok"
    reject(run, "run_tool_version", revision="plain", text="1")


def test_docs_are_shared_paged_and_bound_to_exact_revision():
    run = experiment()
    pipeline(run)
    text = "A" * 480
    act(run, "document_tool", "note", "02", revision="score", text=text)
    act(run, "read_tool_docs", "read", revision="score", page="2")
    assert observe(run)["folder"]["result"]["text"] == "A" * PAGE_SIZE
    reject(run, "document_tool", "03", revision="score", text="private")
    reject(run, "read_tool_docs", "03", revision="score", page="1")
    reject(run, "document_tool", revision="score", text="x" * 641)
    for n in range(workspace.DOC_LIMIT - 1):
        act(run, "document_tool", str(n), revision="score", text=f"example {n}")
    reject(run, "document_tool", revision="score", text="full")
    act(run, "make_tool", "next", name="score.tool", text="data")
    assert "next" not in world.choices(run, "01")["read_tool_docs"]["revision"]
    assert "score" in world.choices(run, "01")["read_tool_docs"]["revision"]
    assert workspace.versions(run)["score"]["docs"][0]["from"] == "02"
    assert "docs" not in workspace.versions(run)["next"]


def test_context_removes_hidden_data_and_revision_references():
    run = experiment()
    pipeline(run)
    for n in range(6):
        act(run, "store_data", str(n), scope="private", name=f"slot{n}", text="true")
    act(run, "document_tool", "doc", revision="total", text="usage")
    view = observe(run)
    size = estimate_tokens(encode(view))
    fit = model_view(view, view_budget=size - 210, total_context_tokens=10000)
    revisions = {r["ref"] for r in fit["folder"]["revisions"]}
    keys = {r["key"] for r in fit["folder"]["data"]}
    assert len(revisions) < 3 and len(keys) < 6
    for options in fit["actions"].values():
        assert set(options.get("revision", [])) <= revisions
        assert set(options.get("data_key", [])) <= keys
    assert "private/slot0" not in encode(action_schema(fit["actions"]))
    assert len(tool_data.snapshot(run, "01")) == 6


def play(store, path, rounds):
    async def play_rounds():
        for _ in range(rounds):
            number = store.load()["round"]
            while (snapshot := store.load())["round"] == number:
                order = world.remaining_agents(snapshot)
                await server.take_round(store, None, path, {}, snapshot, order if snapshot["parallel"] else order[:1])
                assert store.load()["turns"] > snapshot["turns"]
    asyncio.run(play_rounds())


async def dormant(*args):
    await asyncio.Event().wait()


@pytest.mark.parametrize("parallel", [False, True])
def test_execution_uses_the_observed_data_snapshot_and_survives_deletion(tmp_path, monkeypatch, parallel):
    path = tmp_path / "snapshot.db"
    run = experiment(parallel=parallel)
    # Commit the writer first so that only sequential decisions see the new value.
    del run["agents"]["03"]
    writer, reader = world.remaining_agents(run)
    pipeline(run)
    act(run, "store_data", "old", writer, scope="shared", name="samples", text="[1,2]")

    async def decide(inference, keys, snapshot, agent, view, reasoning):
        if agent == writer:
            return encode({"action": "store_data", "scope": "shared", "name": "samples", "text": "[10,20]"}), {}
        return encode({"action": "run_tool_on_data", "name": "score.tool", "data_key": "shared/samples"}), {}

    monkeypatch.setattr(server, "select_action", decide)
    with closing(Storage(path)) as store:
        store.create(run, {"kind": "started"})
        play(store, path, 1)
        end = store.load()
        assert end["agents"][reader]["tool_result"]["text"] == ("6" if parallel else "60")
        item, = store.tool_runs(1)
        seq = item["seq"]
        event = store.events(1, after=seq-1, limit=1)[0]
        assert (event["input_revision"] == "old") == parallel
        store.save(end, act(end, "delete_data", "deleted", writer, data_key="shared/samples"))
    with closing(Storage(path)) as store:
        restored = store.load()
        assert not tool_data.snapshot(restored, reader)
        assert workspace.verify_tool_run(restored, event)["matches"]
        assert restored["agents"][reader]["tool_result"]["ref"] == event["ref"]


@pytest.mark.parametrize("mode", ["compose", "execute", "docs", "collision"])
def test_parallel_tool_edits_and_data_ownership(tmp_path, monkeypatch, mode):
    path = tmp_path / "concurrent.db"
    run = experiment()
    del run["agents"]["03"]
    writer, reader = world.remaining_agents(run)
    pipeline(run)
    act(run, "document_tool", "original", revision="score", text="Initial note")

    async def decide(inference, keys, snapshot, agent, view, reasoning):
        if mode == "collision":
            return encode({"action": "store_data", "scope": "shared", "name": "key", "text": json.dumps(agent)}), {}
        if mode == "docs":
            if agent == writer:
                return encode({"action": "document_tool", "revision": "score", "text": "Later note"}), {}
            return encode({"action": "read_tool_docs", "revision": "score", "page": "1"}), {}
        if agent == writer:
            name = "scale.tool" if mode == "compose" else "score.tool"
            return encode({"action": "make_tool", "name": name, "text": "data * 3"}), {}
        if mode == "compose":
            return encode({"action": "make_tool", "name": "copy.tool",
                           "text": 'pipe("total.tool","scale.tool")'}), {}
        return encode({"action": "run_tool", "name": "score.tool", "text": "[2,3]"}), {}

    monkeypatch.setattr(server, "select_action", decide)
    with closing(Storage(path)) as store:
        store.create(run, {"kind": "started"})
        play(store, path, 1)
        end = store.load()
        if mode == "compose":
            assert act(end, "run_tool", "verify", name="copy.tool", text="[2,3]")["text"] == "10"
        elif mode == "execute":
            assert end["agents"][reader]["tool_result"]["text"] == "10"
        elif mode == "docs":
            text = end["agents"][reader]["workspace_result"]["text"]
            assert "Initial note" in text and "Later note" not in text
            assert len(workspace.versions(end)["score"]["docs"]) == 2
        else:
            assert end["shared_data"]["shared/key"]["owner"] == writer
            assert json.loads(end["shared_data"]["shared/key"]["text"]) == writer
            assert end["agents"][reader]["last"] == "invalid"


def test_snapshot_file_inputs_and_conflict_drafts_keep_independent_steps():
    run = experiment()
    pipeline(run)
    act(run, "make_tool", "size", name="size.tool", text="len(data)")
    act(run, "write_file", "old", name="note.txt", text="hello")
    bases = workspace.heads(run)
    act(run, "write_file", "new", name="note.txt", text="longer")
    act(run, "make_tool", "triple", name="scale.tool", text="data * 3")
    act(run, "make_tool", "new-score", name="score.tool", text="sum(data)")
    draft = world.apply(run, "02", {"action": "make_tool", "name": "score.tool",
                                    "text": 'pipe("total.tool", "scale.tool")'}, "draft", file_bases=bases)
    assert draft["kind"] == "workspace_conflict"
    assert workspace.versions(run)["draft"]["steps"] == ["total", "double"]
    assert act(run, "run_tool_version", "try", revision="draft", text="[1,2]")["text"] == "6"
    assert act(run, "run_tool", "head", name="score.tool", text="[1,2]")["text"] == "3"
    result = world.apply(run, "02", {"action": "run_tool_on_file", "name": "size.tool",
                                     "input_file": "note.txt"}, "read", file_bases=bases)
    assert result["input_revision"] == "old" and result["text"] == "5"
    assert workspace.verify_tool_run(run, result)["matches"]


def test_demo_archive_verification_and_per_agent_isolation(tmp_path, monkeypatch):
    path = tmp_path / "demo.db"
    config = {"mode": "demo", "agents": 1, "width": 1, "height": 1, "agent_tools": True,
              "disable_inspect_terrain": True, "round_limit": 12}
    monkeypatch.setattr(server, "simulate", dormant)
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        assert client.post("/api/runs", json={"agent_tools": "true"}).status_code == 422
        response = client.post("/api/runs", json=config)
        assert response.json()["agent_tools"] is True
        assert client.get("/api/runs/1/setup").json()["setup"]["agent_tools"] is True
    with closing(Storage(path)) as store:
        play(store, path, 12)
        saved = store.load()
        assert saved["status"] == "finished"
        assert saved["agents"]["01"]["private_data"]["private/baseline"]["text"] == "20"
        assert saved["shared_data"]["shared/samples"]["text"] == "[2, 3, 5]"
        assert not any(row["kind"] in ("error", "invalid") for row in store.events(1, limit=500))
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        assert client.post("/api/runs", json=config).json()["workspace"]["data"] == []
        runs = client.get("/api/runs/1/tool-runs").json()["executions"]
        assert [row["turn"] for row in runs] == [12, 11, 9, 6]
        assert not client.get("/api/runs/2/tool-runs").json()["executions"]
        for row, expected in zip(runs, ["20", "30", "20", "20"]):
            route = "/tool-check/" + str(row["seq"])
            check = client.get("/api/runs/1" + route).json()
            assert check["matches"] and check["recorded"] == check["text"] == expected
            assert len(check["steps"]) == 2
            assert client.get("/api/runs/2" + route).status_code == 404
        assert client.get("/api/runs/1/tool-check/1").status_code == 422
        history = client.get("/api/runs/1/workspace-history?file=score.tool").json()["revisions"]
        assert history[0]["docs"][0]["from"] == "01" and "docs" not in history[1]
        before = client.get("/api/runs/1/perspective/01?attempt=6").json()
        assert "private/baseline" not in encode(before)
        assert "private/baseline" in encode(client.get("/api/runs/1/perspective/01").json()["observation"])
        log = client.get("/api/runs/1/export").text.splitlines()
        assert sum("evaluator" in json.loads(row) for row in log) == 4
    with closing(Storage(path)) as store:
        assert store.load(1) == saved
