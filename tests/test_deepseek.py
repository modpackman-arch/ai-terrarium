import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from terrarium.inference import Inference, available_models, hosted_action
from terrarium.server import app_for, take_round
from terrarium.storage import Storage
from terrarium.world import create_run


@pytest.mark.parametrize("mode,thinking", [("structured", True), ("plain", False), ("chat", True)])
def test_deepseek_request_modes_and_exposed_reasoning(mode, thinking):
    view = {"location": [0, 0], "actions": {"wait": {}}}

    def respond(request):
        assert request.url.host == "api.deepseek.com"
        assert request.headers["Authorization"] == "Bearer demo-deepseek-key"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-v4-pro"
        for field in ("tools", "previous_response_id", "store"):
            assert field not in body
        assert "demo-deepseek-key" not in request.content.decode()
        if mode == "chat":
            assert request.url.path == "/chat/completions"
            assert body["messages"][0] == {"role": "system", "content": "Choose carefully."}
            assert json.loads(body["messages"][1]["content"].splitlines()[0]) == view
            assert body["max_tokens"] == 800 and body["reasoning_effort"] == "low"
            assert body["response_format"] == {"type": "json_object"}
            return httpx.Response(200, json={
                "choices": [{"message": {"content": '{"action":"wait"}', "reasoning_content": "I will wait."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15,
                          "completion_tokens_details": {"reasoning_tokens": 5}},
            })
        assert request.url.path == "/responses"
        assert body["instructions"] == "Choose carefully."
        assert json.loads(body["input"].splitlines()[0]) == view
        assert body["reasoning"] == {"effort": "low" if thinking else "none"}
        assert body["max_output_tokens"] == 800
        if mode == "structured":
            assert body["text"]["format"]["type"] == "json_schema"
            assert body["text"]["format"]["schema"]["properties"]["action"]["enum"] == ["wait"]
        else:
            assert "text" not in body and "Return a JSON object" in body["input"]
        return httpx.Response(200, json={
            "output": [
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "I will wait."}]},
                {"type": "message", "content": [{"type": "output_text", "text": '{"action":"wait"}'}]},
            ],
            "usage": {"input_tokens": 20, "output_tokens": 15, "output_tokens_details": {"reasoning_tokens": 5}},
        })

    async def check():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            raw, stats = await hosted_action(client, "deepseek", "demo-deepseek-key", view, thinking,
                                             "deepseek-v4-pro", mode, system_prompt="Choose carefully.")
        assert json.loads(raw) == {"action": "wait"}
        assert stats.get("reasoning") == ("I will wait." if thinking else None)
        assert (stats["input"], stats["output"], stats["reasoning_tokens"]) == (20, 15, 5)

    asyncio.run(check())


def test_deepseek_catalog_and_both_agent_entry_points(tmp_path, monkeypatch):
    async def dormant(*args):
        await asyncio.Event().wait()

    def respond(request):
        assert str(request.url) == "https://api.deepseek.com/models"
        assert request.headers["authorization"] == "Bearer demo-deepseek-key"
        return httpx.Response(200, json={"data": [
            {"id": "deepseek-v4-pro", "input_modalities": ["text"], "output_modalities": ["text"]},
            {"id": "deepseek-flash"},
            {"id": "example-tts", "input_modalities": ["text"], "output_modalities": ["audio"]},
        ]})

    async def catalog(_, provider, key):
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await available_models(client, provider, key)

    monkeypatch.setattr("terrarium.server.simulate", dormant)
    monkeypatch.setattr("terrarium.server.available_models", catalog)
    access = {"provider": "deepseek", "api_key": "demo-deepseek-key"}
    with TestClient(app_for(tmp_path / "deepseek.sqlite3"), base_url="http://127.0.0.1") as client:
        assert client.post("/api/models", json=access).json()["models"] == ["deepseek-flash", "deepseek-v4-pro"]
        state = client.post("/api/runs", json={"mode": "api", "hosted": [access]}).json()
        assert state["agents"][0]["model"] == "deepseek-flash"
        guest = client.post("/api/guests", json={**access, "run_id": state["id"], "model": "deepseek-v4-pro"}).json()["agents"][-1]
        assert guest["model"] == "deepseek-v4-pro" and not guest["entered"]
        broadcast = client.post("/api/signals", json={"run_id": state["id"], "text": "An earlier signal"})
        assert broadcast.json() == {"recipients": ["01"]}
        assert access["api_key"] not in client.get(f'/api/runs/{state["id"]}/export').text


@pytest.mark.parametrize("budget", [1, 2])
def test_deepseek_retries_reasoning_only_if_a_call_remains(tmp_path, budget):
    path = tmp_path / "deepseek-retry.sqlite3"
    calls = []

    def respond(request):
        body = json.loads(request.content)
        effort = body["reasoning"]["effort"]
        calls.append(effort)
        if effort == "low":
            output = [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": "An unfinished thought."}]}]
        else:
            output = [{"type": "message", "content": [{"type": "output_text", "text": '{"action":"wait"}'}]}]
        return httpx.Response(200, json={"output": output})

    async def check(store, run):
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await take_round(store, Inference(client, "ollama", 11434, "unused"), path,
                             {"01": "demo-deepseek-key"}, run, ["01"])

    store = Storage(path)
    try:
        run = create_run(41, 1, "api", time.time())
        run["agents"]["01"].update(provider="deepseek", model="deepseek-flash", budget=budget)
        store.create(run, {"kind": "started"})
        asyncio.run(check(store, run))
        log = store.events(run["id"])
        assert calls == (["low", "none"] if budget == 2 else ["low"])
        assert store.load()["agents"]["01"]["calls"] == budget and store.load()["turns"] == 1
        assert next(item for item in log if item["kind"] == "model_response")["reasoning"] == "An unfinished thought."
        assert log[-1]["kind"] == ("wait" if budget == 2 else "invalid")
    finally:
        store.close()
