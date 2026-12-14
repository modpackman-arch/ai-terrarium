"""No installed GPU, local model or desktop service required for these tests."""

import asyncio
import json
import os
import time
from contextlib import closing, nullcontext
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from terrarium import parallel, server, world
from terrarium.inference import Inference
from terrarium.storage import Storage


def test_dedicated_server_does_not_change_desktop_settings(monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_PARALLEL", "1")
    monkeypatch.setenv("OLLAMA_MAX_LOADED_MODELS", "1")
    env = parallel.ollama_environment(51001)
    assert env["OLLAMA_HOST"] == "127.0.0.1:51001"
    assert env["OLLAMA_NUM_PARALLEL"] == "4"
    assert env["OLLAMA_MAX_LOADED_MODELS"] == "2"
    assert env["OLLAMA_CONTEXT_LENGTH"] == "4096"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert os.environ["OLLAMA_NUM_PARALLEL"] == "1"
    assert os.environ["OLLAMA_MAX_LOADED_MODELS"] == "1"


@pytest.mark.parametrize("vram", [0, 500, 1000])
def test_launcher_checks_full_gpu_residency(vram):
    def ollama(request):
        if request.url.path == "/api/generate":
            body = json.loads(request.content)
            assert body["model"] == parallel.MODEL and body["options"]["num_ctx"] == 4096
            return httpx.Response(200, json={"done": True})
        assert request.url.path in {"/api/tags", "/api/ps"}
        return httpx.Response(200, json={"models": [
            {"name": parallel.MODEL, "size": 1000, "size_vram": vram},
        ]})

    proc = SimpleNamespace(poll=lambda: None)
    with httpx.Client(base_url="http://127.0.0.1", transport=httpx.MockTransport(ollama)) as client:
        if vram == 1000:
            parallel.prepare_model(client, proc)
        else:
            with pytest.raises(RuntimeError, match="whole model"):
                parallel.prepare_model(client, proc)


def test_launch_profile_and_concurrent_round(tmp_path, monkeypatch):
    path = tmp_path / "parallel.db"
    monkeypatch.setenv("TERRARIUM_PORT", "0")
    monkeypatch.setenv("TERRARIUM_DB", str(path))
    launched = {}

    def inspect_console(self, sockets):
        with TestClient(self.config.app, base_url="http://127.0.0.1") as client:
            launched.update(client.get("/api/state").json())
            assert self.config.app.state.inference.url == "http://127.0.0.1:51001"

    monkeypatch.setattr(parallel, "parallel_ollama", lambda: nullcontext(51001))
    monkeypatch.setattr(parallel.uvicorn.Server, "run", inspect_console)
    parallel.main()
    profile = launched["local_defaults"]
    assert profile == {"agents": 4, "local_slots": 4, "context_window_tokens": 4096, "reasoning": False}
    assert launched["model"] == parallel.MODEL
    with TestClient(server.app_for(path), base_url="http://127.0.0.1") as client:
        assert "local_defaults" not in client.get("/api/state").json()

    async def exercise():
        barrier = asyncio.Barrier(4)

        async def reply(request):
            body = json.loads(request.content)
            assert body["model"] == parallel.MODEL and body["options"]["num_ctx"] == 4096
            assert not body["think"]
            # No request gets an answer until the same endpoint has all four.
            await barrier.wait()
            return httpx.Response(200, json={"message": {"content": '{"action":"wait"}'}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            inference = Inference(http, "ollama", 51001, launched["model"])
            with closing(Storage(path)) as store:
                run = world.create_run(41, profile["agents"], "model", time.time(), parallel=True,
                                       local_slots=profile["local_slots"], reasoning=profile["reasoning"])
                store.create(run, server.event("started"))
                await asyncio.wait_for(server.take_round(store, inference, path, {}, run, world.remaining_agents(run)), 5)
                assert store.load()["turns"] == store.load()["attempts"] == 4
                assert len([e for e in store.events(1) if e["kind"] == "wait"]) == 4

    asyncio.run(exercise())
