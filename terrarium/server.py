import asyncio
import json
import os
import secrets
import shutil
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from .inference import HOSTED_MODELS, Inference, demo_action, encode, hosted_action, model_view
from .storage import MAX_RUN_BYTES, Storage
from .world import (
    MAX_ATTEMPTS, MAX_SIGNAL, MAX_TURNS, SYSTEM_PROMPT, acknowledge_signals, action_error,
    add_agent, advance, apply, choices, create_run, next_agent, observe, observer_state, send_signal,
)

STATIC = Path(__file__).with_name("static")
MAX_SIGNALS = 500
REASONS = {
    "time": "Eight-hour limit reached.",
    "turns": "Turn limit reached.",
    "attempts": "Inference attempt limit reached.",
    "disk": "Storage limit reached.",
}


class Start(BaseModel):
    seed: int = Field(41, ge=0, le=2147483647)
    agents: int = Field(10, ge=1, le=10)
    mode: Literal["demo", "model"] = "model"
    reasoning: bool = True


class Signal(BaseModel):
    run_id: int
    text: str = Field(min_length=1, max_length=MAX_SIGNAL)
    recipient: str | None = None


class Guest(BaseModel):
    run_id: int
    provider: Literal["openai", "anthropic"]
    api_key: SecretStr
    budget: int = Field(20, ge=1, le=100)
    reconnect: str | None = None


def event(kind, **details):
    return {"kind": kind, "time": time.time(), **details}


def end_reason(run, path):
    if time.time() >= run["deadline"]:
        return "time"
    if run["turns"] >= MAX_TURNS:
        return "turns"
    attempt_limit = MAX_ATTEMPTS + (MAX_TURNS if run["reasoning"] and run["mode"] == "model" else 0)
    if run["attempts"] >= attempt_limit:
        return "attempts"
    if run["log_bytes"] >= MAX_RUN_BYTES or shutil.disk_usage(path.parent).free < 64 * 1024 * 1024:
        return "disk"
    return None


async def select_action(inference, keys, run, agent, view, reasoning):
    person = run["agents"][agent]
    provider = person["provider"]
    if provider:
        return await hosted_action(inference.http, provider, keys[agent], view, reasoning)
    if run["mode"] == "demo":
        await asyncio.sleep(0.20)
        return encode(demo_action(view, person)), {}
    seed = (run["seed"] + run["turns"]) % 2147483647
    return await inference.act(view, seed, reasoning)


async def simulate(store, inference, path, keys):
    while True:
        run = store.load()
        if not run or run["status"] != "running":
            await asyncio.sleep(0.15)
            continue

        limit = end_reason(run, path)
        if limit:
            keys.clear()
            run.update(status="finished", reason=REASONS[limit])
            store.save(run, event("finished", text=run["reason"]))
            continue

        agent = next_agent(run)
        person = run["agents"][agent]
        provider = person["provider"]
        if provider and (agent not in keys or person["calls"] >= person["budget"]):
            advance(run, agent, "offline")
            store.save(run, event("skipped", agent=agent, text="Guest key missing or call cap reached."))
            await asyncio.sleep(0)
            continue

        await take_turn(store, inference, path, keys, run, agent, provider)


async def take_turn(store, inference, path, keys, run, agent, provider):
    view = model_view(observe(run, agent, choices(run, agent)))
    capture = run["reasoning"] and run["mode"] == "model"
    stages = (True, False) if capture and not provider else (capture,)
    for i, reasoning in enumerate(stages):
        if end_reason(run, path):
            return
        run["attempts"] += 1
        if provider:
            run["agents"][agent]["calls"] += 1
        store.save(run, event("observation", agent=agent, round=run["round"], attempt=run["attempts"],
                              system=SYSTEM_PROMPT, view=view, reasoning_requested=reasoning))
        start = time.monotonic()
        try:
            raw, stats = await select_action(inference, keys, run, agent, view, reasoning)
            fault = None
        except httpx.HTTPStatusError as exc:
            fault = f"Model endpoint returned HTTP {exc.response.status_code}."
        except (httpx.HTTPError, KeyError, TypeError, ValueError, IndexError) as exc:
            fault = f"Model request failed ({type(exc).__name__})."
        current = store.load()
        if current["id"] != run["id"] or current["epoch"] != run["epoch"] or current["status"] != "running":
            return
        run = current
        if time.time() >= run["deadline"]:
            return

        if fault:
            if provider:
                keys.pop(agent, None)
                advance(run, agent, "offline")
                store.save(run, event("error", agent=agent, text=fault + " Reconnect this guest to resume its turns."))
            else:
                run["errors"] += 1
                if run["errors"] >= 2:
                    run.update(status="paused", reason=fault + " Check the model server, then resume.")
                    store.save(run, event("paused", text=run["reason"]))
                else:
                    store.save(run, event("error", text=fault))
                    await asyncio.sleep(1)
            return

        run["errors"] = 0
        try:
            action = json.loads(raw)
        except (TypeError, ValueError):
            action = None
        if provider and isinstance(action, dict):
            action = {name: value for name, value in action.items() if value is not None}
        error = action_error(view["actions"], action)
        metrics = {"output_json": raw, "duration_ms": round((time.monotonic() - start) * 1000), **stats}
        if error and i + 1 < len(stages):
            store.save(run, event("reasoning_attempt", agent=agent, text="No valid action in the thinking pass. Retrying for an action.",
                                  **metrics))
            continue
        result = (event("invalid", agent=agent, text=error) if error else
                  event(**apply(run, agent, action, secrets.token_hex(5))))
        acknowledge_signals(run, agent, view)
        advance(run, agent, result["kind"])
        store.save(run, {**result, "turn": run["turns"], **metrics})
        return


def app_for(path, engine="ollama", port=11434, model="qwen3.5:9b"):
    path = Path(path)
    keys = {}

    @asynccontextmanager
    async def lifespan(app):
        app.state.store = Storage(path)
        async with httpx.AsyncClient(timeout=httpx.Timeout(55, connect=3), trust_env=False) as http:
            task = asyncio.create_task(simulate(app.state.store, Inference(http, engine, port, model), path, keys))
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                keys.clear()
                app.state.store.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(RequestValidationError)
    async def bad_input(request, exc):
        return JSONResponse({"detail": "Check the supplied fields and try again."}, status_code=422)

    @app.middleware("http")
    async def local_controls(request: Request, call_next):
        host = request.url.hostname
        origin = request.headers.get("origin")
        if host not in ("127.0.0.1", "localhost"):
            return JSONResponse({"detail": "Use the local console."}, status_code=403)
        if origin and origin != f"http://{request.headers.get('host')}":
            return JSONResponse({"detail": "Open the local console to use its controls."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; style-src 'self' 'unsafe-inline'"
        return response

    def storage():
        return app.state.store

    def active_run(run_id):
        run = storage().load()
        if not run or run["id"] != run_id:
            raise HTTPException(409, "This run is no longer active.")
        return run

    def editable_run(run_id):
        run = active_run(run_id)
        if run["status"] not in ("running", "paused") or time.time() >= run["deadline"]:
            raise HTTPException(409, "This run is closed.")
        return run

    def public_view(run):
        state = observer_state(run)
        for agent in state["agents"]:
            if agent["provider"]:
                agent["connected"] = agent["id"] in keys and agent["calls"] < agent["budget"]
        return state

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    async def state():
        run = storage().load()
        return {
            "state": public_view(run), "model": model, "engine": engine, "providers": HOSTED_MODELS,
            "events": storage().events(run["id"], last=True, limit=100) if run else [],
        }

    @app.post("/api/runs")
    async def start(data: Start):
        previous = storage().load()
        if previous and previous["status"] in ("running", "paused"):
            raise HTTPException(409, "End the current run before starting another.")
        keys.clear()
        run = create_run(data.seed, data.agents, data.mode, time.time(), data.reasoning)
        storage().create(run, event("started", text="Demo run started." if data.mode == "demo" else "Model run started.",
                                    seed=data.seed, agents=data.agents, model=model if data.mode == "model" else None,
                                    reasoning=data.reasoning, engine=engine if data.mode == "model" else None))
        return public_view(run)

    @app.post("/api/runs/{run_id}/{command}")
    async def control(run_id: int, command: str):
        run = active_run(run_id)
        if command == "pause" and run["status"] == "running":
            run.update(status="paused", reason="Paused from the console.")
        elif command == "resume" and run["status"] == "paused":
            limit = end_reason(run, path)
            if limit:
                keys.clear()
                run.update(status="finished", reason=REASONS[limit])
            else:
                run.update(status="running", reason="", errors=0)
        elif command == "end" and run["status"] in ("running", "paused"):
            keys.clear()
            run.update(status="finished", reason="Ended from the console.")
        else:
            raise HTTPException(409, "This action is unavailable in the current state.")
        run["epoch"] += 1
        storage().save(run, event(run["status"], text=run["reason"] or "Run resumed."))
        return public_view(run)

    @app.post("/api/signals")
    async def signal(data: Signal):
        run = editable_run(data.run_id)
        message = data.text.strip()
        if not message:
            raise HTTPException(422, "Write a message to send.")
        if data.recipient is not None and data.recipient not in run["agents"]:
            raise HTTPException(404, "That agent is unavailable.")
        if run["signal_count"] >= MAX_SIGNALS:
            raise HTTPException(409, "This run has reached its signal limit.")
        details = send_signal(run, message, secrets.token_hex(5), data.recipient)
        storage().save(run, event(**details))
        return {"recipients": details["recipients"]}

    @app.post("/api/guests")
    async def guest(data: Guest):
        run = editable_run(data.run_id)
        if run["mode"] != "model":
            raise HTTPException(409, "Hosted agents join model runs.")
        key = data.api_key.get_secret_value().strip()
        if not 10 <= len(key) <= 512 or not key.isascii() or any(char.isspace() for char in key):
            raise HTTPException(422, "Enter a valid API key.")
        if data.reconnect:
            agent = data.reconnect
            person = run["agents"].get(agent)
            if not person or person["provider"] != data.provider:
                raise HTTPException(404, "That hosted agent is unavailable.")
            if person["calls"] >= person["budget"]:
                raise HTTPException(409, "This agent has reached its call cap.")
            key_event = event("reconnected", agent=agent, text="Hosted agent connected.")
        else:
            agent = add_agent(run, data.provider, data.budget)
            if not agent:
                raise HTTPException(409, "There is no unoccupied starting site with enough separation.")
            key_event = event("joined", agent=agent, text="Hosted agent will start next round.",
                              provider=data.provider, model=HOSTED_MODELS[data.provider], budget=data.budget)
        storage().save(run, key_event)
        keys[agent] = key
        return public_view(run)

    @app.get("/api/runs/{run_id}/export")
    async def export(run_id: int):
        if not storage().load(run_id):
            raise HTTPException(404, "Run unavailable.")
        cutoff = storage().events(run_id, last=True, limit=1)[0]["seq"]

        async def lines():
            cursor = 0
            while True:
                batch = storage().events(run_id, cursor, limit=100)
                if not batch:
                    break
                for item in batch:
                    if item["seq"] > cutoff:
                        return
                    cursor = item["seq"]
                    yield encode(item) + "\n"
                await asyncio.sleep(0)

        return StreamingResponse(lines(), media_type="application/x-ndjson", headers={
            "Content-Disposition": f'attachment; filename="terrarium-run-{run_id}.jsonl"',
        })

    @app.websocket("/ws")
    async def watch(ws: WebSocket):
        origin = ws.headers.get("origin")
        if ws.url.hostname not in ("127.0.0.1", "localhost") or origin != f"http://{ws.headers.get('host')}":
            await ws.close(code=1008)
            return
        await ws.accept()
        previous = ws.query_params.get("run")
        after = ws.query_params.get("after", "")
        cursor = int(after) if after.isdigit() and len(after) < 12 else 0
        try:
            while True:
                run = storage().load()
                if run and str(run["id"]) != previous:
                    previous = str(run["id"])
                    cursor = 0
                    batch = storage().events(run["id"], limit=100, last=True)
                else:
                    batch = storage().events(run["id"], cursor, limit=200) if run else []
                if batch:
                    cursor = batch[-1]["seq"]
                await ws.send_json({"state": public_view(run), "events": batch})
                with suppress(TimeoutError):
                    await asyncio.wait_for(ws.receive_text(), timeout=0.6)
        except (WebSocketDisconnect, RuntimeError):
            return

    return app


def main():
    engine = os.getenv("TERRARIUM_ENGINE", "ollama")
    if engine not in ("ollama", "llama"):
        raise SystemExit("TERRARIUM_ENGINE must be ollama or llama.")
    port = int(os.getenv("TERRARIUM_MODEL_PORT", "11434" if engine == "ollama" else "8080"))
    path = os.getenv("TERRARIUM_DB", ".terrarium/terrarium.sqlite3")
    model = os.getenv("TERRARIUM_MODEL", "qwen3.5:9b")
    uvicorn.run(app_for(path, engine, port, model), host="127.0.0.1",
                port=int(os.getenv("TERRARIUM_PORT", "8765")))


if __name__ == "__main__":
    main()
