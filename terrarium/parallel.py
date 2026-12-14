"""Launch a private, four-slot Ollama server alongside the local console."""

import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager, suppress

import httpx
import uvicorn

from .server import app_for

HOST = "127.0.0.1"
MODEL = "qwen3.5:9b-q4_K_M"
SLOTS = 4
CONTEXT = 4096


def ollama_environment(port):
    # Keep the desktop Ollama process and the user's other models untouched.
    return {
        **os.environ,
        "OLLAMA_HOST": f"{HOST}:{port}",
        "OLLAMA_NO_CLOUD": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        # Keep Qwen resident while Ollama embeds memories with a second model.
        "OLLAMA_MAX_LOADED_MODELS": "2",
        "OLLAMA_NUM_PARALLEL": str(SLOTS),
        "OLLAMA_CONTEXT_LENGTH": str(CONTEXT),
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": "q8_0",
    }


def prepare_model(client, process):
    deadline = time.monotonic() + 30
    while process.poll() is None and time.monotonic() < deadline:
        try:
            tags = client.get("/api/tags", timeout=2).raise_for_status().json()
            break
        except httpx.TransportError:
            time.sleep(0.2)
    else:
        raise RuntimeError("The dedicated Ollama server could not start.")
    if MODEL not in {item["name"] for item in tags["models"]}:
        raise RuntimeError(f"Missing local model. Install it with ollama pull {MODEL}")

    # A single token also warms the inference kernels before the first turn.
    print(f"Loading {MODEL} for {SLOTS} agents. The first start may take a minute.", flush=True)
    client.post("/api/generate", json={
        "model": MODEL, "prompt": "Say OK.", "think": False, "stream": False, "keep_alive": "10m",
        "options": {"num_ctx": CONTEXT, "num_predict": 1},
    }).raise_for_status()
    loaded = client.get("/api/ps").raise_for_status().json()["models"]
    active = next((item for item in loaded if item["name"] == MODEL), None)
    if not active or not active.get("size") or active.get("size_vram", 0) < active["size"]:
        raise RuntimeError("Ollama could not fit the whole model on GPU 0. Free GPU memory and try again.")


@contextmanager
def parallel_ollama():
    executable = shutil.which("ollama")
    if not executable:
        raise RuntimeError("Install Ollama and make sure ollama is on PATH.")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    with httpx.Client(base_url=f"http://{HOST}:{port}", timeout=180, trust_env=False) as client:
        process = subprocess.Popen(
            [executable, "serve"], env=ollama_environment(port),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            prepare_model(client, process)
            yield port
        finally:
            if process.poll() is None:
                with suppress(httpx.HTTPError):
                    client.post("/api/generate", json={"model": MODEL, "keep_alive": 0}, timeout=5)
                process.terminate()
                process.wait()


def main():
    port = int(os.getenv("TERRARIUM_PORT", "8765"))
    path = os.getenv("TERRARIUM_DB", ".terrarium/terrarium.sqlite3")
    # Reserve the console port before loading a second model or opening the database.
    with socket.socket() as console:
        try:
            console.bind((HOST, port))
        except OSError as exc:
            raise SystemExit(f"Cannot use port {port}. Close the running Terrarium console first.") from exc
        try:
            with parallel_ollama() as model_port:
                app = app_for(path, port=model_port, model=MODEL, local_defaults={
                    "agents": SLOTS, "local_slots": SLOTS, "context_window_tokens": CONTEXT, "reasoning": False,
                })
                print(f"Model loaded fully on GPU 0. Ollama is on {HOST}:{model_port}.", flush=True)
                print(f"Open http://{HOST}:{port} and choose New run. Press Ctrl+C to stop.", flush=True)
                uvicorn.Server(uvicorn.Config(app, host=HOST, port=port)).run(sockets=[console])
        except (OSError, RuntimeError, httpx.HTTPError) as exc:
            raise SystemExit(f"Parallel launch failed. {exc}") from exc
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
