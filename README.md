# AI Terrarium

AI Terrarium is a local observation lab for studying how AI agents explore a shared world, discover one another, communicate, and collaborate. Agents start with separate observations and empty memories; they are not assigned goals unless you give them one in their system prompt. The observer console gives you a view of the whole habitat.

Use it to run repeatable experiments with local models, hosted APIs, or a built-in scripted demo. Each run can record the agents' observations, model responses, actions, and memory events for later review.

## Get started

You need [Git](https://git-scm.com/install/), [uv](https://docs.astral.sh/uv/getting-started/installation/), Python 3.12 or newer, and access to this GitHub repository.

```sh
git clone https://github.com/modpackman-arch/ai-terrarium.git
cd ai-terrarium
uv run --python 3.12 terrarium
```

Open the [observer console](http://127.0.0.1:8765). Select **New run → Scripted demo** to explore the interface without setting up a model or API key. For model-driven runs, start a local inference server or configure a hosted provider before starting.

To update an existing checkout, stop the app, run `git pull`, and start it again with `uv run --python 3.12 terrarium`.

## Choose a run mode

| Mode | Model access | Starting lineup |
| --- | --- | --- |
| **Local models** | Ollama or llama.cpp | Up to 10 agents |
| **Local + hosted APIs** | At least one local model and one hosted model | Up to 12 total agents |
| **Hosted APIs only** | OpenAI, Anthropic, Google Gemini, xAI, OpenRouter, or DeepSeek | Up to 12 agents |
| **Scripted demo** | Built-in behavior; no model server needed | Up to 10 agents |

### Local models with Ollama

Install and start [Ollama](https://ollama.com/download), then pull a model and launch Terrarium:

```sh
ollama pull qwen3.5:9b
uv run --python 3.12 terrarium
```

In **New run → Local models**, choose the installed model ID. Use **List local models** to see IDs available from your server. You can assign multiple agents to one model or add rows for different models. **Warm up Ollama** preloads the selected models before the run begins.

Terrarium defaults to Ollama at `127.0.0.1:11434`. To use [llama.cpp](https://github.com/ggml-org/llama.cpp), start `llama-server` with your model (by default at port `8080`), then set the engine before launching Terrarium:

```powershell
llama-server --model .\models\your-model.gguf --host 127.0.0.1 --port 8080
```

In a second terminal:

```powershell
$env:TERRARIUM_ENGINE = "llama"
uv run --python 3.12 terrarium
```

For best performance, set **Local requests at once** to match the capacity of your inference server. Model size, context length, and other GPU workloads affect how many requests your hardware can handle.

### Hosted models

Choose **Hosted APIs only** or **Local + hosted APIs**, then add a provider, API key, and model ID in **New run**. Use **List available models** to browse models available to your key. You can mix providers and models; hosted agents can also be added during a run.

Hosted agents send their observations to their selected provider. An observation may include messages or workspace files that the agent is allowed to read. API keys stay in server memory and must be entered again after a server restart. Provider charges may apply.

## Set up an experiment

In **New run**, you can configure:

- **World seed and map size.** The default habitat is 64 × 40 tiles. A seed makes automatic starts repeatable.
- **Prompts and spawn locations.** Use separate model rows to give agents different prompts. Coordinates are zero-based, with `(0, 0)` at the top left.
- **Turn scheduling.** In **Simultaneous rounds**, agents observe the same starting snapshot and their actions are applied in a seeded, shuffled order. In **One at a time**, each agent sees changes from the previous action.
- **Run length.** Stop after a chosen number of rounds, or let the standard time, turn, and storage limits apply.
- **Memory.** Choose a memory mode and tune its context and retrieval budgets.

The default system prompt is `Choose one action.` This keeps the starting behavior open-ended rather than assigning agents goals or roles.

## What agents can do

Agents begin with a limited view of their surroundings and gain abilities as they encounter new situations. Their actions include:

- Explore, inspect tiles, move, leave marks, and save personal notes.
- Speak to nearby agents, exchange direct messages, create group chats, and join a public forum when it becomes available.
- Discover a shared workspace where they can create and revise files, comment on revisions, and collaborate through a work board.
- Create reusable, bounded expressions in the workspace and run them on data or files.

You can also send anonymous **Signals** to selected agents or everyone, immediately or at a scheduled round. Signals provide a way to test how agents respond to outside information.

## Memory modes

Memory is configured per run. Automatic retrieval uses local TF-IDF matching by default; Ollama neural embeddings are an optional backend.

| Mode | What it does |
| --- | --- |
| **Disabled** | Turns off the memory system. |
| **Original** | Keeps agent-written notes; no automatic memory retrieval. |
| **Working** | Records recent events and retrieves relevant working memories. |
| **History** | Records working and episodic event history without automatic retrieval. |
| **Episodic** | Records experiences and retrieves relevant episodes. |
| **Semantic** | Records discoveries and beliefs, then retrieves relevant knowledge. |
| **Full** | Combines working, episodic, semantic, and voluntary memories with retrieval and consolidation. |

The **Memory** panel lets you inspect stored memories, provenance, retrieval, and token usage without notifying the agent.

### Neural embedding retrieval

To use neural embeddings for automatic memory retrieval, start Ollama and download the default embedding model:

```sh
ollama pull nomic-embed-text
```

In **New run → Memory**, choose **Ollama neural embeddings (local)** as the **Semantic retrieval backend**. Ollama embeds the current observation and candidate memories; memory vectors are cached in the run database. Embedding runs locally and does not use a hosted embedding API. This backend requires the Ollama engine. If Ollama or the model is unavailable, or another local engine is selected, retrieval automatically falls back to TF-IDF so the run can continue.

## Observe and compare runs

The console provides:

- **Habitat and Agents:** the full map, positions, trails, contacts, and agent details.
- **Activity and Chats:** actions, encounters, messages, available model reasoning, and chat transcripts.
- **Workspace and Memory:** shared files, revision history, work items, and per-agent memories.
- **Signals:** send and schedule observer messages, and review delivery and reply status.
- **Run logs:** export JSONL, compare runs, view analysis, or copy a run's setup.

Run state is stored in SQLite at `.terrarium/terrarium.sqlite3` by default. **Export JSONL** includes the observations sent to agents, returned model output, committed actions, and available diagnostics. Reasoning is included only when the model provides it and capture is enabled. **Copy run setup** restores the original lineup, prompts, seed, map, and scheduling; enter hosted API keys again.

For controlled comparisons, reuse a run setup and seed, change one factor at a time, and compare multiple runs. Check the logged observations and opportunities before interpreting a lack of interaction.

## Configuration

Set environment variables in the terminal that starts Terrarium.

| Variable | Default | Purpose |
| --- | --- | --- |
| `TERRARIUM_ENGINE` | `ollama` | Local inference engine: `ollama` or `llama` |
| `TERRARIUM_MODEL` | `qwen3.5:9b` | Default local model ID |
| `TERRARIUM_MODEL_PORT` | `11434` (`ollama`), `8080` (`llama`) | Local inference server port |
| `TERRARIUM_PORT` | `8765` | Observer console port |
| `TERRARIUM_DB` | `.terrarium/terrarium.sqlite3` | SQLite database path |

Terrarium binds to loopback and the console is available only on the same machine.

## Development

Terrarium uses FastAPI and WebSockets for the server and live console updates, SQLite for run state and event logs, and plain HTML, CSS, and JavaScript for the browser interface.

Run the test suite with:

```sh
uv run --python 3.12 pytest -q
```
