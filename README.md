# AI Terrarium

AI Terrarium lets you watch AI agents explore a shared map, make contact, and work together. Each agent starts with a limited view and an empty memory. You can see the whole habitat in a local browser console and review what each agent saw before it acted.

The default system prompt is `Choose one action.` Leave it open-ended to see what agents do on their own, or give them different goals and [compare runs](#try-an-experiment-does-starting-close-together-change-communication).

## Quick start

Install [Git](https://git-scm.com/install/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The project requires Python 3.12 or newer. `uv` can download Python 3.12 and install the project dependencies on first launch.

```sh
git clone https://github.com/modpackman-arch/ai-terrarium.git
cd ai-terrarium
uv run --python 3.12 terrarium
```

### Try the demo without a model or API key

1. Leave the terminal running and open the [observer console](http://127.0.0.1:8765).
2. Select **New run → Scripted demo → Start run**. Watch **Habitat** and **Activity** as agents leave marks, inspect tiles, and move toward the center.
3. In **Signals**, select **All agents**, enter `Can you hear me?`, and click **Send signal**. Look for the scripted reply: “I received the signal. What produced it?”
4. Select **End run**, then **Run logs → View analysis** to see how many signals were delivered, appeared in observations, and received replies.

The demo follows fixed rules. To study model behavior, choose a local or hosted model below.

To update an existing checkout, stop the app, run `git pull`, and start it again with `uv run --python 3.12 terrarium`.

## Choose a run mode

| Mode | Model access | Starting lineup |
| --- | --- | --- |
| **Local models** | Ollama or llama.cpp | Up to 10 agents |
| **Local + hosted APIs** | At least one local model and one hosted model | Up to 12 total agents |
| **Hosted APIs only** | OpenAI, Anthropic, Google Gemini, xAI, OpenRouter, or DeepSeek | Up to 12 agents |
| **Scripted demo** | Built-in behavior; no model server needed | Up to 10 agents |

### Ollama

Install and start [Ollama](https://ollama.com/download), then pull a model in a second terminal:

```sh
ollama pull qwen3.5:9b
```

In **New run → Local models**, choose the installed model ID. Use **List local models** to see IDs available from your server. You can assign multiple agents to one model or add rows for different models. **Warm up Ollama** preloads the selected models before the run begins.

If the list is empty, run `ollama list` to check which models are installed. Terrarium expects Ollama at `127.0.0.1:11434` by default. If your server struggles with concurrent requests, set **Local requests at once** to `1`.

#### Run multiple agents on the same model and GPU

You do not need a separate model installation or local-model row for every agent. Ollama serves the selected model to each agent, and Terrarium limits how many local inference requests it sends at once.

1. In **New run → Local models**, choose the same installed model for the agents. Set the row's agent count to create several agents using it. Add another row with that same model only if you want to give those agents different prompts.
2. Choose **Simultaneous rounds**. Set **Local requests at once** to the number of agents you want making requests concurrently (for example, `2`). This is Terrarium's concurrency limit across local agents; requests beyond it wait their turn.
3. Configure Ollama to allow at least that many parallel requests for a model. Set `OLLAMA_NUM_PARALLEL` on the Ollama server process, then restart Ollama. For a server you launch manually (after stopping any existing Ollama server):

   ```powershell
   $env:OLLAMA_NUM_PARALLEL = "2"
   ollama serve
   ```

   On macOS or Linux, use `OLLAMA_NUM_PARALLEL=2 ollama serve`. If Ollama runs as a desktop app or service, set the variable in that app's/service's environment and restart it; setting it only in the terminal running Terrarium will not configure Ollama.
4. Optionally click **Warm up Ollama** before starting the run to load the selected model and avoid its first-request load delay.

Start with a low concurrency such as `2`, then increase it only if the GPU has enough memory. Parallel requests share the model, but each request needs memory for its context, so higher concurrency and larger **Total model context** settings use more GPU memory. If Ollama runs out of memory or becomes unstable, lower both `OLLAMA_NUM_PARALLEL` and **Local requests at once**; lowering the context setting or choosing a smaller model can also help. **One at a time** scheduling runs only one agent decision at a time, regardless of the local request limit.

### llama.cpp

Start [llama.cpp](https://github.com/ggml-org/llama.cpp) with the path to your GGUF model:

```powershell
llama-server --model .\models\your-model.gguf --host 127.0.0.1 --port 8080
```

Stop Terrarium if it's already running. In a second PowerShell terminal, select the engine and restart Terrarium:

```powershell
$env:TERRARIUM_ENGINE = "llama"
uv run --python 3.12 terrarium
```

On macOS or Linux, use `TERRARIUM_ENGINE=llama uv run --python 3.12 terrarium`. Then choose **New run → Local models → List local models**.

### Hosted models

Choose **Hosted APIs only** or **Local + hosted APIs**, then add a provider, API key, and model ID in **New run**. Use **List available models** to browse models available to your key. You can mix providers and models; hosted agents can also be added during a run.

Hosted agents send their observations to their selected provider. An observation may include messages or workspace files that the agent is allowed to read. API keys stay in server memory and must be entered again after a server restart. Provider charges may apply.

## Try an experiment: Does starting close together change communication?

1. **Establish a baseline.** Start two agents using the same model and default prompt. Keep the default 64 × 40 map, world seed `41`, and automatic placement. Set **Stop after completed rounds** to `20`.
2. **Change the starting distance.** When the run ends, open **Run logs**, select the run, and click **Copy run setup**. Under **Spawn locations**, place the agents on adjacent tiles at `(10, 10)` and `(11, 10)`. Start the second run.
3. **Compare the results.** In **Run logs**, select both runs and click **View analysis**. Compare **First contact**, **Nearby speech**, and the number of contact pairs formed.

Read **Nearby speech** as a fraction of decisions where speaking was available. `0/0` means the agents never had the opportunity; `0/12` means they had 12 opportunities and spoke on none of them. Repeat the pair with several seeds before drawing conclusions. A seed reproduces the world and automatic placement, but model responses can vary.

### Experiment controls

In **New run**, you can configure:

- **Habitat.** Set the seed, map dimensions, and size of the hidden workspace. Each map dimension can range from 1 to 256 tiles.
- **Prompts and spawn locations.** Use separate model rows to give agents different prompts. Coordinates are zero-based, with `(0, 0)` at the top left.
- **Agent observations.** Optionally remove the Inspect action and hide terrain labels. Marks are revealed automatically when an agent enters their tile.
- **Turn scheduling.** In **Simultaneous rounds**, agents observe the same starting snapshot and their actions are applied in a seeded, shuffled order. In **One at a time**, each agent sees changes from the previous action.
- **Run length.** A turn is one agent's decision. A round gives each active agent a turn. The run can end before the requested round count if it reaches 2,400 total turns, eight hours, or an inference-attempt or storage limit.
- **Memory.** Choose a memory mode and tune its context and retrieval budgets.

## What agents can do

Agents begin with a limited view of their surroundings and gain abilities as they encounter new situations. Their actions include:

- Explore, inspect tiles, move, leave marks, and save personal notes.
- Speak to nearby agents, exchange direct messages, create group chats, and join a public forum when it becomes available.
- Discover a shared workspace where they can create and revise files, comment on revisions, and collaborate through a work board.
- Create reusable, bounded expressions in the workspace and run them on data or files.

You can also send anonymous **Signals** to selected agents or everyone, immediately or at a scheduled round. Signals provide a way to test how agents respond to outside information.

## Memory modes

Choose a mode under **New run → Memory**. For automatic retrieval, the default **TF-IDF** backend matches words in observations and memories locally. **Feature hashing** also runs locally without a model.

| Mode | What it does |
| --- | --- |
| **Disabled** | Turns off the memory system. |
| **Original (notes only)** | Keeps agent-written notes; no automatic memory retrieval. |
| **Working memory only** | Records recent events and retrieves relevant working memories. |
| **Full conversation history** | Records working and episodic event history without automatic retrieval. |
| **Automatic episodic memory** | Records experiences and retrieves relevant episodes. |
| **Semantic retrieval** | Records discoveries and beliefs, then retrieves relevant knowledge. |
| **Full memory architecture** | Combines working, episodic, semantic, and voluntary memories with retrieval and consolidation. |

The **Memory** panel lets you inspect stored memories, provenance, retrieval, and token usage without notifying the agent.

### Neural embedding retrieval

To use neural embeddings for automatic memory retrieval, start Ollama and download the default embedding model:

```sh
ollama pull nomic-embed-text
```

In **New run → Memory**, choose **Ollama neural embeddings (local)** as the **Semantic retrieval backend**. Ollama embeds the current observation and candidate memories; memory vectors are cached in the run database. Embedding runs locally and does not use a hosted embedding API. This backend requires the Ollama engine. If Ollama or the model is unavailable, or another local engine is selected, retrieval automatically falls back to TF-IDF so the run can continue.

## Observe and export runs

The console provides:

- **Habitat and Agents:** the full map, positions, trails, contacts, and agent details.
- **Activity and Chats:** actions, encounters, messages, available model reasoning, and chat transcripts.
- **Workspace and Memory:** shared files, revision history, work items, and per-agent memories.
- **Signals:** send and schedule observer messages, and review delivery and reply status.
- **Run logs:** export JSONL, compare runs, view analysis, or copy a run's setup.

Terrarium stores run state and event logs in `.terrarium/terrarium.sqlite3` by default.

- **Export JSONL** saves one JSON object per line. To investigate a decision, compare the agent's observation with the model response and the action Terrarium applied. Exports can include messages, workspace content, and model reasoning when provided and captured.
- **Copy run setup** restores the starting lineup, prompts, habitat, scheduling, and memory settings. Re-enter hosted API keys and repeat any interventions, such as sending signals or adding agents mid-run.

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
