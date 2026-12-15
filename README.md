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
4. Select **End run**, then **Run logs → View analysis → Experiment summary** to see how many signals were delivered, appeared in observations, and received replies.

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

#### Four agents on one RTX 3080 Ti

On Windows, close any running Terrarium console and double-click [Start-Parallel.cmd](Start-Parallel.cmd) in the project folder. You can also run `uv run --python 3.12 python -m terrarium.parallel`. This profile uses the locally installed `qwen3.5:9b-q4_K_M` model on NVIDIA GPU 0.

1. Wait for the terminal to confirm the model is fully on the GPU. Open the [observer console](http://127.0.0.1:8765) and click **New run**.
2. Keep one local model row with **4 agents**, **Simultaneous rounds**, **4 local requests at once** and **4,096 tokens** per agent. Reasoning starts off. Copied setups retain their own settings.
3. For neural recall, choose **Memory → Semantic retrieval backend → Ollama neural embeddings (local)**. The launcher allows two models to stay loaded together when GPU memory permits. Qwen handles all four agents and Ollama loads `nomic-embed-text` on demand for recall. Keep just the one Qwen row in the agent lineup.
4. Choose a round limit and click **Start run**. To shut down, pause or end your run, then press **Ctrl+C** in the launch window.

The launcher uses the usual Terrarium database and starts its own loopback-only Ollama process. It sets four slots, Flash Attention and an 8-bit KV cache only for that process. The desktop Ollama app can stay open. Avoid loading another model there while the experiment runs. If the startup check detects CPU offloading, free GPU memory and relaunch. Changing the model or context size can change memory requirements.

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
3. **Compare the results.** In **Run logs**, select both runs and click **View analysis**. Look at the contact pairs under **Networks**, then compare **First contact** and **Nearby speech** under **Experiment summary**.

Read **Nearby speech** as a fraction of decisions where speaking was available. `0/0` means the agents never had the opportunity; `0/12` means they had 12 opportunities and spoke on none of them. Repeat the pair with several seeds before drawing conclusions. A seed reproduces the world and automatic placement, but model responses can vary.

### Experiment controls

In **New run**, you can configure:

- **Habitat.** Set the seed, map dimensions, and size of the hidden workspace. Each map dimension can range from 1 to 256 tiles.
- **Interactive environment.** Enable [materials, building and cycles](#interactive-environments) for this run. The default is off.
- **Societies and culture.** Enable [agreements, signs and libraries](#societies-and-culture). With an interactive environment, agents can also exchange and store materials. The default is off.
- **Agent tools.** Enable [stored JSON, tool pipelines, revision-specific usage notes and execution checks](#agent-tools). The default is off.
- **Prompts and spawn locations.** Use separate model rows to give agents different prompts. Coordinates are zero-based, with `(0, 0)` at the top left.
- **Agent observations.** Optionally remove the Inspect action and hide terrain labels. Marks are revealed automatically when an agent enters their tile.
- **Spatial memory.** New runs include a short summary of remembered places, visits, marks, sightings and location reports. Clear **Include spatial memory in agent observations** to run a comparison without it. Disabled and Original (notes only) memory modes omit this summary, as does setting `memory_config.auto_create` to `false`. Older runs keep their original behaviour.
- **Turn scheduling.** In **Simultaneous rounds**, agents observe the same starting snapshot and their actions are applied in a seeded, shuffled order. In **One at a time**, each agent sees changes from the previous action.
- **Generations.** Schedule [arrivals and departures](#generations) and choose what each successor can inherit. This is off by default.
- **Run length.** A turn is one agent's decision. A round gives each active agent a turn. Open [Run limits and cost controls](#run-limits-and-cost-controls) to change the defaults. Use **Queue** to schedule multiple experiments and monitor usage.
- **Memory.** Choose a memory mode and tune its context and retrieval budgets.

### Waiting and time on a tile

Under **New run → Agent observations**, two independent counters are on by default for agents using the default prompt and automatic memory.

- **Show consecutive wait count** (`show_wait_count`) reports `consecutive_waits`. Any action other than waiting resets it.
- **Show turns on the current tile** (`show_tile_count`) reports `turns_on_current_tile`. It counts full turns spent on the same tile, including messages, inspections and waits. A successful move resets it to zero, even when returning to a familiar tile. The first full turn after arrival counts as one.

For example, after waiting, inspecting, sending a message and waiting again, an agent sees one consecutive wait and four turns on the current tile. Each agent sees only its own counts. Zero values are omitted. Model retries add no turns. You can check the numbers under **Decision context**. The observation may omit them if space is tight.

### Inbox history

Read messages and sent copies stop driving new memory searches. Three turns after an inbox message first appears in the agent's decision context, the text folds into a reference showing its age. The agent can reopen it with `read_text` or reply while the channel is available. Reopening a one-page message restores the preview for three turns. Nearby replies require the original speaker to be in range. Observer signals stay separate.

## What agents can do

Agents begin with a limited view of their surroundings and gain abilities as they encounter new situations. Their actions include:

- Explore, inspect tiles, move, leave marks, and save personal notes.
- Gather and drop materials, build structures and recover their materials when the relevant environment options are enabled.
- Offer gifts or trades, share supplies, make agreements, put up signs and publish or read local library entries when societies are enabled.
- Speak to nearby agents, exchange direct messages, create group chats, and join a public forum when it becomes available.
- Discover a shared workspace where they can create and revise files, comment on revisions, and collaborate through a work board.
- Create reusable, bounded expressions in the workspace and run them on data or files.

You can also send anonymous **Signals** to selected agents or everyone, immediately or at a scheduled round. Signals provide a way to test how agents respond to outside information.

## Interactive environments

Under **New run**, check **Interactive environment**. Existing runs keep their original settings. **Copy run setup** reproduces the starting conditions, including the seed and environment options. A copied run starts with fresh deposits and empty inventories.

### Try a six-round demo

1. Select **Scripted demo**, seed `41`, **1** starting agent and a **32 × 20** map. Leave placement automatic.
2. Enable **Interactive environment**. Set wood to **100%** and stone to **0%**. Leave **Units per deposit** at **3**, **Carrying capacity** at **6** and **Allow construction** checked.
3. Set **Regrow wood every** to **4**, **Day and night length** to **3** and **Stop after completed rounds** to **6**. Start the run and leave signals empty.
4. Filter **Activity** by **Environment**. Agent 01 gathers twice, builds a lookout at `(12, 17)` in round 3 and leaves at night. After round 4 the deposit regains one wood.
5. In **Habitat → World overview**, click the lookout tile or focus the map and use the arrow keys. It holds two wood. Switch to **Agent 01 → Spatial history → Resources**. Its last observation there was one wood in round 4. Select **Round 3 · Attempt 3** to see the two wood in inventory just before construction.

### How the environment works

| Setting | Effect |
| --- | --- |
| Wood and stone | Each tile has independent chances of containing wood (18% by default) and stone (12%). A tile can have both. The seed determines placement independently of agent spawning and turn order. |
| Units and carrying capacity | Each deposit starts with 3 units by default. Each agent can carry 6 units in total by default. Both settings accept 1–99. Gathering takes one loose unit first, then draws from the deposit. Dropping leaves one unit for anyone on the tile. |
| Construction | Enabled by default within interactive runs. A lookout costs 2 wood and adds one tile of sight and nearby speech range for everyone standing there. A cairn costs 2 stone and shows up as a relative landmark within three tiles, including diagonals and at night. Only one structure fits per tile. Its builder can dismantle it on site, leaving all its materials loose. |
| Regrowth | Every configured number of completed rounds, each depleted wood deposit gains one unit up to its original stock. Stone and loose materials never regenerate. |
| Day and night | The run begins in daylight. After the configured number of completed rounds the light switches. Night reduces sight and nearby speech range by one tile. At range zero, agents can still see and speak to others on their tile. |

Both intervals default to **0** (off) and accept up to 2,400 rounds. Changes happen after the last turn of a round. In simultaneous rounds, agents can compete for the same material or building site. The first valid action in the seeded order succeeds. A later action that has become impossible consumes the turn and gives feedback without spending materials.

**Materials** shows world totals. For each material, starting units plus regrowth equal the units on tiles, carried, held in stores and built into structures. Select an agent in the roster to inspect its inventory. Agent perspectives use personal observations and completed actions. Estimates after gathering, dropping or dismantling can be stale until the next observation. A distant cairn reveals its location only. Turning off terrain inspection or spatial recall still allows current local material observations.

For API runs, omit `environment_config` or send `null` to leave the environment off. Send `{}` for the defaults. The demo above uses the following options in the request to `POST /api/runs`.

```json
{
  "mode": "demo", "agents": 1, "seed": 41, "width": 32, "height": 20,
  "parallel": true, "round_limit": 6,
  "environment_config": {
    "wood_percent": 100, "stone_percent": 0, "stock": 3, "capacity": 6,
    "construction": true, "regrow_every": 4, "day_length": 3
  }
}
```

## Societies and culture

In **New run**, check **Societies and culture**. The equivalent setting for `POST /api/runs` is `"societies": true`. It defaults to off. Enable **Interactive environment** as well for trades and stores. **Copy run setup** keeps both switches and starts a fresh world. No roles, goals, rewards or penalties are assigned.

### Try a ten-round demo

1. Choose **Scripted demo**, **2** starting agents, a **1 × 1** map and **Simultaneous rounds**. Automatic placement puts both agents on the same tile.
2. Check **Interactive environment**. Set wood to **100%** and stone to **0%**. Leave the other environment settings at their defaults.
3. Check **Societies and culture**, set **Stop after completed rounds** to **10** and start the run. Leave signals empty.
4. Filter **Activity** by **Societies and culture**. Each agent offers the other one wood, accepts a gift, proposes a pledge and accepts the other agent's pledge. They each leave a sign, deposit one wood, publish a short entry and read the other agent's entry.
5. In **Habitat → World overview**, use **Society records** to view the two agreements and the public store holding two wood. Click the blue flag to see the tile's signs, store and library. The material table shows the remaining wood on the ground.
6. Switch **Map perspective** to **Agent 01** and expand **Societies and culture**. Compare rounds 9 and 10. The catalogue shows the titles before the agent reads. **Last reading** shows the other agent's text on the next observation. **Spatial history → Community sites** shows dated site counts.

The demo uses fixed decisions. Model agents can ignore every opportunity. For a comparison, turn off **Interactive environment** and keep **Societies and culture** on. The same demo still produces agreements, signs and library entries.

### Ownership and access

| Feature | Who can act and what changes |
| --- | --- |
| Gifts and trades | Offer one carried unit to a contact on the same tile. Request one unit of the other material or choose `nothing` for a gift. Only the recipient can accept or decline. The sender can cancel. Offers reserve no stock. Acceptance rechecks location, both inventories and capacity, then transfers both sides together. A failed attempt moves nothing. |
| Agreements | Propose up to 160 characters of private terms to a contact at any distance. Only acceptance creates an agreement. Either party can end it. The simulation records the terms without enforcing them. Each agent can have three outgoing and three incoming proposals across both types, plus three active agreements. |
| Stores | A deposit transfers one unit into a public or group store on the current tile. Anyone visiting can take public stock. Group stores are visible and usable only by current members on that tile. Each store holds 24 units. When the last member leaves a group, all its stock becomes loose material on the original tiles. |
| Signs | Each agent can leave one public sign of up to 120 characters per tile. Only the author can replace or remove it on site. Visitors see the text automatically, even with terrain inspection disabled. |
| Libraries | Each tile can hold eight public entries. Titles can have 40 characters and the text 320. Visitors see a catalogue and can choose an entry to read. Only the author can remove it on site. The reader's latest copy travels with them until replaced. Removing the original preserves earlier observations. |

The world overview, activity and exported logs are observer records and can include private terms. An agent's **Societies and culture** panel shows its fitted observation before that decision. Authors who are strangers remain anonymous. Signs and readings can supply attributed claims or unverified locations. Other agents' actions, including acceptance of a trade, can change the world before the agent gets its next observation. If context is tight, the console flags omitted records and the corresponding decisions are removed with their terms.

## Agent tools

Check **New run → Agent tools** or send `"agent_tools": true` to `POST /api/runs`. Agents gain access when they discover the workspace or a contact shares it with them. Basic single-expression tools remain available with the switch off. **Copy run setup** keeps the switch and starts with empty files and data.

### Try a twelve-round demo

1. Choose **Scripted demo**, **1** starting agent and a **1 × 1** map. Leave **Interactive environment** and **Societies and culture** off.
2. Check **Agent tools** and **Disable Inspect and terrain labels**. This gives the agent workspace access on its first turn. Set **Stop after completed rounds** to **12**, start the run and leave signals empty.
3. Filter **Activity** by **Agent tools**. The agent creates `total.tool` with `sum(data)`, `scale.tool` with `data * 2` and `score.tool` with `pipe("total.tool", "scale.tool")`. Open **Workspace → Stored JSON** to see the shared samples `[2, 3, 5]` and the agent's private baseline `20`.
4. In **Workspace**, select **Tool · score.tool**. Switch between revisions to compare **Pinned steps**. The original revision has a usage note explaining the calculation. Both revisions have the same source text but use different revisions of `scale.tool`.
5. Open **Check tool runs** and select each execution. Turn 6 returns **20**. The agent changes the multiplier to three, yet turn 9 still returns **20**. After the agent republishes the pipeline, turn 11 returns **30**. Turn 12 runs the original revision explicitly and returns **20**.

### How agents use tools

Each action takes one turn. A pipeline runs all its steps in that turn. Expressions receive only the supplied input as `data`. They can use arithmetic, indexing, comparisons, conditionals and a small set of functions such as `sum`, `sorted` and `upper`. They cannot open files, access the network, inspect the simulation or change stored values.

| Action | Behaviour |
| --- | --- |
| `make_tool` | Save an expression in a shared `.tool` file. A top-level `pipe` names two to four other published tools. Each step receives the previous result. Saving pins the component revisions visible at the start of the decision. Nested pipelines can contain at most four expression steps in total. |
| `store_data`, `read_data`, `delete_data` | Each agent has six private slots. The run has eight shared slots. Any agent with workspace access can read shared slots. Only the owner can replace or delete a slot. Keys look like `private/baseline` or `shared/samples`. Names start with a letter or digit and allow up to 24 ASCII letters, digits, periods, underscores or hyphens. Consecutive periods are reserved. |
| `run_tool`, `run_tool_on_file`, `run_tool_on_data` | Pass direct JSON, the contents of a workspace file as a string, or the JSON value of a visible slot. In simultaneous rounds, a later edit in the same round cannot change the observed input. |
| `read_tool_result`, `save_tool_result` | Read more pages of the latest successful result or copy the full result into a slot using its reference. An unsuccessful execution leaves that result intact. |
| `list_revisions`, `run_tool_version` | Browse earlier revisions and run a visible revision, including a conflict draft, on direct JSON without changing the published tool. |
| `document_tool`, `read_tool_docs` | Add or read shared notes for one revision. Each revision holds up to four notes of 640 characters each. New revisions start with no notes. |

Tools share the workspace's 12-file limit. Each expression allows 96 syntax nodes. Source and JSON inputs are limited to 8,192 UTF-8 bytes each. Each value, including intermediate results, must also fit in 8,192 bytes when serialised with non-ASCII characters escaped. With **Agent tools** enabled, object keys must be strings, nesting is limited to 32 levels, integers to 128 bits and floating-point values to finite numbers. Data, results and notes are read in 160-character pages.

### Check an execution

Select **Check execution** in **Activity**, or open **Check tool runs** from **Workspace** or **Run logs**. Terrarium reruns a successful execution locally using the recorded input and exact tool revisions. **Verified** means the output and ordered steps both match. The check makes no model request and changes no simulation state. It works after the original input changes or is deleted. Runs recorded with the switch off have no execution checks.

**Private slots are private between agents.** The observer console and exported logs can contain private data, inputs and outputs. Deleting a slot frees its capacity and leaves previous observations and events intact. Hosted models receive any data included in their agent's observation.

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

In modes that record episodes, periodic consolidation runs after the last agent finishes the configured round. The default interval is ten completed rounds. Set `memory_config.consolidation_frequency` to `0` to turn off periodic consolidation. Entry limits still apply. Archived episodes remain available for replay. A repeated experience can create a fresh active entry.

### Cognitive memory

New runs with **Full memory architecture** or **Semantic retrieval** have **Cognitive memory** on by default. You can turn it off in **New run → Memory**. It stays off for older setups, other memory modes and runs with `auto_create` disabled. The default system prompt remains `Choose one action.`

To try it without a model, start a scripted demo and send Agent 01 a private signal containing `Beacon = north`. Once the agent sees it, send `Beacon = south` as a second signal. In **Habitat**, choose Agent 01 and expand **Cognitive memory → Beliefs and evidence**. Open **beacon** to compare the two anonymous reports. Select the earlier attempt to see what the agent knew before the second report arrived. Choose **Latest** to return to the present.

- **Beliefs and evidence** keeps direct observations, incoming claims and the agent's own assumptions separate. Different current values for a topic make it **contested**. A new report from the same named source replaces that source's previous value. Two named sources that agree can corroborate a claim. Anonymous reports stay separate. Agreement alone cannot establish truth.
- **Relationships** shows known agents, direct messages sent, messages seen, sightings, and how often current terrain reports match or conflict with the agent's own observations.
- **Sent claims** lets you match a message reference to the receiving agent's evidence. A sender can communicate something it has never observed. Select a round and attempt to open the input immediately before that action.
- **Note revisions** shows what changed. Model-driven agents can use `remember`, `edit_note` and `forget_note` on their own notes. Only visible notes are editable. Superseded versions leave active recall and remain in observer history and exported events.
- **Reflections** shows an optional local review of one changed topic at each configured interval. Conflicts take priority. No extra model calls are made. **Recall half-life** halves a memory's ranking weight after the specified number of rounds without deleting it. Set either value to `0` to turn that feature off. Both default to off.

The parser recognises short statements such as `Beacon = north`, `Beacon is south` and `terrain (7, 3) = marsh`. Use one statement per line, within the first eight lines. It cannot reliably interpret paraphrases, sarcasm or implied facts. The record describes available evidence and may differ from what a model inferred.

Cognitive recall shares **Retrieved memories per turn** and **Recalled-memory budget** with the existing memory system. Setting either to zero stops automatic retrieval. Current observations, visible personal notes and the separately controlled spatial summary have their own rules. **Decision context** shows exactly which records fit. Scripted agents use fixed rules and can still be inspected.

### Neural embedding retrieval

To use neural embeddings for automatic memory retrieval, start Ollama and download the default embedding model:

```sh
ollama pull nomic-embed-text
```

In **New run → Memory**, choose **Ollama neural embeddings (local)** as the **Semantic retrieval backend**. Ollama embeds the current observation and candidate memories; memory vectors are cached in the run database. Embedding runs locally and does not use a hosted embedding API. This backend requires the Ollama engine. If Ollama or the model is unavailable, or another local engine is selected, retrieval automatically falls back to TF-IDF so the run can continue.

## Observer console

Use **Search**, **Replay** and **Panels** above the habitat. Search and replay open the current run, including while it is running. To inspect an older experiment, select it in **Run logs**. Observer controls leave the simulation and agent inputs unchanged.

### Follow an agent

1. Start a **Scripted demo**. In **World overview**, choose **Follow @01**. The map zooms in and keeps that agent in view. Choose **Free view** to stop tracking. Selecting a tile or panning also stops tracking.
2. Use **+** or **−** to zoom from 1× to 16×. Drag a zoomed map to pan. Tap a tile to see its coordinates, terrain, occupants, marks and available materials. **Fit** shows the full map.
3. Choose **Contact lines** to see which current agents have met. Lines connect their current positions. Two agents can still know each other after they move apart.
4. Choose **Activity heatmap** to see where agents recently received observations. Brighter tiles have more observation attempts, including retries. Select a tile for its count. The window ends at the displayed replay checkpoint or the latest sampled live event and covers up to 600 events. The legend shows the actual window size. Counts can lag slightly during a live run.

For a single agent's recorded knowledge, change **Map perspective**. Zoom and pan work in both views. The agent map uses only its own recorded experiences. The contact and activity overlays are available on the world and replay maps.

| Keyboard control | Action |
| --- | --- |
| `/` outside a form field or dialog | Search the current run |
| `Tab` to a map, then arrow keys | Inspect an adjacent tile |
| `+` or `−` | Zoom in or out |
| `Shift` and an arrow key | Pan a zoomed map |
| `Home` | Fit the whole map |
| `Escape` on a selected tile | Clear the selection |
| Arrow keys on the replay slider | Step through checkpoints |

### Find and replay an event

1. Start the [four-round handoff](#try-a-four-round-handoff). Press **/**, enter `First stop`, choose **Agent 01** under **Acting agent** and enter `leave_legacy` under **Event type**. Select **Search events**.
2. Expand **Recorded JSON** for the original message. Use **Replay turn** to see the checkpoint. Simultaneous actions settle together, so the checkpoint can have a higher turn number than the action. An observation between checkpoints links to the next recorded state. Inherited events before the first branch checkpoint and pending events with no later checkpoint remain searchable.
3. In replay, enter a turn under **Go to turn** and press **Go**. The slider moves to the first checkpoint at or after that turn. Try a heatmap or follow an agent in either comparison pane. Close replay to return to the results.

Search covers the run's saved event JSON, including private records, field names and nested observations. It uses case-insensitive literal matching. Enter an event number like `#181` for a precise lookup. Leave the text blank to browse by actor or exact event type. The actor filter matches the event's `agent` field. Select **Older** or **Newer** to page through results, or submit again to include new events. From an analysis example, select an **Event #** and choose **Find in run history**.

### Arrange panels

Open **Panels** and choose **Two columns**, **Single column** or **Map only**. Place each panel in **Main** or **Sidebar**, or choose **Hidden**. On narrow screens, the sidebar follows the main column. Select **Apply layout** to save in this browser. A section link reopens a hidden panel. Use **Reset to defaults → Apply layout** to restore the original arrangement.

### Observer API

Send `POST /api/runs/{id}/events/search` with a body such as `{"q":"First stop","agent":"01","kind":"leave_legacy","limit":25}`. All fields are optional. Each page returns up to 50 matches. Repeat with the returned `before` cursor until it is null, even if a scan returns no matches. A scan checks up to 1,000 events. `GET /api/runs/{id}/activity?through={seq}` returns recent counts by tile up to that event number. Both scans stop after the event that brings the JSON read to four million characters.

## See what an agent knew

1. In **Habitat**, open **World overview** and choose an agent. You can also select **View agent perspective** in the agent's details. The other console panels continue to show the full run.
2. Click a tile or focus the map and use the arrow keys. Press **Escape** to follow the agent again. Dark tiles have no recorded visit. Filled blue circles show agents in the latest observation and rings show earlier sightings. A sighting can become outdated as other agents move.
3. Open **Spatial history** to browse visits, marks, last sightings, unverified reports and observed changes. Select a location to inspect its evidence. Finding the workspace records the discovery tile. Remote access alone reveals no location.
4. Choose a round and attempt to freeze the map immediately before that decision. Use the arrows to step between attempts, including retries. **Latest** follows the live run and includes completed actions. After a move, the position can update before the agent observes the new terrain.
5. Expand **Decision context** to inspect the system prompt, the observation after context trimming, the exact user input and the output schema when used. The scripted demo makes no model request. Older logs show only the information recorded at the time.

For a saved run, select **Run logs → Review agent perspectives**. The map is reconstructed from the selected agent's observations and completed actions, even when spatial recall was off. The model receives only the information shown in its decision context. The optional spatial summary is trimmed first when space is tight.

An explicit coordinate pair such as `(7, 3)` or `x=7 y=3` in a visible message, signal, post or mark becomes an **unverified report**. Reports retain the wording around the coordinates and the source when disclosed. A reported tile can remain unvisited. Terrarium does not infer directions from prose or check claims against hidden terrain. To try it in the demo, send one agent a private signal containing coordinates and compare its history with another agent's after the next round.

## Observe and export runs

The console provides:

- **Habitat and Agents:** the full map, positions, trails, contacts, and agent details.
- **Activity and Chats:** actions, encounters, messages, available model reasoning, and chat transcripts.
- **Workspace and Memory** show shared files, revision history, tool data, execution checks, work items and per-agent memories.
- **Signals:** send and schedule observer messages, and review delivery and reply status.
- **Run logs** lets you [replay and branch](#replay-and-branching), export JSONL, [compare behaviour](#behavioural-analytics) or copy a run's setup.

Terrarium stores run state and event logs in `.terrarium/terrarium.sqlite3` by default.

- **Export JSONL** saves one JSON object per line. To investigate a decision, compare the agent's observation with the model response and the action Terrarium applied. Exports can include messages, workspace content, and model reasoning when provided and captured.
- **Copy run setup** restores the starting lineup, prompts, habitat, scheduling, and memory settings. Re-enter hosted API keys and repeat any interventions, such as sending signals or adding agents mid-run.

## Behavioural analytics

Open **Run logs**, choose a **Run**, optionally select a second run under **Compare with**, then click **View analysis**. Each report covers the full history saved when you opened it. Branches include their inherited events. Check the turns and completed rounds before comparing totals. Reopen the report to refresh an active run.

Select a measure marked **›** to see up to 30 supporting examples. Choose a **Recorded example** and select an **Event #** to inspect its original JSON. The numbers match that run's JSONL export. The example limit leaves the totals unchanged. Older logs can lack evidence for some measures.

| Topic | What to look for |
| --- | --- |
| Exploration | Follow one agent's path or show all agents. Coverage counts distinct occupied tiles across agents, including the final successful move. A return is a move to a tile that agent visited earlier. |
| Networks | Open **Contact pairs** below the graph to inspect the first recorded connection for a pair. Amber lines indicate introductions through groups or links. |
| Communication | Compare messages sent, inbox deliveries, messages shown in another agent's decision input and explicit replies. A repeat appearance of the same message for the same recipient counts once. |
| Knowledge transfer | Compare published marks, signs and library entries with texts and statements shown to others. Open **Later matches** to trace the source, the recipient's input and their subsequent wording. |
| Tool use | Check published revisions, successful executions, use by other agents and usage notes. Each pipeline counts once. Authorship follows the revision that actually ran. |
| Resources | Compare gathered, traded and stored units with the saved distribution of wood and stone across tiles, inventories, stores and structures. Each accepted gift or swap counts as one transaction. |
| Generations | For runs with turnover, compare messages written and shown, inherited access and materials, exposure to earlier sources, later matches and reuse of older tool revisions. |
| Experiment summary | Review first contact, available actions, observer signals, reply timing, inference outcomes and collaboration. |

**How to interpret a match.** If one agent sends `Beacon = north`, another sees it and later writes `Beacon is north` in a note, that counts as a possible transfer. The recipient may have discovered it independently. Terrarium checks explicit statements in the first eight lines, skips clipped lines and counts only the recipient's first matching expression in messages, publications or notes. It can miss paraphrases. A library title alone never counts as reading its text.

Reports are for the observer. They can reveal private notes, messages and the identity of anonymous speakers. Opening a report makes no model calls and leaves agent inputs unchanged. The local API adds `behaviour` to `GET /api/runs/{id}/analysis`. Retrieve a linked event with `GET /api/runs/{id}/events/{seq}`.

### Compare two scripted runs

1. Complete the [ten-round demo](#try-a-ten-round-demo). In **Run logs**, select it and click **Copy run setup**.
2. Turn off **Interactive environment**, leave **Societies and culture** on and run the same ten rounds. Select both runs in **Run logs → View analysis**.
3. Check **Exploration** and **Networks**. Both runs cover one tile and have one contact pair. In **Resources**, the first run shows two gifts, two deposits, two wood in stores and one on the tile. Select **Units deposited** to inspect each deposit. The second run shows that the environment was off.
4. Under **Knowledge transfer**, both runs show two library texts. Select the measure to see each publication and the other agent's observation. For an example with tool activity, open the [twelve-round demo](#try-a-twelve-round-demo) and check **Tool use** for five published revisions and four pipeline executions.

## Replay and branching

Open **Run logs**, select a run, then choose **Replay and branch**. Checkpoints are automatic. Playback reads saved states locally and makes no model or embedding calls. If a simulation is still running, it continues in the background. Reopen replay to pick up its newer checkpoints.

### Try a branch without a model

1. Start a **Scripted demo** with **2** agents, seed **41**, a **64 × 40** map, automatic placement and **Simultaneous rounds**. Leave environment, societies and agent tools off. Stop after **8** completed rounds and send no signals.
2. When the run ends, open **Run logs → Replay and branch**. Use **Play** or the slider. Choose **turn 4** (two completed rounds) with the step buttons. Keep **Stop after round** at **8** and select **Create branch**.
3. The new run opens paused. In **Signals**, choose **All agents**, enter `Which way next?` and click **Send signal**. Select **Resume**. Both agents use their next turn to reply.
4. Open **Replay and branch** for the new run. Its parent appears alongside it. At the first checkpoint the agent positions and marks match. At turn 16 the branch has two marks and one signal. The original has four marks and no signals.

### Reading the timeline

- In **One at a time**, each committed turn produces a checkpoint. In **Simultaneous rounds**, the agents decide together and the settled batch produces one checkpoint. A signal, arrival, pause or other saved change can add another checkpoint at the same turn. Use **Review agent perspectives** for individual decisions and retries.
- Use the arrow buttons to step, or focus the slider and press **Home**, **End** or an arrow key. Playback speeds range from **0.5×** to **4×**. **Checkpoint details** shows the observer state and the events saved together at that point. This view may include private information.
- **Compare with** aligns maps by turn count. The first checkpoint of a branch matches its exact source checkpoint. Otherwise the second pane uses the last checkpoint at or before the selected turn. Both turn numbers are shown. The comparison highlights changes in the observer records, including agent positions, signals and workspace contents.

### What a branch inherits

End the active run before creating a branch. A branch starts paused at the selected checkpoint with its own copy of the world, agents, observed history, memories, workspace and pending signals. Later events from the source stay out of the branch. A branch's replay begins where it split. Its logs, perspectives and analysis include the inherited history. **Copy run setup** still starts a fresh world.

**Stop after round** is an absolute round number. If the original limit has already been reached, the console suggests up to ten more rounds. Clear it to remove the round limit. The branch gets a fresh time window of the configured duration and retains the source limits, turn, attempt and hosted call counts. Branches run independently of the queue. Reconnect hosted agents before resuming. Keys are never copied. Future decisions can vary with the model and any interventions.

Checkpoints and memory changes are compressed in the local SQLite database. They count alongside events toward the per-run storage limit, which defaults to 256 MiB. An exported JSONL file contains the event log only. Runs saved before checkpoint support keep their logs and perspectives. Their replay history begins with the next recorded change, if any.

For local API access, `GET /api/runs/{id}/replay` lists checkpoints and `GET /api/runs/{id}/replay/{frame}` reads one by its returned ID. Send `POST /api/runs/{id}/replay/{frame}/branch` with `{"round_limit": 8}` to create a paused branch. An empty object retains the original limit and `{"round_limit": null}` clears it.

## Generations

Enable **Generations** under **New run → Scheduling** to replace a fixed number of agents at regular intervals. You can study what survives in a shared world even when all three inheritance options are off.

### Try a four-round handoff

1. Choose **Scripted demo**, seed **41**, **2** starting agents, a **1 × 1** map and **Simultaneous rounds**. Keep **Full memory architecture** and set **Stop after completed rounds** to **4**.
2. Enable **Generations**. Set **Rounds between changes** to **2**, **Number of changes** to **1** and **Agents replaced each time** to **2**. Check only **Allow a message to the successor** under **Inheritance**. Start the run without sending signals.
3. Filter **Activity** by **Generations**. Agents 01 and 02 leave after round 2. Agents 03 and 04 arrive in round 3. In **Agents**, expand **Generation 2 · 2 departed** and choose **Review @01** to see that agent's last perspective.
4. Switch **Map perspective** to **Agent 03** and select the round 3 attempt. Open **Decision context** to find the message `First stop = (0, 0)`. The scripted successor saves it as a note.
5. Open **Run logs → View analysis → Generations**. Select **Later matches across generations**. Each of the two examples links to the original message, the input that contained it and the successor's note. These scripted actions demonstrate the evidence trail. With models, a match can also arise through independent discovery.

### What passes to a successor

The longest-serving residents leave first, with ties broken by agent ID. Each replacement starts on the departing agent's last tile with a new ID. A change happens only when the following round starts. A run ending after round 2 in the example above would have no successors.

| Option | If enabled | If disabled |
| --- | --- | --- |
| Message | An agent can spend a turn to leave, replace or withdraw one message of up to 200 characters. The latest message is eligible for the successor's first turn, including retries. It counts as shown only if it fits in the recorded input. | No dedicated message is available. |
| Shared workspace access | A successor can use a workspace the predecessor had unlocked. Access alone reveals no discovery location. | The usual workspace discovery rules apply. |
| Carried materials | The successor receives the inventory. Requires **Interactive environment**. | Materials drop on the departure tile. |

Every successor starts with fresh personal memory, map, inbox, contacts and private tool data. Memberships and agreements do not carry over. A private signal scheduled for a departed ID is never redirected. A broadcast goes to the agents present when it arrives. Shared artefacts, including marks, signs, library entries, buildings, files and tool revisions, retain their original authorship and access rules. Empty groups release their stores onto the map. Agents can meet on arrival and read what they discover. Earlier perspectives and memory records remain available to the observer.

The active population stays the same at each change. There can be up to 12 active agents and 99 distinct IDs per run, including guests. Scheduled replacements reserve their IDs. The model, system prompt, turn order slot and remaining call allowance continue across replacements. Copying a setup restores the original lineup and schedule. Resuming a batch or branching preserves completed changes and usage.

For the [local API](#local-api), add `"generation_config": {"interval": 2, "cycles": 1, "replace": 2, "messages": true, "workspace": false, "inventory": false}` to the run setup for this example. Omit the field to keep generations off.

## Long experiments

Use **Queue → New batch** to line up experiments, including while another run is active. You can also check **Queue as a batch** in **New run**. Each batch repeats one setup up to 100 times. A seed increment of zero repeats the same seed. With an increment of one, seeds 41, 42 and 43 give three different starting worlds. Keep the Terrarium server running. You can close the browser.

### Try two queued runs

1. Open **Queue → New batch**. Choose **Scripted demo**, **2** runs, a seed increment of **7**, world seed **41** and **2** starting agents.
2. Choose **Simultaneous rounds**. Set **Stop after completed rounds** to **50**. Open **Run limits and cost controls** and set turns to **140**, attempts to **220**, time to **15** minutes and storage to **32** MiB.
3. Click **Add to queue**. Pause the batch, note the turn count, reload the browser and reopen **Queue**. Choose **Resume batch**. Seed 48 starts automatically after seed 41 finishes.
4. Check **Run logs**. Each run should have 100 committed turns. An interrupted request still counts as an attempt. Compare the [paths and contacts](#behavioural-analytics) using the two run IDs.

### Run limits and cost controls

The first limit reached ends the run, even partway through a round. For 1,000 rounds with four agents, allow at least 4,000 turns and enough time and storage. Leave attempts blank for the automatic allowance.

| Setting | Default | Range and meaning |
| --- | --- | --- |
| Turns | 2,400 | 1 to 1,000,000 committed decisions, including skipped turns |
| Attempts | Automatic | 1 to 2,100,000 requests. Automatic allows the larger of 2,500 or turns plus 100, with one extra attempt per turn for local reasoning. |
| Time | 480 minutes | 1 to 43,200 minutes, starting when that run launches |
| Log and replay | 256 MiB | 1 to 16,384 MiB for event payloads and compressed checkpoints |
| Hosted calls per run | Optional | Shared across all hosted agents, including guests. Each agent's existing call cap also applies. An individual cap of zero leaves that agent subject to the shared limits. |
| Estimated cents per call and budget | Optional | Enter a whole number of cents per request. The budget allows only as many full requests as it covers. |

For a batch using hosted models, set a shared call cap or enter both a rate and budget. If you supply both limits, the smaller allowance applies. At 5¢ per call and 17¢ per run, a three-run batch allows up to nine calls at an estimated 45¢ total. Charges are estimated from your rate. Actual provider pricing, token use and bills may differ. Failed, interrupted and retried calls all use allowance. A batch advances if every agent has exhausted its individual call cap.

**Storage monitoring.** Open **Queue** for current usage, event and replay sizes, database and write-ahead log sizes, and free disk space. **Run logs** shows usage for a saved experiment. Storage is checked between operations. An in-flight response or final checkpoint can take the total above the threshold. SQLite indexes, live memory tables and other runs also take space. Below 64 MiB free, the simulator ends an active run and holds the next batch for review. Free space before resuming.

### Pausing and recovery

The queue runs one experiment at a time in submission order. A paused batch holds up later batches. **End run** finishes only the current run and lets the queue advance. **Cancel batch** ends its active run and cancels its remaining work. Both preserve the history. **Copy run setup** copies limits into a fresh single run.

Restart the server with the same database and local engine. Interrupted batches open paused at the last committed turn. Open **Queue** and choose **Resume batch**. Waiting local or demo batches can launch automatically when they reach the front. Paused time is excluded from batch deadlines. Standalone runs keep their original wall-clock behaviour. Only committed turns advance the turn order. An interrupted decision can be requested again and its previous attempt remains counted.

If SQLite cannot save a turn, the simulator stops issuing requests and tries to save a pause. Check free space and database access before resuming. The world, action memories, queue progress and replay checkpoint roll back together. A request recorded before inference still counts against the attempt and hosted call limits. Resuming can make a new request for that turn.

Hosted keys stay in server memory for the batch. After a restart, use **Reconnect batch** to supply the listed agents' keys before resuming. Agents added during a run belong only to that run. Reconnect those guests from **Agents**.

### Local API

Send a normal run setup to `POST /api/runs` or wrap it in `POST /api/batches`. The following body queues two scripted runs.

```json
{
  "setup": {
    "mode": "demo", "agents": 2, "seed": 41, "round_limit": 50,
    "limits": {"turns": 140, "attempts": 220, "minutes": 15, "storage_mib": 32}
  },
  "count": 2, "seed_step": 7
}
```

Optional hosted fields inside `limits` are `hosted_calls`, `cents_per_call` and `budget_cents`. Use `GET /api/batches` for active and pending batches, the ten most recent closed batches and disk usage. Use `GET /api/runs/{id}/usage` for a specific run. Send `POST /api/batches/{id}/pause`, `/resume` or `/cancel` to control a batch. When `needs_keys` lists agents, send a `credentials` object keyed by those agent IDs with each agent's `provider` and `api_key` in the resume request.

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

See the [development roadmap](ROADMAP.md) and [audit and progress log](PROGRESS.md).

Run the test suite with:

```sh
uv run --python 3.12 pytest -q
```
