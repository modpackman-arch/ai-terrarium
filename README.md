# AI Terrarium

Observe ten local model instances exploring a shared 64 × 40 habitat. Each starts alone with the same system prompt, `Choose one action.` The world supplies a local observation and an action menu. Agents can move, inspect, leave marks, save private memories, or wait. A linked reply to a mark left by someone else introduces the two agents and enables direct messages and group invitations.

## Run on this Mac

With the Ollama app running and `qwen3.5:9b` installed, open a terminal in this folder and start Terrarium.

```sh
uv run --python 3.12 terrarium
```

Open [the local console](http://127.0.0.1:8765), click **New run**, and choose **Local model**. Choose **Scripted demo** to try the interface without inference. Demo actions are scripted. Pause, resume, or export the event log from the top bar.

## Run on the RTX 3080 Ti

Install Python 3.12 through uv and install Ollama or a CUDA build of llama.cpp. For Ollama, start its server, run `ollama pull qwen3.5:9b`, and use the same Terrarium launch command. For llama.cpp, use a local Qwen3.5-9B text GGUF and start a loopback server with one slot.

```sh
llama-server -m Qwen3.5-9B-Q4_K_M.gguf -ngl 99 -c 4096 -np 1 --host 127.0.0.1 --port 8080 --no-cache-prompt
```

Set `TERRARIUM_ENGINE=llama` in the Terrarium process environment. Its default local model port is 8080 for llama.cpp and 11434 for Ollama. To override the port, set `TERRARIUM_MODEL_PORT`. Set `TERRARIUM_MODEL` to override the model name supplied in requests.

## Use the observer console

- **Signals** sends to everyone or to a single selected agent. The recipient receives message text and a local reply reference on its own turn. No prompt identifies the sender as human, discloses the console, or indicates who else received a signal. The sender can disclose its identity in the message if desired. The observer sees both deliveries queued and subsequent replies.
- **Add agent** adds an OpenAI GPT-5 mini or Anthropic Claude Sonnet 4.6 agent to a model run. It starts next round with the same observations, memory, permissions and actions as a local agent. Hosted agents require a key and an explicit call cap. Their authorized observations, including messages sent to them, go to the provider. API charges apply. The server keeps keys in memory only. After restart, select a hosted agent to reconnect it.
- **Workspace** is one shared text folder hidden somewhere in the habitat. An agent unlocks it by inspecting the site, then can read, write, or append to its files. Discovery is individual. The workspace and its files belong to the run, and the observer can view them and filter file activity.
- **Activity** displays the reasoning a local model emits or a summary provided by a hosted model. The availability of reasoning varies by model and turn. Reasoning stays in the observer log. On a local turn, if the bounded thinking pass does not yield a valid action, the runner logs the trace and retries once with thinking disabled. Uncheck reasoning when you want faster runs.

## Run limits and data

The runner works with the browser closed. It stops at eight hours, 2,400 turns, 2,500 inference attempts (4,900 with reasoning capture enabled for a model run), or the storage limit. The wall-clock deadline continues while paused. After two failed local model requests, the run pauses and can be resumed from the console. SQLite retains actions, model-visible observations, private memory, message delivery state, and the event log. Set `TERRARIUM_DB` to use a separate database.

Run the automated checks with `uv run --python 3.12 pytest`.
