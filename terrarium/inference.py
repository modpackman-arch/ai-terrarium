import json

import httpx

from . import society
from .world import DEFAULT_THINKING_TOKENS, SYSTEM_PROMPT
from .text import PAGE_NUMBER, PAGE_PATTERN
from .memory import DEFAULT_CONTEXT_WINDOW_TOKENS, DEFAULT_RETRIEVAL_TOKEN_BUDGET, estimate_tokens

HOSTED_MODELS = {
    "openai": "gpt-5-mini",
    "anthropic": "claude-sonnet-4-6",
    "gemini": "gemini-3.5-flash-lite",
    "xai": "grok-4.3",
    "openrouter": "openai/gpt-5-mini",
    "deepseek": "deepseek-flash",
}
HOSTED_OUTPUT_LIMIT = 800

DEFAULT_VIEW_BUDGET = DEFAULT_CONTEXT_WINDOW_TOKENS
DEFAULT_MEMORY_RESERVE = DEFAULT_RETRIEVAL_TOKEN_BUDGET


class ContextBudgetError(ValueError):
    """The mandatory prompt/schema cannot fit in the configured model context."""


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def remove_reference(view, action, field, ref):
    refs = view["actions"].get(action, {}).get(field, [])
    if ref in refs:
        refs.remove(ref)
        if not refs:
            del view["actions"][action]
            view.get("action_help", {}).pop(action, None)
            if notices := view.get("new_abilities"):
                notices.pop(action, None)
                if not notices:
                    view.pop("new_abilities", None)


def shorten_society(view):
    """Keep each decision tied to complete, visible terms, even under context pressure."""
    data = view.get("society")
    if not data:
        return False
    for key in ("signs", "library", "agreements", "stores", "proposals"):
        rows = data.get(key)
        if not rows:
            continue
        row = rows.pop(0)
        if not rows:
            del data[key]
        data["partial"] = True
        if key == "signs" and row.get("own"):
            for section in ("actions", "action_help", "new_abilities"):
                view.get(section, {}).pop("remove_sign", None)
        elif key == "library":
            for action in ("read_entry", "remove_entry"):
                remove_reference(view, action, "entry", row["ref"])
        elif key == "agreements":
            remove_reference(view, "end_agreement", "agreement", row["ref"])
        elif key == "stores":
            for material in row["stock"]:
                remove_reference(view, "withdraw", "unit", f"{row['store']}/{material}")
        elif key == "proposals":
            for action in ("accept_proposal", "decline_proposal", "cancel_proposal"):
                remove_reference(view, action, "proposal", row["ref"])
        return True
    if data.pop("reading", None):
        data["partial"] = True
        return True
    return False


def shorten_workspace(view):
    folder = view.get("folder", {})
    for key, field in (("work", "task"), ("revisions", "revision"), ("watched_updates", None),
                       ("data", "data_key")):
        entries = folder.get(key, [])
        if len(entries) > 1:
            removed = entries.pop(0)
            if field:
                for action in list(view["actions"]):
                    remove_reference(view, action, field, removed["key" if key == "data" else "ref"])
            return True
    return False


def shorten_text(view):
    entries = [item for key in ("messages", "signals", "memory") for item in view.get(key, []) if isinstance(item, dict)]
    entries.extend(item.get("context", {}) for item in view.get("signals", []))
    candidates = [(entry, key) for entry in entries for key in ("text", "earlier", "your_reply")
                  if len(entry.get(key, "")) > 32]
    if not candidates:
        return False
    entry, key = max(candidates, key=lambda item: len(item[0][item[1]].encode()))
    entry[key] = entry[key][:len(entry[key]) // 2]
    entry["truncated"] = True
    return True


def model_view(
    view,
    system_prompt=SYSTEM_PROMPT,
    memory_budget=DEFAULT_MEMORY_RESERVE,
    view_budget=None,
    *,
    memory_count=None,
    total_context_tokens=DEFAULT_CONTEXT_WINDOW_TOKENS,
    schema_tokens=None,
    output_tokens=0,
    reasoning_tokens=0,
):
    """Fit an observation into a token-counted model context.

    ``total_context_tokens`` is the model's total context window. Prompt,
    action-schema, reasoning, and output reservations are subtracted before
    fitting the observation. ``memory_budget`` and ``view_budget`` are token
    budgets, not byte counts. The former reserves a portion for recalled
    memories; the latter is an optional additional cap for the observation.
    """
    if schema_tokens is None:
        schema_tokens = estimate_tokens(encode(action_schema(view.get("actions", {}))))
    mandatory_tokens = (
        estimate_tokens(system_prompt)
        + schema_tokens
        + max(0, int(output_tokens))
        + max(0, int(reasoning_tokens))
    )
    available = max(0, int(total_context_tokens) - mandatory_tokens)
    if view_budget is not None:
        available = min(available, max(0, int(view_budget)))
    if available < 1:
        raise ContextBudgetError(
            "System prompt, action schema, and output reservations exceed the model context."
        )

    def view_tokens():
        return estimate_tokens(encode(view))

    def memory_tokens(memories):
        return estimate_tokens(encode(memories)) if memories else 0

    # Include the serialized metadata in the budget. A record that cannot fit
    # even on its own must not crowd out smaller, lower-ranked memories.
    memories = view.get("recalled_memories")
    if isinstance(memories, list):
        limit = min(available, max(0, int(memory_budget)))
        memories[:] = [item for item in memories if memory_tokens([item]) <= limit]
        memories.sort(key=lambda item: item.get("score", 0.0), reverse=True)
        if memory_count is not None:
            del memories[memory_count:]
        while memories and memory_tokens(memories) > limit:
            memories.pop()
        if not memories:
            view.pop("recalled_memories", None)

    optional_lists = (
        "spatial_memory", "memory", "messages", "marks", "receipts", "public_board", "group_links",
        "shared_groups", "group_invitations", "signals", "groups", "inheritance",
    )
    while view_tokens() > available:
        progressed = False
        # Drop older entries from low-priority observation lists before
        # sacrificing the reserved recalled-memory portion.
        for key in optional_lists:
            entries = view.get(key, [])
            if len(entries) > (1 if key in ("signals", "groups", "messages") else 0):
                removed = entries.pop(0)
                if not entries:
                    view.pop(key, None)
                if key in ("marks", "signals"):
                    kind = "answer_mark" if key == "marks" else "answer_signal"
                    if isinstance(removed, dict) and removed.get("ref"):
                        remove_reference(view, kind, "to", removed["ref"])
                elif key == "memory" and view.get("memory_refs"):
                    ref = view["memory_refs"].pop(0)
                    for action in ("edit_note", "forget_note"):
                        remove_reference(view, action, "note", ref)
                    if not view["memory_refs"]:
                        del view["memory_refs"]
                elif key == "messages" and isinstance(removed, dict) and removed.get("ref"):
                    remove_reference(view, "reply_message", "reply_to", removed["ref"])
                progressed = True
                break
        if progressed:
            continue

        # Keep the final message or signal intact ahead of the optional counts.
        if view.pop("turns_on_current_tile", None) is not None:
            continue
        if view.pop("consecutive_waits", None) is not None:
            continue

        # Shorten remaining observation/workspace prose before removing any
        # recalled memory. Each helper reports whether it reduced the view.
        if shorten_text(view) or shorten_workspace(view) or shorten_society(view):
            continue

        memories = view.get("recalled_memories")
        if isinstance(memories, list) and memories:
            # Highest score remains at index 0; discard only the least relevant.
            memories.sort(key=lambda item: item.get("score", 0.0), reverse=True)
            memories.pop()
            if not memories:
                view.pop("recalled_memories", None)
            continue

        # Nothing further can be removed without dropping the action schema.
        # Never return a silently over-budget view.
        break

    if view_tokens() > available:
        raise ContextBudgetError(
            f"Mandatory observation requires {view_tokens()} tokens, but only "
            f"{available} observation tokens remain."
        )
    if refs := view["actions"].get("read_text", {}).get("ref"):
        entries = [item for key in ("memory", "marks", "messages", "signals", "public_board")
                   for item in view.get(key, []) if isinstance(item, dict)]
        entries.extend(post for link in view.get("group_links", []) for post in link["posts"])
        shown = {item.get("ref") or item.get("text_ref") for item in entries}
        for ref in list(refs):
            if ref not in shown:
                remove_reference(view, "read_text", "ref", ref)
        if view.get("text_page", {}).get("ref") not in shown:
            view.pop("text_page", None)
    return view


def action_schema(options):
    variants = []
    for name, fields in options.items():
        properties = {"action": {"const": name}}
        for key, rules in fields.items():
            properties[key] = {"type": "string"}
            if isinstance(rules, list):
                properties[key]["enum"] = rules
            elif rules == PAGE_NUMBER:
                properties[key]["pattern"] = PAGE_PATTERN
            else:
                properties[key]["minLength"] = 1
                if isinstance(rules, int):
                    properties[key]["maxLength"] = rules
        variants.append({
            "type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False,
        })
    return {"anyOf": variants}


class Inference:
    def __init__(self, http, engine, port, model):
        self.http = http
        self.engine = engine
        self.url = f"http://127.0.0.1:{port}"
        self.model = model

    async def available_models(self):
        if self.engine == "ollama":
            route, collection, field = "/api/tags", "models", "name"
        else:
            route, collection, field = "/v1/models", "data", "id"
        response = await self.http.get(self.url + route)
        response.raise_for_status()
        return sorted({entry[field] for entry in response.json()[collection] if isinstance(entry.get(field), str)})

    async def warm(self, model):
        response = await self.http.post(
            self.url + "/api/generate",
            json={"model": model, "stream": False, "keep_alive": "10m", "options": {"num_ctx": 4096}},
            timeout=httpx.Timeout(120, connect=3),
        )
        response.raise_for_status()

    async def embed(self, texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
        """Create local Ollama embeddings. No hosted or external API is used."""
        if self.engine != "ollama":
            raise ValueError("Local neural embeddings require the Ollama engine.")
        response = await self.http.post(
            self.url + "/api/embed",
            json={"model": model, "input": texts},
        )
        response.raise_for_status()
        vectors = response.json().get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ValueError("Ollama returned an invalid embedding response.")
        return vectors

    async def act(self, view, seed, reasoning, model=None, *, system_prompt=SYSTEM_PROMPT,
                  thinking_tokens=DEFAULT_THINKING_TOKENS, context_tokens=DEFAULT_CONTEXT_WINDOW_TOKENS):
        model = model or self.model
        output_limit = thinking_tokens if reasoning else 192
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": encode(view)}]
        schema = action_schema(view["actions"])
        if self.engine == "ollama":
            data = {
                "model": model, "messages": messages, "stream": False, "think": reasoning,
                "format": schema, "keep_alive": "10m",
                "options": {"num_ctx": context_tokens, "num_predict": output_limit, "temperature": 0.8, "seed": seed},
            }
            response = await self.http.post(self.url + "/api/chat", json=data)
            response.raise_for_status()
            data = response.json()
            stats = {"input": data.get("prompt_eval_count"), "output": data.get("eval_count"),
                     "output_limit": output_limit, "finish_reason": data.get("done_reason"),
                     "load_ms": round(data["load_duration"] / 1_000_000) if isinstance(data.get("load_duration"), int) else None}
            message = data["message"]
            return message.get("content") or "", {**stats, **trace(message.get("thinking"), "Model reasoning")}
        data = {
            "model": model, "messages": messages, "stream": False, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": reasoning}, "max_tokens": output_limit,
            "temperature": 0.8, "seed": seed,
            "response_format": {"type": "json_schema", "json_schema": {"name": "action", "schema": schema}},
        }
        response = await self.http.post(self.url + "/v1/chat/completions", json=data)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        choice = data["choices"][0]
        message = choice["message"]
        return message.get("content") or "", {
            "input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens"),
            "output_limit": output_limit, "finish_reason": choice.get("finish_reason"),
            **trace(message.get("reasoning_content"), "Model reasoning"),
        }


def demo_tool_action(folder, options, turn):
    """A small versioning experiment for a demo that starts in the workspace."""
    tools = folder["tool_heads"]
    score = tools.get("score.tool")
    recipe = 'pipe("total.tool", "scale.tool")'
    if turn == 1 and "total.tool" not in tools:
        return {"action": "make_tool", "name": "total.tool", "text": "sum(data)"}
    if turn in (2, 8) and "total.tool" in tools:
        return {"action": "make_tool", "name": "scale.tool", "text": "data * 2" if turn == 2 else "data * 3"}
    if turn in (3, 10) and {"total.tool", "scale.tool"} <= tools.keys():
        return {"action": "make_tool", "name": "score.tool", "text": recipe}
    if turn == 4 and score in options.get("document_tool", {}).get("revision", []):
        return {"action": "document_tool", "revision": score, "text": "Doubles a list's sum. Example [2,3,5] gives 20."}
    if turn == 5:
        return {"action": "store_data", "scope": "shared", "name": "samples", "text": "[2,3,5]"}
    if turn in (6, 9, 11) and score and "shared/samples" in options.get("run_tool_on_data", {}).get("data_key", []):
        return {"action": "run_tool_on_data", "name": "score.tool", "data_key": "shared/samples"}
    if turn == 7 and "save_tool_result" in options:
        return {"action": "save_tool_result", "result": folder["last_tool_result"]["ref"],
                "scope": "private", "name": "baseline"}
    if turn == 12:
        for row in folder.get("revisions", []):
            if row["file"] == "score.tool" and row.get("docs") and row["ref"] != score:
                return {"action": "run_tool_version", "revision": row["ref"], "text": "[2,3,5]"}


def demo_action(view, person, width, height, *, agent=""):
    options = view["actions"]
    answerable = options.get("answer_signal", {}).get("to", [])
    for signal in reversed(person["signals"]):
        if signal["ref"] in answerable and not signal.get("replies"):
            return {"action": "answer_signal", "to": signal["ref"], "text": "I received the signal. What produced it?"}
    if view.get("inheritance") and "remember" in options:
        return {"action": "remember", "text": view["inheritance"][0]["text"]}
    if "leave_legacy" in options and "clear_legacy" not in options:
        x, y = view["location"]
        return {"action": "leave_legacy", "text": f"First stop = ({x}, {y})"}
    if "society" in view:
        if action := society.demo_action(view, person["turns"] + 1, agent):
            return action
    if "tool_heads" in view.get("folder", {}):
        if action := demo_tool_action(view["folder"], options, person["turns"] + 1):
            return action
    if "build" in options:
        return {"action": "build", "structure": options["build"]["structure"][0]}
    if "gather" in options and not view["environment"].get("structure") and person["turns"] % 4 != 3:
        return {"action": "gather", "material": options["gather"]["material"][0]}
    if folder := view.get("folder"):
        name = "survey.txt"
        if name not in folder["files"]:
            return {"action": "write_file", "name": name, "text": "A folder found while exploring the habitat."}
        if not folder.get("result"):
            return {"action": "read_file", "name": name, "page": "1"}
    x, y = person["x"], person["y"]
    center_x, center_y = width // 2, height // 2
    if person["turns"] % 12 == 0:
        return {"action": "mark", "text": "This is the place where I stopped to look around."}
    if "inspect" in options and person["turns"] % 7 == 1:
        return {"action": "inspect"}
    if "answer_mark" in options and person["turns"] % 7 == 2:
        return {"action": "answer_mark", "to": options["answer_mark"]["to"][-1], "text": "I found this mark."}
    if x != center_x:
        return {"action": "move", "direction": "east" if x < center_x else "west"}
    if y != center_y:
        return {"action": "move", "direction": "south" if y < center_y else "north"}
    return {"action": "wait"}


def trace(value, label):
    return {"reasoning": value, "reasoning_label": label} if value else {}


def hosted_schema(options):
    properties = {"action": {"type": "string", "enum": list(options)}}
    for fields in options.values():
        for name in fields:
            properties[name] = {"type": ["string", "null"]}
    return {
        "type": "object", "properties": properties, "required": list(properties),
        "additionalProperties": False,
    }


def provider_connection(provider, key):
    if provider == "anthropic":
        return "https://api.anthropic.com/v1", {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if provider == "gemini":
        return "https://generativelanguage.googleapis.com/v1beta", {"x-goog-api-key": key}
    endpoint = {
        "openai": "https://api.openai.com/v1",
        "xai": "https://api.x.ai/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "deepseek": "https://api.deepseek.com",
    }[provider]
    return endpoint, {"Authorization": f"Bearer {key}"}


async def available_models(http, provider, key):
    endpoint, headers = provider_connection(provider, key)
    if provider != "gemini":
        params = None
        if provider == "anthropic":
            params = {"limit": 1000}
        elif provider == "openrouter":
            params = {"input_modalities": "text", "output_modalities": "text",
                      "endpoints": "/api/v1/chat/completions"}
        response = await http.get(endpoint + "/models", headers=headers, params=params)
        response.raise_for_status()
        models = response.json()["data"]
        if provider == "deepseek":
            models = [item for item in models if all(
                "text" in (item.get(field) or ["text"]) for field in ("input_modalities", "output_modalities")
            )]
        return sorted({item["id"] for item in models if isinstance(item.get("id"), str)})

    names = set()
    params = {"pageSize": 1000}
    seen_tokens = set()
    while True:
        response = await http.get(endpoint + "/models", headers=headers, params=params)
        response.raise_for_status()
        data = response.json()
        names.update(item["name"].removeprefix("models/") for item in data.get("models", [])
                     if isinstance(item.get("name"), str) and "generateContent" in item.get("supportedGenerationMethods", []))
        page_token = data.get("nextPageToken")
        if not page_token or page_token in seen_tokens:
            return sorted(names)
        seen_tokens.add(page_token)
        params["pageToken"] = page_token


async def gemini_action(http, endpoint, headers, model, prompt, schema, reasoning, system_prompt):
    config = {"max_output_tokens": HOSTED_OUTPUT_LIMIT}
    body = {"model": model.removeprefix("models/"), "system_instruction": system_prompt,
            "input": prompt, "store": False, "generation_config": config}
    if schema is not None:
        body["response_format"] = {"type": "text", "mime_type": "application/json", "schema": schema}
        if model.removeprefix("models/").startswith(("gemini-3", "gemini-4")):
            config["thinking_level"] = "low"
        if reasoning:
            config["thinking_summaries"] = "auto"
    response = await http.post(endpoint + "/interactions", headers=headers, json=body)
    response.raise_for_status()
    data = response.json()
    steps = data.get("steps", [])
    raw = "".join(part["text"] for step in steps if step["type"] == "model_output"
                  for part in step.get("content", []) if part["type"] == "text")
    summary = "\n".join(part["text"] for step in steps if step["type"] == "thought"
                        for part in step.get("summary", []) if part["type"] == "text")
    usage = data.get("usage") or {}
    return raw, {"input": usage.get("total_input_tokens"), "output": usage.get("total_output_tokens"),
                 "reasoning_tokens": usage.get("total_thought_tokens"),
                 **trace(summary if reasoning else "", "Provider reasoning summary")}


def prompt_suffix(provider, wire_mode):
    suffix = ""
    if provider and wire_mode != "structured":
        suffix = '\nReturn a JSON object with the selected action under "action" and its fields.'
    if provider == "deepseek" and wire_mode == "chat":
        suffix += '\nJSON shape: {"action":"<selected action>"} plus the listed fields for that action.'
    return suffix


async def hosted_action(http, provider, key, view, reasoning, model=None, wire_mode="structured", *,
                        system_prompt=SYSTEM_PROMPT):
    endpoint, headers = provider_connection(provider, key)
    model = model or HOSTED_MODELS[provider]
    schema = hosted_schema(view["actions"])
    prompt = encode(view) + prompt_suffix(provider, wire_mode)
    if provider == "gemini":
        return await gemini_action(http, endpoint, headers, model, prompt,
                                   schema if wire_mode == "structured" else None, reasoning, system_prompt)
    messages = [{"role": "user", "content": prompt}]
    if provider == "openrouter" or (provider in ("openai", "xai", "deepseek") and wire_mode == "chat"):
        body = {
            "model": model, "messages": [{"role": "system", "content": system_prompt}, *messages],
            ("max_tokens" if provider in ("xai", "deepseek") else "max_completion_tokens"): HOSTED_OUTPUT_LIMIT,
        }
        if provider == "openrouter" and wire_mode == "structured":
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "action", "schema": schema, "strict": True}}
            body["provider"] = {"require_parameters": True}
        if provider == "deepseek":
            body["reasoning_effort"] = "low" if reasoning else "none"
            body["response_format"] = {"type": "json_object"}
        response = await http.post(endpoint + "/chat/completions", headers=headers, json=body)
        response.raise_for_status()
        data = response.json()
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        visible_reasoning = ""
        if reasoning and provider == "deepseek":
            visible_reasoning = message.get("reasoning_content")
        elif reasoning:
            visible_reasoning = message.get("reasoning") or "\n".join(
                (item.get("summary") or item.get("text") or "")
                for item in message.get("reasoning_details") or []
                if item.get("type") in ("reasoning.summary", "reasoning.text")
            )
        return message.get("content") or "", {
            "input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens"),
            **({"reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")}
               if provider == "deepseek" else {}),
            **trace(visible_reasoning, "Provider reasoning"),
        }

    if provider in ("openai", "xai", "deepseek"):
        body = {"model": model, "instructions": system_prompt, "input": prompt,
                "max_output_tokens": HOSTED_OUTPUT_LIMIT}
        if provider == "xai":
            body.pop("instructions")
            body["input"] = [{"role": "system", "content": system_prompt}, *messages]
        if provider == "deepseek":
            body["reasoning"] = {"effort": "low" if reasoning else "none"}
        else:
            body["store"] = False
        if wire_mode == "structured":
            format_config = {"type": "json_schema", "name": "action", "schema": schema}
            if provider != "deepseek":
                format_config["strict"] = True
            body["text"] = {"format": format_config}
            if provider == "openai" and reasoning:
                body["reasoning"] = {"effort": "low", "summary": "auto"}
            elif provider == "xai" and model in {"grok-4.3", "grok-4.5", "grok-4.6", "grok-4.7"}:
                body["reasoning"] = {"effort": "none" if model == "grok-4.3" and not reasoning else "low"}
        response = await http.post(endpoint + "/responses", headers=headers, json=body)
        response.raise_for_status()
        data = response.json()
        output = data["output"]
        usage = data.get("usage") or {}
        raw = "".join(block["text"] for item in output if item["type"] == "message"
                      for block in item["content"] if block["type"] == "output_text")
        if provider == "deepseek":
            thinking = "\n".join(block["text"] for item in output if item["type"] == "reasoning"
                                  for block in item.get("content", []) if block["type"] == "reasoning_text")
            return raw, {
                "input": usage.get("input_tokens"), "output": usage.get("output_tokens"),
                "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
                **trace(thinking if reasoning else "", "Provider reasoning"),
            }
        summary = "\n".join(block["text"] for item in output if item["type"] == "reasoning"
                            for block in item.get("summary", []) if block.get("type") in ("summary_text", "text"))
    else:
        body = {"model": model, "system": system_prompt, "messages": messages, "max_tokens": HOSTED_OUTPUT_LIMIT}
        if wire_mode == "structured":
            body["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
            if reasoning:
                body["thinking"] = {"type": "adaptive", "display": "summarized"}
                body["output_config"]["effort"] = "low"
        response = await http.post(endpoint + "/messages", headers=headers, json=body)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage") or {}
        raw = "".join(block["text"] for block in data["content"] if block["type"] == "text")
        summary = "\n".join(block["thinking"] for block in data["content"] if block["type"] == "thinking")
    return raw, {
        "input": usage.get("input_tokens"), "output": usage.get("output_tokens"),
        **trace(summary if reasoning else "", "Provider reasoning summary"),
    }
