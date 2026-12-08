import json

from .world import SYSTEM_PROMPT

HOSTED_MODELS = {"openai": "gpt-5-mini", "anthropic": "claude-sonnet-4-6"}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def model_view(view):
    # Leave space for the template and completion, including for Unicode text.
    while len(encode(view).encode()) > 3520:
        for key in ("memory", "messages", "marks", "signals", "groups"):
            entries = view.get(key, [])
            if len(entries) > (1 if key in ("signals", "groups") else 0):
                removed = entries.pop(0)
                if not entries:
                    del view[key]
                if key in ("marks", "signals"):
                    kind = "answer_mark" if key == "marks" else "answer_signal"
                    refs = view["actions"][kind]["to"]
                    refs.remove(removed["ref"])
                    if not refs:
                        del view["actions"][kind]
                break
        else:
            result = view.get("folder", {}).get("result", {})
            if result.get("text"):
                # Keep the page reference even if the model has a crowded view.
                result["text"] = result["text"][:max(0, len(result["text"]) - 32)]
                result["truncated"] = True
            else:
                break
    return view


def action_schema(options):
    variants = []
    for name, fields in options.items():
        properties = {"action": {"const": name}}
        for key, rules in fields.items():
            properties[key] = {"type": "string"}
            if isinstance(rules, list):
                properties[key]["enum"] = rules
            else:
                properties[key]["minLength"] = 1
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

    async def act(self, view, seed, reasoning):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": encode(view)}]
        schema = action_schema(view["actions"])
        if self.engine == "ollama":
            data = {
                "model": self.model, "messages": messages, "stream": False, "think": reasoning,
                "format": schema, "keep_alive": "10m",
                "options": {"num_ctx": 4096, "num_predict": 256 if reasoning else 192, "temperature": 0.8, "seed": seed},
            }
            response = await self.http.post(self.url + "/api/chat", json=data)
            response.raise_for_status()
            data = response.json()
            stats = {"input": data.get("prompt_eval_count"), "output": data.get("eval_count")}
            return data["message"]["content"], {**stats, **trace(data["message"].get("thinking"), "Model reasoning")}
        data = {
            "model": self.model, "messages": messages, "stream": False, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": reasoning}, "max_tokens": 256 if reasoning else 192,
            "temperature": 0.8, "seed": seed,
            "response_format": {"type": "json_schema", "json_schema": {"name": "action", "schema": schema}},
        }
        response = await self.http.post(self.url + "/v1/chat/completions", json=data)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage", {})
        message = data["choices"][0]["message"]
        return message["content"], {
            "input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens"),
            **trace(message.get("reasoning_content"), "Model reasoning"),
        }


def demo_action(view, person):
    options = view["actions"]
    if any(not signal["seen"] for signal in person["signals"]) and "answer_signal" in options:
        return {"action": "answer_signal", "to": options["answer_signal"]["to"][-1],
                "text": "I received the signal. What produced it?"}
    if folder := view.get("folder"):
        name = "survey.txt"
        if name not in folder["files"]:
            return {"action": "write_file", "name": name, "text": "A folder found while exploring the habitat."}
        if not folder.get("result"):
            return {"action": "read_file", "name": name, "page": "1"}
    x, y = person["x"], person["y"]
    if person["turns"] % 12 == 0:
        return {"action": "mark", "text": "This is the place where I stopped to look around."}
    if person["turns"] % 7 == 1:
        return {"action": "inspect"}
    if "answer_mark" in options and person["turns"] % 7 == 2:
        return {"action": "answer_mark", "to": options["answer_mark"]["to"][-1], "text": "I found this mark."}
    if x != 32:
        return {"action": "move", "direction": "east" if x < 32 else "west"}
    if y != 20:
        return {"action": "move", "direction": "south" if y < 20 else "north"}
    return {"action": "wait"}


def trace(value, label):
    return {"reasoning": value[:12000], "reasoning_label": label} if value else {}


def hosted_schema(options):
    properties = {"action": {"type": "string", "enum": list(options)}}
    for fields in options.values():
        for name in fields:
            properties[name] = {"type": ["string", "null"]}
    return {
        "type": "object", "properties": properties, "required": list(properties),
        "additionalProperties": False,
    }


async def hosted_action(http, provider, key, view, reasoning):
    schema = hosted_schema(view["actions"])
    model = HOSTED_MODELS[provider]
    if provider == "openai":
        response = await http.post("https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {key}"}, json={
                "model": model, "instructions": SYSTEM_PROMPT, "input": encode(view), "store": False,
                "max_output_tokens": 800, "reasoning": {"effort": "low", **({"summary": "auto"} if reasoning else {})},
                "text": {"format": {"type": "json_schema", "name": "action", "schema": schema, "strict": True}},
            })
        response.raise_for_status()
        data = response.json()
        output = data["output"]
        usage = data["usage"] or {}
        raw = "".join(block["text"] for item in output if item["type"] == "message"
                      for block in item["content"] if block["type"] == "output_text")
        summary = "\n".join(block["text"] for item in output if item["type"] == "reasoning"
                            for block in item.get("summary", []) if block["type"] == "summary_text")
    else:
        response = await http.post("https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"}, json={
                "model": model, "system": SYSTEM_PROMPT, "messages": [{"role": "user", "content": encode(view)}],
                "max_tokens": 800, "thinking": {"type": "adaptive", "display": "summarized"} if reasoning else {"type": "disabled"},
                "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            })
        response.raise_for_status()
        data = response.json()
        usage = data["usage"]
        raw = "".join(block["text"] for block in data["content"] if block["type"] == "text")
        summary = "\n".join(block["thinking"] for block in data["content"] if block["type"] == "thinking")
    return raw, {
        "input": usage.get("input_tokens"), "output": usage.get("output_tokens"),
        **trace(summary, "Provider reasoning summary"),
    }
