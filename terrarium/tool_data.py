"""Bounded JSON slots for agents with workspace access."""

import json
import re

from . import workspace_tools
from .text import PAGE_NUMBER, page_count, page_text

NAME_LIMIT = 24
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,23}")
LIMITS = {"private": 6, "shared": 8}
ACTIONS = {"store_data", "save_tool_result", "read_data", "delete_data"}
HELP = {
    "store_data": "Save bounded JSON text in a named private or shared slot. Only its owner can replace it.",
    "save_tool_result": "Copy your last tool result into a private or shared slot.",
    "read_data": "Read one page of JSON from an accessible slot.",
    "delete_data": "Remove a slot you own. Earlier observations and events remain.",
    "run_tool_on_data": "Run a tool with a slot's JSON value as data.",
}


def snapshot(run, agent):
    """Slot records are replaced as units, so a shallow snapshot keeps the observed values."""
    person = run["agents"][agent]
    if not run.get("agent_tools") or not person.get("workspace_found"):
        return {}
    return {**run.get("shared_data", {}), **person.get("private_data", {})}


def index(slots):
    return [{"key": key, "owner": record["owner"], "ref": record["ref"]} for key, record in slots.items()]


def options(run, agent, tools):
    person = run["agents"][agent]
    slots = snapshot(run, agent)
    target = {"scope": list(LIMITS), "name": NAME_LIMIT}
    actions = {"store_data": {**target, "text": workspace_tools.BYTE_LIMIT}}
    if ref := person.get("tool_result", {}).get("ref"):
        actions["save_tool_result"] = {**target, "result": [ref]}
    if slots:
        actions["read_data"] = {"data_key": list(slots), "page": PAGE_NUMBER}
        if tools:
            actions["run_tool_on_data"] = {"name": tools, "data_key": list(slots)}
        if own := [key for key, record in slots.items() if record["owner"] == agent]:
            actions["delete_data"] = {"data_key": own}
    return actions


def get(slots, key, agent):
    record = slots.get(key)
    if not record or (key.startswith("private/") and record["owner"] != agent):
        raise ValueError("Data unavailable.")
    return record


def act(run, agent, action, ref, observed):
    kind = action["action"]
    person = run["agents"][agent]
    if kind == "read_data":
        key = action["data_key"]
        record = get(observed, key, agent)
        text = record["text"]
        page = int(action["page"])
        if not 1 <= page <= page_count(text):
            raise ValueError("Data page unavailable.")
        person["workspace_result"] = {"data_key": key, "ref": record["ref"], "page": page,
                                      "pages": page_count(text), "text": page_text(text, page)}
        return {"kind": kind, "agent": agent, "data_key": key, "data_ref": record["ref"], "page": page}

    if kind == "delete_data":
        key = action["data_key"]
        get(observed, key, agent)
        scope, name = key.split("/", 1)
    else:
        scope, name = action["scope"], action["name"]
        key = f"{scope}/{name}"
    if scope not in LIMITS or not NAME.fullmatch(name) or ".." in name:
        raise ValueError("Use a private or shared slot with a plain name of up to 24 characters.")

    container = person if scope == "private" else run
    field = scope + "_data"
    slots = container.get(field, {})
    current = slots.get(key)
    if current and current["owner"] != agent:
        raise ValueError("Only the slot owner may change it.")
    if current != observed.get(key):
        raise ValueError("Data changed since observation. Read the current value before retrying.")
    event = {"kind": kind, "agent": agent, "data_key": key, "data_ref": ref}
    if current:
        event["previous"] = current["ref"]
    if kind == "delete_data":
        del slots[key]
        person["workspace_result"] = {"data_key": key, "deleted": True}
        return event

    if not current and len(slots) >= LIMITS[scope]:
        raise ValueError(f"The {scope} slot limit is {LIMITS[scope]}.")
    if kind == "save_tool_result":
        result = person.get("tool_result", {})
        if not result.get("ref") or result["ref"] != action["result"]:
            raise ValueError("Tool result unavailable.")
        raw = result["text"]
        event["source_result"] = result["ref"]
    else:
        raw = action["text"]
    text = json.dumps(workspace_tools.load_data(raw), ensure_ascii=False, allow_nan=False)
    record = {"ref": ref, "text": text, "owner": agent, "turn": run["turns"] + 1}
    container.setdefault(field, {})[key] = record
    person["workspace_result"] = {"data_key": key, "saved": True, "ref": ref}
    return {**event, "value": text}


def observer_view(run):
    rows = [{"key": key, **record} for key, record in run.get("shared_data", {}).items()]
    for person in run["agents"].values():
        rows.extend({"key": key, **record} for key, record in person.get("private_data", {}).items())
    return rows
