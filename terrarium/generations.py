"""Optional, deterministic turnover at a round boundary. The habitat survives."""

from pydantic import BaseModel, Field

from . import environment, society, workspace

MAX_IDENTITIES = 99
HELP = {
    "leave_legacy": "Leave or replace a message for your eventual successor. It may be shown on their first turn.",
    "clear_legacy": "Withdraw the message you left for your successor.",
}


class GenerationConfig(BaseModel, strict=True, extra="forbid"):
    interval: int = Field(10, ge=1, le=1_000_000)
    cycles: int = Field(1, ge=1, le=98)
    replace: int = Field(1, ge=1, le=12)
    messages: bool = False
    workspace: bool = False
    inventory: bool = False


def start(run, settings):
    cfg = GenerationConfig.model_validate(settings)
    count = len(run["agents"])
    if cfg.replace > count:
        raise ValueError("Choose no more replacements than starting agents.")
    if count + cfg.cycles * cfg.replace > MAX_IDENTITIES:
        raise ValueError("Choose at most 99 distinct agents across the whole experiment.")
    if cfg.inventory and not run.get("environment"):
        raise ValueError("Inheriting materials requires an interactive environment.")
    run["generations"] = {"config": cfg.model_dump(), "completed": 0, "departed": {}}
    for person in run["agents"].values():
        person["generation"] = 1


def people(run):
    """Observer history only. World actions always use the active roster."""
    if not (state := run.get("generations")):
        return run["agents"]
    return dict(sorted({**state["departed"], **run["agents"]}.items()))


def has_free_id(run):
    if not (state := run.get("generations")):
        return True
    cfg = state["config"]
    reserved = (cfg["cycles"] - state["completed"]) * cfg["replace"]
    return len(state["departed"]) + len(run["agents"]) + reserved < MAX_IDENTITIES


def next_round(state):
    cfg = state["config"]
    if state["completed"] < cfg["cycles"]:
        return (state["completed"] + 1) * cfg["interval"] + 1
    return None


def actions_for(run, person):
    state = run["generations"]
    if not state["config"]["messages"] or not next_round(state):
        return {}
    options = {"leave_legacy": {"text": 200}}
    if person.get("legacy"):
        options["clear_legacy"] = {}
    return options


def act(run, agent, action, ref):
    person = run["agents"][agent]
    kind = action["action"]
    if kind == "leave_legacy":
        person["legacy"] = {"ref": ref, "text": action["text"]}
        return {"kind": kind, "agent": agent, **person["legacy"]}
    return {"kind": kind, "agent": agent, "ref": person.pop("legacy")["ref"]}


def detach(run, leaving):
    """Revoke live permissions without rewriting authors or the event history."""
    for person in run["agents"].values():
        person["contacts"] = [a for a in person["contacts"] if a not in leaving]
        if "shared_groups" in person:
            person["shared_groups"] = {k: a for k, a in person["shared_groups"].items() if a not in leaving}
    if board := run.get("board"):
        board["members"] = [a for a in board["members"] if a not in leaving]
    released = 0
    for key, group in list(run["groups"].items()):
        group["invited"] = [a for a in group["invited"] if a not in leaving
                            and group.get("inviters", {}).get(a) not in leaving]
        if "inviters" in group:
            group["inviters"] = {a: b for a, b in group["inviters"].items() if a in group["invited"]}
        group["members"] = [a for a in group["members"] if a not in leaving]
        if not group["members"]:
            if run.get("society"):
                released += society.release_stores(run, key)
            del run["groups"][key]
    for ref, link in list(run.get("group_links", {}).items()):
        if not all(key in run["groups"] for key in link["groups"]):
            del run["group_links"][ref]
    for ref, offer in list(run.get("group_invites", {}).items()):
        if offer.get("by") in leaving or any(offer[k] not in run["groups"] for k in ("source", "target")):
            del run["group_invites"][ref]
    for category in ("proposals", "agreements"):
        records = run.get("society", {}).get(category, {})
        for ref, item in list(records.items()):
            if item["from"] in leaving or item["to"] in leaving:
                del records[ref]
    for task in run.get("workboard", {}).values():
        if task["state"] == "finished":
            continue
        task["volunteers"] = [a for a in task["volunteers"] if a not in leaving]
        if task.get("offer") in leaving or task["lead"] in leaving:
            task.pop("offer", None)
        if task["lead"] in leaving:
            task.update(state="open", lead=None, volunteers=[])
            task.pop("request", None)
    return released


def transition(run):
    """Return the ID substitution and events to save together before any decisions."""
    from .world import new_agent

    state = run.get("generations")
    if not state or run["cursor"] or next_round(state) != run["round"]:
        return {}, []
    cfg = state["config"]
    agents = run["agents"]
    order = list(agents)
    oldest = sorted(agents, key=lambda a: (agents[a]["joined"], a))[:cfg["replace"]]
    first = len(agents) + len(state["departed"]) + 1
    successors = {a: f"{first + i:02}" for i, a in enumerate(oldest)}
    state["completed"] += 1
    cohort = state["completed"] + 1
    previous = {}
    events = []
    for agent, successor in successors.items():
        person = previous[agent] = agents.pop(agent)
        archived = {key: person[key] for key in (
            "generation", "predecessor", "joined", "origin", "contacts", "signals", "turns",
            "model", "provider", "system_prompt", "budget", "calls",
        ) if key in person}
        archived.update(departed=run["round"] - 1, successor=successor)
        state["departed"][agent] = archived
        dropped = {}
        if person.get("inventory") and not cfg["inventory"]:
            dropped = person["inventory"]
            tile = environment.tile_at(run, person)
            run["environment"]["tiles"][environment.tile_key(person)] = tile
            for name, amount in dropped.items():
                environment.adjust(tile["loose"], name, amount)
        events.append({"kind": "departure", "agent": agent, "successor": successor, "dropped": dropped,
                       "generation": person["generation"], "location": [person["x"], person["y"]]})

    released = detach(run, set(oldest))
    if released:
        events.append({"kind": "stores_released", "released": released})
    for person in agents.values():
        if person["joined"] == run["round"]:
            person["generation"] = cohort
    for agent, successor in successors.items():
        old = previous[agent]
        # Construct an empty individual. Only execution settings and accounting
        # follow a model slot. No conversation, private storage or recall is copied.
        person = new_agent(old["x"], old["y"], run["round"], old["provider"], old["budget"], old["model"])
        person.update(generation=cohort, predecessor=agent, slot=old.get("slot", agent), calls=old["calls"])
        for key in ("system_prompt", "retry_at", "wire_mode"):
            if key in old:
                person[key] = old[key]
        if run.get("environment"):
            person["inventory"] = old["inventory"].copy() if cfg["inventory"] else {}
        if cfg["workspace"] and old.get("workspace_found"):
            person.update(workspace_found=True, workspace_inherited=True)
        elif run.get("disable_inspect_terrain"):
            workspace.discover(run, person)
        if cfg["messages"] and old.get("legacy"):
            person["inheritance"] = old["legacy"].copy()
        agents[successor] = person
        events.append({"kind": "arrival", "agent": successor, "predecessor": agent, "generation": cohort,
                       "location": person["origin"], "inventory": person.get("inventory", {}),
                       "workspace": person.get("workspace_inherited", False),
                       "message_ref": person.get("inheritance", {}).get("ref")})
    # Keep the same positions in the seed-shuffled turn order, including
    # when a restart happens after this checkpoint but before the first turn.
    run["agents"] = {a: agents[a] for a in (successors.get(old, old) for old in order)}
    return successors, events


def observer_view(run):
    state = run["generations"]
    return {"config": state["config"], "current": state["completed"] + 1, "next_round": next_round(state),
            "has_free_id": has_free_id(run),
            "departed": {a: {k: p[k] for k in ("generation", "joined", "departed", "successor")}
                         for a, p in state["departed"].items()}}
