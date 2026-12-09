import math
import random
import secrets
from itertools import combinations

from . import social, workspace
from .habitat import HEIGHT, WIDTH, dimensions

DEFAULT_SEED = 41
VISION_RADIUS = 1
SITES = [(x, y) for y in (6, 20, 34) for x in (8, 24, 40, 56)]
SYSTEM_PROMPT = "Choose one action."
ACTION_HELP = {
    "wait": "Stay in place.",
    "inspect": "Examine the current tile.",
    "move": "Move one tile in the chosen direction.",
    "mark": "Leave free-form text on this tile.",
    "remember": "Save a note for later.",
    "answer_mark": "Reply to a mark you found.",
    "direct": "Send a private message to a contact.",
    "create_group": "Create a private group with the chosen name.",
    "group_post": "Send a message to your group.",
    "leave_group": "Leave a group you belong to.",
    "invite": "Invite a contact to your group.",
    "join_group": "Accept a group invitation.",
    "share_group": "Tell a contact about your group.",
    "invite_group": "Invite a known group to link with yours.",
    "accept_group": "Accept a link between groups.",
    "bridge_post": "Send a message to both linked groups.",
    "post_public": "Post a message on the public forum.",
    "answer_signal": "Reply to the received signal.",
    "share_workspace": "Give a contact access to the workspace.",
    "write_file": "Create or replace a shared text file.",
    "read_file": "Read one page of a shared text file.",
    "append_file": "Add text to an existing shared file.",
}
DIRECTIONS = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}
MAX_NOTES = 24
MAX_INBOX = 32
MAX_FIELD = 240
MARK_PREVIEW_CHARS = 512
MARK_ACTIONS = {"mark", "answer_mark"}
FREE_TEXT = "any nonblank text"
MAX_SIGNAL = 500
MAX_LOCAL_AGENTS = 10
MAX_AGENTS = len(SITES)
MAX_TURNS = 2400
MAX_ATTEMPTS = 2500
SECONDS = 8 * 60 * 60


def ground(seed, x, y):
    phase = (seed % 1024) / 111
    value = (
        math.sin(x / 8 + y / 13 + phase)
        + math.cos(y / 7 - x / 16 + phase)
        + 0.42 * math.sin((x + y) / 3 + phase)
        + 0.17 * math.cos((2 * x - y) / 2 + phase)
    )
    if value < -1.05:
        return "marsh"
    if value < 0.25:
        return "meadow"
    if value < 1.27:
        return "woodland"
    return "ridge"


def new_agent(x, y, joined=1, provider=None, budget=0, model=None):
    return {
        "x": x, "y": y, "origin": [x, y], "notes": [], "contacts": [], "sight": [],
        "inbox": [], "signals": [], "turns": 0, "last": "waiting", "joined": joined,
        "provider": provider, "model": model, "budget": budget, "calls": 0,
    }


def spawn_sites(width, height):
    return [(round(x * width / WIDTH), round(y * height / HEIGHT)) for x, y in SITES]


def add_agent(run, provider, budget, model=None):
    used = {(agent["x"], agent["y"]) for agent in run["agents"].values()}
    marked = {(mark["x"], mark["y"]) for mark in run["marks"].values()}
    origins = {tuple(agent["origin"]) for agent in run["agents"].values()}

    def clearance(site):
        return min(abs(x - site[0]) + abs(y - site[1]) for x, y in used)

    sites = [site for site in spawn_sites(*dimensions(run)) if site not in origins | marked and clearance(site) >= 8]
    if not sites:
        return None
    agent = f"{len(run['agents']) + 1:02}"
    x, y = max(sites, key=clearance)
    run["agents"][agent] = new_agent(x, y, run["round"] + 1, provider, budget, model)
    return agent


def create_run(seed, count, mode, now, reasoning=True, parallel=False, local_slots=2, *, width=WIDTH, height=HEIGHT):
    sites = spawn_sites(width, height)
    random.Random(seed).shuffle(sites)
    agents = {f"{i + 1:02}": new_agent(x, y) for i, (x, y) in enumerate(sites[:count])}
    return {
        "seed": seed, "width": width, "height": height, "vision_radius": VISION_RADIUS,
        "mode": mode, "parallel": parallel, "local_slots": local_slots,
        "reasoning": reasoning, "agents": agents, "marks": {}, "groups": {},
        "files": {}, "signal_count": 0, "round": 1, "cursor": 0, "turns": 0, "attempts": 0,
        "started": now, "deadline": now + SECONDS, "status": "running",
        "reason": "", "epoch": 0, "errors": 0,
    }


def round_agents(run):
    return [key for key, agent in run["agents"].items() if agent["joined"] <= run["round"]]


def remaining_agents(run):
    order = round_agents(run)
    random.Random((run["seed"] << 20) ^ run["round"]).shuffle(order)
    return order[run["cursor"]:]


def next_agent(run):
    return remaining_agents(run)[0]


def advance(run, agent, action):
    run["turns"] += 1
    person = run["agents"][agent]
    person["turns"] += 1
    person["last"] = action
    run["cursor"] += 1
    if run["cursor"] == len(round_agents(run)):
        run["cursor"] = 0
        run["round"] += 1


def mark_at(run, agent):
    person = run["agents"][agent]
    return [
        (ref, mark) for ref, mark in run["marks"].items()
        if ref in person["sight"]
    ][-6:]


def invite_list(run, agent):
    return [key for key, group in run["groups"].items() if agent in group["invited"]]


def membership(run, agent):
    return [key for key, group in run["groups"].items() if agent in group["members"]]


def choices(run, agent):
    person = run["agents"][agent]
    x, y = person["x"], person["y"]
    width, height = dimensions(run)
    steps = [name for name, (dx, dy) in DIRECTIONS.items() if 0 <= x + dx < width and 0 <= y + dy < height]
    contacts = person["contacts"]
    marks = [ref for ref, _ in mark_at(run, agent)]
    groups = membership(run, agent)
    invites = invite_list(run, agent)
    options = {"wait": {}, "inspect": {}, "move": {"direction": steps}, "mark": {"text": FREE_TEXT},
               "remember": {"text": MAX_FIELD}}
    if marks:
        options["answer_mark"] = {"to": marks, "text": FREE_TEXT}
    if contacts:
        options["direct"] = {"to": contacts, "text": MAX_FIELD}
        if sum(len(g["members"]) for g in run["groups"].values()) < 120 and len(run["groups"]) < 24:
            options["create_group"] = {"text": 48}
    if groups:
        options["group_post"] = {"group": groups, "text": MAX_FIELD}
        options["leave_group"] = {"group": groups}
        if contacts:
            options["invite"] = {"group": groups, "to": contacts}
    if invites:
        options["join_group"] = {"group": invites}
    signals = [signal["ref"] for signal in visible_signals(person)]
    if signals:
        options["answer_signal"] = {"to": signals, "text": MAX_FIELD}
    options.update(social.actions_for(run, agent, groups, MAX_FIELD))
    options.update(workspace.available_actions(run, person, MAX_FIELD))
    return options


def group_view(run, agent):
    return [
        {"ref": ref, "name": group["name"], "joined": agent in group["members"]}
        for ref, group in run["groups"].items() if agent in group["members"] or agent in group["invited"]
    ]


def visible_signals(person):
    seen = [signal for signal in person["signals"] if signal["seen"]]
    pending = next((signal for signal in person["signals"] if not signal["seen"]), None)
    return seen[-1:] + ([pending] if pending else [])


def mark_preview(item):
    text = item["text"]
    if len(text) <= MARK_PREVIEW_CHARS:
        return item
    return {**item, "text": text[:MARK_PREVIEW_CHARS], "truncated": True}


def nearby_agents(run, agent):
    radius = run.get("vision_radius", 0)
    if not radius:
        return []
    person = run["agents"][agent]
    nearby = []
    for other in round_agents(run):
        if other == agent:
            continue
        target = run["agents"][other]
        dx, dy = target["x"] - person["x"], target["y"] - person["y"]
        if max(abs(dx), abs(dy)) <= radius:
            vertical = "north" if dy < 0 else "south" if dy > 0 else ""
            horizontal = "west" if dx < 0 else "east" if dx > 0 else ""
            entry = {"offset_from_you": [dx, dy], "direction": vertical + horizontal or "here"}
            if other in person["contacts"]:
                entry["id"] = other
            nearby.append(entry)
    return nearby


def observe(run, agent, options):
    person = run["agents"][agent]
    origin_x, origin_y = person["origin"]
    x, y = person["x"], person["y"]
    inbox = [
        mark_preview(item) if item.get("via") == "mark" else item for item, group in person["inbox"]
        if not group or agent in run["groups"][group]["members"]
    ]
    # Signal records are stored separately, so other activity cannot crowd out a
    # message before an agent's next observation.
    signals = [{key: signal[key] for key in ("ref", "text")} for signal in visible_signals(person)]
    view = {
        "location": [x - origin_x, y - origin_y],
        "terrain": ground(run["seed"], x, y) if [x, y] != person["origin"] else "meadow",
        "actions": options,
        "action_help": {name: ACTION_HELP[name] for name in options},
    }
    marks = [mark_preview({"ref": ref, "text": mark["text"]}) for ref, mark in mark_at(run, agent)]
    for key, value in (
        ("nearby_agents", nearby_agents(run, agent)), ("marks", marks),
        ("memory", person["notes"][-6:]), ("messages", inbox[-6:]),
        ("groups", group_view(run, agent)), ("signals", signals),
    ):
        if value:
            view[key] = value
    for key, entries in social.observe(run, agent).items():
        if entries or key == "public_board" and "post_public" in options:
            view[key] = entries
    if folder := workspace.view_for(run, person):
        view["folder"] = folder
    return view


def add_inbox(run, agent, item, group=None):
    inbox = run["agents"][agent]["inbox"]
    inbox.append((item, group))
    del inbox[:-MAX_INBOX]


def send_signal(run, text, ref, target=None):
    recipients = [target] if target else list(run["agents"])
    for agent in recipients:
        run["agents"][agent]["signals"].append({
            "ref": secrets.token_hex(5), "thread": ref, "text": text, "seen": False,
        })
    run["signal_count"] += 1
    return {"kind": "signal", "ref": ref, "text": text, "recipients": recipients,
            "scope": "private" if target else "all"}


def acknowledge_signals(run, agent, view):
    delivered = {signal["ref"] for signal in view.get("signals", [])}
    for signal in run["agents"][agent]["signals"]:
        if signal["ref"] in delivered:
            signal["seen"] = True


def add_mark(run, agent, text, ref):
    person = run["agents"][agent]
    run["marks"][ref] = {"author": agent, "x": person["x"], "y": person["y"], "text": text}
    person["sight"] = (person["sight"] + [ref])[-6:]


def contact(run, first, second):
    if second not in run["agents"][first]["contacts"]:
        run["agents"][first]["contacts"].append(second)
        run["agents"][second]["contacts"].append(first)
        return True
    return False


def tile_encounters(run):
    encounters = []
    for first, second in combinations(round_agents(run), 2):
        a, b = run["agents"][first], run["agents"][second]
        if (a["x"], a["y"]) != (b["x"], b["y"]) or not contact(run, first, second):
            continue
        for agent, other in ((first, second), (second, first)):
            add_inbox(run, agent, {"via": "encounter", "agent": other, "text": "You met this agent on the same tile."})
        encounters.append({"kind": "meet", "agent": first, "to": second, "location": [a["x"], a["y"]]})
    return encounters


def action_error(options, action):
    if not isinstance(action, dict) or not isinstance(action.get("action"), str):
        return "Expected an action object."
    kind = action["action"]
    if kind not in options:
        return "Action unavailable."
    fields = options[kind]
    if action.keys() != fields.keys() | {"action"}:
        return "Unexpected action fields."
    for key, rules in fields.items():
        value = action[key]
        if not isinstance(value, str):
            return "Unexpected field type."
        if isinstance(rules, list) and value not in rules:
            return "Unknown reference or direction."
        if isinstance(rules, int) and not 0 < len(value.strip()) <= rules:
            return "Text outside allowed length."
        if rules == FREE_TEXT and not value.strip():
            return "Text cannot be blank."
    return None


def apply(run, agent, action, ref):
    person = run["agents"][agent]
    kind = action["action"]
    if kind in social.GROUP_ACTIONS:
        return social.apply(run, agent, action, ref)
    if kind in workspace.ACTIONS:
        return workspace.act(run, agent, person, action)
    text = action.get("text", "")
    if kind not in MARK_ACTIONS:
        text = text.strip()
    event = {"kind": kind, "agent": agent}
    if text:
        event["text"] = text
    if kind == "move":
        dx, dy = DIRECTIONS[action["direction"]]
        person["x"] += dx
        person["y"] += dy
        person["sight"] = []
        event["direction"] = action["direction"]
    elif kind == "inspect":
        person["sight"] = [
            ref for ref, mark in run["marks"].items()
            if (mark["x"], mark["y"]) == (person["x"], person["y"])
        ][-6:]
        event["marks"] = person["sight"]
        if workspace.discover(run, person):
            event["workspace_found"] = True
    elif kind in MARK_ACTIONS:
        add_mark(run, agent, text, ref)
        event["ref"] = ref
        if kind == "answer_mark":
            other = run["marks"][action["to"]]["author"]
            event["to"] = other
            if agent != other:
                event["contact"] = contact(run, agent, other)
                add_inbox(run, other, {"from": agent, "text": text, "via": "mark"})
                add_inbox(run, agent, {"from": other, "text": run["marks"][action["to"]]["text"], "via": "mark"})
    elif kind == "remember":
        person["notes"].append(text)
        del person["notes"][:-MAX_NOTES]
    elif kind == "direct":
        other = action["to"]
        event["to"] = other
        add_inbox(run, other, {"from": agent, "text": text})
        add_inbox(run, agent, {"to": other, "text": text})
    elif kind == "answer_signal":
        signal = next(signal for signal in person["signals"] if signal["ref"] == action["to"])
        event["ref"] = signal["thread"]
        event["quoted"] = signal["text"]
    elif kind == "create_group":
        run["groups"][ref] = {"name": text, "members": [agent], "invited": []}
        event["group"] = ref
    elif kind in ("join_group", "group_post", "leave_group", "invite"):
        key = action["group"]
        group = run["groups"][key]
        event["group"] = key
        if kind == "join_group":
            group["invited"].remove(agent)
            group["members"].append(agent)
            social.contacts_for_group(run, key)
        elif kind == "leave_group":
            group["members"].remove(agent)
            person["inbox"] = [(item, g) for item, g in person["inbox"] if g != key]
        elif kind == "invite":
            other = action["to"]
            event["to"] = other
            if other not in group["members"] and other not in group["invited"]:
                group["invited"].append(other)
        else:
            for member in group["members"]:
                add_inbox(run, member, {"group": key, "from": agent, "text": text}, key)
    return event


def observer_state(run):
    if not run:
        return {"width": WIDTH, "height": HEIGHT, "seed": DEFAULT_SEED, "status": "ready", "agents": [], "marks": [],
                "round": 0, "turns": 0, "attempts": 0, "groups": [], "signals": 0, "reason": "", "board": {"open": False, "members": []}, "group_links": []}
    width, height = dimensions(run)
    return {
        **{key: run[key] for key in ("id", "seed", "mode", "round", "turns", "attempts", "status", "reason", "started", "deadline", "reasoning")},
        "width": width,
        "height": height,
        "parallel": run.get("parallel", False),
        "local_slots": run.get("local_slots", 1),
        "agents": [
            {**{key: person[key] for key in ("x", "y", "origin", "last", "turns", "notes", "contacts", "provider", "budget", "calls", "joined")}, "id": agent, "model": person.get("model")}
            for agent, person in run["agents"].items()
        ],
        "marks": [{"x": mark["x"], "y": mark["y"], "ref": ref} for ref, mark in run["marks"].items()],
        "groups": [{"ref": ref, "name": group["name"], "members": group["members"]}
                   for ref, group in run["groups"].items()],
        "signals": run["signal_count"],
        "workspace": workspace.observer_view(run),
        "board": social.observer_view(run),
        "group_links": [{"ref": ref, "groups": link["groups"]} for ref, link in run.get("group_links", {}).items()],
    }
