import math
import random
import secrets
from collections import Counter
from itertools import combinations

from . import environment, generations, memory, messages, social, society, workspace
from .abilities import contact
from .habitat import HEIGHT, WIDTH, dimensions
from .text import FREE_TEXT, PAGE_NUMBER, PREVIEW_CHARS, page_count, page_text, preview, valid_page

DEFAULT_SEED = 41
VISION_RADIUS = 1
SITES = [(x, y) for y in (6, 20, 34) for x in (8, 24, 40, 56)]
SYSTEM_PROMPT = "Choose one action."
ACTION_HELP = {
    **generations.HELP,
    **environment.ACTION_HELP,
    **society.ACTION_HELP,
    **workspace.TOOL_HELP,
    "wait": "Stay in place.",
    "inspect": "Examine the current tile.",
    "move": "Move one tile in the chosen direction.",
    "mark": "Leave free-form text on this tile.",
    "remember": "Save a note for later.",
    "edit_note": "Replace your note using its reference in memory_refs.",
    "forget_note": "Remove your note using its reference in memory_refs.",
    "answer_mark": "Reply to a mark you found.",
    "direct": "Send a private message to a contact.",
    "say_nearby": "Speak toward someone nearby.",
    "reply_message": "Reply to a received message in its original channel.",
    "read_text": "Read a page of a long message, signal, or mark using its reference.",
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
    "make_tool": "Save a workspace expression as a reusable .tool file.",
    "run_tool": "Run a saved tool with JSON input supplied as text.",
    "run_tool_on_file": "Run a saved tool with a shared file's text as input.",
    "read_tool_result": "Read another page of the latest tool result.",
    "read_file": "Read one page of a shared text file.",
    "append_file": "Add text to an existing shared file.",
    "read_revision": "Read a page of a saved revision or draft.",
    "list_revisions": "Browse a file's revision history.",
    "comment_revision": "Leave feedback on a particular revision.",
    "merge_draft": "Resolve a draft by writing the combined file text.",
    "watch_file": "Follow updates to a file.",
    "unwatch_file": "Stop following a file.",
    "propose_work": "Post a suggestion on the work board.",
    "volunteer": "Volunteer to help with a proposal.",
    "request_review": "Ask for feedback on work you are leading.",
    "review_work": "Leave feedback on work awaiting review.",
    "offer_handoff": "Offer the lead to a contact who volunteered.",
    "accept_handoff": "Accept the offered responsibility.",
    "decline_handoff": "Decline the offered responsibility.",
    "finish_work": "Mark the work you lead as finished.",
}
DIRECTIONS = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}
MAX_NOTES = 24
MARK_ACTIONS = {"mark", "answer_mark"}
MAX_LOCAL_AGENTS = 10
MAX_AGENTS = len(SITES)
LOCAL_RUN_MODES = {"model", "mixed"}
MAX_TURNS = 2400
MAX_ATTEMPTS = 2500
DEFAULT_THINKING_TOKENS = 256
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


def visible_terrain(run, person):
    if run.get("disable_inspect_terrain"):
        return None
    x, y = person["x"], person["y"]
    return "meadow" if [x, y] == person["origin"] else ground(run["seed"], x, y)


def new_agent(x, y, joined=1, provider=None, budget=0, model=None):
    return {
        "x": x, "y": y, "origin": [x, y], "notes": [], "contacts": [], "sight": [],
        "inbox": [], "signals": [], "turns": 0, "last": "waiting", "joined": joined,
        "provider": provider, "model": model, "budget": budget, "calls": 0,
    }


def spawn_sites(width, height):
    return [(min(width - 1, round(x * width / WIDTH)), min(height - 1, round(y * height / HEIGHT))) for x, y in SITES]


def spaced_spawn(width, height, positions):
    occupied = Counter(positions)
    cells = ((x, y) for y in range(height) for x in range(width))
    return max(cells, key=lambda cell: (
        -occupied[cell],
        min((abs(cell[0] - x) + abs(cell[1] - y) for x, y in occupied), default=0),
    ))


def validate_spawn(spawn, width, height):
    x, y = spawn
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Choose a tile with X from 0 to {width - 1} and Y from 0 to {height - 1}.")


def automatic_guest_spawn(run):
    used = {(agent["x"], agent["y"]) for agent in run["agents"].values()}
    marked = {(mark["x"], mark["y"]) for mark in run["marks"].values()}
    origins = {tuple(agent["origin"]) for agent in run["agents"].values()}

    def clearance(site):
        return min((abs(x - site[0]) + abs(y - site[1]) for x, y in used), default=WIDTH + HEIGHT)

    sites = [site for site in spawn_sites(*dimensions(run)) if site not in origins | marked and clearance(site) >= 8]
    if sites:
        return max(sites, key=clearance)
    return spaced_spawn(*dimensions(run), [(agent["x"], agent["y"]) for agent in run["agents"].values()])


def add_agent(run, provider, budget, model=None, *, spawn=None):
    if len(run["agents"]) >= MAX_AGENTS or not generations.has_free_id(run):
        return None
    if spawn is None:
        spawn = automatic_guest_spawn(run)
        if spawn is None:
            return None
    else:
        validate_spawn(spawn, *dimensions(run))
    agent = f"{len(generations.people(run)) + 1:02}"
    x, y = spawn
    run["agents"][agent] = new_agent(x, y, run["round"] + 1, provider, budget, model)
    if state := run.get("generations"):
        run["agents"][agent]["generation"] = state["completed"] + 1
    if run.get("environment"):
        run["agents"][agent]["inventory"] = {}
    if run.get("disable_inspect_terrain"):
        workspace.discover(run, run["agents"][agent])
    return agent


def create_run(seed, count, mode, now, reasoning=True, parallel=False, local_slots=2, *,
               width=WIDTH, height=HEIGHT, spawns=(), round_limit=None,
               thinking_tokens=DEFAULT_THINKING_TOKENS, workspace_width=None, workspace_height=None,
               memory_config=None, disable_inspect_terrain=False, spatial_memory=True, environment_config=None,
               societies=False, agent_tools=False, generation_config=None, show_wait_count=True,
               show_tile_count=True):
    sites = spawn_sites(width, height)
    random.Random(seed).shuffle(sites)
    if spawns and len(spawns) != count:
        raise ValueError("Supply one spawn choice per starting agent.")
    manual = [spawn for spawn in spawns if spawn is not None]
    for spawn in manual:
        validate_spawn(spawn, width, height)
    if manual:
        sites = [(x, y) for x, y in sites if all(max(abs(x - a), abs(y - b)) > VISION_RADIUS for a, b in manual)]
        sites.sort(key=lambda site: any(abs(site[0] - x) + abs(site[1] - y) < 8 for x, y in manual))
    automatic = iter(dict.fromkeys(sites))
    starts = spawns or [None] * count
    occupied = [tuple(spawn) for spawn in manual]
    agents = {}
    for i, spawn in enumerate(starts, 1):
        if spawn is None:
            spawn = next(automatic, None)
            if spawn is None:
                spawn = spaced_spawn(width, height, occupied)
            occupied.append(spawn)
        agents[f"{i:02}"] = new_agent(*spawn)
    run = {
        "seed": seed, "width": width, "height": height, "vision_radius": VISION_RADIUS,
        "workspace_width": workspace_width, "workspace_height": workspace_height,
        "mode": mode, "parallel": parallel, "local_slots": local_slots,
        "round_limit": round_limit, "thinking_tokens": thinking_tokens,
        "reasoning": reasoning, "agents": agents, "marks": {}, "groups": {},
        "disable_inspect_terrain": disable_inspect_terrain,
        "spatial_memory": spatial_memory,
        "show_wait_count": show_wait_count,
        "show_tile_count": show_tile_count,
        "files": {}, "signal_count": 0, "round": 1, "cursor": 0, "turns": 0, "attempts": 0,
        "started": now, "deadline": now + SECONDS, "status": "running",
        "reason": "", "epoch": 0, "errors": 0,
        "memory_config": memory_config,
    }
    # Resolve the memory configuration at run start, applying defaults, so the
    # exported config is never null when automatic memory retrieval is active.
    run["memory_config"] = memory.memory_config({
        "memory_config": {"cognitive_memory": True, **(memory_config or {})}
    })
    if environment_config is not None:
        run["environment"] = environment.start(environment_config)
        for person in agents.values():
            person["inventory"] = {}
    if societies:
        run["society"] = society.start()
    if agent_tools:
        run["agent_tools"] = True
    if generation_config is not None:
        generations.start(run, generation_config)

    if disable_inspect_terrain:
        for person in agents.values():
            workspace.discover(run, person)

    if manual:
        run["spawns"] = [list(spawn) if spawn is not None else None for spawn in spawns]
    return run


def round_agents(run):
    return [key for key, agent in run["agents"].items() if agent["joined"] <= run["round"]]


def remaining_agents(run):
    order = round_agents(run)
    random.Random((run["seed"] << 20) ^ run["round"]).shuffle(order)
    return order[run["cursor"]:]


def next_agent(run):
    return remaining_agents(run)[0]


def automatic_context_enabled(run, person):
    cfg = run.get("memory_config") or {}
    return (run["mode"] != "demo"
            and cfg.get("auto_create", True) and cfg.get("mode") not in ("disabled", "original")
            and person.get("system_prompt", SYSTEM_PROMPT).strip() == SYSTEM_PROMPT)


def show_wait_count(run):
    # Checkpoints and queued setups may still use the previous option name.
    return run.get("show_wait_count", run.get("wait_feedback", False))


def advance(run, agent, action):
    run["turns"] += 1
    person = run["agents"][agent]
    person["turns"] += 1
    person.pop("inheritance", None)
    person["last"] = action
    # Count completed turns, never inference attempts. Only a successful move
    # ends a stay. The arrival turn was not spent entirely on the new tile.
    track = automatic_context_enabled(run, person)
    if track and action == "wait" and show_wait_count(run):
        person["consecutive_waits"] = person.get("consecutive_waits", 0) + 1
    else:
        person.pop("consecutive_waits", None)
    if track and action != "move" and run.get("show_tile_count"):
        person["turns_on_current_tile"] = person.get("turns_on_current_tile", 0) + 1
    else:
        person.pop("turns_on_current_tile", None)
    run["cursor"] += 1
    if run["cursor"] == len(round_agents(run)):
        run["cursor"] = 0
        run["round"] += 1
        if run.get("environment"):
            return environment.finish_round(run)


def mark_at(run, agent):
    person = run["agents"][agent]
    if run.get("disable_inspect_terrain"):
        return [
            (ref, mark) for ref, mark in run["marks"].items()
            if (mark["x"], mark["y"]) == (person["x"], person["y"])
        ][-6:]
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
    marks = [ref for ref, mark in mark_at(run, agent) if mark.get("author") in run["agents"]]
    groups = membership(run, agent)
    invites = invite_list(run, agent)
    options = {"wait": {}, **({} if run.get("disable_inspect_terrain") else {"inspect": {}}),
               **({"move": {"direction": steps}} if steps else {}),
               "mark": {"text": FREE_TEXT}}
    cfg = run.get("memory_config") or {}
    if cfg.get("mode") != "disabled":
        options["remember"] = {"text": FREE_TEXT}
    if memory.cognitive_enabled(cfg) and person["notes"]:
        refs = [f"note:{index}" for index, _ in observed_notes(person)]
        options["edit_note"] = {"note": refs, "text": FREE_TEXT}
        options["forget_note"] = {"note": refs.copy()}
    if run.get("environment"):
        options.update(environment.actions_for(run, agent))
    if run.get("generations"):
        options.update(generations.actions_for(run, person))
    if marks:
        options["answer_mark"] = {"to": marks, "text": FREE_TEXT}
    if contacts:
        options["direct"] = {"to": contacts, "text": FREE_TEXT}
        if sum(len(g["members"]) for g in run["groups"].values()) < 120 and len(run["groups"]) < 24:
            options["create_group"] = {"text": FREE_TEXT}
    if nearby := nearby_destinations(run, agent):
        options["say_nearby"] = {"direction": list(nearby), "text": FREE_TEXT}
    # Speech stays in the inbox after the speaker leaves. Offer a reply only
    # when it can reach that speaker in this decision's shared snapshot.
    if replies := [item["ref"] for item in messages.visible(run, agent)
                   if item.get("ref") and item["from"] != agent and item["from"] in run["agents"]
                   and (item["via"] != "say_nearby" or messages.in_range(item["from"], nearby))]:
        options["reply_message"] = {"reply_to": replies, "text": FREE_TEXT}
    if groups:
        options["group_post"] = {"group": groups, "text": FREE_TEXT}
        options["leave_group"] = {"group": groups}
        if contacts:
            options["invite"] = {"group": groups, "to": contacts}
    if invites:
        options["join_group"] = {"group": invites}
    signals = [signal["ref"] for signal in visible_signals(person) if not signal.get("replies")]
    if signals:
        options["answer_signal"] = {"to": signals, "text": FREE_TEXT}
    if texts := text_sources(run, agent):
        options["read_text"] = {"ref": list(texts), "page": PAGE_NUMBER}
    options.update(social.actions_for(run, agent, groups, FREE_TEXT))
    if run.get("society"):
        options.update(society.actions_for(run, agent))
    options.update(workspace.available_actions(run, agent, FREE_TEXT))
    return options


def group_view(run, agent):
    return [
        {"ref": ref, "name": group["name"][:PREVIEW_CHARS], "joined": agent in group["members"]}
        for ref, group in run["groups"].items() if agent in group["members"] or agent in group["invited"]
    ]


def visible_signals(person):
    seen = [signal for signal in person["signals"] if signal["seen"]]
    pending = next((signal for signal in person["signals"] if not signal["seen"]), None)
    unanswered = next((signal for signal in seen if not signal.get("replies")), None)
    latest = seen[-1:] if seen and seen[-1] is not unanswered else []
    return ([unanswered] if unanswered else []) + latest + ([pending] if pending else [])


def signal_view(person, signal):
    view = {"ref": signal["ref"], "text": signal["text"]}
    if signal.get("replies"):
        view["replied"] = True
    thread = [item for item in person["signals"] if item["thread"] == signal["thread"]]
    previous = next((item for item in reversed(thread) if item["ref"] == signal.get("previous")), None)
    if previous:
        view["thread"] = thread[0]["ref"]
        context = {"earlier": previous["text"][:PREVIEW_CHARS]}
        if previous.get("replies"):
            context["your_reply"] = previous["replies"][-1]["text"][:PREVIEW_CHARS]
        view["context"] = context
    return view


def note_ids(person):
    if "note_ids" in person:
        return person["note_ids"]
    written = person.get("notes_written", len(person["notes"]))
    return list(range(written - len(person["notes"]) + 1, written + 1))


def observed_notes(person):
    return zip(note_ids(person)[-6:], person["notes"][-6:])


def text_sources(run, agent):
    person = run["agents"][agent]
    public_and_linked = social.observe(run, agent)
    entries = [*messages.visible(run, agent), *visible_signals(person)]
    entries.extend({"ref": ref, "text": mark["text"]} for ref, mark in mark_at(run, agent))
    entries.extend(public_and_linked["public_board"])
    for link in public_and_linked["group_links"]:
        entries.extend(link["posts"])
    sources = {}
    for item in entries:
        ref = item.get("ref") or item.get("text_ref")
        if ref and (len(item["text"]) > PREVIEW_CHARS or messages.earlier_mail(person, item)):
            sources[ref] = item["text"]
    if (run.get("memory_config") or {}).get("mode") != "disabled":
        for index, text in observed_notes(person):
            if len(text) > PREVIEW_CHARS:
                sources[f"note:{index}"] = text
    return sources


def local_sight(run, agent):
    if not run.get("vision_radius"):
        return []
    person = run["agents"][agent]
    radius = environment.radius(run, person)
    nearby = []
    for other in round_agents(run):
        if other == agent:
            continue
        target = run["agents"][other]
        dx, dy = target["x"] - person["x"], target["y"] - person["y"]
        if max(abs(dx), abs(dy)) <= radius:
            vertical = "north" if dy < 0 else "south" if dy > 0 else ""
            horizontal = "west" if dx < 0 else "east" if dx > 0 else ""
            nearby.append((other, [dx, dy], vertical + horizontal or "here"))
    return nearby


def nearby_destinations(run, agent):
    directions = {}
    for other, _, direction in local_sight(run, agent):
        directions.setdefault(direction, []).append(other)
    return directions


def nearby_agents(run, agent):
    contacts = run["agents"][agent]["contacts"]
    return [
        {"offset_from_you": offset, "direction": direction, **({"id": other} if other in contacts else {})}
        for other, offset, direction in local_sight(run, agent)
    ]


def observe(run, agent, options):
    person = run["agents"][agent]
    x, y = person["x"], person["y"]
    inbox = [messages.agent_view(run, agent, item) for item in messages.visible(run, agent)]
    inbox = [preview(item) for item in inbox]
    # Signal records are stored separately, so other activity cannot crowd out a
    # message before an agent's next observation.
    signals = [preview(signal_view(person, signal)) for signal in visible_signals(person)]
    view = {
        "location": [x, y],
        "actions": options,
        "action_help": {name: ACTION_HELP[name] for name in options},
    }
    if automatic_context_enabled(run, person):
        if person.get("consecutive_waits") and show_wait_count(run):
            view["consecutive_waits"] = person["consecutive_waits"]
        if person.get("turns_on_current_tile") and run.get("show_tile_count"):
            view["turns_on_current_tile"] = person["turns_on_current_tile"]
    if terrain := visible_terrain(run, person):
        view["terrain"] = terrain
    if any("previewed_turns_ago" in item for item in inbox):
        view["action_help"]["read_text"] = "Use a reference and page 1 to reopen earlier mail or read long text."
    if run.get("environment"):
        view["environment"] = environment.view(run, person)
    if person.get("inheritance"):
        view["inheritance"] = [person["inheritance"].copy()]
    if run.get("society"):
        view["society"] = society.view(run, agent)
        if "leave_group" in options and run.get("environment"):
            view["action_help"]["leave_group"] += " The last departure releases group stores on their tiles."
    if "edit_note" in options:
        view["memory_refs"] = options["edit_note"]["note"].copy()
    if memory.cognitive_enabled(run.get("memory_config") or {}):
        view["action_help"]["remember"] += " Use topic = value to record a belief."
    marks = [preview({"ref": ref, "text": mark["text"]}) for ref, mark in mark_at(run, agent)]
    for key, value in (
        ("nearby_agents", nearby_agents(run, agent)), ("marks", marks),
        ("memory", [preview({"ref": f"note:{index}", "text": text}) if len(text) > PREVIEW_CHARS else text
                    for index, text in observed_notes(person) if "remember" in options]), ("messages", inbox),
        ("receipts", [text[:PREVIEW_CHARS] for text in person.get("receipts", [])]),
        ("groups", group_view(run, agent)), ("signals", signals),
    ):
        if value:
            view[key] = value
    if (page := person.get("text_page")) and page["ref"] in options.get("read_text", {}).get("ref", []):
        view["text_page"] = page
    for key, entries in social.observe(run, agent).items():
        if entries or key == "public_board" and "post_public" in options:
            if key == "public_board":
                entries = [preview(item) for item in entries]
            elif key == "group_links":
                entries = [{**item, "posts": [preview(post) for post in item["posts"]]} for item in entries]
            view[key] = entries
    if folder := workspace.view_for(run, agent, person):
        view["folder"] = folder
    return view


def add_inbox(run, agent, item, group=None):
    messages.add_inbox(run, agent, item, group)


def send_signal(run, text, ref, target: str | list[str] | None = None, thread=None):
    if isinstance(target, str):
        target = [target]
    arrived = round_agents(run)
    recipients = arrived if target is None else [agent for agent in dict.fromkeys(target) if agent in arrived]
    scope = "all" if target is None else "private" if len(recipients) == 1 else "selected"
    for agent in recipients:
        signals = run["agents"][agent]["signals"]
        previous = next((item for item in reversed(signals) if item["thread"] == thread), None)
        entry = {"ref": secrets.token_hex(5), "thread": thread or ref, "text": text, "seen": False,
                 "sent_turn": run["turns"], "source": ref}
        if previous:
            entry["previous"] = previous["ref"]
        signals.append(entry)
    run["signal_count"] += 1
    return {"kind": "signal", "ref": ref, "thread": thread or ref, "text": text, "recipients": recipients,
            "scope": scope, "turn": run["turns"], "round": run["round"],
            "deliveries": {agent: run["agents"][agent]["signals"][-1]["ref"] for agent in recipients}}


def acknowledge_signals(run, agent, view, attempt=None):
    delivered = {signal["ref"] for signal in view.get("signals", [])}
    for signal in run["agents"][agent]["signals"]:
        if signal["ref"] in delivered and not signal["seen"]:
            signal["seen"] = True
            signal["seen_attempt"] = attempt


def add_mark(run, agent, text, ref):
    person = run["agents"][agent]
    run["marks"][ref] = {"author": agent, "x": person["x"], "y": person["y"], "text": text}
    person["sight"] = (person["sight"] + [ref])[-6:]


def tile_encounters(run):
    encounters = []
    present = round_agents(run)
    # advance() has already incremented the round when resolving its last move.
    # Guests due at turnover must meet the incoming roster, never the outgoing one.
    state = run.get("generations")
    if state and generations.next_round(state) == run["round"]:
        present = [a for a in present if run["agents"][a]["joined"] < run["round"]]
    for first, second in combinations(present, 2):
        a, b = run["agents"][first], run["agents"][second]
        if (a["x"], a["y"]) != (b["x"], b["y"]) or not contact(run, first, second, "tile"):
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
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return "Action contains invalid Unicode."
        if isinstance(rules, list) and value not in rules:
            return "Unknown reference or direction."
        if isinstance(rules, int) and (not value.strip() or len(value) > rules):
            return "Text outside allowed length."
        if rules == FREE_TEXT and not value.strip():
            return "Text cannot be blank."
        if rules == PAGE_NUMBER and not valid_page(value):
            return "Enter a positive page number."
    return None


def apply(run, agent, action, ref, *, nearby=None, file_bases=None, tool_snapshot=None):
    person = run["agents"][agent]
    kind = action["action"]
    if kind in generations.HELP:
        options = generations.actions_for(run, person) if run.get("generations") else {}
        if error := action_error(options, action):
            return {"kind": "invalid", "agent": agent, "text": error}
        return generations.act(run, agent, action, ref)
    if kind == "answer_mark" and run["marks"].get(action["to"], {}).get("author") not in run["agents"]:
        return {"kind": "invalid", "agent": agent, "text": "This mark's author is unavailable."}
    if kind in society.ACTIONS:
        options = society.actions_for(run, agent) if run.get("society") else {}
        if error := action_error(options, action):
            return society.invalid(agent, error)
        return society.act(run, agent, action, ref)
    if kind in environment.ACTIONS:
        if not run.get("environment"):
            return {"kind": "invalid", "agent": agent, "text": "Interactive environment is off."}
        return environment.act(run, agent, action)
    if kind in social.GROUP_ACTIONS:
        return social.apply(run, agent, action, ref)
    if kind in workspace.ACTIONS:
        if kind in workspace.TOOL_HELP and tool_snapshot is None:
            if error := action_error(workspace.available_actions(run, agent, FREE_TEXT), action):
                return {"kind": "invalid", "agent": agent, "text": error}
        return workspace.act(run, agent, person, action, ref, file_bases, tool_snapshot)
    if kind == "read_text":
        target, page = action["ref"], int(action["page"])
        text = text_sources(run, agent).get(target)
        if text is None or page > page_count(text):
            return {"kind": "invalid", "agent": agent, "text": "Text or page unavailable."}
        # Reopening a short message restores its preview. Do not keep offering
        # the same one-page read while the whole message is on screen.
        if page_count(text) == 1:
            for item in messages.visible(run, agent):
                if item.get("ref") == target and messages.earlier_mail(person, item):
                    item.pop("preview_turn")
                    person.pop("text_page", None)
                    return {"kind": kind, "agent": agent, "ref": target, "page": page}
        person["text_page"] = {"ref": target, "page": page, "pages": page_count(text), "text": page_text(text, page)}
        return {"kind": kind, "agent": agent, "ref": target, "page": page}
    if kind in ("say_nearby", "reply_message"):
        if nearby is None:
            nearby = nearby_destinations(run, agent)
        if kind == "reply_message":
            return messages.respond(run, agent, action, ref, nearby)
        return messages.publish(run, agent, kind, ref, action["text"],
                                nearby=nearby.get(action["direction"], ()))
    text = action.get("text", "")
    event = {"kind": kind, "agent": agent}
    if text:
        event["text"] = text
    if kind == "move":
        dx, dy = DIRECTIONS[action["direction"]]
        person["x"] += dx
        person["y"] += dy
        person["sight"] = []
        event["direction"] = action["direction"]
        if run.get("disable_inspect_terrain") and workspace.discover(run, person):
            event["workspace_found"] = True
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
            event["reply_to"] = action["to"]
            other = run["marks"][action["to"]]["author"]
            event["to"] = other
            if agent != other:
                event["contact"] = contact(run, agent, other, "mark")
                add_inbox(run, other, {"from": agent, "text": text, "via": "mark", "text_ref": ref})
                add_inbox(run, agent, {"from": other, "text": run["marks"][action["to"]]["text"], "via": "mark",
                                       "text_ref": action["to"]})
                messages.receipt(run, agent, "Mark reply delivered.")
    elif kind == "remember":
        ids = note_ids(person)
        person["notes_written"] = person.get("notes_written", len(person["notes"])) + 1
        ids.append(person["notes_written"])
        if memory.cognitive_enabled(run.get("memory_config") or {}):
            event["note"] = f"note:{ids[-1]}"
            if len(ids) > MAX_NOTES:
                event["retired_note"] = f"note:{ids[0]}"
            person["note_ids"] = ids[-MAX_NOTES:]
        person["notes"].append(text)
        del person["notes"][:-MAX_NOTES]
    elif kind in ("edit_note", "forget_note"):
        ids = note_ids(person)
        note = action["note"]
        if note not in choices(run, agent).get(kind, {}).get("note", []):
            return {"kind": "invalid", "agent": agent, "text": "Note unavailable."}
        index = ids.index(int(note.split(":")[1]))
        event["note"] = note
        if kind == "edit_note":
            person["notes"][index] = text
        else:
            del person["notes"][index]
            del ids[index]
        person["note_ids"] = ids
        if person.get("text_page", {}).get("ref") == note:
            person.pop("text_page")
    elif kind == "direct":
        return messages.publish(run, agent, kind, ref, text, to=action["to"])
    elif kind == "answer_signal":
        signal = next(signal for signal in person["signals"] if signal["ref"] == action["to"])
        event["ref"] = signal["thread"]
        event["reply_to"] = signal["ref"]
        event["quoted"] = signal["text"]
        signal.setdefault("replies", []).append({"text": text, "turn": run["turns"] + 1})
        messages.receipt(run, agent, "Signal reply delivered.")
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
            inviter = group.get("inviters", {}).pop(agent, None)
            if inviter:
                messages.receipt(run, inviter, f"Agent {agent} accepted your invitation to {group['name']}.")
        elif kind == "leave_group":
            group["members"].remove(agent)
            person["inbox"] = [(item, g) for item, g in person["inbox"] if g != key]
            if run.get("society") and not group["members"]:
                if released := society.release_stores(run, key):
                    event["released"] = released
        elif kind == "invite":
            other = action["to"]
            event["to"] = other
            if other in group["members"] or other in group["invited"]:
                return {"kind": "invalid", "agent": agent, "text": "That contact has already joined or received an invitation."}
            group["invited"].append(other)
            group.setdefault("inviters", {})[other] = agent
            messages.receipt(run, agent, "Group invitation sent.")
        else:
            return messages.publish(run, agent, kind, ref, text, group=key)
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
        "round_limit": run.get("round_limit"),
        "local_slots": run.get("local_slots", 1),
        "disable_inspect_terrain": run.get("disable_inspect_terrain", False),
        "spatial_memory": run.get("spatial_memory", False),
        "show_wait_count": show_wait_count(run),
        "show_tile_count": run.get("show_tile_count", False),
        "agent_tools": run.get("agent_tools", False),
        **({"branch": run["branch"]} if run.get("branch") else {}),
        **{key: run[key] for key in ("limits", "batch") if key in run},
        **({"environment": environment.observer_view(run)} if run.get("environment") else {}),
        **({"society": society.observer_view(run)} if run.get("society") else {}),
        **({"generations": generations.observer_view(run)} if run.get("generations") else {}),
        "agents": [
            {**{key: person[key] for key in ("x", "y", "origin", "last", "turns", "notes", "contacts", "provider", "budget", "calls", "joined")},
             "id": agent, "model": person.get("model"),
             **{k: person[k] for k in ("generation", "predecessor", "workspace_inherited") if k in person},
             **({"inventory": person["inventory"].copy()} if run.get("environment") else {})}
            for agent, person in run["agents"].items()
        ],
        "marks": [{"x": mark["x"], "y": mark["y"], "ref": ref} for ref, mark in run["marks"].items()],
        "groups": [{"ref": ref, "name": group["name"], "members": group["members"]}
                   for ref, group in run["groups"].items()],
        "signals": run["signal_count"],
        "scheduled_signals": list(run.get("scheduled_signals", {}).values()),
        "workspace": workspace.observer_view(run),
        "board": social.observer_view(run),
        "group_links": [{"ref": ref, "groups": link["groups"]} for ref, link in run.get("group_links", {}).items()],
        "memory_config": run.get("memory_config"),
    }
