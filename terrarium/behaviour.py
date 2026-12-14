"""Observer-only measurements over ordered, run-local SQLite events."""

from collections import Counter, defaultdict
from itertools import combinations

from . import environment, generations, messages, workspace
from .habitat import dimensions
from .spatial import communications
from .text import statements, visible_prose
from .world import DIRECTIONS

EXAMPLE_LIMIT = 30
CHANNELS = messages.MESSAGE_ACTIONS - {"reply_message"}
PUBLICATIONS = CHANNELS | {"mark", "answer_mark", "post_sign", "publish_entry", "leave_legacy"}
TOOL_EDITS = {"make_tool", "write_file", "append_file", "merge_draft"}
SUPPLY = {"gather", "drop", "build", "dismantle", "deposit", "withdraw"}
METRICS = (
    "tiles", "moves", "revisits", "inspections", "contacts", "introductions", "groups_joined",
    "sent", "deliveries", "shown", "replies", "publications", "readings", "claims", "echoes",
    "versions", "executions", "cross_author", "pipelines", "documented",
    "gathered", "trades", "deposits", "withdrawals", "carried", "stored", "built", "available",
    "departures", "arrivals", "legacies", "inherited_messages", "inherited_workspace", "inherited_units",
    "earlier_sources", "generation_matches", "earlier_tools",
)


def claims(text):
    return {(topic, value.casefold()): quote for topic, value, quote in statements(text)}


class Network:
    """Track the action that first connected each pair, including indirect introductions."""

    def __init__(self):
        self.members = defaultdict(set)
        self.links = defaultdict(set)
        self.origins = {}

    def connect(self, people, via, seq):
        for pair in combinations(sorted(people), 2):
            self.origins.setdefault(pair, (via, seq))

    def record(self, event):
        kind, actor, seq = event["kind"], event["agent"], event["seq"]
        if (kind == "meet" or event.get("contact")) and event.get("to"):
            self.connect({actor, event["to"]}, kind, seq)
        if kind in {"create_group", "join_group"}:
            group = event["group"]
            self.members[group].add(actor)
            self.connect(self.members[group], "group", seq)
            for other in sorted(self.links[group]):
                self.connect(self.members[group] | self.members[other], "link", seq)
        elif kind == "leave_group":
            self.members[event["group"]].discard(actor)
        elif kind == "departure":
            for members in self.members.values():
                members.discard(actor)
        elif kind == "accept_group":
            a, b = event["groups"]
            self.links[a].add(b)
            self.links[b].add(a)
            self.connect(self.members[a] | self.members[b], "link", seq)


class Behaviour:
    def __init__(self, run):
        self.run = run
        self.width, self.height = dimensions(run)
        self.relative = "memory_config" not in run or "coordinate_hint" in run
        self.people = generations.people(run)
        self.arrivals = {}
        self.agents = {a: Counter(tiles=0, moves=0, revisits=0, contacts=0, sent=0, shown=0, replies=0,
                                 claims=0, echoes=0, executions=0, versions=0, gathered=0)
                       for a in self.people}
        self.values = dict.fromkeys(METRICS, 0)
        self.examples = defaultdict(list)
        self.records = Counter()
        self.paths = defaultdict(list)
        self.visits = defaultdict(set)
        self.tiles = set()
        self.latest = {}
        self.network = Network()
        self.channels = defaultdict(lambda: Counter(sent=0, deliveries=0, shown=0, replies=0))
        self.sources = {}
        self.seen = {}
        self.shown_claims = set()
        self.first_claim = {}
        self.expressed = set()
        self.tools = defaultdict(lambda: Counter(versions=0, executions=0, cross_author=0))
        self.revisions = {}

    def evidence(self, key, label, *seqs):
        self.records[key] += 1
        if len(self.examples[key]) < EXAMPLE_LIMIT:
            self.examples[key].append({"label": label, "events": list(dict.fromkeys(s for s in seqs if s))})

    def count(self, key, agent, label, *seqs, amount=1):
        self.values[key] += amount
        self.agents[agent][key] += amount
        self.evidence(key, label, *seqs)

    def earlier(self, sender, recipient):
        return self.people[sender].get("generation", 1) < self.people[recipient].get("generation", 1)

    def visit(self, agent, point, seq, move=None):
        x, y = point
        label = f"@{agent} · ({x}, {y})"
        if move and point in self.visits[agent]:
            self.count("revisits", agent, label, seq, move)
        if not self.paths[agent] or self.paths[agent][-1][:2] != [x, y]:
            self.paths[agent].append([x, y, move or seq])
        self.visits[agent].add(point)
        if point not in self.tiles:
            self.tiles.add(point)
            self.evidence("tiles", label, seq, move)

    def observe(self, event):
        agent, seq, view = event["agent"], event["seq"], event["view"]
        point = None
        if loc := view.get("location"):
            x, y = loc
            if self.relative:
                ox, oy = self.people[agent]["origin"]
                x, y = x + ox, y + oy
            point = (x, y)
            self.visit(agent, point, seq)
        self.latest[agent] = (event.get("attempt"), seq, point)
        for channel, item in communications(view):
            ref = item.get("ref") or item.get("text_ref")
            if channel == "signal" or ref not in self.sources:
                continue
            sender, kind, origin, published = self.sources[ref]
            if sender == agent:
                continue
            key = (agent, ref)
            if key not in self.seen:
                self.seen[key] = seq
                label = f"@{sender} → @{agent} · {kind.replace('_', ' ')}"
                if self.earlier(sender, agent):
                    self.count("earlier_sources", agent, label, origin, seq)
                if kind == "leave_legacy":
                    self.count("inherited_messages", agent, label, origin, self.arrivals.get(agent), seq)
                if kind in CHANNELS:
                    self.channels[kind]["shown"] += 1
                    self.count("shown", agent, f"@{sender} → @{agent} · {kind}", origin, seq)
                elif kind == "publish_entry":
                    self.count("readings", agent, f"@{agent} saw an entry by @{sender}", origin, seq)
            if not published:
                continue
            shown = claims(visible_prose(item, view.get("text_page", {})))
            for claim, quote in shown.items():
                if claim not in published or (agent, ref, claim) in self.shown_claims:
                    continue
                self.shown_claims.add((agent, ref, claim))
                self.count("claims", agent, f"@{sender} → @{agent} · {quote}", origin, seq)
                self.first_claim.setdefault((agent, claim), (sender, origin, seq))

    def expression(self, event):
        agent, kind, seq = event["agent"], event["kind"], event["seq"]
        written = claims(event.get("text", ""))
        if kind in PUBLICATIONS:
            if ref := event.get("ref"):
                self.sources[ref] = (agent, kind, seq, written)
            if kind in CHANNELS:
                counts = self.channels[kind]
                counts["sent"] += 1
                self.count("sent", agent, f"@{agent} · {kind}", seq)
                recipients = event.get("recipients", [])
                if recipients:
                    counts["deliveries"] += len(recipients)
                    self.count("deliveries", agent, f"@{agent} · {kind} · {len(recipients)} recipients",
                               seq, amount=len(recipients))
                target = event.get("reply_to")
                if (agent, target) in self.seen and self.sources[target][1] in CHANNELS:
                    counts["replies"] += 1
                    self.count("replies", agent, f"@{agent} · {kind}", self.sources[target][2],
                               self.seen[agent, target], seq)
            elif kind == "leave_legacy":
                self.count("legacies", agent, f"@{agent} · Message for successor", seq)
            else:
                self.count("publications", agent, f"@{agent} · {kind}", seq)
        # A repeated statement is evidence of matching text, never of intent.
        for claim, quote in written.items():
            key = (agent, claim)
            if key in self.first_claim and key not in self.expressed:
                sender, original, shown = self.first_claim[key]
                label = f"@{sender} → @{agent} · {quote} · {kind}"
                self.count("echoes", agent, label, original, shown, seq)
                if self.earlier(sender, agent):
                    self.count("generation_matches", agent, label, original, shown, seq)
            self.expressed.add(key)

    def tool(self, event):
        agent, kind, seq = event["agent"], event["kind"], event["seq"]
        name = event.get("file", "")
        if not name.endswith(".tool"):
            return
        label = f"@{agent} · {name}"
        ref = event.get("revision")
        if kind in TOOL_EDITS | {"workspace_conflict"} and ref:
            self.revisions[ref] = (agent, seq)
            if kind != "workspace_conflict":
                self.tools[name]["versions"] += 1
                self.count("versions", agent, label, seq)
        elif kind == "document_tool":
            self.count("documented", agent, label, seq)
        elif kind in workspace.TOOL_RUNS:
            author, edit = self.revisions.get(ref, (None, None))
            self.tools[name]["executions"] += 1
            self.count("executions", agent, label, edit, seq)
            if author and author != agent:
                self.tools[name]["cross_author"] += 1
                self.count("cross_author", agent, f"{label} · revision by @{author}", edit, seq)
                if self.earlier(author, agent):
                    self.count("earlier_tools", agent, f"{label} · revision by @{author}", edit, seq)
            if len(event.get("steps", [])) > 1:
                self.count("pipelines", agent, label, edit, seq)

    def supply(self, event):
        kind, seq = event["kind"], event["seq"]
        trade = kind == "accept_proposal" and event.get("type") == "trade"
        released = kind in ("leave_group", "stores_released") and event.get("released")
        if not (kind in SUPPLY or released or trade or event.get("regrown")):
            return
        agent = event.get("agent")
        action = "trade" if trade else "release" if released else kind
        label = f"@{agent} · {action}" if agent else "Store release" if released else "Regrowth"
        if material := event.get("material") or event.get("give") or event.get("structure"):
            label += " · " + material
        counters = {"trade": "trades", "gather": "gathered", "deposit": "deposits", "withdraw": "withdrawals"}
        if action in counters:
            self.count(counters[action], agent, label, seq)
        if action in {"gather", "drop", "trade", "build", "deposit", "withdraw"}:
            self.evidence("carried", label, seq)
        if action in {"deposit", "withdraw", "release"}:
            self.evidence("stored", label, seq)
        if action in {"build", "dismantle"}:
            self.evidence("built", label, seq)
        if action in {"gather", "drop", "release", "dismantle", "environment_change"}:
            self.evidence("available", label, seq)

    def record(self, event):
        kind, seq = event["kind"], event["seq"]
        if kind == "started" and self.run.get("environment"):
            self.evidence("available", "Starting habitat and seed", seq)
        if self.run.get("environment"):
            self.supply(event)
        agent = event.get("agent")
        if agent not in self.agents:
            return
        if kind == "observation":
            self.observe(event)
            return
        if "turn" not in event or kind in {"invalid", "skipped", "error"}:
            return
        self.network.record(event)
        if kind == "departure":
            label = f"@{agent} · Left after round {event['round'] - 1}"
            self.count("departures", agent, label, seq)
            if event.get("dropped"):
                self.evidence("available", label, seq)
                self.evidence("carried", label, seq)
        elif kind == "arrival":
            label = f"@{event['predecessor']} → @{agent} · Generation {event['generation']}"
            self.arrivals[agent] = seq
            self.count("arrivals", agent, label, seq)
            if event.get("workspace"):
                self.count("inherited_workspace", agent, label, seq)
            if units := sum(event.get("inventory", {}).values()):
                self.count("inherited_units", agent, label, seq, amount=units)
                self.evidence("carried", label, seq)
        elif kind == "move":
            direction = event.get("direction")
            self.count("moves", agent, f"@{agent} · {direction}", seq)
            attempt, observed, location = self.latest.get(agent, (None, None, None))
            if location and direction in DIRECTIONS and event.get("attempt", attempt) == attempt:
                dx, dy = DIRECTIONS[direction]
                self.visit(agent, (location[0] + dx, location[1] + dy), observed, seq)
        elif kind == "inspect":
            self.count("inspections", agent, f"@{agent} inspected a tile", seq)
        elif kind == "join_group":
            self.count("groups_joined", agent, f"@{agent} · {event['group']}", seq)
        if kind in PUBLICATIONS | {"remember", "edit_note"}:
            self.expression(event)
        if "file" in event:
            self.tool(event)

    def finish(self):
        self.values["tiles"] = len(self.tiles)
        edges = []
        agents = {}
        # Departures remove live permissions. The earlier leaver's snapshot
        # preserves both ends of each historical contact for the observer.
        contacts = defaultdict(set)
        for a, person in self.people.items():
            for b in person["contacts"]:
                contacts[a].add(b)
                contacts[b].add(a)
        possible = len(self.people) * (len(self.people) - 1) // 2
        if self.run.get("generations"):
            possible = sum(
                max(a["joined"], b["joined"]) <= min(a.get("departed", self.run["round"]),
                                                     b.get("departed", self.run["round"]))
                for a, b in combinations(self.people.values(), 2)
            )
        for a, person in self.people.items():
            agents[a] = {**self.agents[a], "tiles": len(self.visits[a]), "contacts": len(contacts[a]),
                         **{k: person[k] for k in ("generation", "joined", "departed", "predecessor") if k in person}}
            for b in sorted(contacts[a]):
                if b <= a:
                    continue
                via, seq = self.network.origins.get((a, b), ("saved state", None))
                edges.append({"a": a, "b": b, "via": via, "seq": seq})
                self.values["contacts"] += 1
                if seq:
                    label = f"@{a} ↔ @{b} · {via}"
                    self.evidence("contacts", label, seq)
                    if via in ("group", "link"):
                        self.values["introductions"] += 1
                        self.evidence("introductions", label, seq)
        totals = None
        if self.run.get("environment"):
            totals = environment.observer_view(self.run)["totals"]
            for key in ("carried", "stored", "built", "available"):
                self.values[key] = sum(row.get(key, 0) for row in totals.values())
            for a, person in self.run["agents"].items():
                agents[a]["inventory"] = person["inventory"].copy()
        return {
            "turns": self.run["turns"], "branch": self.run.get("branch"),
            "width": self.width, "height": self.height, "relative": self.relative,
            "possible_pairs": possible,
            "generations": generations.observer_view(self.run) if self.run.get("generations") else None,
            "agents": agents, "paths": self.paths, "edges": edges, "channels": self.channels,
            "tools": self.tools, "materials": totals,
            "metrics": {key: {"value": value, "examples": self.examples[key], "records": self.records[key]}
                        for key, value in self.values.items()},
        }
