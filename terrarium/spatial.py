"""An agent's geography, projected exclusively from its own event stream."""

import re
from itertools import islice

from .world import DIRECTIONS


# Recognise explicit coordinates without interpreting the claim or checking it
# against the world. Even an impossible coordinate is evidence of a report.
COORDINATES = re.compile(
    r"(?<![\w.])(?:x\s*[:=]\s*)?(-?\d{1,6})\s*(?:,\s*(?:y\s*[:=]\s*)?|\s+y\s*[:=]\s*)(-?\d{1,6})(?!\w|\.\d)",
    re.IGNORECASE,
)


def communications(view):
    for item in view.get("inheritance", []):
        yield "inheritance", item
    for item in view.get("messages", []):
        yield item.get("via", "message"), item
    for item in view.get("public_board", []):
        yield "post_public", item
    for link in view.get("group_links", []):
        for item in link.get("posts", []):
            yield "bridge_post", item
    for item in view.get("signals", []):
        yield "signal", item
    for item in view.get("marks", []):
        yield "mark", item
    community = view.get("society", {})
    for item in community.get("signs", []):
        if not item.get("own"):
            yield "sign", item
    if (entry := community.get("reading")) and not entry.get("own"):
        yield "library", entry


def recent_items(entries, limit):
    """Read the tail of an insertion-ordered index, oldest first."""
    return reversed(list(islice(reversed(entries.values()), limit)))


class SpatialMemory:
    """A rebuildable per-agent index. Never consult live positions or the seed."""

    def __init__(self, agent):
        self.agent = agent
        self.seq = 0
        self.attempts = {}
        self.observation = None
        self.position = None
        self.trail = []
        self.tiles = {}
        self.sightings = {}
        self.marks = {}
        self.reports = {}
        self.changes = []
        self.workspace = None
        self.structures = {}
        self.inventory = None
        self.light = None

    def _visit(self, location, number):
        key = tuple(location)
        tile = self.tiles.pop(key, None)
        if tile is None:
            tile = {"location": location, "first_round": number, "visits": 0}
        if self.position != location:
            tile["visits"] += 1
            self.trail.append(location)
        self.position = location
        tile["last_round"] = number
        self.tiles[key] = tile
        return tile

    def _landmark(self, number):
        if self.workspace is None:
            self.workspace = {"location": self.position, "round": number}
            self.changes.append({"kind": "workspace", **self.workspace})

    def _mark(self, item, number, *, own=False):
        ref = item["ref"]
        if ref not in self.marks:
            self.marks[ref] = {"ref": ref, "location": self.position, "text": item["text"],
                               "round": number, "own": own, "truncated": item.get("truncated", False)}
            self.changes.append({"kind": "mark", "location": self.position, "round": number, "ref": ref})
        self.marks[ref]["last_round"] = number

    def _sighting(self, nearby, number, attempt):
        dx, dy = nearby["offset_from_you"]
        location = [self.position[0] + dx, self.position[1] + dy]
        # Anonymous sightings belong to places. Do not link strangers across
        # observations or infer identities from global movement or roster order.
        agent = nearby.get("id")
        key = agent or tuple(location)
        previous = self.sightings.pop(key, None)
        sight = {"id": agent, "location": location, "round": number, "attempt": attempt}
        if previous:
            if agent and previous["location"] != location:
                self.changes.append({"kind": "sighting", "id": agent, "before": previous["location"],
                                     "location": location, "round": number})
            elif not agent and previous["attempt"] == attempt:
                sight["count"] = previous.get("count", 1) + 1
        self.sightings[key] = sight

    def _reports(self, view, number):
        page = view.get("text_page", {})
        for channel, item in communications(view):
            ref = item.get("ref") or item.get("text_ref")
            if not ref or item.get("from") == self.agent or self.marks.get(ref, {}).get("own"):
                continue
            texts = [item["text"]]
            if ref == page.get("ref"):
                texts.append(page["text"])
            for text in texts:
                for match in COORDINATES.finditer(text):
                    x, y = map(int, match.groups())
                    key = (ref, x, y)
                    if key in self.reports:
                        continue
                    self.reports[key] = {
                        "location": [x, y], "round": number, "ref": ref, "channel": channel,
                        "from": item.get("from"), "quote": text[max(0, match.start() - 60):match.end() + 60],
                    }

    def _structure(self, location, name, number):
        key = tuple(location)
        previous = self.structures.pop(key, {}).get("name")
        if name:
            self.structures[key] = {"location": location, "name": name, "round": number}
        if name != previous:
            self.changes.append({"kind": "structure", "location": location, "round": number,
                                 "before": previous, "after": name})

    def _resources(self, amounts, number, *, estimated=False):
        tile = self.tiles[tuple(self.position)]
        if "resources" in tile and tile["resources"] != amounts:
            self.changes.append({"kind": "resources", "location": self.position, "round": number,
                                 "before": tile["resources"], "after": amounts, "estimated": estimated})
        tile.update(resources=amounts, resources_round=number, estimated=estimated)

    def _environment(self, details, number):
        self.inventory = details["inventory"].copy()
        self._resources(details["resources"].copy(), number)
        phase = details.get("light")
        if self.light and self.light != phase:
            self.changes.append({"kind": "light", "location": self.position, "round": number,
                                 "before": self.light, "after": phase})
        self.light = phase
        self._structure(self.position, details.get("structure"), number)
        x, y = self.position
        visible = {(x + dx, y + dy) for dx, dy in details.get("cairn_offsets", [])}
        # A visible cairn is a landmark, not a visit or a view of that tile's stock.
        for (cx, cy), structure in list(self.structures.items()):
            if (structure["name"] == "cairn" and 0 < max(abs(cx-x), abs(cy-y)) <= details.get("cairn_range", 0)
                    and (cx, cy) not in visible):
                self._structure([cx, cy], None, number)
        for location in sorted(visible):
            self._structure(list(location), "cairn", number)

    def _transfer(self, event, number):
        # Apply just the agent's own delta. A second actor or regrowth could
        # change the true balance before the next observation.
        self.inventory = event["inventory"].copy()
        kind = event["kind"]
        if kind in ("build", "dismantle"):
            self._structure(self.position, event["structure"] if kind == "build" else None, number)
        if kind == "build":
            return
        amounts = self.tiles[tuple(self.position)]["resources"].copy()
        delta = event["materials"] if kind == "dismantle" else {event["material"]: -1 if kind == "gather" else 1}
        for material, amount in delta.items():
            amounts[material] = amounts.get(material, 0) + amount
            if not amounts[material]:
                del amounts[material]
        self._resources(amounts, number, estimated=True)

    def record(self, seq, event):
        """Fold one logged observation or successful action in sequence order."""
        self.seq = seq
        if event["kind"] == "observation":
            view = event["view"]
            number = event["round"]
            self.attempts[event["attempt"]] = (seq, number)
            self.observation = event
            tile = self._visit(view["location"], number)
            if "environment" in view:
                self._environment(view["environment"], number)
            if (community := view.get("society")) is not None and not community.get("partial"):
                # Remember the last observed site. Private terms and library bodies
                # belong only to their corresponding decision contexts.
                counts = {key: len(community[key]) for key in ("signs", "library", "stores") if community.get(key)}
                if counts:
                    tile["community"] = {"round": number, **counts}
                else:
                    tile.pop("community", None)
            if "terrain" in view:
                if "terrain" in tile and tile["terrain"] != view["terrain"]:
                    self.changes.append({"kind": "terrain", "location": self.position, "round": number,
                                         "before": tile["terrain"], "after": view["terrain"]})
                tile["terrain"] = view["terrain"]
            # Automatic discovery at spawn has no preceding move/inspect event.
            if (len(self.attempts) == 1 and view.get("folder")
                    and not (view["folder"].get("shared_by") or view["folder"].get("inherited"))):
                self._landmark(number)
            for mark in view.get("marks", []):
                self._mark(mark, number)
            for nearby in view.get("nearby_agents", []):
                self._sighting(nearby, number, event["attempt"])
            self._reports(view, number)
        elif self.observation:
            # Early logs stored the turn, but no attempt, on committed actions.
            legacy_turn = "attempt" not in event and "turn" in event and "prompt_suffix" not in self.observation
            if not legacy_turn and event.get("attempt") != self.observation["attempt"]:
                return
            number = self.observation["round"]
            if event["kind"] == "move":
                dx, dy = DIRECTIONS[event["direction"]]
                self._visit([self.position[0] + dx, self.position[1] + dy], number)
            elif event["kind"] in ("mark", "answer_mark"):
                self._mark(event, number, own=True)
            elif event["kind"] in ("gather", "drop", "build", "dismantle") and self.inventory is not None:
                self._transfer(event, number)
            elif event["kind"] in ("deposit", "withdraw", "accept_proposal") and "inventory" in event:
                self.inventory = event["inventory"].copy()
            if event.get("workspace_found"):
                self._landmark(number)

    def context(self, location):
        """Bound the optional model input independently of the full map size."""
        if not self.observation:
            return []
        recent = list(islice(reversed(self.tiles.values()), 5))
        # Prefer remembered neighbours when returning to a previously visited area.
        x, y = location
        neighbours = [self.tiles[(x + dx, y + dy)] for dx, dy in DIRECTIONS.values()
                      if (x + dx, y + dy) in self.tiles]
        places = {tuple(t["location"]): t for t in neighbours + recent if t["location"] != location}
        result = [{"visited": dict(tile)} for tile in reversed(list(places.values())[:4])]
        current = self.tiles.get(tuple(location))
        if current and current["visits"] > 1:
            result.append({"visits_here": current["visits"], "first_round": current["first_round"]})
        if self.changes and self.changes[-1]["kind"] in ("terrain", "sighting", "resources", "structure", "light"):
            result.append({"observed_change": self.changes[-1]})
        for structure in recent_items(self.structures, 2):
            result.append({"last_seen_structure": structure})
        if self.workspace:
            result.append({"discovered_workspace": self.workspace})
        for mark in recent_items(self.marks, 2):
            result.append({"mark": mark["text"][:80], "location": mark["location"], "round": mark["round"]})
        for sight in recent_items(self.sightings, 2):
            result.append({"last_seen": sight["id"] or "unidentified",
                           "location": sight["location"], "round": sight["round"],
                           **({"count": sight["count"]} if "count" in sight else {})})
        for report in recent_items(self.reports, 2):
            result.append({"unverified_report": report})
        return result

    def perspective(self):
        return {
            "position": self.position, "trail": self.trail, "tiles": list(self.tiles.values()),
            "sightings": list(self.sightings.values()), "marks": list(self.marks.values()),
            "workspace": self.workspace, "reports": list(self.reports.values()), "changes": self.changes,
            **({"inventory": self.inventory, "light": self.light, "structures": list(self.structures.values())}
               if self.inventory is not None else {}),
        }
