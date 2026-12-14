"""Private evidence and relationships reconstructed from one agent's logged experience."""

from .memory import retention
from .spatial import communications
from .text import statements, terrain_topic, visible_prose


def status_of(active):
    if not active:
        return "withdrawn"
    if len({row["value"].casefold() for row in active}) > 1:
        return "contested"
    kinds = {row["kind"] for row in active}
    if "observation" in kinds:
        return "observed"
    if len({row["from"] for row in active if row.get("from")}) > 1:
        return "corroborated"
    return "assumption" if "assumption" in kinds else "reported"


class CognitiveMemory:
    """Materialise a dated history and the latest assertion from each source."""

    def __init__(self, agent, config):
        self.agent = agent
        self.config = config
        self.seq = 0
        self.attempt = self.number = 0
        self.relationships = {}
        self.beliefs = {}
        self.notes = {}
        self.sent_claims = []
        self.reflections = []
        self._seen = {}
        self._own_marks = set()
        self._changes = set()

    def _interaction(self, other, kind):
        if not other or other == self.agent:
            return
        peer = self.relationships.setdefault(other, {
            "agent": other, "first_round": self.number, "sent": 0, "received": 0, "sightings": 0,
        })
        if kind == "sightings":
            if peer.get("last_seen") == self.number:
                return
            peer["last_seen"] = self.number
        if kind:
            peer[kind] += 1
        peer["last_round"] = self.number

    def _evidence(self, topic, source, value, kind, *, channel, ref=None, sender=None, quote=None):
        topic_data = self.beliefs.setdefault(topic, {
            "id": f"b{len(self.beliefs) + 1}", "topic": topic, "active": {}, "history": [],
        })
        active = topic_data["active"]
        previous = active.get(source)
        if kind == "observation" and previous and previous["value"] == value:
            previous["last_round"] = self.number
            return
        item = {"revision": len(topic_data["history"]) + 1, "kind": kind, "round": self.number,
                "attempt": self.attempt, "channel": channel, "value": value, "from": sender,
                "ref": ref, "quote": quote}
        if previous:
            item["supersedes"] = previous["revision"]
        if value is None:
            active.pop(source, None)
        else:
            active[source] = item
        item["status"] = status_of(active.values())
        topic_data["history"].append(item)
        if self.config["reflection_interval"]:
            self._changes.add(topic)

    def _observe(self, view):
        if "terrain" in view:
            self._evidence(terrain_topic(view["location"]), "here", view["terrain"], "observation", channel="terrain")
        for other in view.get("actions", {}).get("direct", {}).get("to", []):
            if other not in self.relationships:
                self._interaction(other, None)
        for nearby in view.get("nearby_agents", []):
            self._interaction(nearby.get("id"), "sightings")
        page = view.get("text_page", {})
        for channel, message in communications(view):
            ref = message.get("ref") or message.get("text_ref")
            if not ref or message.get("from") == self.agent or ref in self._own_marks:
                continue
            if ref not in self._seen:
                self._seen[ref] = (message.get("from"), channel, set())
                self._interaction(message.get("from"), "received")
            sender, original_channel, indexed = self._seen[ref]
            text = visible_prose(message, page)
            claims = {topic: (value, quote) for topic, value, quote in statements(text)}
            for topic, (value, quote) in claims.items():
                if topic in indexed:
                    continue
                indexed.add(topic)
                # Two anonymous sources might be different individuals.
                self._evidence(topic, "speaker:" + sender if sender else "anonymous:" + ref,
                               value, "claim", channel=original_channel, ref=ref, sender=sender, quote=quote)

    def _note(self, ref, kind, text=None):
        history = self.notes.setdefault(ref, [])
        history.append({"round": self.number, "attempt": self.attempt, "kind": kind, "text": text})
        previous = history[-2]["text"] if len(history) > 1 else None
        claims = {topic: (value, quote) for topic, value, quote in statements(text or "")}
        for topic in dict.fromkeys(key for key, _, _ in statements(previous or "")):
            if topic not in claims:
                self._evidence(topic, ref, None, "withdrawal", channel=kind, ref=ref)
        for topic, (value, quote) in claims.items():
            self._evidence(topic, ref, value, "assumption", channel=kind, ref=ref, quote=quote)

    def _reflect(self):
        """Summarise changed evidence locally. Never feed a reflection back as evidence."""
        candidates = [self.beliefs[key] for key in self._changes]
        self._changes.clear()
        candidates.sort(key=lambda b: (b["history"][-1]["status"] == "contested",
                                       b["history"][-1]["round"], b["id"]), reverse=True)
        for belief in candidates:
            history = belief["history"]
            last = history[-1]
            if not belief["active"] or (len(history) == 1 and last["kind"] == "observation"):
                continue
            status = last["status"]
            if status == "contested":
                text = "Current accounts disagree."
            elif any(row["status"] == "contested" for row in history):
                text = "Earlier accounts disagreed. The remaining evidence is consistent."
            elif status == "observed":
                text = ("The current accounts match a direct observation." if len(belief["active"]) > 1
                        else "Only a direct observation remains.")
            elif status == "corroborated":
                text = "Multiple named sources agree. No direct observation is recorded."
            else:
                text = "No independent confirmation is recorded."
            self.reflections.append({
                "round": self.number, "attempt": self.attempt, "topic": belief["topic"],
                "status": status, "text": text, "revision": last["revision"],
            })
            break

    def record(self, seq, event):
        self.seq = seq
        if event.get("agent") != self.agent:
            return
        kind = event["kind"]
        if kind == "observation":
            self.attempt = event["attempt"]
            self.number = event["round"]
            self._observe(event["view"])
            return
        if not self.attempt or event.get("attempt") != self.attempt or "turn" not in event:
            return
        if kind in ("remember", "edit_note", "forget_note") and event.get("note"):
            if retired := event.get("retired_note"):
                self._note(retired, "retired")
            self._note(event["note"], kind, event.get("text"))
        if kind in ("mark", "answer_mark"):
            self._own_marks.add(event["ref"])
        if kind == "direct":
            self._interaction(event["to"], "sent")
        if kind in ("direct", "say_nearby", "group_post", "bridge_post", "post_public", "mark", "answer_mark",
                    "post_sign", "publish_entry", "leave_legacy"):
            for topic, value, _ in statements(event["text"]):
                # Sending a statement does not imply believing it. Record the
                # reference for comparison without exposing the recipient list.
                self.sent_claims.append({"topic": topic, "value": value, "channel": kind, "ref": event["ref"],
                                         "round": self.number, "attempt": self.attempt,
                                         "to": event.get("to") if kind == "direct" else None})
        interval = self.config["reflection_interval"]
        if interval and self.number % interval == 0:
            self._reflect()

    def _strength(self, number, last):
        return round(retention(number - last, self.config["decay_half_life"]), 4)

    def _relationships(self, number):
        peers = {key: {**value, "matches": 0, "conflicts": 0,
                       "retention": self._strength(number, value["last_round"])}
                 for key, value in self.relationships.items()}
        for belief in self.beliefs.values():
            observed = belief["active"].get("here")
            if not observed:
                continue
            for row in belief["active"].values():
                if sender := row.get("from"):
                    field = "matches" if row["value"].casefold() == observed["value"].casefold() else "conflicts"
                    peers[sender][field] += 1
        return list(peers.values())

    def _latest(self, belief):
        return max((row.get("last_round", row["round"]) for row in belief["active"].values()),
                   default=belief["history"][-1]["round"])

    def inspect(self, number):
        topics = []
        for belief in self.beliefs.values():
            current = [entry["revision"] for entry in belief["active"].values()]
            topics.append({"topic": belief["topic"], "id": belief["id"], "current": current,
                           "history": belief["history"], "status": belief["history"][-1]["status"],
                           "retention": self._strength(number, self._latest(belief)) if current else None})
        topics.sort(key=lambda b: (b["status"] == "contested", b["history"][-1]["round"]), reverse=True)
        return {"beliefs": topics, "relationships": self._relationships(number),
                "notes": [{"ref": key, "history": value} for key, value in self.notes.items()],
                "reflections": self.reflections, "sent_claims": self.sent_claims}

    def recall(self, number, view):
        """Offer compact source-labelled records for the shared retrieval budget."""
        candidates = []
        query = " ".join(m["text"] for _, m in communications(view)).casefold()
        here = terrain_topic(view["location"])
        for belief in self.beliefs.values():
            rows = list(belief["active"].values())
            # The spatial summary already covers terrain alone.
            if not rows or all(row["kind"] == "observation" for row in rows):
                continue
            topic = belief["topic"]
            last = self._latest(belief)
            status = belief["history"][-1]["status"]
            score = .72 if status == "contested" else .42
            if topic == here or topic in query:
                score += .19
            # Keep distinct alternatives visible even when many sources agree.
            sources, supporting = {}, []
            for row in sorted(rows, key=lambda r: (r["kind"] == "observation", r["round"]), reverse=True):
                evidence = {
                    "value": row["value"], "kind": row["kind"], "round": row["round"],
                    **({"from": row["from"]} if row["from"] else {}),
                    **({"ref": row["ref"]} if row["ref"] else {}),
                }
                key = row["value"].casefold()
                if key in sources:
                    supporting.append(evidence)
                else:
                    sources[key] = evidence
            candidates.append({"id": belief["id"], "type": "belief", "topic": topic, "status": status,
                               "evidence": [*sources.values(), *supporting][:3], "round": last,
                               "score": round(score * self._strength(number, last), 4)})
        nearby = {item.get("id") for item in view.get("nearby_agents", [])}
        for peer in self._relationships(number):
            last = peer["last_round"]
            score = .58 if peer["agent"] in nearby or peer["conflicts"] else .32
            candidates.append({"id": "peer:" + peer["agent"], "type": "relationship", **peer,
                               "score": round(score * peer["retention"], 4)})
        if self.reflections:
            review = self.reflections[-1]
            last = self.beliefs[review["topic"]]["history"][-1]
            if last["revision"] == review["revision"]:
                candidates.append({"id": f"reflection:{review['round']}", "type": "reflection",
                                   "round": review["round"], "topic": review["topic"], "content": review["text"],
                                   "score": round(.62 * self._strength(number, review["round"]), 4)})
        return sorted(candidates, key=lambda row: row["score"], reverse=True)
