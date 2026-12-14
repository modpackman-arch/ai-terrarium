"""Bounded, read-only queries for the observer console."""

import json
import re
from collections import Counter

from pydantic import BaseModel, Field

from .habitat import dimensions


class Search(BaseModel, extra="forbid"):
    q: str = Field("", max_length=160)
    agent: str = Field("", pattern=r"^([0-9]{2})?$")
    kind: str = Field("", max_length=64, pattern=r"^[a-z_]*$")
    before: int = Field(2**63 - 1, gt=0, lt=2**63)
    limit: int = Field(25, ge=1, le=50)


def following_checkpoint(db, run_id, seq):
    """A decision in flight belongs to the next settled frame, if one exists."""
    row = db.execute("""
        SELECT id, seq, event_count, turns FROM checkpoints
        WHERE run_id=? AND seq>=? ORDER BY seq LIMIT 1
    """, (run_id, seq)).fetchone()
    if not row:
        return None
    # Copied branch history and older logs can predate the first frame.
    first = db.execute("SELECT id FROM checkpoints WHERE run_id=? ORDER BY id LIMIT 1", (run_id,)).fetchone()
    if first["id"] == row["id"] and seq < row["seq"] - row["event_count"] + 1:
        return None
    return {"id": row["id"], "turns": row["turns"], "settled": seq > row["seq"] - row["event_count"]}


def search(db, run_id, query):
    """Bound each scan, including sparse searches. Resume before the last scanned event."""
    term = query.q.strip()
    exact = re.fullmatch(r"#([0-9]+)", term)
    before = min(query.before, int(exact[1]) + 1) if exact else query.before
    pattern = re.compile(re.escape(term), re.IGNORECASE) if term and not exact else None
    # A literal quote or backslash in a message is escaped in the stored JSON.
    escaped = json.dumps(term, ensure_ascii=False)[1:-1]
    encoded_pattern = re.compile(re.escape(escaped), re.IGNORECASE) if escaped != term else None
    rows = db.execute("""
        SELECT seq, event FROM events WHERE run_id=? AND seq<? ORDER BY seq DESC LIMIT 1001
    """, (run_id, before))
    matches = []
    scanned = size = 0
    cursor = last = None
    for seq, raw in rows:
        if exact and seq != int(exact[1]):
            break
        if len(matches) == query.limit or scanned >= 1000 or size >= 4_000_000:
            cursor = last
            break
        last = seq
        size += len(raw)
        scanned += 1
        match = pattern.search(raw) if pattern else None
        if not match and encoded_pattern:
            match = encoded_pattern.search(raw)
        if pattern and not match:
            continue
        event = json.loads(raw)
        if query.agent and event.get("agent") != query.agent:
            continue
        if query.kind and event.get("kind") != query.kind:
            continue
        if match:
            # Prefer the human-readable message to its escaped JSON envelope.
            text = event.get("text")
            if isinstance(text, str) and (direct := pattern.search(text)):
                raw, match = text, direct
            start, end = max(0, match.start() - 55), match.end() + 90
            snippet = ("…" if start else "") + raw[start:end] + ("…" if end < len(raw) else "")
        else:
            snippet = str(event.get("text") or event.get("file") or event.get("direction") or "")[:220]
        matches.append({
            **{k: event[k] for k in ("kind", "agent", "turn", "round", "attempt") if k in event},
            "seq": seq, "snippet": snippet, "frame": following_checkpoint(db, run_id, seq),
        })
    return {"matches": matches, "before": cursor, "scanned": scanned}


def activity(db, run, through):
    """Count actual observation attempts in a trailing window, including retries."""
    width, height = dimensions(run)
    relative = "memory_config" not in run or "coordinate_hint" in run
    counts = Counter()
    scanned = size = 0
    rows = db.execute("""
        SELECT event FROM events WHERE run_id=? AND seq<=? ORDER BY seq DESC LIMIT 600
    """, (run["id"], through))
    for (raw,) in rows:
        if size >= 4_000_000:
            break
        size += len(raw)
        scanned += 1
        event = json.loads(raw)
        if event.get("kind") != "observation" or not (point := event["view"].get("location")):
            continue
        x, y = point
        if relative:
            ox, oy = run["agents"][event["agent"]]["origin"]
            x, y = x + ox, y + oy
        if 0 <= x < width and 0 <= y < height:
            counts[x, y] += 1
    return {"scanned": scanned, "attempts": counts.total(),
            "tiles": [[x, y, count] for (x, y), count in counts.items()]}
