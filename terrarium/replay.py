"""Read-only world checkpoints and the memory history needed for independent forks."""

import json
import zlib

from . import memory
from .inference import encode

# A single embedding owner may have vectors for multiple models. Replace its
# whole group together, including when forgetting a note removes the last one.
TABLES = {"agent_memories": "id", "memory_retrievals": "id", "memory_embeddings": "memory_id"}
IN_FLIGHT = {"observation", "reasoning_attempt", "compatibility", "reasoning_unavailable"}


def initialize(db):
    memory.MemoryStore(db, 0).ensure_schema()
    db.executescript("""
        CREATE TABLE IF NOT EXISTS checkpoints (
            id INTEGER PRIMARY KEY,
            run_id INTEGER NOT NULL REFERENCES runs(id),
            seq INTEGER NOT NULL,
            event_count INTEGER NOT NULL,
            turns INTEGER NOT NULL,
            round INTEGER NOT NULL,
            kind TEXT NOT NULL,
            status TEXT NOT NULL,
            state BLOB NOT NULL,
            changes BLOB NOT NULL,
            log_bytes INTEGER NOT NULL,
            total_bytes INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS replay_frames ON checkpoints(run_id, id);
        CREATE INDEX IF NOT EXISTS replay_events ON checkpoints(run_id, seq);
        CREATE TABLE IF NOT EXISTS replay_dirty (
            run_id INTEGER NOT NULL,
            category TEXT NOT NULL,
            ref INTEGER NOT NULL,
            PRIMARY KEY (run_id, category, ref)
        ) WITHOUT ROWID;
    """)
    # Retrieval can update old rows before the next settled checkpoint.
    # Keep that change set across restarts.
    with db:
        for table, key in TABLES.items():
            for op, row in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD")):
                db.execute(f"""
                    CREATE TRIGGER IF NOT EXISTS track_{table}_{op} AFTER {op} ON {table}
                    BEGIN
                        INSERT OR IGNORE INTO replay_dirty VALUES ({row}.run_id, '{table}', {row}.{key});
                    END
                """)


def changes(db, run_id, first):
    result = {}
    for table, key in TABLES.items():
        dirty = "SELECT ref FROM replay_dirty WHERE run_id=? AND category=?"
        refs = [row[0] for row in db.execute(dirty, (run_id, table))]
        if not refs and not first:
            continue
        sql = f"SELECT * FROM {table} WHERE run_id=?"
        params = [run_id]
        if not first:
            sql += f" AND {key} IN ({dirty})"
            params.extend((run_id, table))
        result[table] = [refs, [dict(row) for row in db.execute(sql, params)]]
    db.execute("DELETE FROM replay_dirty WHERE run_id=?", (run_id,))
    return zlib.compress(encode(result).encode(), 3)


def record(db, run, events, state):
    """Save one settled batch atomically with its events and world state."""
    if not events or events[-1]["kind"] in IN_FLIGHT:
        return
    run_id = run["id"]
    previous = db.execute(
        "SELECT total_bytes FROM checkpoints WHERE run_id=? ORDER BY id DESC LIMIT 1", (run_id,)
    ).fetchone()
    seq = db.execute("SELECT MAX(seq) FROM events WHERE run_id=?", (run_id,)).fetchone()[0]
    body = zlib.compress(state.encode(), 3)
    delta = changes(db, run_id, previous is None)
    run["replay_bytes"] = (previous[0] if previous else 0) + len(body) + len(delta)
    db.execute("""
        INSERT INTO checkpoints(run_id, seq, event_count, turns, round, kind, status,
                                state, changes, log_bytes, total_bytes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (run_id, seq, len(events), run["turns"], run["round"], events[0]["kind"],
          run["status"], body, delta, run["log_bytes"], run["replay_bytes"]))


def timeline(db, run_id):
    return [dict(row) for row in db.execute("""
        SELECT id, seq, turns, round, kind, status FROM checkpoints WHERE run_id=? ORDER BY id
    """, (run_id,))]


def unpack(blob):
    try:
        return json.loads(zlib.decompress(blob))
    except (ValueError, zlib.error):
        raise ValueError("Damaged replay checkpoint.") from None


def restore(db, run_id, frame):
    row = db.execute("""
        SELECT state, seq, event_count, log_bytes, total_bytes FROM checkpoints WHERE run_id=? AND id=?
    """, (run_id, frame)).fetchone()
    if not row:
        raise LookupError("Checkpoint unavailable for this run.")
    run = unpack(row["state"])
    run.update(id=run_id, log_bytes=row["log_bytes"], replay_bytes=row["total_bytes"])
    # Only the events written in this batch, even for a child with a long inherited history.
    rows = db.execute("""
        SELECT seq, event FROM events WHERE run_id=? AND seq<=? ORDER BY seq DESC LIMIT ?
    """, (run_id, row["seq"], row["event_count"])).fetchall()
    if len(rows) != row["event_count"] or rows[0]["seq"] != row["seq"]:
        raise ValueError("Checkpoint events are incomplete.")
    return run, [{"seq": r["seq"], **json.loads(r["event"])} for r in reversed(rows)]


def memory_at(db, run_id, frame):
    records = {table: {} for table in TABLES}
    for row in db.execute("SELECT changes FROM checkpoints WHERE run_id=? AND id<=? ORDER BY id",
                          (run_id, frame)):
        for table, (refs, entries) in unpack(row[0]).items():
            items = records[table]
            for ref in refs:
                items.pop(ref, None)
            for entry in entries:
                items.setdefault(entry[TABLES[table]], []).append(entry)
    return records


def copy_memory(db, parent, frame, child):
    """Allocate fresh primary keys. Keep the original order for retrieval tie breaks."""
    records = memory_at(db, parent, frame)
    last = db.execute("SELECT COALESCE(MAX(id), 0) FROM agent_memories").fetchone()[0]
    ids = {old: new for new, old in enumerate(sorted(records["agent_memories"]), last + 1)}
    for table, groups in records.items():
        if not groups:
            continue
        columns = [col["name"] for col in db.execute(f"PRAGMA table_info({table})")
                   if table != "memory_retrievals" or col["name"] != "id"]
        sql = f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})"
        for ref in sorted(groups):
            for item in groups[ref]:
                item["run_id"] = child
                if table == "agent_memories":
                    item["id"] = ids[ref]
                    if item["is_summary"] and item["source_ref"]:
                        item["source_ref"] = json.dumps([ids[i] for i in json.loads(item["source_ref"]) if i in ids])
                elif table == "memory_embeddings":
                    item["memory_id"] = ids[ref]
                else:
                    previous = json.loads(item["memory_ids"])
                    scores = json.loads(item["scores"])
                    item["memory_ids"] = json.dumps([ids[i] for i in previous if i in ids])
                    item["scores"] = json.dumps([score for i, score in zip(previous, scores) if i in ids])
                db.execute(sql, [item[col] for col in columns])
    return ids
