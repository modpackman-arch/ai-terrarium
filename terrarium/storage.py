import json
import sqlite3
import time

from . import experiments, replay
from .cognition import CognitiveMemory
from .inference import encode
from .spatial import SpatialMemory
from .transactions import transaction

MAX_RUN_BYTES = 256 * 1024 * 1024


class Storage:
    def __init__(self, path, *, read_only=False):
        self._histories = {}
        self.queue = None
        if read_only:
            # A report runs on its own thread. Pin state and events to one WAL
            # snapshot without taking a write lock or changing the live connection.
            self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
            self.db.row_factory = sqlite3.Row
            self.db.execute("BEGIN")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA synchronous = FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY,
                state TEXT NOT NULL,
                log_bytes INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES runs(id),
                event TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS run_events ON events(run_id, seq);
        """)
        replay.initialize(self.db)
        experiments.initialize(self.db)

    def load(self, run_id=None):
        query = """SELECT id, state, log_bytes,
            (SELECT total_bytes FROM checkpoints WHERE run_id=runs.id ORDER BY id DESC LIMIT 1) AS replay_bytes
            FROM runs"""
        row = (self.db.execute(query + " ORDER BY id DESC LIMIT 1").fetchone() if run_id is None
               else self.db.execute(query + " WHERE id=?", (run_id,)).fetchone())
        if not row:
            return None
        return {**json.loads(row["state"]), "id": row["id"], "log_bytes": row["log_bytes"],
                "replay_bytes": row["replay_bytes"] or 0}

    def runs(self):
        rows = self.db.execute("""
            SELECT id, json_extract(state, '$.started') AS started,
                   json_extract(state, '$.mode') AS mode, json_extract(state, '$.status') AS status,
                   json_extract(state, '$.turns') AS turns,
                   json_extract(state, '$.branch.run_id') AS parent
            FROM runs ORDER BY id DESC
        """)
        return [dict(row) for row in rows]

    def create(self, run, event):
        with self.db:
            self.insert_run(run, event)
        return run

    def insert_run(self, run, event):
        """Insert inside the caller's transaction, including a queue claim if present."""
        cur = self.db.execute("INSERT INTO runs(state) VALUES ('{}')")
        run.update(id=cur.lastrowid, log_bytes=0)
        self._write_many(run, [event])

    def branch(self, run, event, *, byte_limit=MAX_RUN_BYTES):
        """Copy just the checkpoint prefix. Never point live queries at the parent."""
        source = run["branch"]
        with self.db:
            cur = self.db.execute("INSERT INTO runs(state, log_bytes) VALUES ('{}', ?)", (run["log_bytes"],))
            run["id"] = cur.lastrowid
            self.db.execute("""
                INSERT INTO events(run_id, event)
                SELECT ?, event FROM events WHERE run_id=? AND seq<=? ORDER BY seq
            """, (run["id"], source["run_id"], source["seq"]))
            ids = replay.copy_memory(self.db, source["run_id"], source["frame"], run["id"])
            self._write_many(run, [{**event, "memory_id_map": ids}])
            if run["log_bytes"] + run["replay_bytes"] >= byte_limit:
                raise ValueError("Branch history exceeds the storage limit. Choose an earlier checkpoint.")
        return run

    def save(self, run, event):
        self.save_many(run, [event])

    def save_many(self, run, events):
        with transaction(self.db):
            self._write_many(run, events)

    def append_event(self, run_id, event):
        payload = encode(event)
        with transaction(self.db):
            self.db.execute("INSERT INTO events(run_id, event) VALUES (?, ?)", (run_id, payload))
            self.db.execute("UPDATE runs SET log_bytes=log_bytes+? WHERE id=?",
                            (len(payload.encode("utf-8")), run_id))

    def _write_many(self, run, events):
        if run.get("batch"):
            run["saved_at"] = time.time()
            if run["status"] == "paused":
                run.setdefault("paused_at", run["saved_at"])
            experiments.record(self.db, run)
        payloads = [encode(event) for event in events]
        self.db.executemany("INSERT INTO events(run_id, event) VALUES (?, ?)",
                            [(run["id"], payload) for payload in payloads])
        added_bytes = sum(len(payload.encode("utf-8")) for payload in payloads)
        state = encode({key: value for key, value in run.items() if key not in ("id", "log_bytes", "replay_bytes")})
        # Memory and model events may have been appended since this state was loaded.
        run["log_bytes"] = self.db.execute(
            "UPDATE runs SET state=?, log_bytes=log_bytes+? WHERE id=? RETURNING log_bytes",
            (state, added_bytes, run["id"]),
        ).fetchone()[0]
        replay.record(self.db, run, events, state)

    def channel_messages(self, run_id, kind, ref=None):
        sql = "SELECT seq, event FROM events WHERE run_id=? AND json_extract(event, '$.kind')=?"
        params = [run_id, kind]
        if ref:
            sql += " AND json_extract(event, ?)=?"
            params.extend(["$.group" if kind == "group_post" else "$.link", ref])
        return [{"seq": row["seq"], **json.loads(row["event"])}
                for row in self.db.execute(sql + " ORDER BY seq", params)]

    def spatial_memory(self, run_id, agent, *, through=None):
        return self._history(run_id, agent, SpatialMemory, through)

    def tool_runs(self, run_id):
        rows = self.db.execute("""
            SELECT seq, json_extract(event, '$.turn') AS turn, json_extract(event, '$.agent') AS agent,
                   json_extract(event, '$.file') AS file, json_extract(event, '$.revision') AS revision
            FROM events WHERE run_id=? AND json_type(event, '$.evaluator')='text'
            ORDER BY seq DESC
        """, (run_id,))
        return [dict(row) for row in rows]

    def cognitive_memory(self, run_id, agent, config, *, through=None):
        return self._history(run_id, agent, CognitiveMemory, through, config)

    def _history(self, run_id, agent, projection, through, *options):
        """Keep the live run and one archive warm. Rebuild pinned views up to their cutoff."""
        if through is None:
            agents = self._histories.pop(run_id, {})
            self._histories[run_id] = agents
            if len(self._histories) > 2:
                del self._histories[next(iter(self._histories))]
            key = (agent, projection)
            if key not in agents:
                agents[key] = projection(agent, *options)
            history = agents[key]
            through = self.db.execute("SELECT MAX(seq) FROM events WHERE run_id=?", (run_id,)).fetchone()[0] or 0
        else:
            history = projection(agent, *options)
        rows = self.db.execute("""
            SELECT seq, event FROM events
            WHERE run_id=? AND seq>? AND seq<=? AND json_extract(event, '$.agent')=?
              AND (json_extract(event, '$.kind')='observation' OR json_type(event, '$.turn') IS NOT NULL)
            ORDER BY seq
        """, (run_id, history.seq, through, agent))
        for row in rows:
            history.record(row["seq"], json.loads(row["event"]))
        history.seq = through
        return history

    def analysis_events(self, run_id):
        rows = self.db.execute("""
            SELECT seq, CASE json_extract(event, '$.kind') WHEN 'model_response' THEN json_object(
                'kind', 'model_response', 'outcome', json_extract(event, '$.outcome'),
                'finish_reason', json_extract(event, '$.finish_reason'), 'output', json_extract(event, '$.output'),
                'output_limit', json_extract(event, '$.output_limit'), 'text', json_extract(event, '$.text')
            ) ELSE event END AS event
            FROM events WHERE run_id=? AND
            (json_extract(event, '$.kind') IN ('observation', 'model_response', 'reasoning_attempt', 'signal',
                                              'started', 'environment_change')
             OR json_type(event, '$.turn') IS NOT NULL)
            ORDER BY seq
        """, (run_id,))
        return ({**json.loads(row["event"]), "seq": row["seq"]} for row in rows)

    def events(self, run_id, after=0, limit=100, last=False):
        order = "DESC" if last else "ASC"
        rows = self.db.execute(
            f"SELECT seq, event FROM events WHERE run_id=? AND seq>? ORDER BY seq {order} LIMIT ?",
            (run_id, after, limit),
        ).fetchall()
        if last:
            rows.reverse()
        return [{"seq": row["seq"], **json.loads(row["event"])} for row in rows]

    def close(self):
        self.db.close()
