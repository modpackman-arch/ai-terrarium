import json
import sqlite3

from .inference import encode

MAX_RUN_BYTES = 256 * 1024 * 1024


class Storage:
    def __init__(self, path):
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

    def load(self, run_id=None):
        query = "SELECT id, state, log_bytes FROM runs"
        row = (self.db.execute(query + " ORDER BY id DESC LIMIT 1").fetchone() if run_id is None
               else self.db.execute(query + " WHERE id=?", (run_id,)).fetchone())
        if not row:
            return None
        return {**json.loads(row["state"]), "id": row["id"], "log_bytes": row["log_bytes"]}

    def runs(self):
        rows = self.db.execute("""
            SELECT id, json_extract(state, '$.started') AS started,
                   json_extract(state, '$.mode') AS mode, json_extract(state, '$.status') AS status,
                   json_extract(state, '$.turns') AS turns
            FROM runs ORDER BY id DESC
        """)
        return [dict(row) for row in rows]

    def create(self, run, event):
        with self.db:
            cur = self.db.execute("INSERT INTO runs(state) VALUES ('{}')")
            run.update(id=cur.lastrowid, log_bytes=0)
            self._write_many(run, [event])
        return run

    def save(self, run, event):
        self.save_many(run, [event])

    def save_many(self, run, events):
        with self.db:
            self._write_many(run, events)

    def append_event(self, run_id, event):
        payload = encode(event)
        with self.db:
            self.db.execute("INSERT INTO events(run_id, event) VALUES (?, ?)", (run_id, payload))
            self.db.execute("UPDATE runs SET log_bytes=log_bytes+? WHERE id=?",
                            (len(payload.encode("utf-8")), run_id))

    def _write_many(self, run, events):
        payloads = [encode(event) for event in events]
        self.db.executemany("INSERT INTO events(run_id, event) VALUES (?, ?)",
                            [(run["id"], payload) for payload in payloads])
        added_bytes = sum(len(payload.encode("utf-8")) for payload in payloads)
        state = {key: value for key, value in run.items() if key not in ("id", "log_bytes")}
        # Memory and model events may have been appended since this state was loaded.
        run["log_bytes"] = self.db.execute(
            "UPDATE runs SET state=?, log_bytes=log_bytes+? WHERE id=? RETURNING log_bytes",
            (encode(state), added_bytes, run["id"]),
        ).fetchone()[0]

    def channel_messages(self, run_id, kind, ref=None):
        sql = "SELECT seq, event FROM events WHERE run_id=? AND json_extract(event, '$.kind')=?"
        params = [run_id, kind]
        if ref:
            sql += " AND json_extract(event, ?)=?"
            params.extend(["$.group" if kind == "group_post" else "$.link", ref])
        return [{"seq": row["seq"], **json.loads(row["event"])}
                for row in self.db.execute(sql + " ORDER BY seq", params)]

    def analysis_events(self, run_id):
        rows = self.db.execute("""
            SELECT CASE json_extract(event, '$.kind') WHEN 'model_response' THEN json_object(
                'kind', 'model_response', 'outcome', json_extract(event, '$.outcome'),
                'finish_reason', json_extract(event, '$.finish_reason'), 'output', json_extract(event, '$.output'),
                'output_limit', json_extract(event, '$.output_limit'), 'text', json_extract(event, '$.text')
            ) ELSE event END AS event
            FROM events WHERE run_id=? AND
            (json_extract(event, '$.kind') IN ('observation', 'model_response', 'reasoning_attempt', 'signal')
             OR json_type(event, '$.turn') IS NOT NULL)
            ORDER BY seq
        """, (run_id,))
        return (json.loads(row["event"]) for row in rows)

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
