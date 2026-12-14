"""Long-run limits, accounting and a durable, single-worker experiment queue."""

import json
import shutil
import time

from pydantic import BaseModel, Field, model_validator

from .inference import encode
from .world import LOCAL_RUN_MODES, MAX_ATTEMPTS, MAX_TURNS, SECONDS

MIB = 1024 * 1024
MAX_ROUNDS = 1_000_000
RESERVE = 64 * MIB


class Limits(BaseModel, extra="forbid", strict=True):
    turns: int = Field(MAX_TURNS, ge=1, le=MAX_ROUNDS)
    attempts: int | None = Field(None, ge=1, le=2_100_000)
    minutes: int = Field(SECONDS // 60, ge=1, le=43_200)
    storage_mib: int = Field(256, ge=1, le=16_384)
    hosted_calls: int | None = Field(None, ge=1, le=2_100_000)
    cents_per_call: int | None = Field(None, ge=1, le=1_000_000)
    budget_cents: int | None = Field(None, ge=1, le=10**10)

    @model_validator(mode="after")
    def check_budget(self):
        if self.budget_cents is not None and (not self.cents_per_call or self.budget_cents < self.cents_per_call):
            raise ValueError("The budget must cover at least one priced call.")
        return self

    def resolve(self, mode, reasoning):
        limits = self.model_dump(exclude_none=True)
        if self.attempts is None:
            extra = self.turns if reasoning and mode in LOCAL_RUN_MODES else 0
            limits["attempts"] = max(MAX_ATTEMPTS, self.turns + 100) + extra
        return limits


def limits_for(run):
    return run.get("limits") or Limits().resolve(run["mode"], run["reasoning"])


def hosted_calls(run):
    # The caller saves this count with the observation *before* dispatch.
    # Failed, interrupted and compatibility requests all consume allowance.
    return sum(a["calls"] for a in run["agents"].values() if a["provider"])


def call_cap(limits):
    cap = limits.get("hosted_calls")
    if "budget_cents" in limits:
        priced = limits["budget_cents"] // limits["cents_per_call"]
        return min(cap, priced) if cap else priced
    return cap


def usage(run):
    limits = limits_for(run)
    calls = hosted_calls(run)
    rate = limits.get("cents_per_call")
    return {
        "id": run["id"], "status": run["status"], "reason": run["reason"],
        "limits": limits, "turns": run["turns"], "attempts": run["attempts"],
        "hosted_calls": calls, "call_cap": call_cap(limits),
        "estimated_cents": calls * rate if rate else None,
        "remaining_seconds": max(0, round(run["deadline"] - run.get("paused_at", time.time()))),
        "log_bytes": run["log_bytes"], "replay_bytes": run.get("replay_bytes", 0),
        "storage_bytes": run["log_bytes"] + run.get("replay_bytes", 0),
    }


def disk_status(path):
    def size(name):
        try:
            return name.stat().st_size
        except FileNotFoundError:
            return 0

    return {"database_bytes": size(path), "wal_bytes": size(path.with_name(path.name + "-wal")),
            "free_bytes": shutil.disk_usage(path.parent).free, "reserve_bytes": RESERVE}


def initialize(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS batches (
            id INTEGER PRIMARY KEY,
            created REAL NOT NULL,
            config TEXT NOT NULL,
            total INTEGER NOT NULL,
            step INTEGER NOT NULL,
            runs TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'queued',
            reason TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS batches_pending ON batches(id)
            WHERE status IN ('queued','running','paused');
    """)


def record(db, run):
    """Advance the queue in the same transaction as the world checkpoint."""
    batch = run.get("batch")
    if not batch:
        return
    status = run["status"]
    if status == "finished" and batch["position"] < batch["total"]:
        status = "queued"
    reason = run["reason"] if status == "paused" else ""
    db.execute("UPDATE batches SET status=?, reason=? WHERE id=? AND status != ? AND status != 'cancelled'",
               (status, reason, batch["id"], status))


class Queue:
    """Only the current run gets a runs row. Future runs have no ticking clock."""

    def __init__(self, store, engine, build):
        self.store = store
        self.db = store.db
        self.engine = engine
        self.build = build
        self.credentials = {}

    def head(self):
        return self.db.execute(
            "SELECT * FROM batches WHERE status IN ('queued','running','paused') ORDER BY id LIMIT 1"
        ).fetchone()

    def get(self, number):
        return self.db.execute("SELECT * FROM batches WHERE id=?", (number,)).fetchone()

    def add(self, config, total, step, credentials):
        with self.db:
            number = self.db.execute(
                "INSERT INTO batches(created, config, total, step) VALUES (?, ?, ?, ?)",
                (time.time(), encode(config), total, step),
            ).lastrowid
        if credentials:
            self.credentials[number] = credentials
        return number

    def describe(self, row):
        config = json.loads(row["config"])
        number = row["id"]
        status = row["status"]
        hosted = {a: p["provider"] for a, p in config["profiles"].items() if p.get("provider")}
        runs = json.loads(row["runs"])
        return {"id": number, "created": row["created"], "status": status, "reason": row["reason"],
                "seed": config["seed"], "mode": config["mode"], "step": row["step"], "total": row["total"],
                "runs": runs, "limits": config["limits"], "round_limit": config["options"]["round_limit"],
                "agents": config["count"], "engine": config["engine"],
                "needs_keys": hosted if hosted and number not in self.credentials and
                status not in ("finished", "cancelled") else {}}

    def overview(self):
        rows = self.db.execute("""
            SELECT * FROM batches WHERE status IN ('queued','running','paused')
            OR id IN (SELECT id FROM batches WHERE status IN ('finished','cancelled') ORDER BY id DESC LIMIT 10)
            ORDER BY status IN ('finished','cancelled'), id
        """)
        return [self.describe(row) for row in rows]

    def set_status(self, number, status, reason=""):
        self.db.execute("UPDATE batches SET status=?, reason=? WHERE id=?", (status, reason, number))

    def recover(self, run):
        # Debits may have been committed for requests still in flight. Keep them
        # and the last committed cursor. Never replay a paid request on startup.
        if run and run.get("batch") and run["status"] == "running":
            message = "Batch interrupted by a restart. Resume from the experiment queue."
            run.update(status="paused", reason=message, epoch=run["epoch"] + 1,
                       paused_at=run.get("saved_at", time.time()))
            self.store.save(run, {"kind": "paused", "text": message, "time": time.time()})
        with self.db:
            self.db.execute("""UPDATE batches SET status='paused', reason='Reconnect hosted agents after restart.'
                WHERE status='queued' AND json_extract(config,'$.mode') IN ('api','mixed')""")

    def launch(self, path, keys):
        from . import run_setup

        row = self.head()
        if not row or row["status"] != "queued":
            return False
        config = json.loads(row["config"])
        number = row["id"]
        runs = json.loads(row["runs"])
        problem = None
        if config["engine"] and config["engine"] != self.engine:
            problem = "Restart Terrarium with the original local engine."
        elif self.describe(row)["needs_keys"]:
            problem = "Reconnect hosted agents after restart."
        elif shutil.disk_usage(path.parent).free < RESERVE:
            problem = "Low disk space. Free some space before resuming."
        if problem:
            with self.db:
                self.set_status(number, "paused", problem)
            return False
        seed = config["seed"] + len(runs) * row["step"]
        run = run_setup.instantiate(config, seed, time.time())
        run["batch"] = {"id": number, "position": len(runs) + 1, "total": row["total"]}
        started = run_setup.started(run, self.engine, self.build)
        with self.db:
            # Claim and create together, including the first checkpoint.
            claimed = self.db.execute("""UPDATE batches SET status='running', reason=''
                WHERE id=? AND status='queued' AND runs=?""", (number, row["runs"]))
            if not claimed.rowcount:
                return False
            self.store.insert_run(run, started)
            self.db.execute("UPDATE batches SET runs=? WHERE id=?", (encode([*runs, run["id"]]), number))
        keys.clear()
        keys.update(self.credentials.get(number, {}))
        return True
