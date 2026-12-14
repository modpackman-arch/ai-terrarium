"""Persistent, per-agent memory architecture for AI Terrarium.

Four memory types:

* **Working** - recent actions, observations, messages and outcomes, kept
  inside a configurable token budget and automatically included in each
  agent's observation context.
* **Episodic** - automatically recorded meaningful experiences, interactions,
  decisions and outcomes, with timestamps, rounds, locations, involved agents
  and references to the original events.
* **Semantic** - accumulated knowledge, beliefs and discoveries with provenance
  (observation, assumption or claim). Beliefs are not treated as objective
  truth and can be updated, contradicted or forgotten.
* **Voluntary** - the existing ``remember`` action expanded: agents can create,
  search, update and delete their own personal notes.

Every agent has an isolated store. Memories survive context truncation, model
changes, application restarts, pauses and save/load cycles via SQLite tables in
the project's existing database.

This module is experimentally neutral: it records what agents actually
experience and generate, never prescribing goals, personalities or behaviour.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import math
import re
import time
from collections import Counter
from typing import Any

from .text import statements
from .transactions import transaction, transactional

# ---------------------------------------------------------------------------
# Memory type constants
# ---------------------------------------------------------------------------

WORKING = "working"
EPISODIC = "episodic"
SEMANTIC = "semantic"
VOLUNTARY = "voluntary"

ALL_TYPES = (WORKING, EPISODIC, SEMANTIC, VOLUNTARY)

# Provenance constants
OBSERVATION = "observation"   # Agent directly experienced the event
ASSUMPTION = "assumption"     # Agent inferred it themselves
CLAIM = "claim"               # Another agent communicated it
SUMMARY = "summary"           # Consolidated summary, not an original observation

PROVENANCE_LABELS = {
    OBSERVATION: "Direct observation",
    ASSUMPTION: "Agent assumption",
    CLAIM: "Claim by another agent",
    SUMMARY: "Consolidated summary",
}

# Default configuration
DEFAULT_MEMORY_MODE = "full"
DEFAULT_TOKEN_BUDGET = 768          # working-memory token budget per observation
DEFAULT_RETRIEVAL_COUNT = 6         # max memories to retrieve per inference
DEFAULT_RETRIEVAL_TOKEN_BUDGET = 512  # token budget for retrieved memories
DEFAULT_CONSOLIDATION_FREQUENCY = 10  # rounds between consolidation passes
DEFAULT_MAX_WORKING_ENTRIES = 24      # cap on working-memory entries per agent
DEFAULT_MAX_EPISODIC_ENTRIES = 200    # soft cap before consolidation
DEFAULT_MAX_SEMANTIC_ENTRIES = 120    # soft cap for semantic beliefs
DEFAULT_RETRIEVAL_DIVERSITY = 0.85    # reject only highly redundant memories
DEFAULT_USE_EMBEDDINGS = False        # use local embedding index instead of TF-IDF
DEFAULT_CONTEXT_WINDOW_TOKENS = 4096
DEFAULT_EMBEDDING_BACKEND = "tfidf"   # tfidf, feature_hash, or ollama
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"

# Token estimation: roughly 4 characters per token for English text.
CHARS_PER_TOKEN = 4.0


def estimate_tokens(text: str) -> int:
    """Rough token count for a string (no external tokenizer dependency)."""
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def retention(age: int, half_life: int) -> float:
    """Optional age weighting, independent of wall time and retrieval frequency."""
    return 2 ** (-max(0, age) / half_life) if half_life else 1.0


def cognitive_enabled(config: dict) -> bool:
    return bool(config.get("cognitive_memory") and config.get("auto_create", True)
                and config.get("mode") in ("semantic", "full"))


def _validate_agent_ids(agent_ids: list[str] | None) -> list[str]:
    """Validate the agent identifiers stored in memory provenance metadata."""
    if agent_ids is None:
        return []
    if not isinstance(agent_ids, (list, tuple)):
        raise TypeError("involved_agents must be a list of agent identifier strings")
    if any(
        not isinstance(agent_id, str) or not agent_id.strip()
        for agent_id in agent_ids
    ):
        raise TypeError("involved_agents must contain only non-empty agent identifier strings")
    return list(agent_ids)


def _stored_agent_ids(value: Any) -> list[str]:
    """Read and repair legacy involved-agent metadata from persistent storage.

    Older runs may contain Boolean contact flags where an agent identifier
    should have been stored. Discard invalid legacy values so loading and
    consolidating those runs remains safe; new writes are strictly validated.
    """
    try:
        decoded = value if isinstance(value, list) else json.loads(value) if value else []
    except (TypeError, ValueError):
        return []
    if not isinstance(decoded, list):
        return []
    return [
        agent_id for agent_id in decoded
        if isinstance(agent_id, str) and bool(agent_id.strip())
    ]


# ---------------------------------------------------------------------------
# TF-IDF similarity (dependency-free local embeddings)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9']+")


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _cosine_similarity(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)


class _TfidfIndex:
    """Tiny TF-IDF cosine-similarity index over memory text.

    Kept intentionally simple: no external dependencies, runs entirely
    locally so no API calls are needed for retrieval.
    """

    def __init__(self) -> None:
        self._documents: dict[int, list[str]] = {}
        self._df: Counter[str] = Counter()
        self._next_id = 0

    def add(self, doc_id: int, text: str) -> None:
        # A newly written entry may already be indexed when the store loads its history.
        if doc_id in self._documents:
            self.remove(doc_id)
        toks = _tokens(text)
        self._documents[doc_id] = toks
        for term in set(toks):
            self._df[term] += 1

    def remove(self, doc_id: int) -> None:
        toks = self._documents.pop(doc_id, None)
        if toks is None:
            return
        for term in set(toks):
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]

    def similarity(self, doc_id: int, query_text: str) -> float:
        if doc_id not in self._documents:
            return 0.0
        doc_toks = self._documents[doc_id]
        query_toks = _tokens(query_text)
        if not doc_toks or not query_toks:
            return 0.0
        n_docs = len(self._documents)
        if n_docs == 0:
            return 0.0

        doc_counter = Counter(doc_toks)
        query_counter = Counter(query_toks)

        def tfidf(counter: Counter[str]) -> dict[str, float]:
            total = sum(counter.values()) or 1
            weights: dict[str, float] = {}
            for term, count in counter.items():
                df = self._df.get(term, 0)
                idf = math.log((n_docs + 1) / (df + 1)) + 1.0
                weights[term] = (count / total) * idf
            return weights

        doc_vec = tfidf(doc_counter)
        query_vec = tfidf(query_counter)

        dot = sum(doc_vec.get(t, 0.0) * w for t, w in query_vec.items())
        doc_norm = math.sqrt(sum(v * v for v in doc_vec.values())) or 1.0
        query_norm = math.sqrt(sum(v * v for v in query_vec.values())) or 1.0
        return dot / (doc_norm * query_norm)


class _LocalEmbeddingIndex:
    """Dependency-free local embedding index using feature hashing.

    Tokens are hashed into a fixed-size signed vector (the "hashing trick"),
    giving a deterministic, dependency-free semantic-ish similarity without any
    external API calls or model downloads. Used as an optional alternative to
    TF-IDF; TF-IDF remains the fallback.
    """

    def __init__(self, dims: int = 128) -> None:
        self.dims = dims
        self._documents: dict[int, list[float]] = {}

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        for tok in _tokens(text):
            h = int(hashlib.sha256(tok.encode()).hexdigest(), 16)
            idx = h % self.dims
            sign = 1.0 if (h // self.dims) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def add(self, doc_id: int, text: str) -> None:
        self._documents[doc_id] = self._vector(text)

    def remove(self, doc_id: int) -> None:
        self._documents.pop(doc_id, None)

    def similarity(self, doc_id: int, query_text: str) -> float:
        if doc_id not in self._documents:
            return 0.0
        q = self._vector(query_text)
        d = self._documents[doc_id]
        return sum(a * b for a, b in zip(d, q))


# ---------------------------------------------------------------------------
# Memory entry
# ---------------------------------------------------------------------------


class MemoryEntry:
    """A single memory record belonging to one agent in one run."""

    def __init__(
        self,
        *,
        id: int | None = None,
        agent_id: str,
        memory_type: str,
        content: str,
        round: int,
        turn: int | None = None,
        timestamp: float | None = None,
        provenance: str = OBSERVATION,
        importance: float = 0.0,
        location_x: int | None = None,
        location_y: int | None = None,
        involved_agents: list[str] | None = None,
        source_ref: str | None = None,
        event_ref: str | None = None,
        is_summary: bool = False,
        parent_ref: str | None = None,
        retrieval_count: int = 0,
        last_retrieved: float | None = None,
        token_count: int | None = None,
        occurrence_count: int = 1,
        first_round: int | None = None,
        first_turn: int | None = None,
        latest_round: int | None = None,
        latest_turn: int | None = None,
        archived: bool = False,
    ):
        self.id = id
        self.agent_id = agent_id
        self.memory_type = memory_type
        self.content = content
        self.round = round
        self.turn = turn
        self.timestamp = timestamp if timestamp is not None else time.time()
        self.provenance = provenance
        self.importance = importance
        self.location_x = location_x
        self.location_y = location_y
        self.involved_agents = _validate_agent_ids(involved_agents)
        self.source_ref = source_ref
        self.event_ref = event_ref
        self.is_summary = is_summary
        self.parent_ref = parent_ref
        self.archived = bool(archived)
        self.retrieval_count = retrieval_count
        self.last_retrieved = last_retrieved
        self.token_count = token_count if token_count is not None else estimate_tokens(content)
        self.occurrence_count = occurrence_count
        self.first_round = first_round if first_round is not None else round
        self.first_turn = first_turn if first_turn is not None else turn
        self.latest_round = latest_round if latest_round is not None else round
        self.latest_turn = latest_turn if latest_turn is not None else turn

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "agent_id": self.agent_id,
            "memory_type": self.memory_type,
            "content": self.content,
            "round": self.round,
            "turn": self.turn,
            "timestamp": self.timestamp,
            "provenance": self.provenance,
            "importance": self.importance,
            "location_x": self.location_x,
            "location_y": self.location_y,
            "involved_agents": self.involved_agents,
            "source_ref": self.source_ref,
            "event_ref": self.event_ref,
            "is_summary": self.is_summary,
            "parent_ref": self.parent_ref,
            "retrieval_count": self.retrieval_count,
            "last_retrieved": self.last_retrieved,
            "token_count": self.token_count,
            "occurrence_count": self.occurrence_count,
            "first_round": self.first_round,
            "first_turn": self.first_turn,
            "latest_round": self.latest_round,
            "latest_turn": self.latest_turn,
            "archived": self.archived,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "MemoryEntry":
        return cls(
            id=row["id"],
            agent_id=row["agent_id"],
            memory_type=row["memory_type"],
            content=row["content"],
            round=row["round"],
            turn=row["turn"],
            timestamp=row["timestamp"],
            provenance=row["provenance"],
            importance=row["importance"],
            location_x=row["location_x"],
            location_y=row["location_y"],
            involved_agents=_stored_agent_ids(row["involved_agents"]),
            source_ref=row["source_ref"],
            event_ref=row["event_ref"] if "event_ref" in row.keys() else None,
            is_summary=bool(row["is_summary"]),
            parent_ref=row["parent_ref"],
            archived=bool(row["archived"]) if "archived" in row.keys() else False,
            retrieval_count=row["retrieval_count"],
            last_retrieved=row["last_retrieved"],
            token_count=row["token_count"],
            occurrence_count=row["occurrence_count"] if "occurrence_count" in row.keys() else 1,
            first_round=row["first_round"] if "first_round" in row.keys() else None,
            first_turn=row["first_turn"] if "first_turn" in row.keys() else None,
            latest_round=row["latest_round"] if "latest_round" in row.keys() else None,
            latest_turn=row["latest_turn"] if "latest_turn" in row.keys() else None,
        )


# ---------------------------------------------------------------------------
# Memory store
# ---------------------------------------------------------------------------


class MemoryStore:
    """Per-run, per-agent persistent memory store backed by SQLite.

    Each agent in a run has an isolated set of memories. The store lives in
    the same SQLite database as the run state, so memories survive application
    restarts, pauses and save/load cycles.
    """

    def __init__(self, db, run_id: int):
        self.db = db
        self.run_id = run_id
        self._indexes: dict[str, _TfidfIndex] = {}
        self._index_loaded: set[str] = set()
        self._embedding_indexes: dict[str, _LocalEmbeddingIndex] = {}
        self._embedding_loaded: set[str] = set()
        self.last_retrieval_diagnostics: list[dict[str, Any]] = []
        self.last_retrieval_filter_counts: dict[str, int] = {}

    # -- schema -----------------------------------------------------------

    def ensure_schema(self) -> None:
        with self.db:
            self.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_memories (
                    id INTEGER PRIMARY KEY,
                    run_id INTEGER NOT NULL REFERENCES runs(id),
                    agent_id TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    round INTEGER NOT NULL,
                    turn INTEGER,
                    timestamp REAL NOT NULL,
                    provenance TEXT NOT NULL DEFAULT 'observation',
                    importance REAL NOT NULL DEFAULT 0,
                    location_x INTEGER,
                    location_y INTEGER,
                    involved_agents TEXT,
                    source_ref TEXT,
                    is_summary INTEGER NOT NULL DEFAULT 0,
                    parent_ref TEXT,
                    retrieval_count INTEGER NOT NULL DEFAULT 0,
                    last_retrieved REAL,
                    token_count INTEGER NOT NULL DEFAULT 0,
                    occurrence_count INTEGER NOT NULL DEFAULT 1,
                    first_round INTEGER,
                    first_turn INTEGER,
                    latest_round INTEGER,
                    latest_turn INTEGER,
                    event_ref TEXT,
                    archived INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_agent_memories
                    ON agent_memories(run_id, agent_id, memory_type);
                CREATE INDEX IF NOT EXISTS idx_memory_round
                    ON agent_memories(run_id, agent_id, round);
                CREATE TABLE IF NOT EXISTS memory_retrievals (
                    id INTEGER PRIMARY KEY,
                    run_id INTEGER NOT NULL REFERENCES runs(id),
                    agent_id TEXT NOT NULL,
                    round INTEGER NOT NULL,
                    turn INTEGER,
                    memory_ids TEXT NOT NULL,
                    scores TEXT NOT NULL,
                    token_budget INTEGER,
                    tokens_used INTEGER,
                    timestamp REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memory_retrievals
                    ON memory_retrievals(run_id, agent_id, round);
                CREATE TABLE IF NOT EXISTS memory_embeddings (
                    run_id INTEGER NOT NULL,
                    agent_id TEXT NOT NULL,
                    memory_id INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    PRIMARY KEY (run_id, agent_id, memory_id, model)
                );
                """
            )
            # Backfill columns added after the table was first created.
            existing = {row[1] for row in self.db.execute("PRAGMA table_info(agent_memories)")}
            for column, definition in (
                ("occurrence_count", "INTEGER NOT NULL DEFAULT 1"),
                ("first_round", "INTEGER"),
                ("first_turn", "INTEGER"),
                ("latest_round", "INTEGER"),
                ("latest_turn", "INTEGER"),
                ("event_ref", "TEXT"),
                ("archived", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if column not in existing:
                    self.db.execute(
                        f"ALTER TABLE agent_memories ADD COLUMN {column} {definition}"
                    )

    # -- index helpers ----------------------------------------------------

    def _index_for(self, agent_id: str) -> _TfidfIndex:
        if agent_id not in self._indexes:
            self._indexes[agent_id] = _TfidfIndex()
        return self._indexes[agent_id]

    def _load_index(self, agent_id: str) -> None:
        if agent_id in self._index_loaded:
            return
        idx = self._index_for(agent_id)
        rows = self.db.execute(
            """
            SELECT id, content FROM agent_memories
            WHERE run_id=? AND agent_id=? AND archived=0 ORDER BY id
            """,
            (self.run_id, agent_id),
        ).fetchall()
        for row in rows:
            idx.add(row["id"], row["content"])
        self._index_loaded.add(agent_id)

    def _embedding_index_for(self, agent_id: str) -> _LocalEmbeddingIndex:
        if agent_id not in self._embedding_indexes:
            self._embedding_indexes[agent_id] = _LocalEmbeddingIndex()
        return self._embedding_indexes[agent_id]

    def _load_embedding_index(self, agent_id: str) -> None:
        if agent_id in self._embedding_loaded:
            return
        idx = self._embedding_index_for(agent_id)
        rows = self.db.execute(
            """
            SELECT id, content FROM agent_memories
            WHERE run_id=? AND agent_id=? AND archived=0 ORDER BY id
            """,
            (self.run_id, agent_id),
        ).fetchall()
        for row in rows:
            idx.add(row["id"], row["content"])
        self._embedding_loaded.add(agent_id)

    def cached_neural_embeddings(
        self, agent_id: str, memory_ids: list[int], model: str
    ) -> dict[int, list[float]]:
        """Load cached local neural embeddings for the requested memories."""
        if not memory_ids:
            return {}
        placeholders = ",".join("?" for _ in memory_ids)
        rows = self.db.execute(
            f"""SELECT memory_id, vector FROM memory_embeddings
                WHERE run_id=? AND agent_id=? AND model=?
                  AND memory_id IN ({placeholders})""",
            (self.run_id, agent_id, model, *memory_ids),
        ).fetchall()
        return {row["memory_id"]: json.loads(row["vector"]) for row in rows}

    @transactional
    def save_neural_embeddings(
        self, agent_id: str, model: str, vectors: dict[int, list[float]]
    ) -> None:
        """Persist local neural vectors to avoid embedding the same memory again."""
        if not vectors:
            return
        self.db.executemany(
            """INSERT OR REPLACE INTO memory_embeddings
               (run_id, agent_id, memory_id, model, vector)
               SELECT run_id, agent_id, id, ?, ? FROM agent_memories
               WHERE run_id=? AND agent_id=? AND id=? AND archived=0""",
            [
                (model, json.dumps(vector), self.run_id, agent_id, memory_id)
                for memory_id, vector in vectors.items()
            ],
        )

    # -- write ------------------------------------------------------------

    @transactional
    def add(
        self,
        *,
        agent_id: str,
        memory_type: str,
        content: str,
        round: int,
        turn: int | None = None,
        provenance: str = OBSERVATION,
        importance: float = 0.0,
        location_x: int | None = None,
        location_y: int | None = None,
        involved_agents: list[str] | None = None,
        source_ref: str | None = None,
        event_ref: str | None = None,
        is_summary: bool = False,
        parent_ref: str | None = None,
    ) -> MemoryEntry:
        """Insert a new memory entry and return it."""
        involved_agents = _validate_agent_ids(involved_agents)
        token_count = estimate_tokens(content)
        row = self.db.execute(
            """
            INSERT INTO agent_memories
                (run_id, agent_id, memory_type, content, round, turn, timestamp,
                 provenance, importance, location_x, location_y, involved_agents,
                 source_ref, event_ref, is_summary, parent_ref, token_count,
                 occurrence_count, first_round, first_turn, latest_round, latest_turn)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
            """,
            (
                self.run_id, agent_id, memory_type, content, round, turn, time.time(),
                provenance, importance, location_x, location_y,
                json.dumps(involved_agents), source_ref, event_ref,
                1 if is_summary else 0, parent_ref, token_count,
                round, turn, round, turn,
            ),
        )
        memory_id = row.lastrowid
        entry = MemoryEntry(
            id=memory_id, agent_id=agent_id, memory_type=memory_type, content=content,
            round=round, turn=turn, provenance=provenance, importance=importance,
            location_x=location_x, location_y=location_y,
            involved_agents=involved_agents, source_ref=source_ref,
            event_ref=event_ref, is_summary=is_summary, parent_ref=parent_ref,
            token_count=token_count, occurrence_count=1,
            first_round=round, first_turn=turn, latest_round=round, latest_turn=turn,
        )
        self._index_for(agent_id).add(memory_id, content)
        self._embedding_index_for(agent_id).add(memory_id, content)
        return entry

    def find_recent_duplicate(
        self,
        agent_id: str,
        memory_type: str,
        content: str,
        location_x: int | None = None,
        location_y: int | None = None,
    ) -> MemoryEntry | None:
        """Find the most recent non-summary memory matching content and
        location, regardless of round. Used to deduplicate repetitive automatic
        memories across rounds while preserving the original entry's round,
        provenance and event reference."""
        row = self.db.execute(
            """
            SELECT * FROM agent_memories
            WHERE run_id=? AND agent_id=? AND memory_type=? AND is_summary=0 AND archived=0
              AND content=?
              AND location_x IS ? AND location_y IS ?
            ORDER BY id DESC LIMIT 1
            """,
            (self.run_id, agent_id, memory_type, content, location_x, location_y),
        ).fetchone()
        return MemoryEntry.from_row(dict(row)) if row else None

    @transactional
    def increment_occurrence(
        self,
        memory_id: int,
        *,
        round: int,
        turn: int | None = None,
        event_ref: str | None = None,
    ) -> None:
        """Bump the occurrence count of a deduplicated memory.

        The duplicate keeps its original round/provenance/event reference as
        the first occurrence, while latest_round/latest_turn advance to the
        most recent occurrence so recency scoring reflects the latest use.
        """
        self.db.execute(
            """
            UPDATE agent_memories
            SET occurrence_count=occurrence_count+1,
                latest_round=?,
                latest_turn=?,
                event_ref=COALESCE(?, event_ref)
            WHERE id=? AND run_id=? AND archived=0
            """,
            (round, turn, event_ref, memory_id, self.run_id),
        )

    @transactional
    def update(
        self,
        memory_id: int,
        *,
        content: str | None = None,
        importance: float | None = None,
        provenance: str | None = None,
    ) -> MemoryEntry | None:
        """Update an existing memory (used for voluntary/semantic edits)."""
        row = self.db.execute(
            "SELECT * FROM agent_memories WHERE id=? AND run_id=?",
            (memory_id, self.run_id),
        ).fetchone()
        if row is None:
            return None
        updates: list[str] = []
        params: list[Any] = []
        if content is not None:
            updates.append("content=?")
            params.append(content)
            updates.append("token_count=?")
            params.append(estimate_tokens(content))
            # Rebuild both indexes for this agent since document text changed.
            agent_id = row["agent_id"]
            self._index_for(agent_id).remove(memory_id)
            self._index_for(agent_id).add(memory_id, content)
            self._embedding_index_for(agent_id).remove(memory_id)
            self._embedding_index_for(agent_id).add(memory_id, content)
            self.db.execute(
                "DELETE FROM memory_embeddings WHERE run_id=? AND memory_id=?",
                (self.run_id, memory_id),
            )
        if importance is not None:
            updates.append("importance=?")
            params.append(importance)
        if provenance is not None:
            updates.append("provenance=?")
            params.append(provenance)
        if not updates:
            return self.get(memory_id)
        params.append(memory_id)
        self.db.execute(
            f"UPDATE agent_memories SET {', '.join(updates)} WHERE id=?",
            params,
        )
        return self.get(memory_id)

    def archive_note(self, agent_id: str, note: str) -> list[int]:
        """Keep superseded versions for audit, outside retrieval and the vector cache."""
        with transaction(self.db):
            rows = self.db.execute(
                """UPDATE agent_memories SET archived=1
                   WHERE run_id=? AND agent_id=? AND memory_type=? AND event_ref=? AND archived=0
                   RETURNING id""", (self.run_id, agent_id, VOLUNTARY, note),
            ).fetchall()
            ids = [row["id"] for row in rows]
            self.db.executemany(
                "DELETE FROM memory_embeddings WHERE run_id=? AND agent_id=? AND memory_id=?",
                [(self.run_id, agent_id, mid) for mid in ids],
            )
        for mid in ids:
            self._index_for(agent_id).remove(mid)
            self._embedding_index_for(agent_id).remove(mid)
        return ids

    @transactional
    def delete(self, memory_id: int) -> bool:
        """Delete a memory (voluntary deletion). Returns True if removed."""
        row = self.db.execute(
            "SELECT agent_id, id FROM agent_memories WHERE id=? AND run_id=?",
            (memory_id, self.run_id),
        ).fetchone()
        if row is None:
            return False
        self._index_for(row["agent_id"]).remove(memory_id)
        self._embedding_index_for(row["agent_id"]).remove(memory_id)
        self.db.execute(
            "DELETE FROM memory_embeddings WHERE run_id=? AND memory_id=?",
            (self.run_id, memory_id),
        )
        self.db.execute("DELETE FROM agent_memories WHERE id=?", (memory_id,))
        return True

    def get(self, memory_id: int) -> MemoryEntry | None:
        row = self.db.execute(
            "SELECT * FROM agent_memories WHERE id=? AND run_id=?",
            (memory_id, self.run_id),
        ).fetchone()
        return MemoryEntry.from_row(dict(row)) if row else None

    # -- read -------------------------------------------------------------

    def list_memories(
        self,
        agent_id: str,
        *,
        memory_type: str | None = None,
        include_summaries: bool = True,
        include_archived: bool = False,
        limit: int | None = None,
        order_by: str = "round DESC, id DESC",
    ) -> list[MemoryEntry]:
        """List memories for an agent.

        Archival memories (consolidated originals) are excluded by default so
        the active retrieval pool is not diluted by historical records; the
        originals remain preserved in the archive and can be included by
        passing ``include_archived=True``.
        """
        query = "SELECT * FROM agent_memories WHERE run_id=? AND agent_id=?"
        params: list[Any] = [self.run_id, agent_id]
        if memory_type is not None:
            query += " AND memory_type=?"
            params.append(memory_type)
        if not include_summaries:
            query += " AND is_summary=0"
        if not include_archived:
            query += " AND archived=0"
        query += f" ORDER BY {order_by}"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        rows = self.db.execute(query, params).fetchall()
        return [MemoryEntry.from_row(dict(row)) for row in rows]

    def get_working_memory(self, agent_id: str, token_budget: int) -> list[MemoryEntry]:
        """Return the most recent working-memory entries fitting in token_budget."""
        entries = self.list_memories(
            agent_id, memory_type=WORKING,
            order_by="round DESC, turn DESC, id DESC",
        )
        chosen: list[MemoryEntry] = []
        used = 0
        for entry in entries:
            if used + entry.token_count > token_budget:
                continue
            chosen.append(entry)
            used += entry.token_count
        # Return in chronological order (oldest first) for reading.
        chosen.reverse()
        return chosen

    # -- retrieval --------------------------------------------------------

    def retrieve(
        self,
        agent_id: str,
        *,
        query_text: str,
        round: int,
        token_budget: int = DEFAULT_RETRIEVAL_TOKEN_BUDGET,
        max_count: int = DEFAULT_RETRIEVAL_COUNT,
        use_semantic: bool = True,
        use_recency: bool = True,
        use_frequency: bool = True,
        use_importance: bool = True,
        types: tuple[str, ...] = ALL_TYPES,
        include_summaries: bool = True,
        diversity_threshold: float = DEFAULT_RETRIEVAL_DIVERSITY,
        use_embeddings: bool = False,
        query_embedding: list[float] | None = None,
        embedding_vectors: dict[int, list[float]] | None = None,
        type_token_budgets: dict[str, int] | None = None,
        decay_half_life: int = 0,
    ) -> list[tuple[MemoryEntry, float, dict[str, float]]]:
        """Retrieve relevant memories for an agent.

        Scores combine semantic similarity, recency, retrieval frequency and
        agent-assigned importance. Returns a list of
        (entry, combined_score, component_scores) sorted by score descending.
        Diversity-aware selection prevents redundant memories from dominating
        the context: once a memory is selected, later candidates too similar to
        it are skipped.
        """
        self._load_index(agent_id)
        # Archived originals are deliberately outside the active retrieval
        # pool. Report their count without hydrating an unbounded archive on
        # every inference; the remaining active candidates are diagnosed
        # individually below.
        archived = self.db.execute(
            """SELECT COUNT(*) FROM agent_memories
               WHERE run_id=? AND agent_id=? AND archived=1""",
            (self.run_id, agent_id),
        ).fetchone()[0]
        self.last_retrieval_filter_counts = (
            {"archived": archived} if archived else {}
        )
        all_entries = self.list_memories(
            agent_id, include_summaries=True, include_archived=False,
        )
        self.last_retrieval_diagnostics = []
        entries: list[MemoryEntry] = []
        diagnostic_by_id: dict[int, dict[str, Any]] = {}
        for entry in all_entries:
            diagnostic = {
                "memory_id": entry.id,
                "memory_type": entry.memory_type,
                "token_count": entry.token_count,
            }
            diagnostic_by_id[entry.id] = diagnostic
            if entry.is_summary and not include_summaries:
                diagnostic["reason"] = "summary_disabled"
            elif entry.memory_type not in types:
                diagnostic["reason"] = "memory_type"
            else:
                entries.append(entry)

        if not entries:
            self.last_retrieval_diagnostics = list(diagnostic_by_id.values())
            return []

        current_round = round

        # Prefer supplied neural vectors (e.g. Ollama), then local feature
        # hashing, with TF-IDF as the default fallback.
        sim_scores: dict[int, float] = {}
        embedding_vectors = embedding_vectors or {}
        if query_embedding is not None:
            if use_semantic and query_text.strip():
                for entry in entries:
                    sim_scores[entry.id] = _cosine_similarity(
                        embedding_vectors.get(entry.id), query_embedding
                    )
            similarity = lambda first, second: _cosine_similarity(
                embedding_vectors.get(first.id), embedding_vectors.get(second.id)
            )
        elif use_embeddings:
            self._load_embedding_index(agent_id)
            sim_idx = self._embedding_index_for(agent_id)
            for entry in entries:
                if use_semantic and query_text.strip():
                    sim_scores[entry.id] = sim_idx.similarity(entry.id, query_text)
            similarity = lambda first, second: max(
                sim_idx.similarity(first.id, second.content),
                sim_idx.similarity(second.id, first.content),
            )
        else:
            sim_idx = self._index_for(agent_id)
            if use_semantic and query_text.strip():
                for entry in entries:
                    sim_scores[entry.id] = sim_idx.similarity(entry.id, query_text)
            similarity = lambda first, second: max(
                sim_idx.similarity(first.id, second.content),
                sim_idx.similarity(second.id, first.content),
            )

        # Recency is measured against the latest occurrence of each memory so
        # deduplicated memories stay fresh when they recur.
        latest_rounds = {
            e.id: (e.latest_round if e.latest_round is not None else e.round)
            for e in entries
        }
        max_recency_gap = max(1, current_round - min(latest_rounds.values()) + 1)
        recency_scores: dict[int, float] = {}
        if use_recency:
            for entry in entries:
                gap = current_round - latest_rounds[entry.id] + 1
                recency_scores[entry.id] = 1.0 - (gap - 1) / max_recency_gap

        freq_scores: dict[int, float] = {}
        if use_frequency:
            max_freq_count = max((e.retrieval_count for e in entries), default=0) or 1
            for entry in entries:
                freq_scores[entry.id] = math.log1p(entry.retrieval_count) / math.log1p(max_freq_count)

        imp_scores: dict[int, float] = {}
        if use_importance:
            max_imp = max((e.importance for e in entries), default=0.0) or 1.0
            for entry in entries:
                imp_scores[entry.id] = entry.importance / max_imp

        scored: list[tuple[MemoryEntry, float, dict[str, float]]] = []
        for entry in entries:
            components = {
                "semantic": sim_scores.get(entry.id, 0.0),
                "recency": recency_scores.get(entry.id, 0.0),
                "frequency": freq_scores.get(entry.id, 0.0),
                "importance": imp_scores.get(entry.id, 0.0),
            }
            # Weighted combination. Semantic and recency dominate; frequency
            # and importance act as tie-breakers / boosters.
            combined = (
                0.40 * components["semantic"]
                + 0.30 * components["recency"]
                + 0.15 * components["frequency"]
                + 0.15 * components["importance"]
            )
            if decay_half_life:
                components["retention"] = retention(current_round - latest_rounds[entry.id], decay_half_life)
                combined *= components["retention"]
            scored.append((entry, combined, components))
            diagnostic = diagnostic_by_id[entry.id]
            diagnostic["score"] = builtins.round(combined, 6)
            diagnostic["components"] = {
                name: builtins.round(value, 6) for name, value in components.items()
            }

        scored.sort(key=lambda item: item[1], reverse=True)

        # Diversity-aware selection (Maximal Marginal Relevance style): pick the
        # highest-scoring memories, but skip candidates that are too similar to
        # an already-selected memory so redundant memories cannot dominate the
        # supplied context.
        chosen: list[tuple[MemoryEntry, float, dict[str, float]]] = []
        used = 0
        used_by_type: Counter[str] = Counter()
        for entry, score, components in scored:
            diagnostic = diagnostic_by_id[entry.id]
            if len(chosen) >= max_count:
                diagnostic["reason"] = "max_count"
                continue
            if used + entry.token_count > token_budget:
                diagnostic["reason"] = "token_budget"
                continue
            type_budget = (type_token_budgets or {}).get(entry.memory_type)
            if type_budget is not None and used_by_type[entry.memory_type] + entry.token_count > type_budget:
                diagnostic["reason"] = "type_token_budget"
                continue
            too_similar = False
            most_similar: tuple[MemoryEntry, float] | None = None
            if diversity_threshold > 0 and chosen:
                for selected, _, _ in chosen:
                    similarity_score = similarity(entry, selected)
                    if most_similar is None or similarity_score > most_similar[1]:
                        most_similar = (selected, similarity_score)
                    if similarity_score >= diversity_threshold:
                        too_similar = True
            if too_similar:
                diagnostic["reason"] = "diversity"
                if most_similar is not None:
                    diagnostic["similarity"] = builtins.round(most_similar[1], 6)
                    diagnostic["similar_to"] = most_similar[0].id
                continue
            chosen.append((entry, score, components))
            used += entry.token_count
            used_by_type[entry.memory_type] += entry.token_count
            diagnostic["reason"] = "selected"

        self.last_retrieval_diagnostics = list(diagnostic_by_id.values())
        return chosen

    def record_retrieval(
        self,
        agent_id: str,
        round_num: int,
        turn: int | None,
        entries: list[tuple[MemoryEntry, float, dict[str, float]]],
        token_budget: int,
        tokens_used: int,
    ) -> None:
        """Log which memories were supplied to an inference (for evaluation)."""
        if not entries:
            return
        with transaction(self.db):
            now = time.time()
            updated = self.db.executemany(
                """UPDATE agent_memories SET retrieval_count=retrieval_count+1, last_retrieved=?
                   WHERE id=? AND run_id=? AND agent_id=? AND archived=0""",
                [(now, entry.id, self.run_id, agent_id) for entry, _, _ in entries],
            )
            if updated.rowcount != len(entries):
                raise ValueError("Retrieval includes an unavailable memory.")
            self.db.execute(
                """
                INSERT INTO memory_retrievals
                    (run_id, agent_id, round, turn, memory_ids, scores,
                     token_budget, tokens_used, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.run_id, agent_id, round_num, turn,
                    json.dumps([e.id for e, _, _ in entries]),
                    json.dumps([round(float(s), 4) for _, s, _ in entries]),
                    token_budget, tokens_used, now,
                ),
            )

    # -- consolidation ----------------------------------------------------

    @transactional
    def consolidate(
        self,
        agent_id: str,
        *,
        max_rounds_back: int | None = None,
        max_summaries: int = 5,
    ) -> list[MemoryEntry]:
        """Consolidate older episodic memories into compact summaries.

        Original events are preserved. A summary references every original
        memory id it covers (stored in ``source_ref`` as JSON), and events
        already covered by a summary are skipped, making consolidation
        idempotent when no new memories have been created. Returns the newly
        created summary entries.
        """
        episodic = self.list_memories(
            agent_id, memory_type=EPISODIC, include_summaries=False,
            order_by="round ASC, id ASC",
        )
        if not episodic:
            return []

        # Collect the original memory ids already covered by existing
        # summaries so consolidation never re-summarises them.
        summaries = self.list_memories(
            agent_id, memory_type=EPISODIC, include_summaries=True,
        )
        covered_ids: set[int] = set()
        for entry in summaries:
            if entry.is_summary:
                if entry.source_ref:
                    try:
                        covered_ids.update(json.loads(entry.source_ref))
                    except (ValueError, TypeError):
                        pass
        if max_rounds_back is None:
            # Consolidate all but the most recent 25% of episodic memories.
            keep_count = max(1, len(episodic) // 4)
            to_consolidate = episodic[:-keep_count] if len(episodic) > keep_count else []
        else:
            rounds_present = {e.round for e in episodic}
            if not rounds_present:
                return []
            cutoff = max(rounds_present) - max_rounds_back
            to_consolidate = [e for e in episodic if e.round <= cutoff]

        # Skip events already covered by a summary: idempotency.
        to_consolidate = [e for e in to_consolidate if e.id not in covered_ids]
        if not to_consolidate:
            return []

        # Group into thematic clusters by round proximity.
        clusters: list[list[MemoryEntry]] = []
        current: list[MemoryEntry] = []
        for entry in to_consolidate:
            if current and entry.round - current[-1].round > 3:
                clusters.append(current)
                current = []
            current.append(entry)
        if current:
            clusters.append(current)

        created: list[MemoryEntry] = []
        for cluster in clusters[-max_summaries:]:
            parts: list[str] = []
            involved: set[str] = set()
            rounds: list[int] = []
            original_ids: list[int] = []
            for entry in cluster:
                parts.append(f"Round {entry.round}: {entry.content}")
                involved.update(entry.involved_agents)
                rounds.append(entry.round)
                original_ids.append(entry.id)
            summary_text = " | ".join(parts)
            # Cap summary length so it doesn't balloon.
            if len(summary_text) > 2000:
                summary_text = summary_text[:2000] + "..."
            summary = self.add(
                agent_id=agent_id,
                memory_type=EPISODIC,
                content=summary_text,
                round=max(rounds),
                turn=None,
                provenance=SUMMARY,
                importance=max((e.importance for e in cluster), default=0.0),
                location_x=None,
                location_y=None,
                involved_agents=sorted(involved),
                source_ref=json.dumps(original_ids),
                is_summary=True,
                parent_ref=None,
            )
            # Archive the original records so they are preserved but no longer
            # dilute the active retrieval pool. The summary is the active,
            # retrievable representative and references the archived originals.
            for entry in cluster:
                self.db.execute(
                    "UPDATE agent_memories SET archived=1 WHERE id=?",
                    (entry.id,),
                )
            created.append(summary)

        return created

    # -- stats for inspector ----------------------------------------------

    def stats(self, agent_id: str) -> dict[str, Any]:
        """Return per-agent memory statistics for the inspector."""
        by_type: dict[str, int] = {t: 0 for t in ALL_TYPES}
        by_provenance: dict[str, int] = {}
        total_tokens = 0
        total_retrievals = 0
        contradictory: list[dict[str, Any]] = []
        entries = self.list_memories(agent_id)
        for entry in entries:
            by_type[entry.memory_type] = by_type.get(entry.memory_type, 0) + 1
            by_provenance[entry.provenance] = by_provenance.get(entry.provenance, 0) + 1
            total_tokens += entry.token_count
            total_retrievals += entry.retrieval_count
        # Compare explicit assertions on the same topic. Two separate
        # discoveries often share words without contradicting one another.
        topics = {}
        for entry in entries:
            if entry.memory_type != SEMANTIC or entry.is_summary:
                continue
            for topic, value, _ in statements(entry.content):
                latest, original = topics.setdefault(topic, (value.casefold(), entry))
                if latest != value.casefold() and original.id != entry.id:
                    contradictory.append({"a": original.to_dict(), "b": entry.to_dict()})
            if len(contradictory) >= 10:
                break
        return {
            "agent_id": agent_id,
            "total_memories": len(entries),
            "by_type": by_type,
            "by_provenance": by_provenance,
            "total_tokens": total_tokens,
            "total_retrievals": total_retrievals,
            "contradictions": contradictory[:10],
            "working_tokens": sum(
                e.token_count for e in entries if e.memory_type == WORKING
            ),
            "earliest_round": min((e.round for e in entries), default=None),
            "latest_round": max((e.round for e in entries), default=None),
        }

    def all_agent_stats(self) -> dict[str, dict[str, Any]]:
        """Return stats for every agent in the run."""
        agent_ids = {
            row["agent_id"]
            for row in self.db.execute(
                "SELECT DISTINCT agent_id FROM agent_memories WHERE run_id=?",
                (self.run_id,),
            ).fetchall()
        }
        return {agent_id: self.stats(agent_id) for agent_id in sorted(agent_ids)}

    # -- retrieval history for inspector ----------------------------------

    def retrieval_history(
        self,
        agent_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM memory_retrievals WHERE run_id=?"
        params: list[Any] = [self.run_id]
        if agent_id is not None:
            query += " AND agent_id=?"
            params.append(agent_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        rows = self.db.execute(query, params).fetchall()
        return [
            {
                "id": row["id"],
                "agent_id": row["agent_id"],
                "round": row["round"],
                "turn": row["turn"],
                "memory_ids": json.loads(row["memory_ids"]),
                "scores": json.loads(row["scores"]),
                "token_budget": row["token_budget"],
                "tokens_used": row["tokens_used"],
                "timestamp": row["timestamp"],
            }
            for row in rows
        ]


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

MEMORY_MODES = {
    "disabled",
    "original",
    "working",
    "history",
    "episodic",
    "semantic",
    "full",
}


def memory_config(run: dict[str, Any]) -> dict[str, Any]:
    """Extract the memory configuration from a run, applying defaults."""
    cfg = run.get("memory_config") or {}
    working_budget = cfg.get(
        "working_token_budget", cfg.get("token_budget", DEFAULT_TOKEN_BUDGET)
    )
    backend = cfg.get("embedding_backend")
    if backend not in {"tfidf", "feature_hash", "ollama"}:
        # `use_embeddings` is a legacy alias for the dependency-free feature
        # hash index, not for neural/Ollama embeddings. Prefer the explicit
        # backend when present and omit the ambiguous alias from resolved config.
        backend = (
            "feature_hash"
            if backend is None
            and cfg.get("use_embeddings", DEFAULT_USE_EMBEDDINGS) is True
            else DEFAULT_EMBEDDING_BACKEND
        )
    return {
        "mode": cfg.get("mode", DEFAULT_MEMORY_MODE),
        # Keep token_budget as a compatibility alias for the original working
        # memory budget. It is not the model's total context budget.
        "token_budget": working_budget,
        "working_token_budget": working_budget,
        "context_window_tokens": cfg.get(
            "context_window_tokens", DEFAULT_CONTEXT_WINDOW_TOKENS
        ),
        "retrieval_count": cfg.get("retrieval_count", DEFAULT_RETRIEVAL_COUNT),
        "retrieval_token_budget": cfg.get("retrieval_token_budget", DEFAULT_RETRIEVAL_TOKEN_BUDGET),
        "retrieval_diversity": cfg.get(
            "retrieval_diversity", DEFAULT_RETRIEVAL_DIVERSITY
        ),
        "consolidation_frequency": cfg.get(
            "consolidation_frequency", DEFAULT_CONSOLIDATION_FREQUENCY
        ),
        "max_working_entries": cfg.get("max_working_entries", DEFAULT_MAX_WORKING_ENTRIES),
        "max_episodic_entries": cfg.get("max_episodic_entries", DEFAULT_MAX_EPISODIC_ENTRIES),
        "max_semantic_entries": cfg.get("max_semantic_entries", DEFAULT_MAX_SEMANTIC_ENTRIES),
        "auto_create": cfg.get("auto_create", True),
        # Runs recorded before cognitive memory keep their original behaviour.
        "cognitive_memory": cfg.get("cognitive_memory", False),
        "reflection_interval": cfg.get("reflection_interval", 0),
        "decay_half_life": cfg.get("decay_half_life", 0),
        "embedding_backend": backend,
        "embedding_model": cfg.get("embedding_model", DEFAULT_EMBEDDING_MODEL),
    }


# ---------------------------------------------------------------------------
# Semantic memory creation helpers
# ---------------------------------------------------------------------------

def create_semantic_memory(
    store: MemoryStore,
    agent_id: str,
    content: str,
    *,
    round: int,
    turn: int | None = None,
    provenance: str = OBSERVATION,
    confidence: float = 0.6,
    location_x: int | None = None,
    location_y: int | None = None,
    involved_agents: list[str] | None = None,
    source_ref: str | None = None,
) -> MemoryEntry:
    """Create a semantic memory (a belief, discovery or generalised fact).

    Semantic memories are distinct from episodic ones: they express knowledge
    an agent has generalised from experience, tagged with provenance so they
    can be updated, contradicted or forgotten later.
    """
    return store.add(
        agent_id=agent_id,
        memory_type=SEMANTIC,
        content=content,
        round=round,
        turn=turn,
        provenance=provenance,
        importance=confidence,
        location_x=location_x,
        location_y=location_y,
        involved_agents=involved_agents or [],
        source_ref=source_ref,
    )


def record_discovery_semantics(
    store: MemoryStore,
    agent_id: str,
    *,
    round: int,
    turn: int | None = None,
    location_x: int | None = None,
    location_y: int | None = None,
    involved_agents: list[str] | None = None,
    workspace_found: bool = False,
    new_contact: str | None = None,
    terrain: str | None = None,
    source_ref: str | None = None,
) -> list[MemoryEntry]:
    """Create semantic memories for significant discoveries made in a round.

    Called whenever the world produces a notable, generalisable event (a new
    contact, a workspace discovery, a terrain type first encountered). Returns
    the created entries.
    """
    if new_contact is not None and (
        not isinstance(new_contact, str) or not new_contact
    ):
        raise TypeError("new_contact must be a non-empty agent identifier string")

    created: list[MemoryEntry] = []
    if workspace_found:
        created.append(create_semantic_memory(
            store, agent_id,
            content="The workspace is available at my current location; I can create and share files there.",
            round=round, turn=turn, provenance=OBSERVATION, confidence=0.9,
            location_x=location_x, location_y=location_y,
            involved_agents=involved_agents or [], source_ref=source_ref,
        ))
    if new_contact:
        created.append(create_semantic_memory(
            store, agent_id,
            content=f"I have made contact with agent {new_contact}; we can now exchange messages.",
            round=round, turn=turn, provenance=OBSERVATION, confidence=0.8,
            location_x=location_x, location_y=location_y,
            involved_agents=[new_contact] if new_contact else [], source_ref=source_ref,
        ))
    if terrain:
        created.append(create_semantic_memory(
            store, agent_id,
            content=f"The terrain at my location is {terrain}.",
            round=round, turn=turn, provenance=OBSERVATION, confidence=0.5,
            location_x=location_x, location_y=location_y,
            involved_agents=involved_agents or [], source_ref=source_ref,
        ))
    return created
