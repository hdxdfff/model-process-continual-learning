from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .records import Experience


class Conflict(RuntimeError):
    """The process changed since the caller's snapshot."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class ProcessStore:
    """Immutable SHA-256 objects with transactional SQLite process references."""

    def __init__(self, root):
        self.root = Path(root)
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS processes (
                    id TEXT PRIMARY KEY, head TEXT, status TEXT NOT NULL,
                    base BLOB NOT NULL, generation INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS commits (
                    hash TEXT PRIMARY KEY, manifest BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS membership (
                    process_id TEXT NOT NULL, commit_hash TEXT NOT NULL,
                    PRIMARY KEY (process_id, commit_hash)
                );
                CREATE TABLE IF NOT EXISTS experiences (
                    process_id TEXT NOT NULL, episode_id TEXT NOT NULL,
                    payload BLOB NOT NULL, learned_commit TEXT,
                    PRIMARY KEY (process_id, episode_id)
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.root / "metadata.sqlite", timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        try:
            with db:
                yield db
        finally:
            db.close()

    @contextmanager
    def transaction(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def put(self, payload: bytes):
        digest = hashlib.sha256(payload).hexdigest()
        dest = self.objects / digest
        if dest.exists():
            self.get(digest)
            return digest
        fd, temp = tempfile.mkstemp(dir=self.objects, prefix=".candidate-")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, dest)
            dir_fd = os.open(self.objects, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        return digest

    def get(self, digest):
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid object hash")
        data = (self.objects / digest).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("corrupt object")
        return data

    def process(self, process_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM processes WHERE id=?", (process_id,)).fetchone()
        if row is None:
            raise KeyError(process_id)
        return dict(row)

    def commit(self, digest):
        return json.loads(self.get(digest))

    def snapshot(self, digest):
        manifest = self.commit(digest)
        return {k: self.get(v) for k, v in manifest["objects"].items()}

    def snapshot_for(self, process_id, digest):
        """Check process membership before reading the immutable snapshot."""
        with self.connect() as db:
            member = db.execute(
                "SELECT 1 FROM membership WHERE process_id=? AND commit_hash=?",
                (process_id, digest),
            ).fetchone()
        if member is None:
            raise ValueError("commit is not part of this process")
        return self.snapshot(digest)

    def spawn(self, process_id, base, snapshot, state):
        """Create a process and its first valid commit in the same DB transaction."""
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", process_id):
            raise ValueError("invalid process id")
        refs = {k: self.put(v) for k, v in snapshot.items()}
        manifest = {"schema": 1, "process_id": process_id, "parent": None,
                    "base": base, "objects": refs, "metadata": {"kind": "spawn"}, "state": state}
        payload = canonical(manifest)
        digest = self.put(payload)
        encoded_base = canonical(base)
        with self.transaction() as db:
            db.execute("INSERT INTO processes(id,head,status,base,generation) VALUES (?,?,'RUNNING',?,1)",
                       (process_id, digest, encoded_base))
            db.execute("INSERT OR IGNORE INTO commits VALUES (?,?)", (digest, payload))
            db.execute("INSERT INTO membership VALUES (?,?)", (process_id, digest))
        return {"id": process_id, "head": digest, "status": "RUNNING", "base": encoded_base,
                "generation": 1}

    def publish(self, process_id, expected, snapshot, metadata, state, *,
                status="RUNNING", episode_id=None):
        refs = {k: self.put(v) for k, v in snapshot.items()}
        manifest = {"schema": 1, "process_id": process_id, "parent": expected["head"],
                    "base": json.loads(expected["base"]), "objects": refs,
                    "metadata": metadata, "state": state}
        payload = canonical(manifest)
        digest = self.put(payload)
        with self.transaction() as db:
            cursor = db.execute("""UPDATE processes SET head=?, status=?, generation=generation+1
                WHERE id=? AND head IS ? AND generation=? AND status=?""",
                (digest, status, process_id, expected["head"], expected["generation"],
                 expected["status"]))
            if cursor.rowcount != 1:
                raise Conflict("stale head or lifecycle state")
            if episode_id is not None:
                cursor = db.execute("""UPDATE experiences SET learned_commit=?
                    WHERE process_id=? AND episode_id=? AND learned_commit IS NULL""",
                    (digest, process_id, episode_id))
                if cursor.rowcount != 1:
                    raise Conflict("episode missing or already learned")
            db.execute("INSERT OR IGNORE INTO commits VALUES (?,?)", (digest, payload))
            db.execute("INSERT OR IGNORE INTO membership VALUES (?,?)", (process_id, digest))
        return digest

    def observe(self, experience):
        payload = canonical(asdict(experience))
        with self.transaction() as db:
            row = db.execute("SELECT head,status FROM processes WHERE id=?",
                             (experience.process_id,)).fetchone()
            if row is None:
                raise KeyError(experience.process_id)
            if row["status"] == "ARCHIVED":
                raise Conflict("process terminated")
            old = db.execute("SELECT payload FROM experiences WHERE process_id=? AND episode_id=?",
                             (experience.process_id, experience.episode_id)).fetchone()
            if old:
                if bytes(old[0]) != payload:
                    raise Conflict("episode id reused with different content")
                return
            member = db.execute("SELECT 1 FROM membership WHERE process_id=? AND commit_hash=?",
                                (experience.process_id, experience.parent_commit)).fetchone()
            if not member:
                raise ValueError("experience parent is not part of this process")
            db.execute("INSERT INTO experiences(process_id,episode_id,payload) VALUES (?,?,?)",
                       (experience.process_id, experience.episode_id, payload))

    def experience(self, process_id, episode_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM experiences WHERE process_id=? AND episode_id=?",
                             (process_id, episode_id)).fetchone()
        if row is None:
            raise KeyError(episode_id)
        value = json.loads(row["payload"])
        value["actions"] = tuple(value["actions"])
        return Experience(**value), row["learned_commit"]

    def replay(self, process_id, limit=128, seed=0):
        """Deterministic recent/important/old/random mixture, deduplicated."""
        import random
        if limit < 1:
            raise ValueError("positive replay limit required")
        with self.connect() as db:
            ids = [r[0] for r in db.execute("SELECT episode_id FROM experiences WHERE process_id=? ORDER BY rowid",
                                            (process_id,))]
        episodes = [self.experience(process_id, key)[0] for key in ids]
        episodes = [e for e in episodes if e.eligible]
        recent = max(1, int(limit * .3))
        important = max(1, int(limit * .3))
        old = max(1, int(limit * .2))
        shuffled = list(episodes)
        random.Random(seed).shuffle(shuffled)
        candidates = (episodes[-recent:][::-1]
                      + sorted(episodes, key=lambda e: (-e.importance, -e.reward))[:important]
                      + episodes[:old] + shuffled)
        selected = {}
        for e in candidates:
            selected.setdefault(e.episode_id, e)
            if len(selected) == limit:
                break
        return list(selected.values())

    def move(self, process_id, expected, target, status="RUNNING"):
        with self.transaction() as db:
            if not db.execute("SELECT 1 FROM membership WHERE process_id=? AND commit_hash=?",
                              (process_id, target)).fetchone():
                raise ValueError("commit is not part of this process")
            cursor = db.execute("""UPDATE processes SET head=?,status=?,generation=generation+1
                WHERE id=? AND head IS ? AND generation=? AND status=?""",
                (target, status, process_id, expected["head"], expected["generation"], expected["status"]))
            if cursor.rowcount != 1:
                raise Conflict("stale process reference")

    def fork(self, process_id, new_id, expected):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", new_id):
            raise ValueError("invalid fork process id")
        with self.transaction() as db:
            current = db.execute("SELECT * FROM processes WHERE id=?", (process_id,)).fetchone()
            if (current["head"], current["generation"]) != (expected["head"], expected["generation"]):
                raise Conflict("stale fork source")
            db.execute("INSERT INTO processes(id,head,status,base) VALUES (?,?,'HIBERNATED',?)",
                       (new_id, current["head"], current["base"]))
            db.execute("INSERT INTO membership SELECT ?,commit_hash FROM membership WHERE process_id=?",
                       (new_id, process_id))
