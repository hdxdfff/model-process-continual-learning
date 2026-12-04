"""Meter blind, immutable first submissions for the independent audit."""
from __future__ import annotations

import fcntl
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from model_process.store import Conflict, canonical
from mpbench.h1_workload import LABELS


@contextmanager
def audit_journal(directory, identity, plan):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "writer.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Conflict("a blind audit already has a writer") from exc
        path = directory / "ledger.sqlite"
        with closing(sqlite3.connect(path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            yield AuditJournal(db, identity, plan)


class AuditJournal:
    def __init__(self, db, identity, plan):
        self.db = db
        self.calls_per_arm = (
            len(plan["protocols"]) * len(plan["domains"]) * plan["queries_per_domain_and_protocol"]
            * (len(plan["support_sizes"]) + 2) + plan["extra_inference_reservations_per_arm"]
        )
        self.token_cap_per_call = plan["maximum_prompt_tokens"]
        db.executescript("""
            CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY CHECK(id=1), body BLOB);
            CREATE TABLE IF NOT EXISTS predictions (
                serial INTEGER PRIMARY KEY, seed INTEGER NOT NULL, arm TEXT NOT NULL,
                query_id TEXT NOT NULL, q INTEGER NOT NULL, readout TEXT NOT NULL,
                prompt_sha256 TEXT NOT NULL, model_calls INTEGER NOT NULL, upper_tokens INTEGER NOT NULL,
                actual_tokens INTEGER, elapsed_us INTEGER, answer TEXT, intermediate TEXT,
                status TEXT NOT NULL DEFAULT 'reserved'
            );
            CREATE UNIQUE INDEX IF NOT EXISTS predictions_once
                ON predictions(seed, arm, query_id, q, readout) WHERE status='done';
            CREATE UNIQUE INDEX IF NOT EXISTS predictions_inflight
                ON predictions(status) WHERE status='reserved';
            CREATE TABLE IF NOT EXISTS arm_verification (
                seed INTEGER, arm TEXT, adapter_sha256 TEXT NOT NULL, PRIMARY KEY(seed,arm)
            );
        """)
        with db:
            body = canonical(identity)
            db.execute("INSERT OR IGNORE INTO identity VALUES(1,?)", (body,))
            if body != db.execute("SELECT body FROM identity").fetchone()[0]:
                raise Conflict("blinded audit identity changed")
            db.execute("UPDATE predictions SET status='interrupted' WHERE status='reserved'")

    def begin(self, key, prompt_sha256, calls, upper_tokens):
        if not 1 <= calls <= 2 or not 0 < upper_tokens <= calls * self.token_cap_per_call:
            raise ValueError("invalid blind inference reservation")
        seed, arm, *_ = key
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            previous = self.db.execute("""SELECT prompt_sha256 FROM predictions
                WHERE seed=? AND arm=? AND query_id=? AND q=? AND readout=? AND status='done'""", key).fetchone()
            if previous:
                if previous[0] != prompt_sha256:
                    raise Conflict("prompt changed after blind submission")
                return None
            total = self.db.execute(
                "SELECT COALESCE(SUM(model_calls),0) FROM predictions WHERE seed=? AND arm=?", (seed, arm)
            ).fetchone()[0]
            if total + calls > self.calls_per_arm:
                raise Conflict("blind audit inference budget exhausted")
            return self.db.execute("""INSERT INTO predictions(seed,arm,query_id,q,readout,prompt_sha256,
                model_calls,upper_tokens) VALUES(?,?,?,?,?,?,?,?)""",
                                   (*key, prompt_sha256, calls, upper_tokens)).lastrowid

    def submit(self, serial, answer, actual_tokens, elapsed_us, intermediate=None):
        if answer not in LABELS:
            raise ValueError("prediction is not a permitted label")
        with self.db:
            result = self.db.execute("""UPDATE predictions SET answer=?,actual_tokens=?,elapsed_us=?,
                intermediate=?,status='done' WHERE serial=? AND status='reserved' AND upper_tokens>=?""",
                                     (answer, actual_tokens, elapsed_us, intermediate, serial, actual_tokens))
            if result.rowcount != 1:
                raise Conflict("the reservation is missing or too small")

    def verify_arm(self, seed, arm, hash_after, hash_before):
        if hash_after != hash_before:
            raise Conflict("adapter weights changed during blind inference")
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO arm_verification VALUES(?,?,?)", (seed, arm, hash_after))

    def records(self):
        return [dict(row) for row in self.db.execute("SELECT * FROM predictions ORDER BY serial")]

    def arms(self):
        return [dict(current) for current in self.db.execute("SELECT * FROM arm_verification ORDER BY seed,arm")]
