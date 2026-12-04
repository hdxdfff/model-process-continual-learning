"""Crash-recoverable experiment state alongside the frozen model process."""
from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager

from model_process.records import Experience
from model_process.store import Conflict, ProcessStore, canonical


@contextmanager
def open_stream(store: ProcessStore, process_id, task_ids, delay, budgets, identity, *, learning_cost=None):
    """Hold the writer lock. A learning cost function meters recovered model commits."""
    with (store.root / "stream.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Conflict("the experiment already has a writer") from exc
        ledger = StreamLedger(store, process_id, tuple(task_ids), delay, budgets, identity)
        ledger._recover(learning_cost)
        yield ledger


class StreamLedger:
    """Persist first submissions, delayed feedback, and operation reservations.

    The writer reserves upper-bound cost before work. A crashed attempt keeps
    its charge, including when no actual-cost measurement reached disk. A
    retry has its own reservation. Model rollback never rewinds this ledger.
    """

    def __init__(self, store, process_id, task_ids, delay, budgets, identity):
        if not task_ids or any(not isinstance(key, str) or not key for key in task_ids):
            raise ValueError("nonempty public task IDs required")
        if len(set(task_ids)) != len(task_ids) or type(delay) is not int or delay < 0:
            raise ValueError("unique task IDs and a nonnegative integer delay required")
        if not budgets or any(not isinstance(key, str) or not key or
                              type(limit) is not int or limit < 0 for key, limit in budgets.items()):
            raise ValueError("nonnegative integer budgets required")
        self.store = store
        self.process_id = process_id
        self.task_ids = task_ids
        self.delay = delay
        self.budgets = dict(budgets)
        manifest = canonical({"process_id": process_id, "task_ids": task_ids, "delay": delay,
                              "budgets": budgets, "identity": identity, "version": 1})
        with store.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS stream_manifest (
                    id INTEGER PRIMARY KEY CHECK (id = 1), body BLOB NOT NULL,
                    cursor INTEGER NOT NULL DEFAULT 0, clock INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS stream_attempts (
                    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, step INTEGER,
                    head TEXT NOT NULL, generation INTEGER NOT NULL,
                    reserved BLOB NOT NULL, actual BLOB, outcome BLOB,
                    status TEXT NOT NULL DEFAULT 'reserved'
                );
                CREATE UNIQUE INDEX IF NOT EXISTS stream_one_open_attempt
                    ON stream_attempts(status) WHERE status = 'reserved';
                CREATE TABLE IF NOT EXISTS stream_submissions (
                    step INTEGER PRIMARY KEY, attempt INTEGER NOT NULL UNIQUE,
                    observation TEXT NOT NULL, action TEXT NOT NULL, release_clock INTEGER NOT NULL,
                    receipt BLOB
                );
                CREATE TABLE IF NOT EXISTS stream_paid_feedback (
                    step INTEGER PRIMARY KEY REFERENCES stream_submissions(step),
                    attempt INTEGER NOT NULL UNIQUE REFERENCES stream_attempts(id)
                );
            """)
        with store.transaction() as db:
            db.execute("INSERT OR IGNORE INTO stream_manifest(id,body) VALUES (1,?)", (manifest,))
            if db.execute("SELECT body FROM stream_manifest").fetchone()[0] != manifest:
                raise Conflict("experiment manifest changed")
            self._process(db)

    def _process(self, db):
        row = db.execute("SELECT head,generation,status FROM processes WHERE id=?",
                         (self.process_id,)).fetchone()
        if row is None or row["status"] == "ARCHIVED":
            raise Conflict("a live or hibernated model process is required")
        return row

    def _position(self, db):
        return db.execute("SELECT cursor,clock FROM stream_manifest").fetchone()

    def _totals(self, db, column):
        totals = dict.fromkeys(self.budgets, 0)
        # Only call with the fixed internal column names "reserved" or "actual".
        for row in db.execute(f"SELECT {column} FROM stream_attempts"):
            if row[0] is not None:
                for key, units in json.loads(row[0]).items():
                    totals[key] += units
        return totals

    def _validate_units(self, units, ceilings):
        if (units.keys() - ceilings.keys() or
                any(type(n) is not int or not 0 <= n <= ceilings[key] for key, n in units.items())):
            raise ValueError("cost exceeds the declared operation or uses an unknown unit")

    def _submission(self, db, step):
        row = db.execute("SELECT * FROM stream_submissions WHERE step=?", (step,)).fetchone()
        if row is None:
            raise Conflict("task has no committed first submission")
        return row

    def _attempt(self, db, attempt):
        row = db.execute("SELECT * FROM stream_attempts WHERE id=?", (attempt,)).fetchone()
        if row is None or row["status"] != "reserved":
            raise Conflict("attempt is missing or already resolved")
        return row

    def _learned_commit(self, db, step):
        row = db.execute("SELECT learned_commit FROM experiences WHERE process_id=? AND episode_id=?",
                         (self.process_id, self.task_ids[step])).fetchone()
        return row[0] if row else None

    def _recover(self, learning_cost):
        with self.store.transaction() as db:
            rows = db.execute("""SELECT * FROM stream_attempts
                WHERE status='reserved' OR (status='recovered' AND ?) ORDER BY id""",
                (learning_cost is not None,)).fetchall()
            for row in rows:
                learned = self._learned_commit(db, row["step"]) if row["kind"] == "learn" else None
                if row["status"] == "recovered" and learned != json.loads(row["outcome"])["learned_commit"]:
                    raise Conflict("recovered learning no longer matches the experience record")
                if learned and learning_cost is not None:
                    commit = self.store.commit(learned)
                    metadata = commit["metadata"]
                    if (commit["process_id"] != self.process_id or commit["parent"] != row["head"]
                            or metadata["kind"] != "learn" or metadata["episode_id"] != self.task_ids[row["step"]]):
                        raise Conflict("committed learning does not match the reserved operation")
                    metrics = metadata["metrics"]
                    self._settle(db, row, learning_cost(metrics),
                                 {"learned_commit": learned, "metrics": metrics, "recovered": True})
                    continue
                status = "recovered" if learned else "interrupted"
                outcome = canonical({"learned_commit": learned}) if learned else None
                db.execute("UPDATE stream_attempts SET status=?,outcome=? WHERE id=?",
                           (status, outcome, row["id"]))

    def begin(self, kind, units, *, step=None):
        if kind not in {"predict", "learn", "retrieve", "verify", "probe"}:
            raise ValueError("unsupported experiment operation")
        if not units or not any(units.values()):
            raise ValueError("an operation needs a nonzero cost reservation")
        self._validate_units(units, self.budgets)
        with self.store.transaction() as db:
            if db.execute("SELECT 1 FROM stream_attempts WHERE status='reserved'").fetchone():
                raise Conflict("finish the active operation first")
            process = self._process(db)
            if process["status"] != "RUNNING":
                raise Conflict("resume the model process before starting work")
            cursor = self._position(db)["cursor"]
            if kind == "predict" and (type(step) is not int or step != cursor or step >= len(self.task_ids)):
                raise Conflict("prediction must be for the next unsubmitted task")
            if kind in {"learn", "verify"} and (type(step) is not int or not 0 <= step < cursor):
                raise Conflict("the operation requires a submitted task")
            if kind == "verify":
                task = self._submission(db, step)
                if task["receipt"] is not None or self._position(db)["clock"] < task["release_clock"]:
                    raise Conflict("feedback is already released or is not due")
            if kind == "learn":
                task = self._submission(db, step)
                if task["receipt"] is None or not json.loads(task["receipt"])["verified_target"]:
                    raise Conflict("learning requires released verified feedback")
                if self._learned_commit(db, step):
                    raise Conflict("the feedback was already consumed by the runtime")
            spent = self._totals(db, "reserved")
            if any(spent[key] + n > self.budgets[key] for key, n in units.items()):
                raise Conflict("experiment budget exhausted")
            return db.execute("""INSERT INTO stream_attempts(kind,step,head,generation,reserved)
                VALUES(?,?,?,?,?)""", (kind, step, process["head"], process["generation"],
                                       canonical(units))).lastrowid

    def _settle(self, db, row, actual, outcome):
        self._validate_units(actual, json.loads(row["reserved"]))
        db.execute("""UPDATE stream_attempts SET status='done',actual=?,outcome=? WHERE id=?""",
                   (canonical(actual), canonical(outcome), row["id"]))

    def purchase_feedback(self, step):
        """Commit one paid authorization with an idempotent retry for the same step."""
        if type(step) is not int or not 0 <= step < len(self.task_ids):
            raise ValueError("purchase requires a known submission step")
        units = {"purchases": 1}
        self._validate_units(units, self.budgets)
        with self.store.transaction() as db:
            prior = db.execute("SELECT attempt FROM stream_paid_feedback WHERE step=?", (step,)).fetchone()
            if prior is not None:
                return prior["attempt"]
            if db.execute("SELECT 1 FROM stream_attempts WHERE status='reserved'").fetchone():
                raise Conflict("finish the active operation before purchasing feedback")
            process = self._process(db)
            if process["status"] != "RUNNING":
                raise Conflict("resume the model process before purchasing feedback")
            if self._position(db)["cursor"] != step+1:
                raise Conflict("purchase feedback immediately after the first submission")
            if self._submission(db, step)["receipt"] is not None:
                raise Conflict("feedback already exists for this submission")
            spent = self._totals(db, "reserved")["purchases"]
            if spent >= self.budgets["purchases"]:
                raise Conflict("experiment purchase budget exhausted")
            charge = canonical(units)
            attempt = db.execute("""INSERT INTO stream_attempts
                (kind,step,head,generation,reserved,actual,outcome,status)
                VALUES('probe',?,?,?,?,?,?,'done')""",
                (step, process["head"], process["generation"], charge, charge, canonical({"purchase":step}))).lastrowid
            db.execute("INSERT INTO stream_paid_feedback(step,attempt) VALUES(?,?)", (step, attempt))
            return attempt

    def pending_paid_feedback(self):
        """Read durable purchases whose delayed receipts are still outstanding."""
        with self.store.transaction() as db:
            rows = db.execute("""SELECT s.step,p.attempt,s.release_clock FROM stream_paid_feedback p
                JOIN stream_submissions s ON s.step=p.step WHERE s.receipt IS NULL ORDER BY s.step""")
            return [dict(row) for row in rows]

    def submit(self, attempt, observation, action, actual, *, prediction=None):
        """Commit the first answer and optional model output in the same transaction."""
        if not isinstance(observation, str) or not isinstance(action, str):
            raise TypeError("observation and action must be strings")
        outcome = {"submitted": True}
        if prediction is not None:
            if not isinstance(prediction, dict):
                raise TypeError("prediction must be a structured model output")
            outcome["prediction"] = prediction
        with self.store.transaction() as db:
            row = self._attempt(db, attempt)
            pos, process = self._position(db), self._process(db)
            if row["kind"] != "predict" or row["step"] != pos["cursor"]:
                raise Conflict("attempt is not the next first submission")
            if (row["head"], row["generation"]) != (process["head"], process["generation"]):
                raise Conflict("model version changed during prediction")
            release_clock = pos["clock"] + 1 + self.delay
            db.execute("INSERT INTO stream_submissions VALUES (?,?,?,?,?,NULL)",
                       (row["step"], attempt, observation, action, release_clock))
            db.execute("UPDATE stream_manifest SET cursor=cursor+1,clock=clock+1")
            self._settle(db, row, actual, outcome)

    def finish(self, attempt, actual, outcome):
        """Settle a non-prediction attempt with measured costs and its outcome."""
        with self.store.transaction() as db:
            row = self._attempt(db, attempt)
            if row["kind"] in {"predict", "verify"}:
                raise Conflict("use submit or release to settle this attempt")
            if row["kind"] == "learn":
                outcome = {**outcome, "learned_commit": self._learned_commit(db, row["step"])}
            self._settle(db, row, actual, outcome)

    def cancel(self, attempt, reason):
        """Record a failed attempt without refunding its recorded reservation."""
        with self.store.transaction() as db:
            row = self._attempt(db, attempt)
            if row["kind"] == "learn" and self._learned_commit(db, row["step"]):
                raise Conflict("the update committed and must be reconciled")
            db.execute("UPDATE stream_attempts SET status='interrupted',outcome=? WHERE id=?",
                       (canonical({"reason": reason}), row["id"]))

    def release(self, attempt, task_id, actual, *, correct, verified_target=None):
        """Atomically publish and meter a due receipt for the matching task."""
        if type(correct) is not bool:
            raise ValueError("correctness must be a boolean")
        if verified_target is not None and (not isinstance(verified_target, str) or not verified_target.strip()):
            raise ValueError("a verified target must be a nonempty string")
        receipt = {"correct": correct, "verified_target": verified_target}
        with self.store.transaction() as db:
            row = self._attempt(db, attempt)
            if row["kind"] != "verify" or self.task_ids[row["step"]] != task_id:
                raise Conflict("receipt task ID does not match its verification attempt")
            task = self._submission(db, row["step"])
            if task["receipt"] is not None or self._position(db)["clock"] < task["release_clock"]:
                raise Conflict("feedback is already released or is not due")
            db.execute("UPDATE stream_submissions SET receipt=? WHERE step=?",
                       (canonical(receipt), row["step"]))
            self._settle(db, row, actual, {"released": True})

    def drain_clock(self):
        """Advance logical delivery time once the last first answer is durable."""
        with self.store.transaction() as db:
            if self._position(db)["cursor"] != len(self.task_ids):
                raise Conflict("the stream still has unsubmitted tasks")
            db.execute("UPDATE stream_manifest SET clock=?", (len(self.task_ids) + self.delay,))

    def experience(self, step):
        """Reconstruct an identical runtime experience from a released receipt."""
        with self.store.connect() as db:
            task = self._submission(db, step)
            if task["receipt"] is None:
                raise Conflict("feedback has not been released")
            result = json.loads(task["receipt"])
            target = result["verified_target"]
            head = db.execute("SELECT head FROM stream_attempts WHERE id=?",
                              (task["attempt"],)).fetchone()[0]
        return Experience(self.task_ids[step], self.process_id, head,
                          task["observation"], (task["action"],), "released evaluator receipt",
                          float(target is not None), "stream-evaluator", canonical(result).decode(),
                          target is not None, target)

    def snapshot(self):
        """Read a consistent view of the stream before selecting the next action."""
        with self.store.transaction() as db:
            pos, process = dict(self._position(db)), dict(self._process(db))
            rows = db.execute("""SELECT step,release_clock FROM stream_submissions
                               WHERE receipt IS NULL ORDER BY step""").fetchall()
            pending = [{**dict(row), "task_id": self.task_ids[row["step"]]} for row in rows]
            return {**pos, "process": process, "pending": pending,
                    "charged": self._totals(db, "reserved"), "measured": self._totals(db, "actual")}

    def records(self):
        """Read scored first answers and resolved or unfinished operation records."""
        with self.store.transaction() as db:
            submissions = [dict(row) for row in db.execute("""SELECT s.*, a.head
                FROM stream_submissions s JOIN stream_attempts a ON a.id=s.attempt ORDER BY step""")]
            for row in submissions:
                row["task_id"] = self.task_ids[row["step"]]
                row["receipt"] = json.loads(row["receipt"]) if row["receipt"] else None
            attempts = [dict(row) for row in db.execute("SELECT * FROM stream_attempts ORDER BY id")]
            for row in attempts:
                for field in ("reserved", "actual", "outcome"):
                    row[field] = json.loads(row[field]) if row[field] else None
            return {"submissions": submissions, "attempts": attempts}
