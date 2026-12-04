"""Evaluator-only side of the H1 development protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

from mpbench.h1_workload import LABELS


class Evaluator:
    def __init__(self, private_path, database, digest):
        payload = private_path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("evaluator cohort digest mismatch")
        private = json.loads(payload)
        self.requests = Counter()
        self.stream = private["stream"]
        self.gate = {row["task_id"]: row["label"] for row in private["gate"]}
        self.database = database.resolve().as_uri() + "?mode=ro"

    def evaluate(self, request):
        operation, attempt = request["operation"], request["attempt"]
        with closing(sqlite3.connect(self.database, uri=True, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
            row = db.execute("SELECT kind,step,reserved FROM stream_attempts WHERE id=? "
                             "AND status='reserved'", (attempt,)).fetchone()
            if row is None:
                raise ValueError("an active metered attempt is required")
            reserved = json.loads(row["reserved"])
            if operation == "verify" and row["kind"] == "verify":
                self.consume(attempt, reserved["receipt_calls"])
                return self.verify(db, row["step"])
            if operation == "gate" and row["kind"] in {"learn", "probe"}:
                cycle = row["step"] // 25 if row["kind"] == "learn" else row["step"]
                self.consume(attempt, reserved["gate_calls"])
                return self.score(request["predictions"], cycle)
        raise ValueError("attempt does not authorize the evaluator operation")

    def consume(self, attempt, limit):
        if self.requests[attempt] >= limit:
            raise ValueError("evaluator request exceeds the reserved call count")
        self.requests[attempt] += 1

    def verify(self, db, step):
        manifest = db.execute("SELECT body,clock FROM stream_manifest").fetchone()
        submission = db.execute(
            "SELECT action,release_clock,receipt FROM stream_submissions WHERE step=?", (step,)
        ).fetchone()
        if submission is None or submission["receipt"] is not None or manifest["clock"] < submission["release_clock"]:
            raise ValueError("feedback is not pending and due")
        answer = self.stream[step]
        if json.loads(manifest["body"])["task_ids"][step] != answer["task_id"]:
            raise ValueError("the evaluator stream differs from the learner stream")
        return {"correct": answer["label"] == submission["action"], "verified_target": answer["label"]}

    def score(self, predictions, cycle):
        expected = tuple(self.gate)[cycle * 8:(cycle + 1) * 8]
        if len(expected) != 8 or predictions.keys() != set(expected) or any(
            value not in LABELS for value in predictions.values()
        ):
            raise ValueError("the probe must use the development gate for the reserved cycle")
        return {"correct": sum(self.gate[key] == value for key, value in predictions.items()),
                "total": len(predictions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    evaluator = Evaluator(args.private, args.database, args.digest)
    for line in sys.stdin:
        try:
            reply = {"result": evaluator.evaluate(json.loads(line))}
        except (KeyError, ValueError, TypeError, sqlite3.Error) as exc:
            reply = {"error": str(exc)}
        print(json.dumps(reply, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
