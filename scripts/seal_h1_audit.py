#!/usr/bin/env python3
"""Commit the audit design and separate a blinded query lane from the evaluator's answers."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import tempfile
from pathlib import Path

from model_process.store import canonical
from mpbench.h1_audit_workload import make_audit

SOURCE_FILES = (
    "configs/h1-independent-audit.json", "docs/h1-independent-audit.md",
    "src/mpbench/h1_audit_workload.py", "src/mpbench/h1_audit_journal.py",
    "src/mpbench/h1_qwen.py", "scripts/seal_h1_audit.py", "scripts/predict_h1_audit.py",
    "scripts/score_h1_audit.py", "scripts/probe_h1_bottlenecks.py",
    "scripts/train_h1_audit_histories.py", "scripts/run_h1_development.py",
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def payload(value):
    return canonical(value) + b"\n"


def verify_snapshots(study, plan):
    root = study / "snapshots"
    blob = (root / "manifest.json").read_bytes()
    manifest = json.loads(blob)
    if set(manifest["streams"]) != {str(seed) for seed in plan["history_seeds"]}:
        raise ValueError("audit histories are incomplete")
    history_lock = json.loads((study / "history-lock.json").read_bytes())
    if history_lock["plan"] != plan:
        raise ValueError("audit plan differs from the study used for training")
    if manifest["history_lock_sha256"] != sha256(canonical(history_lock)):
        raise ValueError("snapshot manifest does not bind the history plan")
    base = {canonical(row["base"]) for row in manifest["streams"].values()}
    if len(base) != 1:
        raise ValueError("audit arms do not have a common foundation model")
    for seed, row in manifest["streams"].items():
        history = study / "training" / seed / "report.json"
        if sha256(history.read_bytes()) != row["training_report_sha256"]:
            raise ValueError("training report does not match its frozen snapshot manifest")
        if set(row["arms"]) != {"initial", "learned"}:
            raise ValueError("both initial and learned version are required")
        for arm, reference in row["arms"].items():
            for name, digest in reference["objects"].items():
                if sha256((root / seed / arm / name).read_bytes()) != digest:
                    raise ValueError("snapshot object digest mismatch")
    return sha256(blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="completed training study")
    args = parser.parse_args()
    study = args.study.resolve()
    plan = json.loads(Path(SOURCE_FILES[0]).read_bytes())
    tracked = subprocess.check_output(["git", "ls-files", "--", *SOURCE_FILES], text=True).splitlines()
    if set(tracked) != set(SOURCE_FILES) or subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *SOURCE_FILES, "src/model_process"]
    ).returncode:
        raise ValueError("commit all audit methods and the protocol before sealing queries")
    code_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    output = study / "sealed-audit"
    if output.exists():
        raise FileExistsError(output)
    lock = {
        "schema": "h1-audit-lock-v1", "plan": plan, "audit_code_commit": code_commit,
        "sources": {name: sha256(Path(name).read_bytes()) for name in SOURCE_FILES},
        "snapshot_manifest_sha256": verify_snapshots(study, plan),
    }
    temporary = Path(tempfile.mkdtemp(prefix=".sealing-audit-", dir=study))
    lock_blob = payload(lock)
    (temporary / "method-lock.json").write_bytes(lock_blob)
    # Query entropy is drawn only after the methods and trained snapshots are frozen.
    nonce = secrets.token_hex(32)
    query, answer = make_audit(plan, nonce)
    evaluator_blob = payload({"nonce": nonce, "answers": answer})
    evaluator = temporary / "evaluator"
    evaluator.mkdir(mode=0o700)
    with open(evaluator / "answers.json", "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(evaluator_blob)
    public = {
        "schema": "h1-blind-queries-v1", "method_lock_sha256": sha256(lock_blob),
        "evaluator_sha256": sha256(evaluator_blob), "nonce_commitment": sha256(bytes.fromhex(nonce)),
        "records": query,
    }
    public_blob = payload(public)
    (temporary / "public.json").write_bytes(public_blob)
    temporary.rename(output)
    print(json.dumps({"streams": len(plan["history_seeds"]), "query_count": len(answer),
                      "method_lock_sha256": sha256(lock_blob), "public_sha256": sha256(public_blob),
                      "evaluator_commitment": public["evaluator_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
