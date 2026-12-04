#!/usr/bin/env python3
"""Seal queries drawn after all matched histories and confirmatory methods are frozen."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import tempfile
from pathlib import Path

from model_process.store import canonical
from mpbench.mechanism_audit_workload import make_heldout
from scripts.seal_h1_audit import payload, sha256
from scripts.train_mechanism_audit_histories import PLAN, SOURCES

ARMS = ("initial", "native-label", "canonical-value")
METHODS = tuple(dict.fromkeys((*SOURCES,
    "docs/h1-mechanism-independent-audit.md", "src/mpbench/mechanism_audit_workload.py",
    "src/mpbench/h1_audit_workload.py", "src/mpbench/h1_audit_journal.py", "src/mpbench/h1_workload.py",
    "scripts/seal_h1_audit.py", "scripts/train_h1_audit_histories.py", "scripts/predict_h1_audit.py",
    "scripts/seal_mechanism_audit.py", "scripts/predict_mechanism_audit.py",
    "scripts/score_mechanism_audit.py",
)))


def verify_histories(root, plan):
    lock = json.loads((root / "history-lock.json").read_bytes())
    data = (root / "snapshots" / "manifest.json").read_bytes()
    manifest = json.loads(data)
    if (lock["plan"] != plan or manifest["training_commit"] != lock["training_commit"] or
            sha256(canonical(lock)) != manifest["history_lock_sha256"]):
        raise ValueError("the frozen histories do not bind the preregistered training plan")
    if lock["sources"] != {name: sha256(Path(name).read_bytes()) for name in SOURCES}:
        raise ValueError("training sources differ from the frozen histories")
    streams = manifest["streams"]
    if set(streams) != {str(seed) for seed in plan["history_seeds"]}:
        raise ValueError("the complete cohort is required before sealing")
    if len({canonical(row["base"]) for row in streams.values()}) != 1:
        raise ValueError("histories use different foundation checkpoints")
    for seed, stream in streams.items():
        if set(stream["arms"]) != set(ARMS):
            raise ValueError("incomplete snapshot conditions")
        start = stream["arms"]["initial"]["objects"]["adapters.safetensors"]
        if stream["initial_adapters"] != {arm: start for arm in plan["training_conditions"]}:
            raise ValueError("paired policies have different initial adapters")
        for arm, reference in stream["arms"].items():
            directory = root / "snapshots" / seed / arm
            if not reference["objects"] or set(reference["objects"]) != {p.name for p in directory.iterdir()}:
                raise ValueError("the frozen manifest does not cover all snapshot objects")
            for name, digest in reference["objects"].items():
                if sha256((directory / name).read_bytes()) != digest:
                    raise ValueError("snapshot object differs from its manifest")
        for condition in plan["training_conditions"]:
            report = root / "training" / seed / condition / "report.json"
            if sha256(report.read_bytes()) != stream["training_reports_sha256"][condition]:
                raise ValueError("training report differs from its frozen manifest")
    return sha256(data)


def seal(root):
    plan = json.loads(Path(PLAN).read_bytes())
    tracked = subprocess.check_output(["git", "ls-files", "--", *METHODS], text=True).splitlines()
    if set(tracked) != set(METHODS) or subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", *METHODS, "src/model_process"]
    ).returncode or subprocess.run(
        ["git", "diff", "--quiet", "runtime-v0.1", "--", "src/model_process"]
    ).returncode:
        raise ValueError("audit methods must be committed and runtime-v0.1 must be unchanged")
    target = root / "sealed-audit"
    if target.exists():
        raise FileExistsError(target)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    lock = payload({
        "schema": "mechanism-audit-lock-v1", "plan": plan, "audit_code_commit": commit,
        "sources": {name: sha256(Path(name).read_bytes()) for name in METHODS},
        "snapshot_manifest_sha256": verify_histories(root, plan),
    })
    temporary = Path(tempfile.mkdtemp(prefix=".sealing-mechanism-", dir=root))
    (temporary / "method-lock.json").write_bytes(lock)
    nonce = secrets.token_hex(32)
    queries, answers = make_heldout(plan, nonce)
    private = payload({"nonce": nonce, "answers": answers})
    evaluator = temporary / "evaluator"
    evaluator.mkdir(mode=0o700)
    with open(evaluator / "answers.json", "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(private)
    public = payload({
        "schema": "mechanism-blind-queries-v1", "method_lock_sha256": sha256(lock),
        "evaluator_sha256": sha256(private), "nonce_commitment": sha256(bytes.fromhex(nonce)),
        "records": queries,
    })
    (temporary / "public.json").write_bytes(public)
    temporary.rename(target)
    return {"queries": len(answers), "method_lock_sha256": sha256(lock),
            "public_sha256": sha256(public), "evaluator_commitment": sha256(private)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    print(json.dumps(seal(args.study.resolve()), sort_keys=True))


if __name__ == "__main__":
    main()
