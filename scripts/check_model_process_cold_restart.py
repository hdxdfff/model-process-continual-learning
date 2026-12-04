#!/usr/bin/env python3
"""Prepare/verify a disk-only persistence test across a real WSL kernel restart.

This script never shuts down WSL or reboots a host. The user schedules that
disruptive step after other jobs are safely finished. The model is a tiny local
random Transformer: lifecycle evidence only, not a pretrained-model experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def frozen_sources():
    freeze = json.loads((ROOT / "docs/runtime-v0.1-freeze.json").read_text())
    snapshot = ROOT / "research/runtime-v0.1/source"
    if snapshot.is_dir():
        archived = {name: digest((snapshot / name).read_bytes()) for name in freeze["sources"]}
        if archived != freeze["sources"]:
            raise ValueError("archived runtime sources differ from the freeze manifest")
    else:
        tag = subprocess.check_output(["git", "rev-parse", freeze["tag"] + "^{commit}"],
                                      cwd=ROOT, text=True).strip()
        if tag != freeze["commit"]:
            raise ValueError("frozen runtime tag moved")
    hashes = {name: digest((ROOT / name).read_bytes()) for name in freeze["sources"]}
    if hashes != freeze["sources"]:
        raise ValueError("runtime differs from runtime-v0.1")
    for name in ("scripts/check_model_process_cold_restart.py", "tests/test_model_process_neural.py"):
        hashes[name] = digest((ROOT / name).read_bytes())
    return hashes


def boot_identity():
    if "microsoft" not in Path("/proc/sys/kernel/osrelease").read_text().lower():
        raise ValueError("run the cold test in WSL, not the VM")
    return {"boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "pid1_start_ticks": Path("/proc/1/stat").read_text().rsplit(")", 1)[1].split()[19]}


def environment():
    return {"python": sys.version, **{name: importlib.metadata.version(name)
                                     for name in ("torch", "transformers", "safetensors", "tokenizers")}}


def compare(expected, actual, current_boot):
    """Pure, strict comparison: an interpreter restart never counts as cold."""
    if expected["boot"]["boot_id"] == current_boot["boot_id"]:
        raise ValueError("WSL kernel boot_id did not change; not a cold restart")
    mismatches = [key for key in ("process_id", "head", "base", "objects", "parts", "state",
                                 "sources", "environment", "outputs")
                  if expected[key] != actual[key]]
    if mismatches:
        raise ValueError("cold restart mismatch: " + ", ".join(mismatches))
    return {"passed": True, "scope": "WSL kernel restart persistence, tiny CPU model only",
            "before_boot": expected["boot"], "after_boot": current_boot,
            "process_id": expected["process_id"], "head": expected["head"],
            "checked": ["base", "slow", "fast", "optimizers", "RNG", "head", "outputs", "sources"]}


def snapshot_parts(snapshot):
    from safetensors.torch import load, save
    from model_process.neural import pack_tree, unpack_tree
    weights = load(snapshot["adapters.safetensors"])
    parts = {kind: digest(save({name: value for name, value in weights.items() if f".{kind}." in name}))
             for kind in ("slow", "fast")}
    tree = unpack_tree(snapshot["optimizer.safetensors"], snapshot["optimizer.json"])
    for key in ("slow", "fast", "cpu_rng", "cuda_rng"):
        tensors, structure = pack_tree(tree[key])
        parts[key + "_state"] = digest(len(structure).to_bytes(8, "big") + structure + tensors)
    return parts


def record(store, process_id, snapshot, outputs):
    ref = store.process(process_id)
    return {"process_id": process_id, "head": ref["head"], "base": json.loads(ref["base"]),
            "objects": {name: digest(payload) for name, payload in snapshot.items()},
            "parts": snapshot_parts(snapshot), "state": store.commit(ref["head"])["state"],
            "sources": frozen_sources(), "environment": environment(), "outputs": outputs}


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "verify"))
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    boot = boot_identity()
    frozen_sources()
    if args.mode == "prepare" and (args.record.exists() or args.store.exists()):
        raise ValueError("prepare requires new store and record paths")
    expected = None
    if args.mode == "verify":
        if not args.report or args.report.exists():
            raise ValueError("verify requires a new --report path")
        expected = json.loads(args.record.read_text())
        # Reject warm verification before loading a model or changing references.
        if expected["boot"]["boot_id"] == boot["boot_id"]:
            raise ValueError("WSL kernel boot_id did not change; not a cold restart")
        if not args.store.is_dir():
            raise ValueError("prepared store is missing")
    from model_process import Experience, ModelProcess, ProcessStore, TrainingExample
    from model_process.verifier import run_verifier
    sys.path.insert(0, str(ROOT / "tests"))
    from test_model_process_neural import tiny_backend
    backend = tiny_backend()
    store = ProcessStore(args.store)
    inputs = ("task", "other task")
    if args.mode == "prepare":
        process = ModelProcess.spawn(store, backend, "mp-cold")
        check = run_verifier([sys.executable, "-c", "assert 'repair safe'.split() == ['repair', 'safe']"], ROOT)
        import torch
        batch = backend._batch(TrainingExample("task", "repair safe"))
        def evaluate(candidate):
            with torch.no_grad():
                return {"toy_target_neg_nll": -float(candidate.model(**batch).loss)}
        for index in (1, 2):
            episode_id = f"e{index}"
            process.observe(Experience(episode_id, process.process_id, process.commit, "task",
                                       ("repair safe",), "synthetic verifier", 1., "external-synthetic",
                                       check.evidence, check.passed, "repair safe"))
            if not process.learn(episode_id, evaluate, steps=4)["accepted"]:
                raise ValueError("prepare learning rejected")
            if index == 1 and not process.consolidate(evaluate, steps=16)["accepted"]:
                raise ValueError("prepare consolidation rejected")
        # Both adapter states and both optimizer momenta now contain real updates.
        outputs = {text: process.infer(text) for text in inputs}
        process.hibernate()
        snapshot = store.snapshot(process.commit)
        value = {"schema": 1, "boot": boot, "created_at": datetime.now(timezone.utc).isoformat(),
                 **record(store, process.process_id, snapshot, outputs)}
        write_new(args.record, value)
        print(json.dumps({"prepared": True, "cold_restart_verified": False,
                          "head": process.commit, "record": str(args.record), "boot": boot}))
    else:
        snapshot = store.snapshot(expected["head"])
        before = record(store, expected["process_id"], snapshot, expected["outputs"])
        # Check persisted head and compatibility before resume performs its CAS.
        compare(expected, before, boot)
        process = ModelProcess.resume(store, expected["process_id"], backend)
        def deny_archive(*_args, **_kwargs):
            raise AssertionError("archive read during cold verification")
        store.experience = store.replay = deny_archive
        restored_snapshot = backend.snapshot()
        outputs = {text: process.infer(text) for text in expected["outputs"]}
        actual = record(store, process.process_id, restored_snapshot, outputs)
        result = compare(expected, actual, boot)
        write_new(args.report, {**result, "verified_at": datetime.now(timezone.utc).isoformat(),
                                "actual": actual})
        process.hibernate()
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
