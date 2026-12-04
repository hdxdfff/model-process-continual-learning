#!/usr/bin/env python3
"""Offline, CPU-only tiny-Transformer runtime integration smoke (no research claim)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from model_process import Experience, ModelProcess, ProcessStore, TrainingExample
from model_process.verifier import run_verifier
from test_model_process_neural import tiny_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--resume-check", action="store_true")
    args = parser.parse_args()
    backend = tiny_backend()
    store = ProcessStore(args.store)
    if args.resume_check:
        process = ModelProcess.resume(store, "mp-smoke", backend)
        # Deliberately deny archive reads in the restart process.
        store.experience = store.replay = lambda *a, **k: (_ for _ in ()).throw(AssertionError("archive access"))
        state_hash = store.put(backend.snapshot()["adapters.safetensors"])
        print(json.dumps({"adapter_hash": state_hash, "answer": process.infer("task")}, sort_keys=True))
        return
    process = ModelProcess.spawn(store, backend, "mp-smoke")
    check = run_verifier([sys.executable, "-c", "assert {'task': 'repair safe'}['task'] == 'repair safe'"], ROOT)
    process.observe(Experience("e1", process.process_id, process.commit, "task", ("repair safe",),
                               "synthetic target checked", 1., "trusted-synthetic-test", check.evidence,
                               check.passed, "repair safe"))
    import torch
    batch = backend._batch(TrainingExample("task", "repair safe"))
    def evaluate(candidate):
        with torch.no_grad():
            return {"toy_target_neg_nll": -float(candidate.model(**batch).loss)}
    learned = process.learn("e1", evaluate, steps=4, max_drop=0.)
    if not learned["accepted"]:
        raise RuntimeError("toy learning rejected")
    fork_id = process.fork("mp-smoke-child")
    consolidated = process.consolidate(evaluate, steps=16, max_drop=.02)
    expected = store.put(backend.snapshot()["adapters.safetensors"])
    answer = process.infer("task")
    process.hibernate()
    interpreter = [sys.executable, "-B"]
    if sys.flags.no_site:
        interpreter.append("-S")
    child = subprocess.run([*interpreter, __file__, "--store", str(args.store.resolve()),
                            "--resume-check"], capture_output=True, text=True, timeout=180, check=True)
    restored = json.loads(child.stdout)
    if restored != {"adapter_hash": expected, "answer": answer}:
        raise AssertionError("fresh interpreter did not restore identical private neural state")
    print(json.dumps({"scope": "runtime smoke only, not capability evidence", "learn": learned,
                      "consolidate": consolidated, "fork": fork_id,
                      "fresh_interpreter_resume": restored}, indent=2))


if __name__ == "__main__":
    main()
