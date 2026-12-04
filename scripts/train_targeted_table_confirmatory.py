#!/usr/bin/env python3
"""Train the prespecified second-base histories only if the development gate passes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from model_process import ProcessStore
from model_process.store import canonical
from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_mechanism_matched import run_trial
from scripts.run_targeted_table_development import backend, materialize
from scripts.score_targeted_table_development import score
from scripts.train_h1_audit_histories import save_json

PLAN = "configs/targeted-table-confirmatory.json"
TRAIN_SOURCES = (PLAN, "docs/targeted-table-confirmatory.md", "scripts/train_targeted_table_confirmatory.py",
                 "scripts/run_targeted_table_development.py", "scripts/run_mechanism_matched.py",
                 "scripts/probe_factorial_bottleneck.py", "scripts/probe_h1_bottlenecks.py",
                 "src/mpbench/mechanism_workload.py", "src/mpbench/stream_ledger.py",
                 "src/mpbench/h1_qwen.py", "src/mpbench/h1_evaluator.py")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def history_inputs(seed, cohort):
    if not cohort.exists():
        return materialize(seed, cohort)
    public, evaluator = (cohort / name for name in ("public.json", "evaluator.json"))
    return json.loads(public.read_bytes()), evaluator, {"seed": seed,
         "digests": {"public": sha(public.read_bytes()), "evaluator": sha(evaluator.read_bytes())}}


def snapshots(output, seed, report, path):
    store = ProcessStore(path / "store")
    pid = "mechanism-canonical-value"
    committed = store.process(pid)
    if committed["status"] != "HIBERNATED" or committed["head"] != report["state"]["process"]["head"]:
        raise ValueError("confirmed training did not reach a hibernated state")
    initial = next(row["head"] for row in report["attempts"] if row["kind"] == "probe")
    if store.commit(initial)["metadata"]["kind"] != "spawn":
        raise ValueError("missing paired initial state")
    arms = {}
    for arm, head in (("initial", initial), ("learned", committed["head"])):
        dest = output / "snapshots" / str(seed) / arm
        dest.mkdir(parents=True, exist_ok=True)
        data = store.snapshot(head)
        for name, value in data.items():
            item = dest / name
            if item.exists() and item.read_bytes() != value:
                raise ValueError("an exported snapshot was already committed with different bytes")
            if not item.exists():
                item.write_bytes(value)
        arms[arm] = {"head": head, "objects": {name: sha(value) for name, value in data.items()}}
    return {"arms": arms, "base": report["identity"]["base"], "report_sha256": sha((path / "report.json").read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "development", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    result = score(args.development)
    if not result["preregistered_confirmation_entry"]:
        print("The preregistered table development entry criterion was not met.", flush=True)
        return
    if args.model.resolve().name != QWEN2:
        parser.error("the second-base model revision is fixed")

    import torch
    from scripts.probe_h1_bottlenecks import choose

    if subprocess.check_output(["git", "status", "--porcelain", "--", *TRAIN_SOURCES, "src/model_process"], text=True).strip():
        raise ValueError("commit confirmed training sources")
    if subprocess.run(["git", "diff", "--quiet", "runtime-v0.1", "--", "src/model_process"]).returncode:
        raise ValueError("runtime-v0.1 was modified")
    plan = json.loads(Path(PLAN).read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / "training-lock.json"
    expected = {"plan": plan, "development_sha256": sha(canonical(result)),
                "sources": {name: sha(Path(name).read_bytes()) for name in TRAIN_SOURCES}}
    if lock.exists():
        stored = json.loads(lock.read_bytes())
        if any(stored[key] != value for key, value in expected.items()):
            raise ValueError("confirmed training sources differ from the recorded inputs")
        commit = stored["training_commit"]
    else:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        save_json(lock, {**expected, "training_commit": commit})
    streams = {}
    for seed in plan["history_seeds"]:
        data, evaluator, identity = history_inputs(seed, args.output / "cohorts" / str(seed))
        identity.update(git_commit=commit, training_lock_sha256=sha(lock.read_bytes()))
        run = args.output / "training" / str(seed)
        run.mkdir(parents=True, exist_ok=True)
        report_path = run / "report.json"
        if report_path.exists():
            report = json.loads(report_path.read_bytes())
            if any(report["identity"].get(k) != v for k, v in identity.items()):
                raise ValueError("existing training belongs to a different formal setup")
        else:
            started = time.monotonic()
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            net = backend(args.model)
            report = run_trial(net, run, evaluator, identity, data, "canonical-value", choose)
            report.update(elapsed_seconds=time.monotonic() - started,
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
            save_json(report_path, report)
        if report["n"] != plan["history_tasks"] or report["state"]["pending"]:
            raise ValueError("not all planned training tasks received their verified labels")
        streams[str(seed)] = snapshots(args.output, seed, report, run)
        print(f"{seed}: frozen {report['first_correct']}/{report['n']}", flush=True)
    save_json(args.output / "snapshots" / "manifest.json",
              {"streams": streams, "training_lock_sha256": sha(lock.read_bytes()), "training_commit": commit})


if __name__ == "__main__":
    main()
