#!/usr/bin/env python3
"""Train and freeze the independent H1 histories before any audit query exists."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from model_process import ProcessStore
from model_process.store import canonical
from mpbench.h1_workload import Task
from scripts.materialize_h1_development import write_cohort
from scripts.run_h1_development import run_condition

TRAINING_FILES = (
    "configs/h1-independent-audit.json", "scripts/train_h1_audit_histories.py",
    "scripts/materialize_h1_development.py", "scripts/run_h1_development.py",
    "src/mpbench/h1_evaluator.py", "src/mpbench/h1_qwen.py",
    "src/mpbench/h1_workload.py", "src/mpbench/stream_ledger.py",
)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def save_json(path, data):
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(canonical(data) + b"\n")
    temporary.replace(path)


def lock_training(plan, output):
    exact = {name: digest(Path(name).read_bytes()) for name in TRAINING_FILES}
    if subprocess.run(["git", "diff", "--quiet", "runtime-v0.1", "--", "src/model_process"]).returncode:
        raise ValueError("the frozen model runtime differs from its tag")
    lock_path = output / "history-lock.json"
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        if lock["sources"] != exact or lock["plan"] != plan:
            raise ValueError("training inputs differ from the durable history lock")
        return lock
    lock = {"plan": plan, "sources": exact,
            "training_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    save_json(lock_path, lock)
    return lock


def freeze_snapshots(output, plan, reports, lock):
    manifest = {"schema": "h1-frozen-histories-v1", "history_lock_sha256": digest(canonical(lock)),
                "training_commit": lock["training_commit"], "streams": {}}
    for seed in plan["history_seeds"]:
        report = reports[seed]
        directory = output / "training" / str(seed)
        store = ProcessStore(directory / "store")
        process = store.process("h1-lora-replay")
        if process["head"] != report["state"]["process"]["head"] or process["status"] != "HIBERNATED":
            raise ValueError("training result is not at its recorded frozen head")
        initial = next(row["head"] for row in report["attempts"] if row["kind"] == "probe")
        if store.commit(initial)["metadata"]["kind"] != "spawn":
            raise ValueError("the initial comparison is not the spawn snapshot")
        arms = {}
        for name, head in (("initial", initial), ("learned", process["head"])):
            destination = output / "snapshots" / str(seed) / name
            destination.mkdir(parents=True, exist_ok=True)
            objects = store.snapshot(head)
            for relative, blob in objects.items():
                dest = destination / relative
                if dest.exists() and dest.read_bytes() != blob:
                    raise ValueError("existing exported snapshot differs")
                temporary = dest.with_name(f".{dest.name}.tmp")
                temporary.write_bytes(blob)
                temporary.replace(dest)
            arms[name] = {"head": head, "objects": {key: digest(blob) for key, blob in objects.items()}}
        manifest["streams"][str(seed)] = {
            "base": report["identity"]["base"], "arms": arms,
            "training_report_sha256": digest((directory / "report.json").read_bytes()),
        }
    save_json(output / "snapshots" / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from mpbench.h1_qwen import load_backend

    plan = json.loads(Path(TRAINING_FILES[0]).read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    lock = lock_training(plan, args.output)
    cohort = args.output / "history-cohort"
    if not cohort.exists():
        temporary = cohort.with_name(".history-cohort.tmp")
        write_cohort(temporary, plan["history_seeds"])
        temporary.rename(cohort)
    reports = {}
    for seed in plan["history_seeds"]:
        directory = args.output / "training" / str(seed)
        directory.mkdir(parents=True, exist_ok=True)
        report_path = directory / "report.json"
        manifest = json.loads((cohort / "public" / f"{seed}.manifest.json").read_text())
        identity = {**manifest, "git_commit": lock["training_commit"],
                    "history_lock_sha256": digest(canonical(lock))}
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if any(report["identity"].get(key) != value for key, value in identity.items()):
                raise ValueError("history report differs from the locked run")
        else:
            blob = (cohort / "public" / f"{seed}.json").read_bytes()
            if digest(blob) != manifest["digests"]["public"]:
                raise ValueError("history cohort digest mismatch")
            tasks = {lane: [Task(**row) for row in rows] for lane, rows in json.loads(blob).items()}
            if len(tasks["stream"]) != plan["history_tasks_per_stream"]:
                raise ValueError("unexpected history length")
            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            backend = load_backend(args.model, seed, "cuda")
            report = run_condition(backend, directory, cohort / "evaluator" / f"{seed}.json",
                                   identity, tasks["stream"], tasks["gate"], plan["history_condition"])
            report.update(elapsed_seconds=time.monotonic() - started,
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
            save_json(report_path, report)
        if report["n"] != plan["history_tasks_per_stream"] or report["state"]["pending"]:
            raise ValueError("training stream has missing task or receipt records")
        reports[seed] = report
        print(f"history {seed}: {report['first_correct']}/{report['n']} first answers", flush=True)
    snapshot_manifest = freeze_snapshots(args.output, plan, reports, lock)
    print(f"frozen histories: {len(snapshot_manifest['streams'])}", flush=True)


if __name__ == "__main__":
    main()
