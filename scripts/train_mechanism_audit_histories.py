#!/usr/bin/env python3
"""Train the frozen matched mechanism histories without access to audit queries."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from model_process import ProcessStore
from model_process.store import canonical
from mpbench.mechanism_workload import binding_from_support
from scripts.prepare_mechanism_study import materialize
from scripts.run_mechanism_matched import run_trial, sha
from scripts.train_h1_audit_histories import save_json

PLAN = "configs/mechanism-independent-audit.json"
SOURCES = (
    PLAN, "scripts/train_mechanism_audit_histories.py", "scripts/prepare_mechanism_study.py",
    "scripts/run_mechanism_matched.py", "scripts/probe_mechanism_rendering.py",
    "scripts/probe_h1_bottlenecks.py", "scripts/run_h1_development.py",
    "src/mpbench/mechanism_workload.py", "src/mpbench/h1_qwen.py",
    "src/mpbench/h1_evaluator.py", "src/mpbench/stream_ledger.py",
)


def freeze_training(root, plan):
    if subprocess.run(["git", "diff", "--quiet", "runtime-v0.1", "--", "src/model_process"]).returncode:
        raise ValueError("model runtime differs from runtime-v0.1")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *SOURCES]).returncode:
        raise ValueError("commit training sources before running the audit histories")
    committed = subprocess.check_output(["git", "ls-files", "--", *SOURCES], text=True).splitlines()
    if set(committed) != set(SOURCES):
        raise ValueError("all methods must be tracked before history training")
    path = root / "history-lock.json"
    digests = {name: sha(Path(name).read_bytes()) for name in SOURCES}
    if path.exists():
        original = json.loads(path.read_bytes())
        if original["sources"] != digests or original["plan"] != plan:
            raise ValueError("the durable history plan or sources changed")
        return original
    content = {"training_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "sources": digests, "plan": plan}
    save_json(path, content)
    return content


def cohort_data(root, seeds):
    final = root / "history-cohort"
    if final.exists():
        return final
    staging = root / ".history-cohort.tmp"
    for lane in ("public", "evaluator"):
        (staging / lane).mkdir(parents=True, exist_ok=True, mode=0o700)
    for seed in seeds:
        public, private = materialize(seed)
        manifest = {"seed": seed, "scope": "independent history, no audit queries", "digests": {}}
        for lane, data in (("public", public), ("evaluator", private)):
            content = canonical(data) + b"\n"
            (staging / lane / f"{seed}.json").write_bytes(content)
            manifest["digests"][lane] = sha(content)
        save_json(staging / "public" / f"{seed}.manifest.json", manifest)
    staging.rename(final)
    return final


def matched_training(data, reports):
    compiled = []
    for condition in ("native-label", "canonical-value"):
        report = reports[condition]
        rows = []
        for step, (task, row) in enumerate(zip(data["stream"], report["submissions"], strict=True)):
            if row["step"] != step or row["task_id"] != task["task_id"] or not row["receipt"]:
                raise ValueError("missing verified historical task")
            label = row["receipt"]["verified_target"]
            if condition == "canonical-value":
                label = binding_from_support(task["visible_support"])[label]
            if row["receipt"]["correct"] != (label == row["action"]):
                raise ValueError("historical receipt fails the verified mapping check")
            rows.append((row["observation"], label))
        compiled.append(rows)
    if compiled[0] != compiled[1]:
        raise ValueError("the historical arms saw different observations or supervised information")


def export_seed(root, seed, reports):
    arms, initial, reports_sha = {}, {}, {}
    for condition, report in reports.items():
        directory = root / "training" / str(seed) / condition
        store = ProcessStore(directory / "store")
        process_id = "mechanism-" + condition
        state = store.process(process_id)
        if state["status"] != "HIBERNATED" or state["head"] != report["state"]["process"]["head"]:
            raise ValueError("a training policy was not frozen at its recorded final state")
        start = next(a["head"] for a in report["attempts"] if a["kind"] == "probe")
        if store.commit(start)["metadata"]["kind"] != "spawn":
            raise ValueError("the frozen comparison does not have the spawn state")
        initial[condition] = sha(store.snapshot(start)["adapters.safetensors"])
        reports_sha[condition] = sha((directory / "report.json").read_bytes())
        versions = [(condition, state["head"])]
        if condition == "native-label":
            versions.insert(0, ("initial", start))
        for arm, head in versions:
            destination = root / "snapshots" / str(seed) / arm
            destination.mkdir(parents=True, exist_ok=True)
            payloads = store.snapshot(head)
            for name, content in payloads.items():
                file = destination / name
                if file.exists() and file.read_bytes() != content:
                    raise ValueError("frozen snapshot conflicts with existing bytes")
                temp = file.with_name(f".{file.name}.tmp")
                temp.write_bytes(content)
                temp.replace(file)
            arms[arm] = {"head": head, "objects": {name: sha(content) for name, content in payloads.items()}}
    if len(set(initial.values())) != 1:
        raise ValueError("paired policies do not share initial adapters")
    base = reports["native-label"]["identity"]["base"]
    if reports["canonical-value"]["identity"]["base"] != base:
        raise ValueError("paired policies do not share the foundation model")
    return {"arms": arms, "base": base, "initial_adapters": initial, "training_reports_sha256": reports_sha}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from mpbench.h1_qwen import load_backend
    from scripts.probe_h1_bottlenecks import choose

    plan = json.loads(Path(PLAN).read_bytes())
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = freeze_training(root, plan)
    history = cohort_data(root, plan["history_seeds"])
    lock_sha = sha(canonical(lock))
    freezes = {}
    for seed in plan["history_seeds"]:
        source = history / "public"
        blob = (source / f"{seed}.json").read_bytes()
        manifest = json.loads((source / f"{seed}.manifest.json").read_bytes())
        if sha(blob) != manifest["digests"]["public"]:
            raise ValueError("public history artifact differs")
        identity = {**manifest, "git_commit": lock["training_commit"], "history_lock_sha256": lock_sha}
        data = json.loads(blob)
        reports = {}
        for condition in plan["training_conditions"]:
            directory = root / "training" / str(seed) / condition
            directory.mkdir(parents=True, exist_ok=True)
            report_path = directory / "report.json"
            if report_path.exists():
                report = json.loads(report_path.read_bytes())
                if any(report["identity"].get(key) != value for key, value in identity.items()):
                    raise ValueError("existing history report belongs to different inputs")
            else:
                started = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                backend = load_backend(args.model, seed, "cuda")
                report = run_trial(backend, directory, history / "evaluator" / f"{seed}.json",
                                   identity, data, condition, choose)
                report.update(elapsed_seconds=time.monotonic() - started,
                              peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
                save_json(report_path, report)
            if report["n"] != plan["history_tasks"] or report["state"]["pending"]:
                raise ValueError("training history has unverified tasks")
            reports[condition] = report
            print(f"{seed} {condition}: {report['first_correct']}/{report['n']}", flush=True)
        matched_training(data, reports)
        freezes[str(seed)] = export_seed(root, seed, reports)
    exported = {"schema": "mechanism-frozen-histories-v1", "streams": freezes,
                "history_lock_sha256": lock_sha, "training_commit": lock["training_commit"]}
    save_json(root / "snapshots" / "manifest.json", exported)
    print(f"{len(freezes)} paired histories frozen", flush=True)


if __name__ == "__main__":
    main()
