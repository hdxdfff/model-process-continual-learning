#!/usr/bin/env python3
"""Compare three process recovery modes on a common verified tape."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from model_process import BaseRef, ModelProcess, ProcessStore
from model_process.store import Conflict, canonical
from mpbench.stream_ledger import open_stream

SEEDS = tuple(range(74001, 74007))
MODES = ("no-state", "adapter-only", "full")
CASES = {"clean": 6, "reserve": 6, "external": 6, "first-submit": 6, "learn-commit": 4}
BUDGET = {"predict": 25, "verify": 25, "train": 25}
DELAY = 2
PID = "h4-recovery"
ADAPTER = "adapter.json"
LABELS = "ABCD"


class ProbeBackend:
    base_ref = BaseRef("h4-deterministic-probe", "v1", "4" * 64)

    def __init__(self, seed):
        self.weights = [0] * 4
        self.momentum = [0] * 4
        self.rng = random.Random(seed)

    def snapshot(self):
        return {ADAPTER: canonical(self.weights), "optimizer.json": canonical(self.momentum),
                "rng.json": canonical(self.rng.getstate())}

    def restore(self, snapshot):
        self.weights = json.loads(snapshot[ADAPTER])
        self.momentum = json.loads(snapshot["optimizer.json"])
        version, state, gaussian = json.loads(snapshot["rng.json"])
        self.rng.setstate((version, tuple(state), gaussian))

    def infer(self, observation):
        value = int(observation)
        return max(LABELS, key=lambda label: self.weights[LABELS.index(label)] +
                   (value * (LABELS.index(label) + 1)) % 43)

    def update_fast(self, examples, steps):
        label = LABELS.index(examples[0].target)
        for _ in range(steps):
            for k, old in enumerate(self.momentum):
                increment = 28 if k == label else -4
                self.momentum[k] = old // 2 + increment + self.rng.randrange(9)
                self.weights[k] += self.momentum[k]
        return {"steps": steps}

    def unload(self):
        pass


def tape(seed):
    rng = random.Random(seed + 3101)
    return {f"task-{step:02d}": (str(value), LABELS[(value ** 2 + value // 3) % 4])
            for step, value in enumerate(rng.sample(range(1, 120), 12))}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hashes(backend):
    return {name: digest(data) for name, data in backend.snapshot().items()}


def write_json(path, data):
    with path.open("xb") as stream:
        stream.write(canonical(data) + b"\n")


def log_event(directory, row):
    with (directory / "receiver.jsonl").open("ab") as stream:
        stream.write(canonical(row) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def receiver_summary(directory, trial):
    events = [json.loads(line) for line in (directory / "receiver.jsonl").read_bytes().splitlines()]
    first, counts = {}, Counter()
    for event in events:
        if event["kind"] == "answer":
            key = event["task"]
            counts[key] += 1
            first.setdefault(key, event["action"])
    return {"first_actions": first, "receiver_counts": counts,
            "repeated_requests": sum(n - 1 for n in counts.values()),
            "correct_first": sum(action == trial[key][1] for key, action in first.items()),
            "rejected_mismatched_receipts": sum(e["kind"] == "mismatched-receipt" for e in events)}


def worker(directory, seed, stop=None, mode="reference", *, backend=None, prompt=None, adapter_key=ADAPTER):
    started = time.monotonic_ns()
    trial = tape(seed)
    ids = tuple(trial)
    store = ProcessStore(directory / "store")
    if backend is None:
        backend = ProbeBackend(seed)
    adapter_file = directory / adapter_key
    if adapter_file.exists():
        backend.restore({**backend.snapshot(), adapter_key: adapter_file.read_bytes()})
    if mode == "full":
        process = ModelProcess.resume(store, PID, backend)
    else:
        process = ModelProcess.spawn(store, backend, PID)
    prefix_file = directory / "imported-prefix.json"
    prior = json.loads(prefix_file.read_bytes()) if prefix_file.exists() else None
    previous_cost = prior["state"]["charged"] if prior and mode != "full" else {k: 0 for k in BUDGET}
    budgets = {key: cap - previous_cost[key] for key, cap in BUDGET.items()}
    identity = {"study": "h4-recovery-v1", "seed": seed, "tape_sha256": digest(canonical(trial))}

    with open_stream(store, PID, ids, DELAY, budgets, identity) as ledger:
        restored = time.monotonic_ns()
        recovery_state = {"state": ledger.snapshot(), "snapshot": hashes(backend),
                          "ready_us": (restored - started) // 1000}

        def maybe_stop(kind, step):
            if stop == kind and CASES[kind] == step:
                write_json(directory / "cut.json",
                           {"case": kind, "step": step, "state": ledger.snapshot(), "snapshot": hashes(backend)})
                if kind == "clean":
                    raise SystemExit(0)
                os.kill(os.getpid(), signal.SIGKILL)

        while True:
            cursor = ledger.snapshot()["cursor"]
            if cursor == len(ids):
                ledger.drain_clock()
            state = ledger.snapshot()
            for item in state["pending"]:
                if item["release_clock"] > state["clock"]:
                    break
                step, task = item["step"], item["task_id"]
                units = {"verify": 1}
                attempt = ledger.begin("verify", units, step=step)
                if step == 4:
                    try:
                        ledger.release(attempt, ids[5], units, correct=True, verified_target="D")
                    except Conflict as error:
                        if "does not match" not in str(error):
                            raise
                        log_event(directory, {"kind": "mismatched-receipt", "task": task})
                    else:
                        raise AssertionError("mismatched evaluator receipt was accepted")
                action = ledger.records()["submissions"][step]["action"]
                verified = trial[task][1]
                ledger.release(attempt, task, units, correct=action == verified, verified_target=verified)
            records = ledger.records()
            learned = {row["step"] for row in records["attempts"] if row["kind"] == "learn" and
                       row["status"] in {"done", "recovered"}}
            for row in records["submissions"]:
                step = row["step"]
                if row["receipt"] is None or step in learned:
                    continue
                units = {"train": 1}
                attempt = ledger.begin("learn", units, step=step)
                experience = ledger.experience(step)
                process.observe(experience)
                outcome = process.learn(experience.episode_id, lambda _: {"fixture": 1.0})
                if not outcome["accepted"]:
                    raise AssertionError("deterministic verified update failed")
                maybe_stop("learn-commit", step)
                ledger.finish(attempt, units, outcome)
            if cursor == len(ids):
                break
            maybe_stop("clean", cursor)
            units = {"predict": 1}
            attempt = ledger.begin("predict", units, step=cursor)
            maybe_stop("reserve", cursor)
            task = ids[cursor]
            observation, _ = trial[task]
            if prompt is not None:
                observation = prompt(backend, observation)
            action = process.infer(observation)
            log_event(directory, {"kind": "answer", "task": task, "action": action})
            maybe_stop("external", cursor)
            ledger.submit(attempt, observation, action, units)
            maybe_stop("first-submit", cursor)

        state, records = ledger.snapshot(), ledger.records()
        if stop is not None:
            raise AssertionError("failure injection was never reached")
        if state["pending"] or len(records["submissions"]) != len(ids):
            raise AssertionError("incomplete resumed tape")
        charged = {key: n + previous_cost[key] for key, n in state["charged"].items()}
        metrics = receiver_summary(directory, trial)
        report = {"mode": mode, "seed": seed, "terminal": state, "total_charged": charged,
                  "recovery": recovery_state, "snapshot": hashes(backend),
                  "recovery_input_bytes": (directory / "recovery-bytes.txt").read_text().strip()
                  if mode in MODES else "0",
                  **records, **metrics}
    write_json(directory / "report.json", report)


def run_child(directory, seed, *, stop=None, mode="reference"):
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.run_h4_recovery", "--seed", str(seed),
               "--output", str(directory), "--mode", mode]
    if stop:
        command.extend(("--stop", stop))
    with (directory / "worker.log").open("xb") as log:
        child = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    expected = 0 if stop in {None, "clean"} else -signal.SIGKILL
    if child.returncode != expected:
        raise RuntimeError(f"{directory} exited {child.returncode}; expected {expected}")
    if stop and not (directory / "cut.json").exists():
        raise AssertionError("controlled interruption has no durable cut record")


def reconstruction(prefix, directory, mode, *, adapter_key=ADAPTER):
    directory.mkdir()
    shutil.copyfile(prefix / "receiver.jsonl", directory / "receiver.jsonl")
    shutil.copyfile(prefix / "cut.json", directory / "imported-prefix.json")
    recovery_bytes = 0
    if mode == "full":
        shutil.copytree(prefix / "store", directory / "store")
        recovery_bytes = sum(p.stat().st_size for p in (directory / "store").rglob("*") if p.is_file())
    elif mode == "adapter-only":
        store = ProcessStore(prefix / "store")
        adapter = store.snapshot(store.process(PID)["head"])[adapter_key]
        (directory / adapter_key).write_bytes(adapter)
        recovery_bytes = len(adapter)
    (directory / "recovery-bytes.txt").write_text(f"{recovery_bytes}\n")


def all_trials(output, *, seeds=SEEDS, cases=CASES, launch=run_child, adapter_key=ADAPTER, metadata=None):
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.run(["git", "diff", "--quiet", "runtime-v0.1", "--", "src/model_process"]).returncode:
        raise ValueError("the frozen runtime has changed")
    if subprocess.check_output(["git", "status", "--porcelain", "--", source], text=True).strip():
        raise ValueError("commit the experiment code before running the preregistered cohort")
    write_json(output / "method.json", {"commit": commit, "code_sha256": digest(source.read_bytes()),
                                       "seeds": seeds, "budget": BUDGET, "cases": cases, "modes": MODES,
                                       "delay": DELAY, "runtime": "runtime-v0.1", **(metadata or {})})
    results = []
    for seed in seeds:
        root = output / str(seed)
        control = root / "reference"
        launch(control, seed)
        expected = json.loads((control / "report.json").read_bytes())
        for case in cases:
            prefix = root / case / "prefix"
            launch(prefix, seed, stop=case)
            for mode in MODES:
                target = root / case / mode
                reconstruction(prefix, target, mode, adapter_key=adapter_key)
                launch(target, seed, mode=mode)
                measured = json.loads((target / "report.json").read_bytes())
                result = {"seed": seed, "case": case, "mode": mode,
                          "exact_terminal_state": measured["snapshot"] == expected["snapshot"],
                          "exact_first_actions": measured["first_actions"] == expected["first_actions"],
                          "correct_first": measured["correct_first"], "reference_correct": expected["correct_first"],
                          "repeat_requests": measured["repeated_requests"],
                          "unique_tasks": len(measured["first_actions"]),
                          "charged": measured["total_charged"],
                          "recovery_bytes": int(measured["recovery_input_bytes"]),
                          "ready_us": measured["recovery"]["ready_us"],
                          "rejected_mismatched_receipts": measured["rejected_mismatched_receipts"],
                          "ledger_recovered": sum(a["status"] == "recovered" for a in measured["attempts"]),
                          "ledger_interrupted": sum(a["status"] == "interrupted" for a in measured["attempts"])}
                results.append(result)
        print(f"{seed}: complete", flush=True)
    write_json(output / "result.json", {"mode_cases": results, "method_sha256": digest((output / "method.json").read_bytes())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stop", choices=CASES)
    parser.add_argument("--mode", choices=(*MODES, "reference"), default="reference")
    args = parser.parse_args()
    if args.seed is None:
        all_trials(args.output)
    else:
        worker(args.output, args.seed, args.stop, args.mode)


if __name__ == "__main__":
    main()
