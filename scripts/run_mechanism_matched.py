#!/usr/bin/env python3
"""Compare native-label and canonical-value supervision with the same delayed feedback."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

from model_process import ModelProcess, ProcessStore, TrainingExample
from model_process.store import canonical
from mpbench.mechanism_workload import DIGITS, LABELS, binding_from_support
from mpbench.stream_ledger import open_stream
from scripts.prepare_mechanism_study import SEEDS
from scripts.run_h1_development import BUDGETS, DELAY, MAX_GATE_DROP, assessor, archive_rows, gate_cost

CONDITIONS = ("frozen", "native-label", "canonical-value")
READOUTS = ("execution", "native-label")
UPDATE_EVERY = 5
REHEARSAL_SIZE = 2
MATCHED_BUDGETS = {**BUDGETS, "inference_calls": 640, "input_tokens": 640 * 1024, "gate_calls": 64}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prompt_parts(task, readout):
    if readout == "execution":
        return task["normalized_problem"] + "\nReturn the task result as a single digit.", "Value: "
    if readout == "native-label":
        card = ", ".join(f"{value} -> {label}" for value, label in task["visible_support"])
        base = f"{task['normalized_problem']}\nVerified protocol support: {card}."
        return base + "\nConvert the task result to its supported label. Return one letter.", "Label: "
    raise ValueError("unknown readout")


def prompt(backend, task, readout):
    text, prefix = prompt_parts(task, readout)
    return backend.prompt(text) + prefix


def action(backend, task, readout, chooser):
    text, prefix = prompt_parts(task, readout)
    candidates = DIGITS if readout == "execution" else LABELS
    selected = chooser(backend, text, candidates, prefix=prefix)
    if readout == "execution":
        return binding_from_support(task["visible_support"])[selected]
    return selected


def receipt_target(task, verified_label, condition):
    if condition != "canonical-value":
        return verified_label
    binding = binding_from_support(task["visible_support"])
    reverse = {label: value for value, label in binding.items()}
    return reverse[verified_label]


def deliver(ledger, evaluator, stream, condition):
    state = ledger.snapshot()
    for item in state["pending"]:
        if item["release_clock"] > state["clock"]:
            break
        step = item["step"]
        units = {"receipt_calls": 1}
        attempt = ledger.begin("verify", units, step=step)
        receipt = evaluator("verify", attempt)
        if receipt["verified_target"]:
            receipt["verified_target"] = receipt_target(stream[step], receipt["verified_target"], condition)
        ledger.release(attempt, item["task_id"], units, **receipt)


def inspect_gate(backend, scorer, attempt, options, readout, chooser):
    predictions = {task["task_id"]: action(backend, task, readout, chooser) for task in options}
    return scorer("gate", attempt, predictions=predictions)


def probes(backend, ledger, evaluator, gate, phase, chooser):
    seen = {(entry["step"], entry["outcome"].get("readout")) for entry in ledger.records()["attempts"]
            if entry["kind"] == "probe" and entry["outcome"] and entry["outcome"].get("phase") == phase}
    for cycle in range(4):
        options = [task for task in gate if task["cycle"] == cycle]
        for readout in READOUTS:
            if (cycle, readout) in seen:
                continue
            costs = gate_cost(backend, {t["task_id"]: prompt(backend, t, readout) for t in options}, 1)
            attempt = ledger.begin("probe", costs, step=cycle)
            score = inspect_gate(backend, evaluator, attempt, options, readout, chooser)
            ledger.finish(attempt, costs, {**score, "phase": phase, "readout": readout})


def train_due(process, ledger, evaluator, stream, gate, train_readout, chooser):
    released = archive_rows(ledger)
    attempted = {row["step"] for row in ledger.records()["attempts"]
                 if row["kind"] == "learn" and row["status"] in {"done", "recovered"}}
    backend = process.backend
    for row in released:
        step = row["step"]
        if step in attempted or (step + 1) % UPDATE_EVERY:
            continue
        task = stream[step]
        history = [item for item in released if item["step"] < step
                   and stream[item["step"]]["protocol"] == task["protocol"]]
        replay = [TrainingExample(prompt(backend, stream[item["step"]], train_readout),
                                  item["receipt"]["verified_target"])
                  for item in history[-REHEARSAL_SIZE:]]
        experience = replace(ledger.experience(step), observation=prompt(backend, task, train_readout))
        n = sum(backend.tokens(example.prompt) + backend.tokens(example.target) + 1
                for example in [experience.example(), *replay])
        options = [candidate for candidate in gate if candidate["cycle"] == task["cycle"]]
        costs = {**gate_cost(backend, {t["task_id"]: prompt(backend, t, "execution") for t in options}, 2),
                 "train_steps": 1, "train_tokens": n, "anchor_tokens": n}
        attempt = ledger.begin("learn", costs, step=step)
        process.observe(experience)
        backend.rehearsal = tuple(replay)
        try:
            def criterion(candidate):
                score = inspect_gate(candidate, evaluator, attempt, options, "execution", chooser)
                return {"execution_bound_accuracy": score["correct"] / score["total"]}
            result = process.learn(experience.episode_id, criterion, steps=1, max_drop=MAX_GATE_DROP)
        finally:
            backend.rehearsal = ()
        ledger.finish(attempt, costs, {**result, "replay_examples": len(replay)})


def run_trial(backend, output, private, manifest, data, condition, chooser):
    process_id = "mechanism-" + condition
    store = ProcessStore(output / "store")
    identity = {**manifest, "condition": condition, "base": backend.base_ref.to_dict(),
                "delay": DELAY, "update_every": UPDATE_EVERY, "rehearsal_size": REHEARSAL_SIZE,
                 "gate_max_drop": MAX_GATE_DROP, "budget": MATCHED_BUDGETS,
                "presentation": "public-verbal-v1"}
    stream, gate = data["stream"], data["gate"]
    process = None
    try:
        store.process(process_id)
    except KeyError:
        process = ModelProcess.spawn(store, backend, process_id)
    with open_stream(store, process_id, [task["task_id"] for task in stream], DELAY, MATCHED_BUDGETS, identity) as ledger:
        if process is None:
            process = ModelProcess.resume(store, process_id, backend)
        train_readout = "native-label" if condition == "native-label" else "execution"
        with assessor(private, store.root / "metadata.sqlite", manifest["digests"]["evaluator"]) as evaluator:
            probes(backend, ledger, evaluator, gate, "initial", chooser)
            while ledger.snapshot()["cursor"] < len(stream):
                deliver(ledger, evaluator, stream, condition)
                if condition != "frozen":
                    train_due(process, ledger, evaluator, stream, gate, train_readout, chooser)
                step = ledger.snapshot()["cursor"]
                task = stream[step]
                costs = {"inference_calls": 1, "input_tokens": backend.tokens(prompt(backend, task, "execution"))}
                attempt = ledger.begin("predict", costs, step=step)
                first = action(backend, task, "execution", chooser)
                ledger.submit(attempt, prompt(backend, task, "execution"), first, costs)
            ledger.drain_clock()
            deliver(ledger, evaluator, stream, condition)
            if condition != "frozen":
                train_due(process, ledger, evaluator, stream, gate, train_readout, chooser)
            probes(backend, ledger, evaluator, gate, "final", chooser)
        process.hibernate()
        state, records = ledger.snapshot(), ledger.records()
    return {"identity": identity, "state": state, **records,
            "first_correct": sum(entry["receipt"]["correct"] for entry in records["submissions"]),
            "n": len(records["submissions"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()

    import torch
    from mpbench.h1_qwen import load_backend
    from scripts.probe_h1_bottlenecks import choose

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for seed in args.seeds:
        blob = (args.cohort / "public" / f"{seed}.json").read_bytes()
        manifest = json.loads((args.cohort / "public" / f"{seed}.manifest.json").read_bytes())
        if sha(blob) != manifest["digests"]["public"] or manifest["seed"] != seed:
            raise ValueError("cohort digest or seed mismatch")
        manifest["git_commit"] = commit
        for condition in CONDITIONS:
            output = args.output / str(seed) / condition
            output.mkdir(parents=True, exist_ok=True)
            dest = output / "report.json"
            if dest.exists():
                identity = json.loads(dest.read_bytes())["identity"]
                if any(identity.get(key) != value for key, value in manifest.items()):
                    raise ValueError("completed run has different inputs")
                continue
            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            backend = load_backend(args.model, seed, "cuda")
            report = run_trial(backend, output, args.cohort / "evaluator" / f"{seed}.json",
                               manifest, json.loads(blob), condition, choose)
            report.update(elapsed_seconds=time.monotonic() - started,
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
            tmp = dest.with_name(".report.tmp")
            tmp.write_bytes(canonical(report) + b"\n")
            tmp.replace(dest)
            print(f"{seed} {condition}: {report['first_correct']}/{report['n']}", flush=True)


if __name__ == "__main__":
    main()
