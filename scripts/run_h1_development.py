#!/usr/bin/env python3
"""Run paired first-submission experiments on the H1 development cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from model_process import ModelProcess, ProcessStore, TrainingExample
from mpbench.h1_workload import SEEDS, Task, public_remainder
from mpbench.stream_ledger import open_stream

CONDITIONS = ("frozen", "retrieve", "lora-replay")
DELAY = 2
UPDATE_EVERY = 5
REHEARSAL_SIZE = 2
RETRIEVAL_SIZE = 3
MAX_GATE_DROP = 1 / 8
BUDGETS = {
    "inference_calls": 540, "input_tokens": 540 * 1024, "retrieved_examples": 300,
    "receipt_calls": 110, "gate_calls": 60, "train_steps": 22,
    "train_tokens": 22 * 3 * 1024, "anchor_tokens": 22 * 3 * 1024,
}


@contextmanager
def assessor(private_path, database, digest):
    command = [sys.executable, "-m", "mpbench.h1_evaluator", "--private",
               str(private_path), "--database", str(database), "--digest", digest]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        def evaluate(operation, attempt, **data):
            child.stdin.write(json.dumps({"operation": operation, "attempt": attempt, **data}) + "\n")
            child.stdin.flush()
            response = child.stdout.readline()
            if not response:
                raise RuntimeError("the evaluator did not return a response")
            message = json.loads(response)
            if "error" in message:
                raise RuntimeError(message["error"])
            return message["result"]

        try:
            yield evaluate
        finally:
            child.stdin.close()


def archive_rows(ledger):
    return [row for row in ledger.records()["submissions"]
            if row["receipt"] and row["receipt"]["verified_target"]]


def augmented_prompt(task, stream, archive):
    same_protocol = [row for row in archive if stream[row["step"]].protocol == task.protocol]
    remainder = public_remainder(task)
    ranked = sorted(same_protocol, key=lambda row: (
        public_remainder(stream[row["step"]]) == remainder,
        stream[row["step"]].domain == task.domain,
        row["step"],
    ), reverse=True)
    selected = ranked[:RETRIEVAL_SIZE]
    examples = [
        f"{stream[row['step']].domain} example:\n{stream[row['step']].body}\n"
        f"Label: {row['receipt']['verified_target']}"
        for row in selected
    ]
    context = "\n\n".join(examples)
    return f"Released examples in this protocol:\n{context}\n\n{task.prompt()}", selected


def predict_first(process, ledger, stream, step, condition):
    task = stream[step]
    observation = process.backend.prompt(task.prompt())
    prompt, supporting = observation, []
    if condition == "retrieve":
        text, supporting = augmented_prompt(task, stream, archive_rows(ledger))
        if supporting:
            prompt = process.backend.prompt(text)
    units = {"input_tokens": process.backend.tokens(prompt), "inference_calls": 1}
    if supporting:
        units["retrieved_examples"] = len(supporting)
    attempt = ledger.begin("predict", units, step=step)
    answer = process.infer(prompt)
    ledger.submit(attempt, observation, answer, units)


def gate_inputs(backend, tasks, cycle):
    return {task.task_id: backend.prompt(task.prompt()) for task in tasks if task.cycle == cycle}


def gate_cost(backend, gate, repeats):
    return {"inference_calls": repeats * len(gate), "gate_calls": repeats,
            "input_tokens": repeats * sum(backend.tokens(prompt) for prompt in gate.values())}


def gate_score(backend, evaluator, attempt, gate):
    actions = {key: backend.infer(prompt) for key, prompt in gate.items()}
    return evaluator("gate", attempt, predictions=actions)


def probes(process, ledger, evaluator, gate_tasks, phase):
    complete = {row["step"] for row in ledger.records()["attempts"]
                if row["kind"] == "probe" and row["outcome"] and row["outcome"].get("phase") == phase}
    for cycle in range(4):
        if cycle in complete:
            continue
        gate = gate_inputs(process.backend, gate_tasks, cycle)
        cost = gate_cost(process.backend, gate, 1)
        attempt = ledger.begin("probe", cost, step=cycle)
        score = gate_score(process.backend, evaluator, attempt, gate)
        ledger.finish(attempt, cost, {"phase": phase, **score})


def deliver(ledger, evaluator):
    state = ledger.snapshot()
    for item in state["pending"]:
        if item["release_clock"] > state["clock"]:
            break
        units = {"receipt_calls": 1}
        attempt = ledger.begin("verify", units, step=item["step"])
        received = evaluator("verify", attempt)
        ledger.release(attempt, item["task_id"], units, **received)


def learn_due(process, ledger, evaluator, stream, gate_tasks):
    archive = archive_rows(ledger)
    attempted = {row["step"] for row in ledger.records()["attempts"]
                 if row["kind"] == "learn" and row["status"] in {"done", "recovered"}}
    backend = process.backend
    for row in archive:
        step = row["step"]
        if (step + 1) % UPDATE_EVERY or step in attempted:
            continue
        protocol = stream[step].protocol
        candidates = [past for past in archive if past["step"] < step
                      and stream[past["step"]].protocol == protocol]
        replay = [TrainingExample(past["observation"], past["receipt"]["verified_target"])
                  for past in candidates[-REHEARSAL_SIZE:]]
        experience = ledger.experience(step)
        examples = [experience.example(), *replay]
        train_tokens = sum(backend.tokens(ex.prompt) + backend.tokens(ex.target) + 1 for ex in examples)
        gate = gate_inputs(backend, gate_tasks, stream[step].cycle)
        costs = {**gate_cost(backend, gate, 2), "train_steps": 1, "train_tokens": train_tokens,
                 "anchor_tokens": train_tokens}
        attempt = ledger.begin("learn", costs, step=step)
        process.observe(experience)
        backend.rehearsal = tuple(replay)
        try:
            def check(candidate):
                score = gate_score(candidate, evaluator, attempt, gate)
                return {"gate_accuracy": score["correct"] / score["total"]}

            result = process.learn(experience.episode_id, check, steps=1, max_drop=MAX_GATE_DROP)
        finally:
            backend.rehearsal = ()
        ledger.finish(attempt, costs, {**result, "replay_examples": len(replay)})


def run_condition(backend, destination, private_path, manifest, stream, gate, condition):
    store = ProcessStore(destination / "store")
    identity = {**manifest, "condition": condition, "base": backend.base_ref.to_dict(),
                "update_every": UPDATE_EVERY, "rehearsal_size": REHEARSAL_SIZE,
                "retrieval_size": RETRIEVAL_SIZE, "gate_max_drop": MAX_GATE_DROP}
    process_id = "h1-" + condition
    process = None
    try:
        store.process(process_id)
    except KeyError:
        process = ModelProcess.spawn(store, backend, process_id)
    with open_stream(store, process_id, [t.task_id for t in stream], DELAY, BUDGETS, identity) as ledger:
        if process is None:
            process = ModelProcess.resume(store, process_id, backend)
        with assessor(private_path, store.root / "metadata.sqlite", manifest["digests"]["evaluator"]) as evaluator:
            probes(process, ledger, evaluator, gate, "initial")
            while ledger.snapshot()["cursor"] < len(stream):
                deliver(ledger, evaluator)
                if condition == "lora-replay":
                    learn_due(process, ledger, evaluator, stream, gate)
                step = ledger.snapshot()["cursor"]
                predict_first(process, ledger, stream, step, condition)
            ledger.drain_clock()
            deliver(ledger, evaluator)
            if condition == "lora-replay":
                learn_due(process, ledger, evaluator, stream, gate)
            probes(process, ledger, evaluator, gate, "final")
        process.hibernate()
        state = ledger.snapshot()
        records = ledger.records()
    return {
        "identity": identity, "state": state, **records,
        "first_correct": sum(row["receipt"]["correct"] for row in records["submissions"]),
        "n": len(records["submissions"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    args = parser.parse_args()

    import torch
    from mpbench.h1_qwen import load_backend

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for seed in args.seeds:
        public_dir = args.cohort / "public"
        manifest = json.loads((public_dir / f"{seed}.manifest.json").read_text())
        blob = (public_dir / f"{seed}.json").read_bytes()
        if hashlib.sha256(blob).hexdigest() != manifest["digests"]["public"]:
            raise ValueError("public cohort digest mismatch")
        tasks = {lane: [Task(**row) for row in rows] for lane, rows in json.loads(blob).items()}
        for condition in args.conditions:
            destination = args.output / str(seed) / condition
            destination.mkdir(parents=True, exist_ok=True)
            report_file = destination / "report.json"
            run_identity = {**manifest, "git_commit": commit}
            if report_file.exists():
                old = json.loads(report_file.read_text())
                if all(old["identity"].get(k) == v for k, v in run_identity.items()):
                    print(f"{seed} {condition}: complete", flush=True)
                    continue
                raise ValueError(f"report identity differs at {destination}")
            started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            backend = load_backend(args.model, seed, "cuda")
            report = run_condition(backend, destination, args.cohort / "evaluator" / f"{seed}.json",
                                   run_identity, tasks["stream"], tasks["gate"], condition)
            report.update(elapsed_seconds=time.monotonic() - started,
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
            temp = destination / ".report.tmp"
            temp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            temp.replace(report_file)
            print(f"{seed} {condition}: {report['first_correct']}/{report['n']}", flush=True)


if __name__ == "__main__":
    main()
