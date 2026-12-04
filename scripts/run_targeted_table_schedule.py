#!/usr/bin/env python3
"""Real short-stream scheduling and cumulative retention screen on frozen model revision."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory
import time

from model_process import ModelProcess, ProcessStore, TrainingExample
from mpbench.mechanism_workload import DIGITS, binding_from_support, evaluate, make_problems, render
from mpbench.stream_ledger import open_stream
from scripts.probe_factorial_bottleneck import QWEN2
from scripts.probe_mechanism_rendering import verbal_parts
from scripts.run_h1_development import DELAY, MAX_GATE_DROP, archive_rows, assessor, gate_cost
from scripts.run_mechanism_matched import MATCHED_BUDGETS, deliver, inspect_gate, prompt, prompt_parts, sha
from scripts.run_online_lora_baselines import install_ilora
from scripts.run_targeted_table_development import SEEDS as TRAIN_SEEDS, backend, materialize, output_row
from scripts.run_targeted_table_h2 import compact
from scripts.train_h1_audit_histories import save_json

SEEDS = (96701, 96702, 96703)
SCHEDULES = ("fixed", "random", "rule", "learned")
BASELINES = ("frozen-two", "verified-memory", "ilora-adapted")
MODES = (*SCHEDULES, *BASELINES)
BUDGET = {**MATCHED_BUDGETS, "retrieved_examples": 400}
SOURCES = (
    "docs/targeted-table-schedule-development.md", "scripts/run_targeted_table_schedule.py",
    "scripts/run_targeted_table_development.py", "scripts/run_mechanism_matched.py",
    "scripts/run_online_lora_baselines.py", "scripts/run_targeted_table_h2.py",
    "scripts/score_targeted_table_schedule.py",
    "src/mpbench/stream_ledger.py", "src/mpbench/h1_evaluator.py",
)


def read(path):
    return json.loads(path.read_bytes())


def features(rows, index, stream=None):
    current = rows[index]["receipt"]["correct"]
    previous = []
    for candidate in range(index - 1, -1, -1):
        row = rows[candidate]
        if stream is None or stream[row["step"]]["domain"] == "table":
            previous.append(row)
            if len(previous) == 2:
                break
    recent_errors = sum(not row["receipt"]["correct"] for row in previous)
    return f"{int(current)}:{recent_errors}"


def policy(training):
    groups = defaultdict(list)
    digests = {}
    for seed in TRAIN_SEEDS:
        path = training / str(seed) / "canonical-value" / "report.json"
        digests[str(seed)] = sha(path.read_bytes())
        data = read(path)
        if data["identity"]["base"]["revision"] != QWEN2:
            raise ValueError("scheduling examples use a different pinned base")
        rows = data["submissions"]
        for attempt in data["attempts"]:
            if attempt["kind"] != "learn" or attempt["status"] != "done":
                continue
            check = attempt["outcome"]["validation"]
            delta = check["after"]["execution_bound_accuracy"] - check["before"]["execution_bound_accuracy"]
            groups[features(rows, attempt["step"])].append(delta)
    common = mean(x for group in groups.values() for x in group)
    table = {key: {"n": len(group), "utility": (sum(group) + 4 * common) / (len(group) + 4)}
             for key, group in groups.items()}
    return {"scores": table, "mean": common, "training_reports": digests}


def workload(seed, directory):
    if directory.exists():
        return
    with TemporaryDirectory() as staging:
        data, answer_path, _ = materialize(seed, Path(staging) / "base")
        answers = read(answer_path)
    dsl = [p for p in make_problems(seed + 75000, "development", 8) if p.domain == "dsl"]
    for block in range(20):
        i = block * 5 + 4
        original = data["stream"][i]
        exercise = dsl[block]
        facts, question = verbal_parts(exercise)
        protocol = original["protocol"]
        public, private = output_row(seed, "old-probe", i, original["cycle"], protocol, "dsl",
                                     render(exercise, protocol), "\n".join([*facts, question]), evaluate(exercise))
        data["stream"][i], answers["stream"][i] = public, private
    texts = [row["normalized_problem"] for lane in ("stream", "gate") for row in data[lane]]
    if len(texts) != len(set(texts)):
        raise ValueError("development history and gates have a duplicate task")
    directory.mkdir(parents=True)
    save_json(directory / "public.json", data)
    save_json(directory / "evaluator.json", answers)


def wants_update(mode, seed, step, feature, learned):
    offset = step % 5
    first = 2 if step < 5 else 0
    if offset == 4 or offset < first:
        return False
    if mode == "random":
        return offset == Random(f"schedule:{seed}:{step // 5}").randrange(first, 4)
    if offset == 3:
        return True
    if mode == "rule":
        return feature.startswith("0:") and not feature.endswith(":0")
    if mode == "learned":
        return learned["scores"].get(feature, {}).get("utility", learned["mean"]) > learned["mean"]
    return False


def learn_due(process, ledger, evaluator, stream, gate, mode, seed, learned):
    from scripts.probe_h1_bottlenecks import choose

    net = process.backend
    rows = archive_rows(ledger)
    done = {row["step"] // 5 for row in ledger.records()["attempts"]
            if row["kind"] == "learn" and row["status"] in {"done", "recovered"}}
    for index, row in enumerate(rows):
        step = row["step"]
        block = step // 5
        if block in done or step % 5 == 4:
            continue
        feature = features(rows, index, stream)
        if not wants_update(mode, seed, step, feature, learned):
            continue
        task = stream[step]
        prior = [r for r in rows[:index] if stream[r["step"]]["domain"] == "table"]
        same = [r for r in prior if stream[r["step"]]["protocol"] == task["protocol"]][-2:]
        backups = [r for r in prior if r not in same]
        prior = same if len(same) == 2 else [*backups[-(2 - len(same)):], *same]
        replay = [TrainingExample(r["observation"], r["receipt"]["verified_target"]) for r in prior]
        if len(replay) != 2 or task["domain"] != "table":
            raise ValueError("each scheduled candidate needs two earlier table examples")
        experience = replace(ledger.experience(step), observation=prompt(net, task, "execution"))
        counts = [net.tokens(example.prompt) + net.tokens(example.target) + 1
                  for example in [experience.example(), *replay]]
        if max(counts) > 1024:
            raise ValueError("candidate exceeds the common context limit")
        controls = [t for t in gate if t["cycle"] == task["cycle"]]
        costs = {**gate_cost(net, {t["task_id"]: prompt(net, t, "execution") for t in controls}, 2),
                 "train_steps": 1, "train_tokens": sum(counts),
                 "anchor_tokens": sum(counts[1:] if mode == "ilora-adapted" else counts)}
        attempt = ledger.begin("learn", costs, step=step)
        process.observe(experience)
        net.rehearsal = tuple(replay)
        try:
            def criterion(candidate):
                score = inspect_gate(candidate, evaluator, attempt, controls, "execution", choose)
                return {"execution_bound_accuracy": score["correct"] / score["total"]}

            result = process.learn(experience.episode_id, criterion, steps=1, max_drop=MAX_GATE_DROP)
        finally:
            net.rehearsal = ()
        ledger.finish(attempt, costs, {**result, "policy_feature": feature, "replay_steps": [r["step"] for r in prior]})
        done.add(block)


def retrieval(task, stream, rows):
    recent = [r for r in rows[-64:] if stream[r["step"]]["domain"] == task["domain"]]
    ranked = sorted(recent, key=lambda r: (stream[r["step"]]["protocol"] == task["protocol"],
                                          r["step"]), reverse=True)
    return ranked[:3]


def choice(net, task, stream, ledger, step, mode):
    import torch
    from scripts.probe_h1_bottlenecks import choose

    user, suffix = prompt_parts(task, "execution")
    requests, outcomes = [user], []
    if mode == "frozen-two":
        alternate = compact(task["normalized_problem"]) if task["domain"] == "table" else task["problem"]
        requests.append(alternate + "\nReturn the task result as a single digit.")
    elif mode == "verified-memory":
        outcomes = retrieval(task, stream, archive_rows(ledger))
        history = "\n\n".join(stream[r["step"]]["normalized_problem"] +
                              "\nVerified value: " + r["receipt"]["verified_target"] for r in outcomes)
        if history:
            requests = ["Previously verified examples:\n" + history + "\n\nNew task:\n" + user]
    batch = [net.prompt(request) + suffix for request in requests]
    sizes = [net.tokens(text) for text in batch]
    if max(sizes) > 1024:
        raise ValueError("a first answer exceeds the common context limit")
    cost = {"inference_calls": len(batch), "input_tokens": sum(sizes)}
    if outcomes:
        cost["retrieved_examples"] = len(outcomes)
    attempt = ledger.begin("predict", cost, step=step)
    if len(requests) == 1:
        value = choose(net, requests[0], DIGITS, prefix=suffix)
    else:
        ids = [net.tokenizer.encode(digit, add_special_tokens=False) for digit in DIGITS]
        if any(len(tokens) != 1 for tokens in ids):
            raise ValueError("the frozen repeated-inference arm needs single token digits")
        values = []
        with torch.inference_mode():
            for text in batch:
                tokenized = net.tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
                logits = net.model(input_ids=tokenized.to(net.device), use_cache=False, logits_to_keep=1).logits[0, -1]
                values.append(logits[[tokens[0] for tokens in ids]].float().log_softmax(-1))
        value = DIGITS[int(torch.stack(values).mean(0).argmax().item())]
    action = binding_from_support(task["visible_support"])[value]
    ledger.submit(attempt, batch[0], action, cost)


def trial(net, output, directory, identity, mode, seed, learned):
    data = read(directory / "public.json")
    stream, gate = data["stream"], data["gate"]
    active = mode not in ("verified-memory", "frozen-two")
    if mode == "ilora-adapted":
        install_ilora(net)
    store = ProcessStore(output / "store")
    try:
        store.process(mode)
    except KeyError:
        process = ModelProcess.spawn(store, net, mode)
    else:
        process = ModelProcess.resume(store, mode, net)
    with open_stream(store, mode, [task["task_id"] for task in stream], DELAY, BUDGET, identity) as ledger:
        with assessor(directory / "evaluator.json", store.root / "metadata.sqlite", identity["evaluator_sha256"]) as scorer:
            while ledger.snapshot()["cursor"] < len(stream):
                deliver(ledger, scorer, stream, "canonical-value")
                if active:
                    learn_due(process, ledger, scorer, stream, gate, mode, seed, learned)
                i = ledger.snapshot()["cursor"]
                choice(net, stream[i], stream, ledger, i, mode)
            ledger.drain_clock()
            deliver(ledger, scorer, stream, "canonical-value")
            if active:
                learn_due(process, ledger, scorer, stream, gate, mode, seed, learned)
        process.hibernate()
        state, records = ledger.snapshot(), ledger.records()
    if state["pending"] or len(records["submissions"]) != len(stream):
        raise ValueError("not all short-stream first answers were verified")
    attempts = [x for x in records["attempts"] if x["kind"] == "learn" and x["status"] in {"done", "recovered"}]
    if len(attempts) != (20 if active else 0):
        raise ValueError("candidate quota is not matched")
    return {"identity": identity, "state": state, **records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "confirmation", "development", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = args.confirmation / "result.json"
    if not read(result)["h2_entry"] or args.model.resolve().name != QWEN2:
        parser.error("this trial requires the approved targeted table result and fixed model")
    import torch

    if subprocess.run(["git", "diff", "--quiet", "runtime-v0.1", "--", "src/model_process"]).returncode:
        raise ValueError("the frozen runtime changed")
    learned = policy(args.development)
    release = {name: sha(Path(name).read_bytes()) for name in SOURCES}
    expected = {"model": QWEN2, "h1_result": sha(result.read_bytes()), "seeds": SEEDS, "modes": MODES,
                "budget": BUDGET, "policy": learned, "sources": release}
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / "method.json"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not lock.exists():
        if subprocess.check_output(["git", "status", "--porcelain", "--", *SOURCES], text=True).strip():
            raise ValueError("the schedule and workload sources must be committed")
        save_json(lock, {**expected, "commit": commit})
    else:
        stored = read(lock)
        commit = stored.pop("commit")
        if stored != json.loads(json.dumps(expected)):
            raise ValueError("the short-stream schedule or source artifacts changed")
    for seed in SEEDS:
        directory = args.output / "cohorts" / str(seed)
        workload(seed, directory)
        for mode in MODES:
            started = time.monotonic()
            output = args.output / "runs" / str(seed) / mode
            output.mkdir(parents=True, exist_ok=True)
            identity = {"seed": seed, "mode": mode, "git_commit": commit, "model_revision": QWEN2,
                        "public_sha256": sha((directory / "public.json").read_bytes()),
                        "evaluator_sha256": sha((directory / "evaluator.json").read_bytes()),
                        "method_sha256": sha(lock.read_bytes())}
            file = output / "report.json"
            if file.exists():
                if read(file)["identity"] != identity:
                    raise ValueError("existing arm was produced from different inputs")
                continue
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            net = backend(args.model)
            report = trial(net, output, directory, identity, mode, seed, learned)
            report.update(wall_seconds=time.monotonic() - started, peak_cuda_bytes=torch.cuda.max_memory_allocated())
            save_json(file, report)
            print(seed, mode, sum(r["receipt"]["correct"] for r in report["submissions"]), flush=True)


if __name__ == "__main__":
    main()
