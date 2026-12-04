#!/usr/bin/env python3
"""Compare equal-compute same-view and cross-view distillation on a slow adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from model_process import Experience, ModelProcess, ProcessStore
from mpbench.mechanism_workload import DIGITS, PROTOCOLS, evaluate, make_problems, render
from scripts.prepare_mechanism_study import SEEDS
from scripts.train_h1_audit_histories import save_json

ARMS = ("same-view", "cross-view")
STEPS = 2
PREFIX = "Value: "


def fingerprints(blobs):
    return {key: hashlib.sha256(data).hexdigest() for key, data in blobs.items()}


def select_pairs(tasks, report):
    groups = {}
    for task, row in zip(tasks, report["submissions"], strict=True):
        if row["task_id"] != task["task_id"] or not row["receipt"]:
            raise ValueError("unverified source training history")
        verified_digit = row["receipt"]["verified_target"]
        if verified_digit not in DIGITS:
            raise ValueError("H2 requires verified canonical digits")
        key = (task["domain"], task["normalized_problem"])
        if task["protocol"] in groups.setdefault(key, {}):
            continue
        groups[key][task["protocol"]] = (task["problem"], verified_digit)
    pairs = []
    for domain in ("dsl", "table"):
        complete = [pair for (d, _), pair in groups.items() if d == domain and set(pair) == set(PROTOCOLS)]
        if len(complete) < 4:
            raise ValueError("incomplete training view pairs")
        for pair in complete[:4]:
            group = [pair[protocol] for protocol in PROTOCOLS]
            if len({digit for _, digit in group}) != 1:
                raise ValueError("paired verified views disagree on their canonical target")
            pairs.append(group)
    return pairs


def prompt(text):
    return text + "\nReturn the task result as a single digit."


def prepare_experiences(process, pairs):
    paired_ids = {}
    for index, group in enumerate(pairs):
        ids = []
        for protocol, (text, target) in zip(PROTOCOLS, group, strict=True):
            episode_id = f"paired-{index}-{protocol}"
            text = process.backend.prompt(prompt(text)) + PREFIX
            process.observe(Experience(episode_id, process.process_id, process.commit, text, (),
                                       "verified historical canonical target", 1.0, "receipt",
                                       f"paired development replay {index} in {protocol}", True, target))
            ids.append(episode_id)
        paired_ids[ids[0]], paired_ids[ids[1]] = ids[1], ids[0]
    return paired_ids


def probe(backend, seed):
    from scripts.probe_h1_bottlenecks import choose

    rows = []
    for task in make_problems(seed, "development", 1):
        correct = evaluate(task)
        for protocol in PROTOCOLS:
            request = prompt(render(task, protocol))
            answer = choose(backend, request, DIGITS, prefix=PREFIX)
            rows.append({"task_id": task.id, "domain": task.domain, "protocol": protocol, "expected": correct,
                         "answer": answer, "tokens": backend.tokens(backend.prompt(request) + PREFIX)})
    return rows


def record_accuracy(rows):
    return {domain: sum(row["answer"] == row["expected"] for row in subset) / len(subset)
            for domain in ("dsl", "table") if (subset := [r for r in rows if r["domain"] == domain])}


def teachers(backend, replay):
    import torch

    options = [backend.tokenizer.encode(value, add_special_tokens=False) for value in DIGITS]
    if any(len(tokens) != 1 for tokens in options) or len({tokens[0] for tokens in options}) != 4:
        raise ValueError("canonical digits must use distinct single tokens")
    ids = [tokens[0] for tokens in options]
    result = {}
    with torch.no_grad():
        for experience in replay:
            batch = backend.tokenizer(experience.observation, add_special_tokens=False,
                                      return_tensors="pt").input_ids.to(backend.device)
            logits = backend.model(input_ids=batch, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float()
            result[experience.episode_id] = logits.softmax(-1)
    return result, ids


def session(backend, output, initial, pairs, seed, arm, probe_fn=probe):
    import torch
    from torch.nn import functional as F

    backend.restore(initial)
    start_hash = fingerprints(backend.snapshot())
    store = ProcessStore(output / "store")
    process = ModelProcess.spawn(store, backend, arm)
    links = prepare_experiences(process, pairs)
    replay = store.replay(arm, len(links), seed)
    if set(links) != {e.episode_id for e in replay} or links.keys() != {links[k] for k in links}:
        raise ValueError("both training views must occur in the slow replay")
    before = probe_fn(backend, seed + 11000)
    anchor, digits = teachers(backend, replay)
    teacher = [anchor[e.episode_id] if arm == "same-view"
               else (anchor[e.episode_id] + anchor[links[e.episode_id]]) / 2 for e in replay]
    original = backend._kl
    gate = []
    indices = iter(list(range(len(replay))) * STEPS)
    anchor_calls = 0

    def aligned_kl(logits, target, mask):
        nonlocal anchor_calls
        index = next(indices)
        anchor_calls += 1
        answer_logits = logits[mask][0, digits]
        restricted = F.kl_div(answer_logits.log_softmax(-1), teacher[index], reduction="sum")
        return original(logits, target, mask) + restricted

    def gatekeeper(candidate):
        rows = probe_fn(candidate, seed + 13000)
        gate.append(rows)
        return record_accuracy(rows)

    backend._kl = aligned_kl
    try:
        result = process.consolidate(gatekeeper, steps=STEPS, max_drop=.03, replay_limit=len(links), seed=seed)
    finally:
        del backend._kl
    if anchor_calls != len(replay) * STEPS or len(gate) != 2:
        raise ValueError("the paired arms did not use the same anchor and gate exposures")
    after = probe_fn(backend, seed + 11000)
    end_hash = fingerprints(backend.snapshot())
    final_head = process.commit
    process.hibernate()
    return {
        "arm": arm, "seed": seed, "start_snapshot": start_hash, "end_snapshot": end_hash,
        "final_head": final_head, "result": result, "replay_ids": [e.episode_id for e in replay],
        "pairing": links, "pre_probe": before, "post_probe": after, "gate": gate,
        "teacher_calls": len(replay) * 2, "student_calls": anchor_calls,
         "prompt_tokens_per_teacher_pass": sum(len(backend.tokenizer.encode(e.observation, add_special_tokens=False))
                                                 for e in replay),
        "gate_calls": sum(len(x) for x in gate), "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "development", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    from mpbench.h1_qwen import load_backend

    args.output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    save_json(args.output / "method.json", {"commit": commit, "arms": ARMS, "steps": STEPS, "seeds": SEEDS,
                                          "scope": "matched H2 development pilot"})
    for seed in SEEDS:
        root = args.development
        tasks = json.loads((root / "matched-development-cohort-v2" / "public" / f"{seed}.json").read_bytes())["stream"]
        training = root / "matched-development-runs-v2" / str(seed) / "canonical-value"
        source = json.loads((training / "report.json").read_bytes())
        pairs = select_pairs(tasks, source)
        source_store = ProcessStore(training / "store")
        initial = source_store.snapshot(source["state"]["process"]["head"])
        reports = {}
        for arm in ARMS:
            output = args.output / str(seed) / arm
            output.mkdir(parents=True)
            backend = load_backend(args.model, seed, "cuda")
            row = session(backend, output, initial, pairs, seed, arm)
            save_json(output / "report.json", row)
            reports[arm] = row
        for key in ("start_snapshot", "replay_ids", "pairing", "pre_probe", "teacher_calls", "student_calls",
                    "prompt_tokens_per_teacher_pass", "gate_calls"):
            if reports[ARMS[0]][key] != reports[ARMS[1]][key]:
                raise ValueError(f"mismatched dev arms: {key}")
        print(seed, [(arm, reports[arm]["result"]["accepted"], record_accuracy(reports[arm]["post_probe"]))
                     for arm in ARMS], flush=True)


if __name__ == "__main__":
    main()
