#!/usr/bin/env python3
"""Conditional second-base ordinary and cross-view slow consolidation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from statistics import mean
import subprocess

from mpbench.mechanism_workload import DIGITS, evaluate, make_problems
from scripts.probe_mechanism_rendering import verbal_parts
from scripts.run_h2_matched_development import ARMS, session
from scripts.run_targeted_table_confirmatory_audit import new_table
from scripts.run_targeted_table_development import backend
from scripts.score_mechanism_audit import interval
from scripts.seal_h1_audit import sha256
from scripts.train_h1_audit_histories import save_json
import random

ROW = re.compile(r"Team ([A-Z]), zone ([A-Z]), rank (\d+), value (\d+)\.")


def compact(text):
    facts = text.splitlines()
    rows = []
    for line in facts[:-1]:
        parsed = ROW.fullmatch(line)
        if parsed is None:
            raise ValueError("the public training table cannot be rendered as a paired view")
        rows.append(" | ".join(parsed.groups()))
    return "\n".join(["Team | Zone | Rank | Value", *rows, facts[-1]])


def select_training(root, seed):
    cohort = root / "cohorts" / str(seed)
    public = json.loads((cohort / "public.json").read_bytes())
    train_file = root / "training" / str(seed) / "report.json"
    report = json.loads(train_file.read_bytes())
    groups = {digit: [] for digit in DIGITS}
    for task, row in zip(public["stream"], report["submissions"], strict=True):
        if task["task_id"] != row["task_id"] or not row["receipt"]:
            raise ValueError("wrong verified historical trajectory")
        digit = row["receipt"]["verified_target"]
        group = groups[digit]
        if len(group) < 2:
            text = task["normalized_problem"]
            group.append([(text, digit), (compact(text), digit)])
    if any(len(x) != 2 for x in groups.values()):
        raise ValueError("not enough verified paired text for each digit")
    return [pair for d in DIGITS for pair in groups[d]]


def probe(net, seed):
    from scripts.probe_h1_bottlenecks import choose

    rng = random.Random(seed)
    result = []
    for family in range(2):
        for digit in range(4):
            body, rule, textual = new_table(rng, family, digit)
            compact_view = "\n".join(["Team | Area | Rank | Tie | Value",
                                       *(" | ".join(map(str, r.values())) for r in body), rule, "Return its value."])
            for view, prompt in (("text", textual), ("array", compact_view)):
                request = prompt + "\nReturn one digit."
                result.append({"domain": "table", "protocol": view, "expected": str(digit),
                               "answer": choose(net, request, DIGITS, prefix="Value: "),
                               "tokens": net.tokens(net.prompt(request) + "Value: ")})
    for problem in (p for p in make_problems(seed + 6000, "development", 1) if p.domain == "dsl"):
        facts, question = verbal_parts(problem)
        request = "\n".join([*facts, question, "Return one digit."])
        result.append({"domain": "dsl", "protocol": "text", "expected": evaluate(problem),
                       "answer": choose(net, request, DIGITS, prefix="Value: "),
                       "tokens": net.tokens(net.prompt(request) + "Value: ")})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "confirmation", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    primary = (args.confirmation / "result.json").read_bytes()
    result = json.loads(primary)
    if not result["h2_entry"]:
        print("The preregistered main and retention gates did not qualify H2.", flush=True)
        return

    import torch

    manifest = json.loads((args.confirmation / "snapshots" / "manifest.json").read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    save_json(args.output / "method.json", {"commit": commit, "confirmed_h1_sha256": sha256(primary),
                                          "arms": ARMS, "history_seeds": list(manifest["streams"])})
    outcomes = {}
    for number, source in manifest["streams"].items():
        seed = int(number)
        pairs = select_training(args.confirmation, seed)
        snapshot = args.confirmation / "snapshots" / number / "learned"
        reference = source["arms"]["learned"]["objects"]
        initial = {name: (snapshot / name).read_bytes() for name in reference}
        if any(sha256(data) != reference[key] for key, data in initial.items()):
            raise ValueError("confirmed history state changed")
        if sha256((args.confirmation / "training" / number / "report.json").read_bytes()) != source["report_sha256"]:
            raise ValueError("previous verified receipts changed")
        outcomes[number] = {}
        for arm in ARMS:
            dest = args.output / number / arm
            dest.mkdir(parents=True)
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            net = backend(args.model)
            run = session(net, dest, initial, pairs, seed, arm, probe_fn=probe)
            save_json(dest / "report.json", run)
            outcomes[number][arm] = run
        keys = ("start_snapshot", "replay_ids", "pairing", "pre_probe", "teacher_calls", "student_calls",
                "gate_calls", "prompt_tokens_per_teacher_pass")
        if any(outcomes[number][ARMS[0]][k] != outcomes[number][ARMS[1]][k] for k in keys):
            raise ValueError("the cross-view control changed training exposure or compute")
        print(f"{seed}: paired second-base consolidation committed", flush=True)
    analysis = {}
    for domain in ("table", "dsl"):
        differences = []
        for run in outcomes.values():
            observations = [[r["answer"] == r["expected"] for r in run[arm]["post_probe"] if r["domain"] == domain]
                            for arm in ARMS]
            differences.append(100 * (mean(observations[1]) - mean(observations[0])))
        plan = {"confidence": .95, "bootstrap_seed": 964214, "bootstrap_draws": 20000}
        analysis[domain] = {"mean_pp": mean(differences), "interval_pp": interval(differences, plan),
                            "differences_pp": differences}
    save_json(args.output / "result.json", analysis)
    print(json.dumps(analysis, sort_keys=True))


if __name__ == "__main__":
    main()
