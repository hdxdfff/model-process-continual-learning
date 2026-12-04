#!/usr/bin/env python3
"""Use the better-observed table presentation in a matched online trial."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

from model_process import BaseRef
from model_process.store import canonical
from mpbench.mechanism_workload import DIGITS, PROTOCOLS, binding_from_support, evaluate, make_problems, render, supports
from scripts.probe_factorial_bottleneck import QWEN2, get_backend
from scripts.probe_mechanism_rendering import verbal_parts
from scripts.run_mechanism_matched import run_trial
from scripts.train_h1_audit_histories import save_json

SEEDS = (96311, 96312, 96313)
ARMS = ("frozen", "canonical-value")


def body(seed, lane, index, expected, compound):
    rng = random.Random(f"{seed}:{lane}:{index}")
    pattern = [("J", "K"), ("J", "K"), ("J", "L"), ("H", "K"), ("H", "L"), ("J", "L")]
    rank = rng.sample(range(1, 14), len(pattern))
    records = [dict(team=team, zone=zone, rank=r, value=rng.randrange(4))
               for (team, zone), r in zip(pattern, rank, strict=True)]
    column = "team" if index % 2 == 0 else "zone"
    conditions = {"team": "J", "zone": "K"} if compound else {column: {"team": "J", "zone": "K"}[column]}
    highest = bool((index // 3) % 2)
    matches = [r for r in records if all(r[k] == v for k, v in conditions.items())]
    ranked = max(matches, key=lambda r: r["rank"]) if highest else min(matches, key=lambda r: r["rank"])
    ranked["value"] = int(expected)
    rng.shuffle(records)
    return records, conditions, highest


def table_row(seed, lane, index, cycle, protocol, digit, compound):
    rows, flags, highest = body(seed, lane, index, digit, compound)
    terms = " and ".join(f"{key} {value}" for key, value in flags.items())
    facts = "\n".join(f"Team {r['team']}, zone {r['zone']}, rank {r['rank']}, value {r['value']}." for r in rows)
    criterion = "largest" if highest else "smallest"
    readable = f"{facts}\nAmong the rows with {terms}, find the row with the {criterion} rank. What is its value?"
    wire = {"rows": rows, "where": flags, "rank": criterion}
    source = readable if protocol == PROTOCOLS[0] else json.dumps(wire, separators=(",", ":"))
    return output_row(seed, lane, index, cycle, protocol, "table", source, readable, digit)


def output_row(seed, lane, index, cycle, protocol, domain, raw, normalized, digit):
    task = hashlib.sha256(canonical([seed, lane, index, domain])).hexdigest()[:24]
    visible = supports(seed, protocol)
    return {"task_id": task, "cycle": cycle, "domain": domain, "protocol": protocol, "problem": raw,
            "normalized_problem": normalized, "visible_support": visible}, {
        "task_id": task, "label": binding_from_support(visible)[digit]}


def materialize(seed, destination):
    public, private = {"stream": [], "gate": []}, {"stream": [], "gate": []}
    cases = [p for p in make_problems(seed + 33000, "development", 2) if p.domain == "dsl"]
    if len(cases) < 16:
        raise ValueError("independent DSL retention fixture is incomplete")
    for cycle in range(4):
        protocol = PROTOCOLS[cycle % 2]
        digits = list(DIGITS) * 6 + [DIGITS[cycle]]
        random.Random(seed + cycle).shuffle(digits)
        for i, digit in enumerate(digits):
            row, answer = table_row(seed, "train", 25 * cycle + i, cycle, protocol, digit, False)
            public["stream"].append(row)
            private["stream"].append(answer)
        for i, digit in enumerate(DIGITS):
            row, answer = table_row(seed, "gate", 4 * cycle + i, cycle, protocol, digit, True)
            public["gate"].append(row)
            private["gate"].append(answer)
        for i, problem in enumerate(cases[4 * cycle:4 * (cycle + 1)]):
            facts, question = verbal_parts(problem)
            row, answer = output_row(seed, "gate", 4 * cycle + i, cycle, protocol, "dsl", render(problem, protocol),
                                     "\n".join([*facts, question]), evaluate(problem))
            public["gate"].append(row)
            private["gate"].append(answer)
    if len({t["task_id"] for t in [*public["stream"], *public["gate"]]}) != 132:
        raise ValueError("repeated episode ID")
    destination.mkdir(parents=True, exist_ok=False)
    paths = {}
    for lane, data in (("public", public), ("evaluator", private)):
        path = destination / f"{lane}.json"
        save_json(path, data)
        paths[lane] = hashlib.sha256(path.read_bytes()).hexdigest()
    return public, destination / "evaluator.json", {"seed": seed, "digests": paths}


def backend(model):
    from model_process.neural import base_fingerprint
    from mpbench.h1_qwen import H1Backend

    core = get_backend(model)
    identity = BaseRef("Qwen/Qwen3.5-2B", QWEN2, base_fingerprint(core.model))
    return H1Backend(core.model, core.tokenizer, identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from scripts.probe_h1_bottlenecks import choose

    if args.model.resolve().name != QWEN2:
        parser.error("the preregistered Qwen3.5-2B revision is required")
    args.output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    save_json(args.output / "method.json", {"git_commit": commit, "arms": ARMS, "seeds": SEEDS, "base": QWEN2})
    for seed in SEEDS:
        public, private, identity = materialize(seed, args.output / "cohorts" / str(seed))
        identity["git_commit"] = commit
        for mode in ARMS:
            started = time.monotonic()
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            model = backend(args.model)
            root = args.output / str(seed) / mode
            root.mkdir(parents=True)
            result = run_trial(model, root, private, identity, public, mode, choose)
            result.update(elapsed_seconds=time.monotonic() - started,
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
            save_json(root / "report.json", result)
            print(seed, mode, result["first_correct"], flush=True)


if __name__ == "__main__":
    main()
