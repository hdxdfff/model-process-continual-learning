#!/usr/bin/env python3
"""Materialize matched two-view development streams and paired gate lanes."""
from __future__ import annotations

import argparse
import hashlib
import random
from collections import defaultdict
from pathlib import Path

from model_process.store import canonical
from mpbench.mechanism_workload import (
    DIGITS, FAMILIES, PROTOCOLS, binding_from_support, evaluate, make_problems, render, supports,
)

from scripts.probe_mechanism_rendering import verbal_parts

SEEDS = (13321, 13322, 13323)
SCHEMA = "mechanism-matched-development-v2"


def task_row(problem, lane, cycle, protocol, seed):
    visible = supports(seed, protocol)
    task_id = hashlib.sha256(canonical([SCHEMA, seed, lane, cycle, problem.id])).hexdigest()[:24]
    digit = evaluate(problem)
    facts, question = verbal_parts(problem)
    observation = {"task_id": task_id, "cycle": cycle, "domain": problem.domain, "protocol": protocol,
                   "problem": render(problem, protocol), "normalized_problem": "\n".join([*facts, question]),
                   "visible_support": visible}
    answer = {"task_id": task_id, "semantic_id": problem.id, "family": problem.family,
              "label": binding_from_support(visible)[digit], "digit": digit}
    return observation, answer


def materialize(seed):
    rng = random.Random(seed)
    train = defaultdict(list)
    for problem in make_problems(seed, "train", 4):
        train[problem.family].append(problem)
    problems = []
    for group in FAMILIES["train"].values():
        for position, family in enumerate(group):
            values = defaultdict(list)
            for problem in train[family]:
                values[evaluate(problem)].append(problem)
            for value in DIGITS:
                problems.extend(values[value][:3])
            if position == 1:
                problems.append(values[rng.choice(DIGITS)][3])
    rng.shuffle(problems)
    if len(problems) != 50:
        raise ValueError("expected 50 training problems")
    dev = defaultdict(list)
    for problem in make_problems(seed + 9000, "development", 2):
        dev[problem.domain, evaluate(problem)].append(problem)
    public, private = {"stream": [], "gate": []}, {"stream": [], "gate": []}
    for cycle in range(4):
        protocol = PROTOCOLS[cycle % len(PROTOCOLS)]
        block = (cycle // len(PROTOCOLS)) * 25
        chosen = {
            "stream": problems[block:block + 25],
            "gate": [dev[domain, digit][cycle] for domain in FAMILIES["development"] for digit in DIGITS],
        }
        for lane, selected in chosen.items():
            ordered = list(selected)
            rng.shuffle(ordered)
            for problem in ordered:
                observation, answer = task_row(problem, lane, cycle, protocol, seed)
                public[lane].append(observation)
                private[lane].append(answer)
    return public, private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ("public", "evaluator"):
        (args.output / name).mkdir(parents=True, exist_ok=False, mode=0o700)
    for seed in SEEDS:
        public, private = materialize(seed)
        manifest = {"schema": SCHEMA, "scope": "development", "seed": seed, "digests": {}}
        for lane, data in (("public", public), ("evaluator", private)):
            blob = canonical(data) + b"\n"
            (args.output / lane / f"{seed}.json").write_bytes(blob)
            manifest["digests"][lane] = hashlib.sha256(blob).hexdigest()
        (args.output / "public" / f"{seed}.manifest.json").write_bytes(canonical(manifest) + b"\n")


if __name__ == "__main__":
    main()
