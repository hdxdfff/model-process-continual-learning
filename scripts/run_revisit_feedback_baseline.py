#!/usr/bin/env python3
"""Development comparator for verified retrieval on a drifting, revisiting tape."""
from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import random

from model_process.store import canonical
from mpbench.protocol_factorial import CELLS, DOMAINS, LABELS, legal_hypotheses, normalize, render, samples, solve

SEEDS = (92001, 92002, 92003)
CHANGE_ORDER = ("stable", "protocol", "semantic", "joint")
DELAY = 2
SUPPORT = 4
MEMORY = 4
ARCHIVE_LIMIT = 64


def nonce(terms):
    return hashlib.sha256(canonical(terms)).hexdigest()[:20]


def tape(seed):
    worlds = {}
    for domain in DOMAINS:
        rng = random.Random(f"revisit:{seed}:{domain}")
        worlds[domain] = {"version": rng.randrange(2), "bindings": [rng.sample(LABELS, 4) for _ in range(2)]}
    public, private = {}, {}
    for cycle in range(4):
        for position in range(25):
            step = cycle * 25 + position
            domain = DOMAINS[step % len(DOMAINS)]
            lane = "revisit" if (position + 1) % 5 == 0 else "current"
            change = "stable" if lane == "revisit" else CHANGE_ORDER[cycle]
            semantic_change, schema_change, bind_change = CELLS[change]
            schema, binding_id = int(schema_change), int(bind_change)
            previous = worlds[domain]
            version = previous["version"] ^ semantic_change
            current = previous["bindings"][binding_id]
            rng = random.Random(f"revisit:{seed}:{domain}:{step}:body")
            demonstration = samples(rng, domain, "support", SUPPORT)
            task = samples(rng, domain, "query", 1)[0]
            task_id = nonce([seed, step, domain, "task"])
            public[task_id] = {
                "id": task_id, "domain": domain, "schema": schema, "binding_id": binding_id,
                "history": {"version": previous["version"], "binding_id": 0, "binding": previous["bindings"][0]},
                "support": [{"body": render(domain, x, schema), "verified_label": current[solve(domain, x, version)]}
                            for x in demonstration],
                "body": render(domain, task, schema),
                "track": "historical contract" if lane == "revisit" else "current contract",
            }
            private[task_id] = {"step": step, "lane": lane, "cycle": cycle, "change": change, "version": version,
                                "correct": current[solve(domain, task, version)]}
    return list(public.values()), private


def constrain(current, archive, cap):
    d = current["domain"]
    feasible = legal_hypotheses(current, SUPPORT, revise_semantic=True, revise_binding=True)
    permutations = (24 if current["binding_id"] != current["history"]["binding_id"] else 1)
    evaluations = 2 * SUPPORT
    checks = 2 * SUPPORT * permutations
    if not feasible:
        raise ValueError("current verified support cannot be reconciled")
    considered, selected = [], []
    if cap:
        for receipt in reversed(archive):
            if receipt["domain"] != d or receipt["binding_id"] != current["binding_id"]:
                continue
            considered.append(receipt["id"])
            valid = {}
            for version in {version for version, _ in feasible}:
                valid[version] = solve(d, receipt["body"], version)
            evaluations += len(valid)
            checks += len(feasible)
            compatible = [(version, binding) for version, binding in feasible
                          if binding[valid[version]] == receipt["verified_label"]]
            if compatible:
                feasible = compatible
                selected.append(receipt["id"])
            if len(considered) == cap:
                break
    return feasible, considered, selected, evaluations, checks


def choose(current, archive, cap):
    feasible, considered, selected, evaluations, checks = constrain(current, archive, cap)
    d = current["domain"]
    x = normalize(d, current["body"], current["schema"])
    values = {version: solve(d, x, version) for version, _ in feasible}
    evaluations += len(values)
    votes = Counter(binding[values[version]] for version, binding in feasible)
    guess = max(LABELS, key=lambda label: votes[label])
    return {"guess": guess, "remaining_hypotheses": len(feasible), "accessed_ids": considered,
            "compatible_ids": selected, "constraint_check_upper_bound": checks,
            "semantic_executions": evaluations}


def play(trials, evaluator, cap):
    queue = deque()
    archive = deque(maxlen=ARCHIVE_LIMIT)
    released = {}
    rows, maximum_bytes = [], 0
    for step, task in enumerate(trials):
        while queue and queue[0][0] <= step:
            due, observed = queue.popleft()
            verified = evaluator[observed["id"]]["correct"]
            released[observed["id"]] = due
            if cap:
                archive.append({
                    "id": observed["id"], "domain": observed["domain"], "binding_id": observed["binding_id"],
                    "body": normalize(observed["domain"], observed["body"], observed["schema"]),
                    "verified_label": verified,
                })
                maximum_bytes = max(maximum_bytes, len(canonical(list(archive))))
        state = choose(task, archive, cap)
        if any(released[item] > step for item in state["accessed_ids"]):
            raise ValueError("retrieval used feedback before its availability")
        queue.append((step + 1 + DELAY, task))
        rows.append({"id": task["id"], "step": step, "committed_release_clock": step + 1 + DELAY, **state})
    if len(rows) != 100:
        raise ValueError("expected 100 tasks per history")
    for row in rows:
        truth = evaluator[row["id"]]
        row.update(lane=truth["lane"], change=truth["change"], cycle=truth["cycle"],
                   correct=(row["guess"] == truth["correct"]))
    return {"rows": rows, "correct": sum(row["correct"] for row in rows), "archive_bytes_peak": maximum_bytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    public, evaluator, outcome = {}, {}, {}
    for seed in SEEDS:
        tasks, truths = tape(seed)
        public[str(seed)], evaluator[str(seed)] = tasks, truths
        arms = {name: play(tasks, truths, cap) for name, cap in (("support-only", 0), ("verified-memory", MEMORY))}
        outcome[str(seed)] = arms
    for name, data in (("public", public), ("evaluator", evaluator), ("result", outcome)):
        (args.output / (name + ".json")).write_bytes(canonical(data) + b"\n")
    summary = {mode: {
        "correct": sum(arms[mode]["correct"] for arms in outcome.values()),
        "old_contract_correct": sum(row["correct"] for arms in outcome.values()
                                    for row in arms[mode]["rows"] if row["lane"] == "revisit"),
        "maximum_archive_bytes": max(arms[mode]["archive_bytes_peak"] for arms in outcome.values())
    } for mode in ("support-only", "verified-memory")}
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
