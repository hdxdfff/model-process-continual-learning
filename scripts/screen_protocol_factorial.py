#!/usr/bin/env python3
"""Use legal public information to compare adaptation under orthogonal shifts."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from model_process.store import canonical
from mpbench.protocol_factorial import CELLS, DOMAINS, LABELS, legal_hypotheses, make_pair, normalize, solve

SEEDS = (81001, 81002, 81003)
Q = (0, 1, 2, 4, 8, 16)
MODES = {"joint": (True, True), "binding-only": (False, True), "semantic-only": (True, False),
         "history": (False, False)}
GOAL_ACCURACY = .75


def assess(public, truth, q, mode):
    history = public["history"]
    if mode == "history":
        hypotheses = [(history["version"], tuple(history["binding"]))]
    else:
        revise_semantic, revise_binding = MODES[mode]
        hypotheses = legal_hypotheses(public, q, revise_semantic=revise_semantic, revise_binding=revise_binding)
    examples, agreement = [], []
    for query, actual in zip(public["query"], truth["labels"], strict=True):
        value = normalize(public["domain"], query["body"], public["schema"])
        votes = Counter(binding[solve(public["domain"], value, version)] for version, binding in hypotheses)
        guess = max(LABELS, key=lambda label: votes[label]) if votes else None
        if hypotheses:
            agreement.append(votes[guess] / len(hypotheses))
        examples.append({"id": query["id"], "first_label": guess, "correct": guess == actual})
    return {"q": q, "hypotheses": len(hypotheses), "n": len(examples),
            "hypothesis_query_votes": len(hypotheses) * len(examples),
            "correct": sum(e["correct"] for e in examples), "unresolved": sum(e["first_label"] is None for e in examples),
            "conditional_guess_accuracy": mean(agreement) if agreement else None, "rows": examples}


def screen():
    public_record, private_record, results = {}, {}, {}
    for seed in SEEDS:
        for domain in DOMAINS:
            key = f"{seed}:{domain}"
            public, private = make_pair(seed, domain)
            outcomes = {}
            for cell in CELLS:
                world, truth = public[cell], private[cell]
                oracle = [truth["binding"][solve(domain, normalize(domain, task["body"], world["schema"]),
                                                  truth["version"])] for task in world["query"]]
                if oracle != truth["labels"]:
                    raise AssertionError("public schema transformation changed task semantics")
                scores = {mode: [assess(world, truth, q, mode) for q in Q] for mode in MODES}
                if not all(row["hypotheses"] for row in scores["joint"]):
                    raise AssertionError("legal support excluded the true world")
                outcomes[cell] = {
                    "oracle_correct": len(oracle), "scores": scores,
                    "first_q_at_75_percent": {
                        mode: next((row["q"] for row in rows if row["correct"] / row["n"] >= GOAL_ACCURACY), ">16")
                        for mode, rows in scores.items()
                    }}
            public_record[key], private_record[key], results[key] = public, private, outcomes
    return public_record, private_record, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    public, private, results = screen()
    for name, data in (("public", public), ("evaluator", private), ("result", results)):
        with (args.output / f"{name}.json").open("xb") as handle:
            handle.write(canonical(data) + b"\n")
    print(json.dumps({
        cell: {f"q={q}": sum(run[cell]["scores"]["joint"][i]["correct"] for run in results.values())
               for i, q in enumerate(Q)} for cell in CELLS
    }, sort_keys=True))


if __name__ == "__main__":
    main()
