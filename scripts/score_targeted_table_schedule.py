#!/usr/bin/env python3
"""Check the predeclared scheduling and scale gates against complete first-answer ledgers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from mpbench.mechanism_workload import binding_from_support
from scripts.run_targeted_table_schedule import BASELINES, MODES, SEEDS, features, read, sha, wants_update
from scripts.run_h1_development import DELAY
from scripts.train_h1_audit_histories import save_json


def replay(root, method, lock):
    histories = {}
    for seed in SEEDS:
        cohort = root / "cohorts" / str(seed)
        public, evaluator = cohort / "public.json", cohort / "evaluator.json"
        tasks = read(public)["stream"]
        answers = read(evaluator)["stream"]
        expected = {"seed": seed, "git_commit": method["commit"], "model_revision": method["model"],
                    "public_sha256": sha(public.read_bytes()), "evaluator_sha256": sha(evaluator.read_bytes()),
                    "method_sha256": sha(lock.read_bytes())}
        history = {}
        for mode in MODES:
            report = read(root / "runs" / str(seed) / mode / "report.json")
            if report["identity"] != {**expected, "mode": mode}:
                raise ValueError("the report belongs to a different locked history")
            sub = report["submissions"]
            by_domain = {"table": 0, "dsl": 0}
            by_cycle = [{"table": 0, "dsl": 0} for _ in range(4)]
            for step, (task, truth, row) in enumerate(zip(tasks, answers, sub, strict=True)):
                if task["task_id"] != truth["task_id"] or task["task_id"] != row["task_id"]:
                    raise ValueError("the same first-answer tape is required across arms")
                mapping = {label: digit for digit, label in binding_from_support(task["visible_support"]).items()}
                correct = row["action"] == truth["label"]
                if (row["receipt"] != {"correct": correct, "verified_target": mapping[truth["label"]]}
                        or row["step"] != step or row["release_clock"] != step + 1 + DELAY):
                    raise ValueError("first answer or delayed feedback was changed")
                by_domain[task["domain"]] += correct
                by_cycle[task["cycle"]][task["domain"]] += correct
            learns = [r for r in report["attempts"] if r["kind"] == "learn"]
            done = [r for r in learns if r["status"] in {"done", "recovered"}]
            chosen_steps = []
            if mode not in ("frozen-two", "verified-memory"):
                for step, row in enumerate(sub):
                    if wants_update(mode, seed, step, features(sub, step, tasks), method["policy"]):
                        if not chosen_steps or chosen_steps[-1] // 5 != step // 5:
                            chosen_steps.append(step)
                if len(chosen_steps) != 20:
                    raise ValueError("the schedule failed to allocate all update slots")
            if [r["step"] for r in done] != chosen_steps:
                raise ValueError("experiment decisions differ from the locked causal policy")
            state = report["state"]
            if state["pending"] or state["cursor"] != 100:
                raise ValueError("the trial has unfinished or unverified observations")
            history[mode] = {**by_domain, "total": sum(by_domain.values()), "blocks": by_cycle,
                             "updates_completed": len(done), "updates_charged": len(learns),
                             "updates_accepted": sum(bool((r["outcome"] or {}).get("learned_commit")) for r in done),
                             "cost": state["charged"], "measured_cost": state["measured"],
                             "wall_seconds": report["wall_seconds"], "peak_cuda_bytes": report["peak_cuda_bytes"]}
        histories[str(seed)] = history
    return histories


def analysis(histories):
    def paired(left, right, metric="total"):
        factor = 5 if metric == "dsl" else 1
        return [factor * (h[left][metric] - h[right][metric]) for h in histories.values()]

    def effect(left, right):
        score = paired(left, right)
        return {"first_pp": mean(score), "per_history_first_pp": score, "dsl_pp": mean(paired(left, right, "dsl"))}

    learned = {other: effect("learned", other) for other in ("fixed", "random", "rule")}
    fixed = learned["fixed"]
    controller = (fixed["first_pp"] >= 5 and sum(d > 0 for d in fixed["per_history_first_pp"]) >= 2
                  and fixed["dsl_pp"] >= -3 and all(x["first_pp"] > 0 for x in learned.values()))
    selected = "learned" if controller else "fixed"
    strongest = max(BASELINES, key=lambda name: sum(h[name]["total"] for h in histories.values()))
    scale = effect(selected, strongest)
    enter = (scale["first_pp"] >= 5 and sum(d > 0 for d in scale["per_history_first_pp"]) >= 2
             and scale["dsl_pp"] >= -3)
    return {"learned_contrasts": learned, "expand_controller": controller, "selected_schedule": selected,
            "strongest_cumulative_baseline": strongest, "scale_contrast": scale, "expand_500": enter,
            "histories": histories}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lock = args.study / "method.json"
    method = read(lock)
    if method["seeds"] != list(SEEDS) or method["modes"] != list(MODES):
        raise ValueError("incomplete locked experiment")
    if any(sha(Path(name).read_bytes()) != digest for name, digest in method["sources"].items()):
        raise ValueError("check out the locked scheduling method before replay")
    result = analysis(replay(args.study, method, lock))
    save_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "histories"}, sort_keys=True))


if __name__ == "__main__":
    main()
