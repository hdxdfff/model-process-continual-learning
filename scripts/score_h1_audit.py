#!/usr/bin/env python3
"""Verify completeness before opening the H1 answers and compute paired effects."""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from mpbench.h1_audit_workload import make_audit
from mpbench.h1_workload import LABELS
from scripts.seal_h1_audit import payload, sha256, verify_snapshots

ARMS = ("initial", "learned")


def require_complete(plan, public, predictions, manifest):
    keys = {}
    for record in public:
        seed = record["seed"]
        for task in record["queries"]:
            for q in plan["support_sizes"]:
                keys[seed, task["id"], q, "direct"] = {}
            keys[seed, task["id"], plan["secondary_factored_support_size"], "factored"] = {}
    cost = defaultdict(lambda: {"calls_reserved": 0, "calls_completed": 0,
                                "token_capacity_reserved": 0, "input_tokens": 0,
                                "interrupted": 0, "elapsed_us": 0})
    for row in predictions["predictions"]:
        seed, arm = row["seed"], row["arm"]
        key = seed, row["query_id"], row["q"], row["readout"]
        if arm not in ARMS or key not in keys:
            raise ValueError("unexpected blind prediction key")
        calls = 1 if row["readout"] == "direct" else 2
        upper_tokens = row["upper_tokens"]
        if row["model_calls"] != calls or not 0 < upper_tokens <= plan["maximum_prompt_tokens"] * calls:
            raise ValueError("blind reservation disagrees with its budget")
        budget = cost[seed, arm]
        budget["calls_reserved"] += calls
        budget["token_capacity_reserved"] += upper_tokens
        if row["status"] == "interrupted":
            if any(row[field] is not None for field in ("answer", "actual_tokens", "elapsed_us", "intermediate")):
                raise ValueError("interrupted reservation has a partially committed prediction")
            budget["interrupted"] += 1
            continue
        if (row["status"] != "done" or arm in keys[key] or row["answer"] not in LABELS or
                not 0 < row["actual_tokens"] <= upper_tokens or row["elapsed_us"] < 0):
            raise ValueError("missing, duplicate or invalid blind submission")
        intermediate = row["intermediate"]
        if (calls == 1 and intermediate is not None) or (calls == 2 and intermediate not in {"0", "1", "2", "3"}):
            raise ValueError("unexpected first-stage output")
        keys[key][arm] = row
        budget["calls_completed"] += calls
        budget["input_tokens"] += row["actual_tokens"]
        budget["elapsed_us"] += row["elapsed_us"]

    for pair in keys.values():
        if set(pair) != set(ARMS):
            raise ValueError("paired audit is incomplete; answers remain sealed")
        if pair["initial"]["prompt_sha256"] != pair["learned"]["prompt_sha256"]:
            raise ValueError("a paired result used nonidentical prompts")
    if len(cost) != len(plan["history_seeds"]) * len(ARMS):
        raise ValueError("audit cost ledger is incomplete")
    normal_calls = (len(plan["protocols"]) * len(plan["domains"]) * plan["queries_per_domain_and_protocol"]
                    * (len(plan["support_sizes"]) + 2))
    for budget in cost.values():
        if not budget["calls_completed"] == normal_calls or not (
            normal_calls <= budget["calls_reserved"] <= normal_calls + plan["extra_inference_reservations_per_arm"]
        ):
            raise ValueError("audit scope disagrees with the preregistered forward budget")
    frozen = {(seed, arm): ref["objects"]["adapters.safetensors"]
              for seed, data in manifest["streams"].items() for arm, ref in data["arms"].items()}
    observed = {(str(row["seed"]), row["arm"]): row["adapter_sha256"] for row in predictions["arms"]}
    if observed != frozen or len(predictions["arms"]) != len(frozen):
        raise ValueError("not all model arms were verified unchanged")
    return keys, cost


def interval(values, plan):
    rng = random.Random(plan["bootstrap_seed"])
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(plan["bootstrap_replicates"]))
    tail = (1 - plan["confidence_level"]) / 2
    return [draws[round(tail * (len(draws) - 1))], draws[round((1 - tail) * (len(draws) - 1))]]


def group_scores(keys, answers, filters):
    counters = defaultdict(lambda: {arm: {"correct": 0, "n": 0} for arm in ARMS})
    for (seed, query_id, q, readout), pair in keys.items():
        answer = answers[query_id]
        if not filters(answer, q, readout):
            continue
        for arm, row in pair.items():
            counts = counters[seed][arm]
            counts["n"] += 1
            counts["correct"] += row["answer"] == answer["label"]
    return dict(counters)


def pooled_scores(rows):
    return {arm: sum(seed[arm]["correct"] for seed in rows.values()) / sum(seed[arm]["n"] for seed in rows.values())
            for arm in ARMS}


def summarize(plan, keys, private, cost):
    answers = {row["id"]: row for row in private}
    primary_q = plan["primary_support_size"]
    direct = {
        q: group_scores(keys, answers, lambda answer, size, mode: size == q and mode == "direct")
        for q in plan["support_sizes"]
    }
    primary = direct[primary_q]
    effects = [primary[seed]["learned"]["correct"] / primary[seed]["learned"]["n"] -
               primary[seed]["initial"]["correct"] / primary[seed]["initial"]["n"] for seed in plan["history_seeds"]]
    low, high = interval(effects, plan)
    point = mean(effects)
    if point >= plan["minimum_effect"] and low > 0:
        decision = "supports_practical_h1"
    elif high < plan["minimum_effect"]:
        decision = "excludes_preregistered_practical_gain"
    else:
        decision = "inconclusive_for_preregistered_practical_gain"
    diagnostic = group_scores(keys, answers, lambda a, q, mode: mode == "factored")
    outcome = {
        "decision": decision, "primary_support": primary_q, "history_count": len(primary),
        "primary_accuracy": pooled_scores(primary), "primary_paired_difference": point,
        "primary_paired_95_percent_interval": [low, high],
        "primary_per_history": [
            {"seed": seed, "scores": primary[seed], "difference": delta}
            for seed, delta in zip(plan["history_seeds"], effects, strict=True)
        ],
        "direct_q_curve": [{"q": q, "accuracy": pooled_scores(rows)} for q, rows in direct.items()],
        "factored_diagnostic_at_q4": {
            "accuracy": pooled_scores(diagnostic),
            "intermediate_accuracy": {arm: mean(
                row[arm]["intermediate"] == str(answers[key[1]]["remainder"])
                for key, row in keys.items() if key[3] == "factored"
            ) for arm in ARMS},
        },
        "primary_domains": {
            name: pooled_scores(group_scores(keys, answers, lambda a, q, mode:
                q == primary_q and mode == "direct" and a["domain"] == name)) for name in plan["domains"]
        },
        "primary_protocols": {
            name: pooled_scores(group_scores(keys, answers, lambda a, q, mode:
                q == primary_q and mode == "direct" and a["protocol"] == name)) for name in plan["protocols"]
        },
        "measured_audit_costs": {
            arm: {field: sum(row[field] for (seed, condition), row in cost.items() if condition == arm)
                  for field in next(iter(cost.values()))}
            for arm in ARMS
        },
    }
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    study = args.study.resolve()
    root = study / "sealed-audit"
    target = args.output or study / "audit-result.json"
    if target.exists():
        raise FileExistsError(target)
    lock_bytes = (root / "method-lock.json").read_bytes()
    public_bytes = (root / "public.json").read_bytes()
    prediction_bytes = (study / "blind" / "predictions.json").read_bytes()
    lock = json.loads(lock_bytes)
    plan = lock["plan"]
    public = json.loads(public_bytes)
    predictions = json.loads(prediction_bytes)
    if any(sha256(Path(name).read_bytes()) != value for name, value in lock["sources"].items()):
        raise ValueError("local experimental code differs from the locked audit")
    if verify_snapshots(study, plan) != lock["snapshot_manifest_sha256"]:
        raise ValueError("trained states differ from the sealed study")
    identity = predictions["identity"]
    if (identity["method_lock_sha256"] != sha256(lock_bytes) or identity["public_sha256"] != sha256(public_bytes)
            or identity["snapshot_manifest_sha256"] != lock["snapshot_manifest_sha256"]
            or public["method_lock_sha256"] != sha256(lock_bytes)):
        raise ValueError("blind predictions do not bind the sealed audit inputs")
    ledger = study / "blind" / "ledger.sqlite"
    with closing(sqlite3.connect(ledger.as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        rows = [dict(row) for row in db.execute("SELECT * FROM predictions ORDER BY serial")]
        arms = [dict(row) for row in db.execute("SELECT * FROM arm_verification ORDER BY seed,arm")]
        if (rows != predictions["predictions"] or arms != predictions["arms"] or
                json.loads(db.execute("SELECT body FROM identity").fetchone()[0]) != identity):
            raise ValueError("prediction export does not match the blind inference ledger")
    manifest = json.loads((study / "snapshots" / "manifest.json").read_bytes())
    keys, cost = require_complete(plan, public["records"], predictions, manifest)

    # This is the first operation that reads the committed query answers.
    evaluator = (root / "evaluator" / "answers.json").read_bytes()
    revealed = json.loads(evaluator)
    nonce = revealed["nonce"]
    if sha256(evaluator) != public["evaluator_sha256"] or sha256(bytes.fromhex(nonce)) != public["nonce_commitment"]:
        raise ValueError("the evaluator reveal does not match the sealed commitments")
    replay_public, replay_private = make_audit(plan, nonce)
    if replay_public != public["records"] or replay_private != revealed["answers"]:
        raise ValueError("recreated audit data differs from the committed records")

    result = summarize(plan, keys, revealed["answers"], cost)
    reports = [json.loads((study / "training" / str(seed) / "report.json").read_bytes())
               for seed in plan["history_seeds"]]
    result["training_costs"] = {
        "measured": {
            field: sum(row["state"]["measured"][field] for row in reports)
            for field in reports[0]["state"]["measured"]
        },
        "charged": {
            field: sum(row["state"]["charged"][field] for row in reports)
            for field in reports[0]["state"]["charged"]
        },
        "elapsed_seconds": sum(row["elapsed_seconds"] for row in reports),
        "candidate_promotions": sum(bool(a["outcome"] and a["outcome"].get("learned_commit"))
                                    for row in reports for a in row["attempts"] if a["kind"] == "learn"),
    }
    result.update(method_lock_sha256=sha256(lock_bytes), public_sha256=sha256(public_bytes),
                  evaluator_sha256=sha256(evaluator), predictions_sha256=sha256(prediction_bytes),
                  audit_code_commit=lock["audit_code_commit"], training_commit=manifest["training_commit"],
                  prediction_count=len(keys) * len(ARMS), audit_gpu=predictions["gpu"],
                  peak_audit_cuda_allocated_bytes=predictions["peak_cuda_allocated_bytes"])
    with target.open("xb") as stream:
        stream.write(payload(result))
    names = ("decision", "primary_accuracy", "primary_paired_difference",
             "primary_paired_95_percent_interval", "prediction_count")
    print(json.dumps({name: result[name] for name in names}, sort_keys=True))


if __name__ == "__main__":
    main()
