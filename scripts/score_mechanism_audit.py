#!/usr/bin/env python3
"""Validate complete blind evidence before reading the sealed evaluator answers."""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from model_process.store import canonical
from mpbench.mechanism_audit_workload import make_heldout
from mpbench.mechanism_workload import DIGITS, LABELS, binding_from_support
from scripts.predict_mechanism_audit import checked_inputs
from scripts.seal_h1_audit import payload, sha256
from scripts.seal_mechanism_audit import ARMS


def verify_export(db_path, export, identity):
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        stored = db.execute("SELECT body FROM identity WHERE id=1").fetchone()[0]
        if stored != canonical(identity) or export["identity"] != identity:
            raise ValueError("blind export identity disagrees with the sealed files")
        for key, query in (("arms", "SELECT * FROM arm_verification ORDER BY seed,arm"),
                           ("predictions", "SELECT * FROM predictions ORDER BY serial")):
            if export[key] != [dict(row) for row in db.execute(query)]:
                raise ValueError("blind export differs from its immutable first submissions")


def require_complete(plan, public, export, streams):
    cases, expected = {}, {}
    for record in public:
        mapping = binding_from_support(record["support"])
        for query in record["queries"]:
            query_id = query["id"]
            if query_id in cases:
                raise ValueError("duplicate query identifier")
            cases[query_id] = (record["seed"], mapping)
            for q in plan["support_sizes"]:
                expected[query_id, q, "direct"] = {}
            expected[query_id, 4, "factored"] = {}
    if set(seed for seed, _ in cases.values()) != set(plan["history_seeds"]):
        raise ValueError("unexpected history in public workload")
    costs = defaultdict(lambda: {name: 0 for name in
                        ("calls_reserved", "calls_completed", "tokens_reserved", "input_tokens",
                         "interrupted_reservations", "elapsed_us")})
    for row in export["predictions"]:
        arm, key = row["arm"], (row["query_id"], row["q"], row["readout"])
        if arm not in ARMS or key not in expected:
            raise ValueError("unexpected prediction key")
        seed, mapping = cases[key[0]]
        calls = 1 if row["readout"] == "direct" else 2
        upper = row["upper_tokens"]
        if row["seed"] != seed or row["model_calls"] != calls or not 0 < upper <= calls * plan["maximum_prompt_tokens"]:
            raise ValueError("invalid audit reservation")
        cost = costs[seed, arm]
        cost["calls_reserved"] += calls
        cost["tokens_reserved"] += upper
        if row["status"] == "interrupted":
            if any(row[field] is not None for field in ("answer", "intermediate", "actual_tokens", "elapsed_us")):
                raise ValueError("interrupted reservation contains an answer")
            cost["interrupted_reservations"] += 1
            continue
        if (row["status"] != "done" or arm in expected[key] or row["answer"] not in LABELS or
                not 0 < row["actual_tokens"] <= upper or row["elapsed_us"] < 0):
            raise ValueError("invalid or duplicate first submission")
        if calls == 1:
            if row["intermediate"] is not None:
                raise ValueError("direct readout contains a factored answer")
        else:
            digit, cue = json.loads(row["intermediate"])
            if digit not in DIGITS or cue not in LABELS or row["answer"] != mapping[digit]:
                raise ValueError("factored readout disagrees with the public compiler")
        expected[key][arm] = row
        cost["calls_completed"] += calls
        cost["input_tokens"] += row["actual_tokens"]
        cost["elapsed_us"] += row["elapsed_us"]
    for completed in expected.values():
        if set(completed) != set(ARMS) or len({r["prompt_sha256"] for r in completed.values()}) != 1:
            raise ValueError("incomplete or unmatched predictions; answers remain sealed")
    planned = (len(plan["domains"]) * len(plan["protocols"]) * plan["queries_per_domain_and_protocol"]
               * (len(plan["support_sizes"]) + 2))
    for seed in plan["history_seeds"]:
        for arm in ARMS:
            cost = costs[seed, arm]
            if cost["calls_completed"] != planned or not (
                planned <= cost["calls_reserved"] <= planned + plan["extra_inference_reservations_per_arm"]
            ):
                raise ValueError("audit footprint disagrees with the preregistered budget")
    frozen = {(int(seed), arm): ref["objects"]["adapters.safetensors"]
              for seed, stream in streams.items() for arm, ref in stream["arms"].items()}
    observed = {(row["seed"], row["arm"]): row["adapter_sha256"] for row in export["arms"]}
    if observed != frozen or len(export["arms"]) != len(frozen):
        raise ValueError("the complete cohort must retain its frozen adapter digests")
    return expected, {str(seed): {arm: costs[seed, arm] for arm in ARMS} for seed in plan["history_seeds"]}


def interval(values, plan):
    rng = random.Random(plan["bootstrap_seed"])
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(plan["bootstrap_draws"]))
    tail = (1 - plan["confidence"]) / 2
    return [samples[round(p * (len(samples) - 1))] for p in (tail, 1 - tail)]


def readout_scores(plan, predictions, truth, *, readout="factored", q=4, binding=False, domain=None, protocol=None):
    counts = {seed: {arm: {"correct": 0, "n": 0} for arm in ARMS} for seed in plan["history_seeds"]}
    for (query_id, size, mode), pair in predictions.items():
        answer = truth[query_id]
        if (readout != mode or q != size or (domain is not None and domain != answer["domain"]) or
                (protocol is not None and protocol != answer["protocol"])):
            continue
        for arm, row in pair.items():
            values = counts[answer["seed"]][arm]
            correct = (json.loads(row["intermediate"])[1] == answer["binding_label"] if binding
                       else row["answer"] == answer["label"])
            values["correct"] += correct
            values["n"] += 1
    pool = {arm: {field: sum(row[arm][field] for row in counts.values()) for field in ("correct", "n")}
            for arm in ARMS}
    contrasts = {}
    for a, b in (("canonical-value", "initial"), ("native-label", "initial"), ("canonical-value", "native-label")):
        paired = [100 * (row[a]["correct"] / row[a]["n"] - row[b]["correct"] / row[b]["n"])
                  for row in counts.values()]
        contrasts[f"{a}_minus_{b}"] = {"mean_pp": mean(paired), "interval_pp": interval(paired, plan),
                                      "paired_pp": paired}
    return {"pooled": pool, "by_history": {str(key): value for key, value in counts.items()}, "contrasts": contrasts}


def summarize(plan, predictions, answers):
    truth = {row["id"]: row for row in answers}
    primary = readout_scores(plan, predictions, truth)
    effect = primary["contrasts"]["canonical-value_minus_initial"]
    lower, upper = effect["interval_pp"]
    minimum = plan["minimum_gain_pp"]
    return {
        "primary": primary,
        "decision": {"h2_entry": effect["mean_pp"] >= minimum and lower > 0,
                     "excludes_practical_gain": upper < minimum, "minimum_gain_pp": minimum},
        "direct": {str(q): readout_scores(plan, predictions, truth, readout="direct", q=q)
                   for q in plan["support_sizes"]},
        "independent_binding_probe": readout_scores(plan, predictions, truth, binding=True),
        "primary_by_domain": {domain: readout_scores(plan, predictions, truth, domain=domain)
                              for domain in plan["domains"]},
        "primary_by_protocol": {p: readout_scores(plan, predictions, truth, protocol=p) for p in plan["protocols"]},
    }


def training_cost(study, plan, streams):
    reports = {}
    for seed in plan["history_seeds"]:
        reports[str(seed)] = {}
        for arm in plan["training_conditions"]:
            blob = (study / "training" / str(seed) / arm / "report.json").read_bytes()
            if sha256(blob) != streams[str(seed)]["training_reports_sha256"][arm]:
                raise ValueError("training report differs from its frozen snapshot")
            data = json.loads(blob)
            events = [i for i in data["attempts"] if i["kind"] == "learn"]
            reports[str(seed)][arm] = {"history_first_correct": data["first_correct"], "history_tasks": data["n"],
                                       "update_attempts": len(events),
                                       "promoted": sum(bool((i["outcome"] or {}).get("learned_commit")) for i in events),
                                       "measured": data["state"]["measured"], "charged": data["state"]["charged"]}
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.study
    seal = root / "sealed-audit"
    public_file = seal / "public.json"
    plan, records, streams, identity = checked_inputs(seal / "method-lock.json", public_file, root / "snapshots")
    blind = root / "blind"
    source = (blind / "predictions.json").read_bytes()
    export = json.loads(source)
    verify_export(blind / "ledger.sqlite", export, identity)
    predictions, cost = require_complete(plan, records, export, streams)
    observed_training = training_cost(root, plan, streams)
    public = json.loads(public_file.read_bytes())
    # The evaluator path is accessed only after the entire blinded cohort passes validation.
    private = (seal / "evaluator" / "answers.json").read_bytes()
    if sha256(private) != public["evaluator_sha256"]:
        raise ValueError("evaluator bytes differ from the blind commitment")
    evaluator = json.loads(private)
    nonce = evaluator["nonce"]
    if sha256(bytes.fromhex(nonce)) != public["nonce_commitment"]:
        raise ValueError("audit nonce differs from its blind commitment")
    replay, answers = make_heldout(plan, nonce)
    if payload(replay) != payload(records) or payload({"nonce": nonce, "answers": answers}) != private:
        raise ValueError("sealed workload fails deterministic reconstruction")
    result = summarize(plan, predictions, answers)
    result.update(schema="mechanism-audit-result-v1", identity=identity, plan=plan, blind_sha256=sha256(source),
                  evaluator_sha256=sha256(private), histories=len(plan["history_seeds"]), queries=len(answers),
                  cost=cost, training=observed_training)
    with args.output.open("xb") as stream:
        stream.write(payload(result))
    print(json.dumps({"primary": result["primary"]["pooled"],
                      "effect": result["primary"]["contrasts"]["canonical-value_minus_initial"],
                      "decision": result["decision"]}, sort_keys=True))


if __name__ == "__main__":
    main()
