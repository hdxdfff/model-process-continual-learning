"""Recompute the registered hidden-input effect from sealed integer counts."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from json import dumps, loads
from math import isclose
from pathlib import Path


HEADS = ("digit", "code")
GROUPS = ("stream", "transfer", "old_change")
PRIMARY = "independent held transfer digit accuracy, per paired history"


def read(path):
    return loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rate(arm, group, head):
    if group == "old_change":
        before, after = arm["old_before"], arm["old_after"]
        assert before["n"] == after["n"]
        return Fraction(after[head] - before[head], before["n"])
    counts = arm[group]
    return Fraction(counts[head], counts["n"])


def paired_endpoints(scored, control, intervention):
    """Retain the frozen result and count all exact whole-history sign flips."""
    frozen = scored["paired"][f"{intervention}/vs/{control}"]
    histories = scored["histories"]
    assert len({row["seed"] for row in histories}) == len(histories) == 3
    endpoint_results = {}
    for group in GROUPS:
        for head in HEADS:
            key = f"{group}/{head}"
            rows = []
            for history in histories:
                baseline, masked = (history["arms"][arm] for arm in (control, intervention))
                difference = rate(masked, group, head) - rate(baseline, group, head)
                rows.append({"seed": history["seed"], "difference": str(difference)})
            changes = [Fraction(row["difference"]) for row in rows]
            reported = frozen[key]
            assert all(isclose(float(value), expected, rel_tol=0.0, abs_tol=1e-12)
                       for value, expected in zip(changes, reported["per_history"], strict=True))
            total = sum(changes)
            assert isclose(float(total / len(changes)), reported["diff"], rel_tol=0.0, abs_tol=5.001e-9)
            draws = tuple(product((-1, 1), repeat=len(changes)))
            tails = sum(abs(sum(sign * change for sign, change in zip(draw, changes, strict=True))) >= abs(total)
                        for draw in draws)
            endpoint_results[key] = {"official": reported, "by_history": rows,
                                     "exact_two_sided_sign_flip_p": tails / len(draws)}
    return endpoint_results


def arm_totals(scored, arms):
    result = {}
    for arm in arms:
        totals = {group: Counter() for group in ("stream", "transfer", "old_before", "old_after")}
        resources = {name: Counter() for name in ("prior", "stream", "audit")}
        hits = first_checkpoint_cost = scopes = 0
        for history in scored["histories"]:
            row = history["arms"][arm]
            for group, counts in totals.items():
                counts.update({label: row[group][label] for label in ("n", *HEADS)})
            for category, ledger in resources.items():
                ledger.update(row["resources"][category])
            assert len(row["threshold"]) == 20
            for threshold in row["threshold"]:
                hits += threshold["hit"]
                first_checkpoint_cost += threshold["first"]
                scopes += 1
        result[arm] = {"answers": {group: dict(values) for group, values in totals.items()},
                       "resources": {category: dict(ledger) for category, ledger in resources.items()},
                       "attainment": {"hit": hits, "scopes": scopes,
                                      "registered_total_first_checkpoint_cost": first_checkpoint_cost}}
    return result


def analyze(study, design, pilot):
    assert int((study / "controller-exit.txt").read_text()) == 0
    registration_path = study / "registration.json"
    registration = read(registration_path)
    method_path = study / "method.json"
    assert digest(method_path) == registration["method"]
    method = read(method_path)
    binding = read(study / "prospective-binding.json")
    plan_path = design / "prospective-comparison.json"
    plan = read(plan_path)
    assert binding["predeclared_analysis"] == digest(plan_path)
    assert binding["cpu_certificate"] == digest(design / "completed-cpu-reference-certificate.json")
    assert digest(registration_path) == binding["registration"]
    assert plan["primary_mechanism_endpoint"] == PRIMARY
    control, intervention = arms = (plan["control"], plan["intervention"])
    assert method["packed_trace"]["arms"] == list(arms)
    assert [method["pass_count"], method["panel_n"]] == plan["original_goal_gates"]["attainment"]
    assert method["dataset"] == plan["cpu_reference_registration"]
    assert method["pilot"] == plan["gpu_engineering_registration"] == digest(pilot / "registration.json")
    pilot_path = pilot / "verification.json"
    pilot_score = read(pilot_path)
    assert pilot_score["verified"] and pilot_score["engineering"] and pilot_score["matched_tensor_shapes"]
    assert pilot_score["registration"] == method["pilot"]
    assert binding["engineering_verification"] == digest(pilot_path)
    assert method["cycles"] == 100 and method["histories"] == 3 and not method["engineering"]

    scored_path = study / "verification.json"
    scored = read(scored_path)
    assert scored["verified"] and scored["matched_tensor_shapes"] and not scored["engineering"]
    assert scored["registration"] == binding["registration"] and scored["dataset"] == method["dataset"]
    seeds = [entry["seed"] for entry in registration["cohorts"]]
    assert seeds == [history["seed"] for history in scored["histories"]]
    exit_log = (study / "branch-exits.log").read_text().splitlines()
    records = {(phase, int(seed), arm): int(status) for phase, seed, arm, status in
               (line.split() for line in exit_log)}
    assert records == dict.fromkeys(product(("run", "audit"), seeds, arms), 0)
    assert len(exit_log) == len(records)
    endpoints = paired_endpoints(scored, control, intervention)
    totals = arm_totals(scored, arms)
    assert totals[control]["resources"] == totals[intervention]["resources"]
    per_arm = totals[control]["resources"]
    assert per_arm["stream"]["purchases"] == 300
    assert per_arm["stream"]["first_answers"] == 1500
    return {
        "registration": binding["registration"],
        "prospective_analysis": binding["predeclared_analysis"],
        "registered_verification": digest(scored_path),
        "primary_endpoint": "transfer/digit",
        "frozen_estimates_and_exact_sign_flips": endpoints,
        "arm_totals": totals,
        "original_goal_gates": plan["original_goal_gates"],
        "acquisition_design": "Same preregistered fixed paid receipt tape in the two arms.",
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("study", "design", "pilot", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args.study, args.design, args.pilot)
    with args.output.open("x") as stream:
        stream.write(dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(digest(args.output), result["frozen_estimates_and_exact_sign_flips"]["transfer/digit"])
