"""Diagnose sealed packed LoRA forecasts with the binding visible at each checkpoint."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter, defaultdict
from functools import cache
from json import loads
from pathlib import Path

from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import PERMUTATIONS, compose, mapping
from scripts.replay_model_process_paid_evidence import pick
from scripts.run_model_process_paid_lora import PACKED_ARMS, checked, inputs, run_folder
from scripts.verify_model_process_cycle_study import read


VIEWS = ("stream", "transfer", "old_before", "old_after")
POLICIES = ("native_code", "numeric_with_due_binding", "perfect_binding", "perfect_numeric_with_due_binding")


@cache
def binding(observations):
    observed = dict(observations)
    compatible = tuple(rule for rule in PERMUTATIONS if all(rule[digit] == code for digit, code in observations))
    assert compatible
    return mapping(observed), compatible


def snapshots(trace, ledger, scopes, delay):
    """Retain the released mapping after each authentic event, including the empty start."""
    events = trace["released"]
    assert trace["paid"] == [event["step"] for event in events]
    assert trace["paid"] == [i for i, row in enumerate(ledger["submissions"]) if row["receipt"] is not None]
    known = [{} for _ in range(scopes)]
    current = [()] * scopes
    states = [tuple(current)]
    clocks = []
    for event in events:
        step, clock = event["step"], event["clock"]
        submission = ledger["submissions"][step]
        receipt = loads(submission["receipt"]["verified_target"])
        assert submission["step"] == step and receipt["id"] == submission["task_id"]
        assert submission["release_clock"] == clock == step + 1 + delay
        assert not clocks or clock > clocks[-1]
        scope, digit, code = receipt["scope"], receipt["digit"], receipt["label"]
        assert 0 <= scope < scopes and 0 <= digit < 4 and 0 <= code < 4
        assert known[scope].setdefault(digit, code) == code
        current[scope] = tuple(sorted(known[scope].items()))
        binding(current[scope])
        states.append(tuple(current))
        clocks.append(clock)
    return clocks, states


def decisions(answer, target, observations):
    decoder, compatible = binding(observations)
    digit, code = target["digit"], LABELS.index(target["label"])
    assert any(rule[digit] == code for rule in compatible)
    numeric = answer["digit"]
    native_code = pick(answer["code"]) == code
    native_digit = pick(numeric) == digit
    return {
        "n": 1, "native_code": native_code, "native_digit": native_digit,
        "numeric_with_due_binding": pick(compose(numeric, decoder)) == code,
        "perfect_binding": native_digit,
        "perfect_numeric_with_due_binding": compatible[0][digit] == code,
        "digit_and_code_correct": native_digit and native_code,
        "correct_digit_wrong_code": native_digit and not native_code,
        "wrong_digit_correct_code": not native_digit and native_code,
        "both_wrong": not native_digit and not native_code,
        "true_digit_binding_identified": max(decoder[digit]) == 1,
    }


def audit_rows(records):
    totals, by_remaining = Counter(), defaultdict(Counter)
    for answer, target, state in records:
        observations = state[target["scope"]]
        row = decisions(answer, target, observations)
        totals.update(row)
        _, compatible = binding(observations)
        by_remaining[str(len(compatible))].update(row)
    return {"all": dict(totals), "by_compatible_bindings": {key: dict(v) for key, v in by_remaining.items()}}


def perfect_numeric_gate(truth, observations, gate):
    """Integrate the gate over compatible permutations shared by all items in a panel."""
    _, compatible = binding(observations)
    remaining = len(compatible)
    choice = compatible[0]
    by_digit = Counter(row["digit"] for row in truth)
    scores = [sum(count for digit, count in by_digit.items() if rule[digit] == choice[digit])
              for rule in compatible]
    return {"hitting_rules": sum(score >= gate for score in scores), "compatible_rules": remaining,
            "correct_over_rules": sum(scores)}


def panels(trace, predictions, targets, states, clocks, method, official):
    counts = Counter()
    by_prefix = defaultdict(Counter)
    scope_reports = []
    gate = method["pass_count"]
    for scope, (versions, truth, reference) in enumerate(zip(predictions, targets, official, strict=True)):
        points = trace["prefixes"][str(scope)]
        start = scope * method["scope_length"]
        stop = start + method["scope_length"]
        first, last = (bisect_right(clocks, moment) for moment in (start, stop))
        assert [row["settled"] for row in points] == list(range(first, last + 1))
        assert points[0]["head"] == trace["first"][start]["head"]
        assert [row["head"] for row in points[1:]] == [row["head"] for row in trace["released"][first:last]]
        assert all(row["scope"] == scope for row in truth) and len(truth) == method["panel_n"]
        curves = {name: [] for name in POLICIES}
        oracle = []
        for i, (answers, point) in enumerate(zip(versions, points, strict=True)):
            state = states[point["settled"]]
            scored = audit_rows(zip(answers, truth, [state] * len(truth), strict=True))
            by_prefix[str(i)].update(scored["all"])
            for name in POLICIES:
                curves[name].append(scored["all"][name])
            oracle.append(perfect_numeric_gate(truth, state[scope], gate))
        assert reference["scope"] == scope and curves["native_code"] == reference["count"]
        counts.update({"protocols": 1, "native_final": curves["native_code"][-1],
                       "numeric_final": curves["perfect_binding"][-1],
                       "remaining_permutation_unique": oracle[-1]["compatible_rules"] == 1})
        for name, series in curves.items():
            counts[f"{name}_ever"] += max(series) >= gate
            counts[f"{name}_terminal"] += series[-1] >= gate
        scope_reports.append({"scope": scope, "curves": curves, "perfect_numeric_conditional_gate": oracle})
    return {"counts": dict(counts), "by_prefix": {key: dict(v) for key, v in by_prefix.items()},
            "protocols": scope_reports}


def read_history(root, dataset, entry, method, arm, official, input_record):
    cohort = dataset / "cohorts" / str(entry["seed"])
    folder = run_folder(root, entry["seed"], arm)
    seal = read(folder / "training-seal.json")
    trace = checked(folder / "training.json", seal["training.json"])
    ledger = checked(folder / "ledger.json", seal["ledger.json"])
    forecast = checked(folder / "predictions.json", input_record["predictions"])
    assert forecast["training"] == file_hash(folder / "training-seal.json")
    assert forecast["audit_compute"] == input_record["audit_compute"]
    stream = checked(cohort / "evaluator.json", entry["objects"]["evaluator"])["stream"]
    test = checked(cohort / "audit-private.json", entry["objects"]["audit-private"])["audit"]
    truth_panels = checked(cohort / "panel-private.json", entry["objects"]["panel-private"])["panels"]
    clocks, states = snapshots(trace, ledger, len(truth_panels), method["delay"])
    midpoint = len(stream) // 2
    old_in = [row for row in test if row["scope"] < len(truth_panels) // 2]
    post = list(zip(forecast["terminal"], test, strict=True))
    records = []
    for step, (first, gold, submission) in enumerate(zip(trace["first"], stream, ledger["submissions"], strict=True)):
        assert first["step"] == step == submission["step"] and gold["task_id"] == submission["task_id"]
        assert submission["action"] == LABELS[pick(first["answer"]["code"])]
        records.append((first["answer"], gold, states[bisect_right(clocks, step)]))
    middle = states[bisect_right(clocks, midpoint)]
    views = {
        "stream": audit_rows(records),
        "transfer": audit_rows((row, gold, states[-1]) for row, gold in post if gold["lane"] == "transfer"),
        "old_before": audit_rows((row, gold, middle) for row, gold in zip(forecast["old_before"], old_in, strict=True)),
        "old_after": audit_rows((row, gold, states[-1]) for row, gold in post if gold["scope"] < len(truth_panels) // 2),
    }
    for name, result in views.items():
        result = result["all"]
        expected = official[name]
        assert (result["n"], result["native_code"], result["native_digit"]) == (expected["n"], expected["code"], expected["digit"])
    views["panels"] = panels(trace, forecast["prefix"], truth_panels, states, clocks, method, official["threshold"])
    return views


def diagnose(root, dataset, seal_path):
    method, registration = inputs(root, dataset)
    official = read(root / "verification.json")
    verified = read(seal_path)
    register_id = file_hash(root / "registration.json")
    proof = file_hash(root / "verification.json")
    assert int((root / "controller-exit.txt").read_text()) == 0
    assert official["verified"] and official["matched_tensor_shapes"] and not official["engineering"]
    assert official["registration"] == verified["registration"] == register_id
    assert verified["independent_frozen_score_hash"] == proof
    assert verified["expected_arms"] == verified["verified_arms"] == 2 * len(registration["cohorts"])
    histories = []
    for entry, scores, raw in zip(registration["cohorts"], official["histories"], verified["histories"], strict=True):
        assert entry["seed"] == scores["seed"] == raw["seed"] and raw["paired_compute"]
        arms = {arm: read_history(root, dataset, entry, method, arm, scores["arms"][arm], raw["sealed"][arm])
                for arm in PACKED_ARMS}
        histories.append({"seed": entry["seed"], "arms": arms})
    totals = {}
    for arm in PACKED_ARMS:
        rows = [history["arms"][arm] for history in histories]
        totals[arm] = {
            name: dict(sum((Counter(row[name]["all"]) for row in rows), Counter())) for name in VIEWS
        }
        keys = rows[0]["panels"]["counts"]
        totals[arm]["panels"] = {key: sum(row["panels"]["counts"][key] for row in rows) for key in keys}
        totals[arm]["by_prefix"] = {key: dict(sum((Counter(row["panels"]["by_prefix"][key]) for row in rows), Counter()))
                                    for key in rows[0]["panels"]["by_prefix"]}
    return {"classification": "post hoc audit, neither an evaluated policy nor model self-assessment",
            "registration": register_id, "score": proof, "input_readout_certificate": file_hash(seal_path),
            "decoder": "Only earlier paid due receipts; uniform compatible permutations; perfect numeric supplies the scored residue",
            "gate": [method["pass_count"], method["panel_n"]], "histories": histories, "totals": totals}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--readout-proof", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    put(args.output, diagnose(args.root, args.dataset, args.readout_proof))
    print("Matched supervision bottleneck audit:", file_hash(args.output))


if __name__ == "__main__":
    main()
