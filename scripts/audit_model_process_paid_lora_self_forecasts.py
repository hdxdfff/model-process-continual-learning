"""Replay receipt-only calibration and local release decisions on sealed Qwen traces."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import groupby
from json import loads
from math import fsum, log
from pathlib import Path

from scripts.model_process_cycle_workload import file_hash, put
from scripts.replay_model_process_paid_evidence import pick
from scripts.run_model_process_paid_lora import PACKED_ARMS, checked, run_folder
from scripts.verify_model_process_cycle_study import read


FORECASTS = ("uniform", "domain_history", "raw", "calibrated")
RELEASES = ("always", "raw", "calibrated")


class Calibration:
    """Fixed beta prior for public domain rates, and fixed shrinkage per confidence bin."""

    def __init__(self):
        self.domains = defaultdict(Counter)
        self.bins = defaultdict(Counter)

    @staticmethod
    def bin(value):
        assert 0.249999 <= value <= 1
        return min(5, max(0, int(8 * (value - 0.25))))

    def update(self, domain, confidence, correct):
        for state in (self.domains[domain], self.bins[domain, self.bin(confidence)]):
            state["total"] += 1
            state["correct"] += correct

    def forecast(self, domain, confidence):
        recent = self.domains.get(domain, {})
        public = (1 + recent.get("correct", 0)) / (4 + recent.get("total", 0))
        similar = self.bins.get((domain, self.bin(confidence)), {})
        own = (8 * public + similar.get("correct", 0)) / (8 + similar.get("total", 0))
        return {"uniform": 0.25, "domain_history": public, "raw": confidence, "calibrated": own}


def evidence(root, dataset, certificate):
    registry = read(root / "registration.json")
    method = checked(root / "method.json", registry["method"])
    earlier = checked(dataset / "registration.json", method["dataset"])
    assert registry["cohorts"] == earlier["cohorts"][:method["histories"]]
    proof = read(certificate)
    assert proof["registration"] == file_hash(root / "registration.json")
    assert proof["expected_arms"] == proof["verified_arms"] == 2 * len(registry["cohorts"])
    assert int((root / "controller-exit.txt").read_text()) == 0
    assert len(registry["cohorts"]) == 3 and tuple(method["packed_trace"]["arms"]) == PACKED_ARMS
    return registry, method, proof


def point_receipts(trace, ledger, public, delay):
    first, submissions = trace["first"], ledger["submissions"]
    assert len(first) == len(submissions) == len(public)
    paid = [index for index, row in enumerate(submissions) if row["receipt"] is not None]
    assert paid == trace["paid"] == [event["step"] for event in trace["released"]]
    events = []
    for event in trace["released"]:
        step, clock = event["step"], event["clock"]
        answer = first[step]["answer"]["digit"]
        row, item = submissions[step], public[step]["task"]
        receipt = loads(row["receipt"]["verified_target"])
        assert receipt["id"] == row["task_id"] == item["task_id"]
        assert clock == row["release_clock"] == step + delay + 1
        assert not events or clock > events[-1][0]
        events.append((clock, item["domain"], max(answer), pick(answer) == receipt["digit"]))
    return events


def forecast_history(root, dataset, entry, method, arm, readout):
    cohort = dataset / "cohorts" / str(entry["seed"])
    public = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
    panels = checked(cohort / "panel-public.json", entry["objects"]["panel-public"])["panels"]
    home = run_folder(root, entry["seed"], arm)
    seal = read(home / "training-seal.json")
    trace = checked(home / "training.json", seal["training.json"])
    ledger = checked(home / "ledger.json", seal["ledger.json"])
    guesses = checked(home / "predictions.json", readout["predictions"])
    assert guesses["training"] == file_hash(home / "training-seal.json")
    assert guesses["audit_compute"] == readout["audit_compute"]
    events = point_receipts(trace, ledger, public, method["delay"])

    live = Calibration()
    cursor = 0
    stream = []
    for step, (first, task, row) in enumerate(zip(trace["first"], public, ledger["submissions"], strict=True)):
        assert step == first["step"] == row["step"]
        assert task["task"]["task_id"] == row["task_id"]
        while cursor < len(events) and events[cursor][0] <= step:
            live.update(*events[cursor][1:])
            cursor += 1
        domain = task["task"]["domain"]
        prob = first["answer"]["digit"]
        stream.append({"step": step, "task": row["task_id"], "paid": row["receipt"] is not None,
                       "domain": domain, "digit": pick(prob), "forecast": live.forecast(domain, max(prob))})

    live = Calibration()
    cursor = 0
    release = []
    for scope, (versions, public_panel) in enumerate(zip(guesses["prefix"], panels, strict=True)):
        markers = trace["prefixes"][str(scope)]
        assert len(versions) == len(markers)
        for index, (before, after) in enumerate(zip(versions[:-1], versions[1:], strict=True)):
            settled = markers[index + 1]["settled"]
            assert settled == markers[index]["settled"] + 1 and cursor == settled - 1
            step = trace["released"][cursor]["step"]
            clock = events[cursor][0]
            assert markers[index + 1]["head"] == trace["released"][cursor]["head"]
            assert public[step]["scope"] == scope
            diffs = defaultdict(list)
            output = []
            for item, left, right in zip(public_panel, before, after, strict=True):
                assert item["scope"] == scope
                domain = item["task"]["domain"]
                a = live.forecast(domain, max(left["digit"]))
                b = live.forecast(domain, max(right["digit"]))
                for key in ("raw", "calibrated"):
                    diffs[key].append(b[key] - a[key])
                output.append({"task": item["task"]["task_id"], "before": pick(left["digit"]),
                               "after": pick(right["digit"])})
            expected = {key: fsum(values) for key, values in diffs.items()}
            release.append({"scope": scope, "step": step, "clock": clock, "checks": output,
                            "predicted_gain": expected, "accept": {k: expected[k] >= -1e-12 for k in expected}})
            # The candidate's own triggering receipt is excluded from the shared
            # calibration for the before/after comparison and expires here.
            live.update(*events[cursor][1:])
            cursor += 1
    assert cursor == len(events)
    return {"stream": stream, "release": release, "training_seal": guesses["training"],
            "sealed_predictions": readout["predictions"]}


def forecast(root, dataset, certificate):
    reg, method, proof = evidence(root, dataset, certificate)
    rows = []
    for entry, raw in zip(reg["cohorts"], proof["histories"], strict=True):
        assert entry["seed"] == raw["seed"] and raw["paired_compute"]
        row = {arm: forecast_history(root, dataset, entry, method, arm, raw["sealed"][arm]) for arm in PACKED_ARMS}
        rows.append({"seed": entry["seed"], "arms": row})
    return {"registration": proof["registration"], "sealed_input": file_hash(certificate),
            "receipt_rule": "fixed same feedback, decision only after already-due receipts",
            "uses_evaluator_files": False, "histories": rows}


def metric(pairs):
    n = len(pairs)
    correct = sum(y for _, y in pairs)
    by_probability = sorted(pairs)
    prior_negative = 0
    winning_pairs = 0.0
    for _, group in groupby(by_probability, key=lambda row: row[0]):
        group = list(group)
        positives = sum(row[1] for row in group)
        negatives = len(group) - positives
        winning_pairs += positives * (prior_negative + negatives / 2)
        prior_negative += negatives
    return {"n": n, "correct": correct, "mean_probability": fsum(q for q, _ in pairs) / n,
            "brier": fsum((q-y)**2 for q, y in pairs) / n,
            "log_loss": -fsum(log(max(1e-12, q if y else 1-q)) for q, y in pairs) / n,
            "auc": winning_pairs / (correct * (n-correct)) if 0 < correct < n else None}


def measure_history(stream, panels, plan, official):
    groups = {name: defaultdict(list) for name in FORECASTS}
    for exam, output in zip(stream, plan["stream"], strict=True):
        assert exam["task_id"] == output["task"]
        correct = output["digit"] == exam["digit"]
        partition = "paid" if output["paid"] else "unpaid"
        for name in groups:
            q = output["forecast"][name]
            for key in ("all", partition, output["domain"]):
                groups[name][key].append((q, correct))
    assert sum(y for _, y in groups["raw"]["all"]) == official["stream"]["digit"]
    assert abs(fsum((q-y)**2 for q, y in groups["raw"]["all"]) - official["stream"]["brier_error"]) < 1e-7
    releases = {name: Counter() for name in RELEASES}
    opportunity = Counter()
    for proposal in plan["release"]:
        before = after = 0
        for expected, record in zip(panels[proposal["scope"]], proposal["checks"], strict=True):
            assert expected["task_id"] == record["task"]
            before += record["before"] == expected["digit"]
            after += record["after"] == expected["digit"]
        gain = after - before
        opportunity.update({"candidates": 1, "helpful": gain > 0, "harmful": gain < 0, "flat": gain == 0,
                            "perfect_local_gain": max(gain, 0), "always_gain": gain})
        for policy in RELEASES:
            yes = policy == "always" or proposal["accept"][policy]
            releases[policy].update({"accepted": yes, "rejected": not yes,
                                     "rejected_helpful": not yes and gain > 0,
                                     "rejected_harmful": not yes and gain < 0,
                                     "local_gain": gain if yes else 0})
    return {"forecast_metrics": {name: {k: metric(pairs) for k, pairs in groups[name].items()} for name in groups},
            "release_opportunity": dict(opportunity), "release_choices": {k: dict(v) for k, v in releases.items()}}


def score(root, dataset, certificate, forecasts):
    reg, _, proof = evidence(root, dataset, certificate)
    planned = read(forecasts)
    assert planned["registration"] == proof["registration"] and planned["sealed_input"] == file_hash(certificate)
    assert not planned["uses_evaluator_files"]
    original = checked(root / "verification.json", proof["independent_frozen_score_hash"])
    histories = []
    for entry, tray, summary in zip(reg["cohorts"], planned["histories"], original["histories"], strict=True):
        assert tray["seed"] == entry["seed"] == summary["seed"]
        cohort = dataset / "cohorts" / str(entry["seed"])
        stream = checked(cohort / "evaluator.json", entry["objects"]["evaluator"])["stream"]
        panels = checked(cohort / "panel-private.json", entry["objects"]["panel-private"])["panels"]
        arms = {arm: measure_history(stream, panels, tray["arms"][arm], summary["arms"][arm]) for arm in PACKED_ARMS}
        histories.append({"seed": entry["seed"], "arms": arms})
    return {"classification": "post hoc paired diagnostics; candidate choices do not alter later replay states",
            "registration": planned["registration"], "forecast_digest": file_hash(forecasts),
            "histories": histories}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("forecast", "score"))
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--certificate", required=True, type=Path)
    p.add_argument("--forecasts", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.phase == "forecast":
        result = forecast(args.study, args.dataset, args.certificate)
    else:
        result = score(args.study, args.dataset, args.certificate, args.forecasts)
    put(args.output, result)
    print("Paid LoRA self-forecast audit", args.phase, file_hash(args.output))


if __name__ == "__main__":
    main()
