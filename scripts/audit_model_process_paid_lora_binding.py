"""Separate numeric prediction and protocol binding in sealed paid LoRA traces."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from json import loads
from pathlib import Path

from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import compose, mapping
from scripts.replay_model_process_paid_evidence import pick
from scripts.verify_model_process_cycle_study import read


def checked(path, digest):
    assert file_hash(path) == digest
    return read(path)


def reveal(event, submissions, known):
    step = event["step"]
    row = submissions[step]
    receipt = loads(row["receipt"]["verified_target"])
    assert step == row["step"] and receipt["id"] == row["task_id"]
    assert row["release_clock"] <= event["clock"]
    prior = known[receipt["scope"]].setdefault(receipt["digit"], receipt["label"])
    assert prior == receipt["label"]


def add(result, answer, target, known):
    digit = target["digit"]
    code = LABELS.index(target["label"])
    numeric = answer["digit"]
    decoder = mapping(known[target["scope"]])
    truth = [int(i == digit) for i in range(4)]
    result.update({
        "n": 1,
        "native_code": pick(answer["code"]) == code,
        "native_digit": pick(numeric) == digit,
        "numeric_with_due_binding": pick(compose(numeric, decoder)) == code,
        "true_digit_with_due_binding": pick(compose(truth, decoder)) == code,
        "mapping_known_for_true_digit": max(decoder[digit]) == 1.0,
    })


def compare(root, dataset):
    registration = read(root / "registration.json")
    method = checked(root / "method.json", registration["method"])
    proof = read(root / "verification.json")
    assert proof["verified"] and proof["registration"] == file_hash(root / "registration.json")
    original = checked(dataset / "registration.json", method["dataset"])
    assert registration["cohorts"] == original["cohorts"][:method["histories"]]
    rows = []
    for entry, validated in zip(registration["cohorts"], proof["histories"], strict=True):
        seed = entry["seed"]
        assert validated["seed"] == seed
        cohort = dataset / "cohorts" / str(seed)
        run = root / "runs" / str(seed)
        seal = read(run / "training-seal.json")
        trace = checked(run / "training.json", seal["training.json"])
        ledger = checked(run / "ledger.json", seal["ledger.json"])
        tests = read(run / "predictions.json")
        assert tests["training"] == file_hash(run / "training-seal.json")
        labels = checked(cohort / "evaluator.json", entry["objects"]["evaluator"])["stream"]
        held = checked(cohort / "audit-private.json", entry["objects"]["audit-private"])["audit"]
        stream, transfer = Counter(), Counter()
        # Move one chronological event at a time without consuming the next
        # event's information ahead of its recorded clock.
        event_pos = 0
        events = trace["released"]
        known = defaultdict(dict)
        for i, (first, target) in enumerate(zip(trace["first"], labels, strict=True)):
            assert i == first["step"] and target["task_id"] == ledger["submissions"][i]["task_id"]
            while event_pos < len(events) and events[event_pos]["clock"] <= i:
                reveal(events[event_pos], ledger["submissions"], known)
                event_pos += 1
            add(stream, first["answer"], target, known)
        for event in events[event_pos:]:
            reveal(event, ledger["submissions"], known)
        for answer, target in zip(tests["terminal"], held, strict=True):
            if target["lane"] == "transfer":
                add(transfer, answer, target, known)
        for observed, expected in ((stream, validated["stream"]), (transfer, validated["transfer"])):
            assert observed["native_code"] == expected["code"] and observed["native_digit"] == expected["digit"]
        rows.append({"seed": seed, "stream": dict(stream), "transfer": dict(transfer)})
    return {"classification": "sealed-trajectory diagnostic", "registration": proof["registration"],
            "time_rule": "consume only actual paid releases with clock at most the first-answer index",
            "histories": rows,
            "totals": {key: dict(sum((Counter(row[key]) for row in rows), Counter()))
                       for key in ("stream", "transfer")}}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    put(args.output, compare(args.root, args.dataset))
