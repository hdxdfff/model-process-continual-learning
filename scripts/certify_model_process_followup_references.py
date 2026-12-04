"""Verify physical CPU references and receipt equivalence without exporting locked data."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from pathlib import Path

from model_process.store import canonical
from scripts.model_process_cycle_workload import file_hash, put
from scripts.audit_model_process_same_history_ordinary_lora import checked
from scripts.verify_model_process_cycle_study import read


def arm_records(root, seed, arm, method):
    directory = root / "runs" / str(seed) / arm
    training = directory / "training-seal.json"
    seal = read(training)
    assert set(seal) == {"initial.json", "ledger.json", "trace.json"}
    ledger, trace = [checked(directory / name, seal[name]) for name in ("ledger.json", "trace.json")]
    forecasts = read(directory / "sealed-predictions.json")
    assert forecasts["registration"] == file_hash(root / "registration.json")
    assert forecasts["train_seal"] == file_hash(training)
    assert len(ledger["submissions"]) == len(trace["first"]) == method["cycles"] * 5
    assert [segment["end"] for segment in trace["segments"]] == [250, 500]
    assert len({segment["pid"] for segment in trace["segments"]}) == 2
    for index, segment in enumerate(trace["segments"], 1):
        assert file_hash(directory / f"worker-{index}.log") == segment["log"]

    events = []
    for index, first in enumerate(trace["first"]):
        row = ledger["submissions"][index]
        assert row["step"] == index
        if row["receipt"] is not None:
            clock = row["release_clock"]
            receipt = loads(row["receipt"]["verified_target"])
            assert receipt["id"] == row["task_id"]
            assert clock == index + 1 + method["delay"]
            events.append((index, clock, row["task_id"], row["receipt"]["verified_target"]))
    assert [x[0] for x in events] == trace["purchased"]
    assert [(x[0], x[1]) for x in events] == [(x["step"], x["clock"]) for x in trace["releases"]]
    spent = Counter()
    for entry in ledger["attempts"]:
        assert entry["status"] == "done"
        spent.update(entry["actual"])
    assert spent["predict"] == len(trace["first"])
    assert spent["purchases"] == len(events) == spent["receipt_calls"]
    return events, {
        "training_seal": file_hash(training), "prediction_seal": file_hash(directory / "sealed-predictions.json"),
        "resource_usage": dict(spent), "cold_recovery": 1,
        "receipt_schedule_digest": sha256(canonical(events)).hexdigest(),
    }


def certify(root, inputs, prospective):
    registration = read(root / "registration.json")
    method = checked(root / "method.json", registration["method"])
    sealed_scores = read(root / "verification.json")
    planned = read(prospective)
    workload = read(inputs)
    register = file_hash(root / "registration.json")
    assert int((root / "controller-exit.txt").read_text()) == 0
    assert sealed_scores["verified"] and sealed_scores["registration"] == planned["cpu_reference_registration"] == register
    assert workload["verified"] and workload["registration_sha256"] == planned["input"]
    assert workload["registration_sha256"] == method["blind_input"]["original_registration_sha256"]
    assert len(sealed_scores["histories"]) == len(registration["cohorts"]) == 3
    assert method["cycles"] == 100 and method["pass_count"] == 18 and method["panel_n"] == 24
    fixed = (method["acquisition_comparison"]["private_fixed"], method["acquisition_comparison"]["retrieval_fixed"])
    assert len(method["policy"]) == 4 and all(arm in method["policy"] for arm in fixed)
    histories = []
    for entry, verified in zip(registration["cohorts"], sealed_scores["histories"], strict=True):
        seed = entry["seed"]
        assert seed == verified["seed"] and set(verified["arms"]) == set(method["policy"])
        cells = {name: arm_records(root, seed, name, method) for name in method["policy"]}
        shared = cells[fixed[0]][0]
        assert shared == cells[fixed[1]][0] and len(shared) == 100
        histories.append({"seed": seed, "paired_fixed_receipts": len(shared), "arms": {
            name: counts for name, (_, counts) in cells.items()
        }})
    return {"verified": True, "runtime_registration": register,
            "sealed_reference_verdict": file_hash(root / "verification.json"),
            "fresh_controlled_workload": planned["input"], "predeclared_gpu_comparison": file_hash(prospective),
            "experiment_cases_and_labels_exported": False, "histories": histories}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--input-proof", required=True, type=Path)
    p.add_argument("--prospective", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    put(args.output, certify(args.study, args.input_proof, args.prospective))
    print("Fresh CPU reference certificate", file_hash(args.output))
