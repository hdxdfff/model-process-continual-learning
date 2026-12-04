"""Check the registered terminal-input intervention on freshly paid training receipts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from pathlib import Path

from transformers import AutoTokenizer

from model_process.store import canonical
from scripts.audit_model_process_packed_trace import TRACE_FINAL_PLACEHOLDER, packed_batch
from scripts.model_process_cycle_workload import file_hash, put
from scripts.run_model_process_paid_lora import checked
from scripts.verify_model_process_cycle_study import read


def purchased_rows(dataset, entry, method, evidence):
    cohort = dataset / "cohorts" / str(entry["seed"])
    public = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
    arm = method["acquisition_comparison"]["private_fixed"]
    folder = dataset / "runs" / str(entry["seed"]) / arm
    seal = checked(folder / "training-seal.json", evidence["arms"][arm]["training_seal"])
    ledger = checked(folder / "ledger.json", seal["ledger.json"])
    trace = checked(folder / "trace.json", seal["trace.json"])
    events, paired = [], []
    for released in trace["releases"]:
        step, clock = released["step"], released["clock"]
        submission, item = ledger["submissions"][step], public[step]
        assert submission["step"] == step
        assert submission["release_clock"] == clock == step + 1 + method["delay"]
        raw_receipt = submission["receipt"]["verified_target"]
        packet = loads(raw_receipt)
        assert packet["id"] == submission["task_id"] == item["task"]["task_id"]
        assert packet["scope"] == item["scope"]
        events.append((step, clock, packet["id"], raw_receipt))
        paired.append((item, packet))
    assert [row[0] for row in events] == trace["purchased"]
    digest = sha256(canonical(events)).hexdigest()
    assert digest == evidence["arms"][arm]["receipt_schedule_digest"]
    assert len(events) == method["cycles"] == evidence["paired_fixed_receipts"] == 100
    return digest, paired


def intervention_geometry(tokenizer, rows, limits):
    replacement, = tokenizer.encode(TRACE_FINAL_PLACEHOLDER, add_special_tokens=False)
    assert replacement not in tokenizer.all_special_ids
    totals = Counter()
    largest = 0
    for item, packet in rows:
        exposed = packed_batch(tokenizer, item, packet, packed=True)
        hidden = packed_batch(tokenizer, item, packet, packed=True, hide_final_input=True)
        view, coordinate = exposed.coordinates[0]
        changed_input = exposed.width - exposed.keep + coordinate + 1
        assert view == 0 and exposed[1:] == hidden[1:]
        assert exposed.input_ids[view][changed_input] == exposed.targets[0] != replacement
        expected = [list(row) for row in exposed.input_ids]
        expected[view][changed_input] = replacement
        assert expected == hidden.input_ids
        largest = max(largest, exposed.width)
        totals.update({
            "purchased_receipts": 1,
            "changed_input_tokens": 1,
            "supervised_tokens_per_arm": len(exposed.targets),
            "padded_positions_per_arm": len(exposed.input_ids) * exposed.width,
            "projected_positions_per_arm": len(exposed.input_ids) * exposed.keep,
        })
    assert largest <= limits["training_width_upper"]
    return dict(totals) | {"maximum_width": largest}


def verify(dataset, design, pilot, weights):
    registry = read(dataset / "registration.json")
    method = checked(dataset / "method.json", registry["method"])
    certificate = read(design / "completed-cpu-reference-certificate.json")
    limits = read(design / "public-gpu-geometry.json")
    plan = read(design / "prospective-comparison.json")
    cpu_id = file_hash(dataset / "registration.json")
    assert plan["cpu_reference_registration"] == limits["runtime_registration"] == certificate["runtime_registration"] == cpu_id
    assert certificate["verified"] and limits["no_private_targets_opened"]
    assert certificate["predeclared_gpu_comparison"] == file_hash(design / "prospective-comparison.json")
    pilot_registry = read(pilot / "registration.json")
    pilot_method = checked(pilot / "method.json", pilot_registry["method"])
    assert file_hash(pilot / "registration.json") == plan["gpu_engineering_registration"]
    assert pilot_method["base"] == weights.resolve().name
    assert pilot_method["packed_trace"]["arms"] == [plan["control"], plan["intervention"]]
    tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
    histories = []
    for entry, evidence, ceiling in zip(registry["cohorts"], certificate["histories"], limits["histories"], strict=True):
        assert entry["seed"] == evidence["seed"] == ceiling["seed"]
        digest, rows = purchased_rows(dataset, entry, method, evidence)
        histories.append({"seed": entry["seed"], "receipt_schedule": digest,
                          **intervention_geometry(tokenizer, rows, ceiling)})
    assert len(histories) == 3
    return {
        "training_reference": cpu_id,
        "prospective_comparison": certificate["predeclared_gpu_comparison"],
        "gpu_engineering_registration": plan["gpu_engineering_registration"],
        "tokenizer": file_hash(weights / "tokenizer.json"),
        "histories": histories,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("dataset", "design", "pilot", "weights", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    put(args.output, verify(args.dataset, args.design, args.pilot, args.weights))
