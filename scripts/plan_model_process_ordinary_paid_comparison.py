"""Bind an unchanged ordinary Online LoRA run to the formal experiment's public workload."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

from model_process.store import canonical
from scripts.audit_model_process_packed_trace import padded_width, prompt_ids
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_paid_binding import acquire
from scripts.model_process_paid_rehearsal import training_cost
from scripts.run_model_process_paid_lora import (
    MODE, PACKED_ARMS, checked, inputs, run_folder, training_segment_stops,
)
from scripts.run_model_process_paid_neural_retrieval import open_tokenizer
from scripts.verify_model_process_cycle_study import read


def canonical_digest(value):
    return sha256(canonical(value)).hexdigest()


def ordinary_schedule(rows, policy, scope_length, tokenizer):
    selected = []
    accounting = Counter()
    counts = Counter()
    for index, item in enumerate(rows):
        scope = index // scope_length
        if acquire(policy, index, item["scope"], counts[scope], selected, {}):
            selected.append(index)
            counts[scope] += 1
            lengths = list(map(len, prompt_ids(tokenizer, item)))
            accounting.update(training_cost(lengths, padded_width(lengths)))
    return selected, accounting


def history(args, method, entry, public, tokenizer):
    seed = entry["seed"]
    assert public["seed"] == seed
    cohort = args.dataset / "cohorts" / str(seed)
    rows = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
    selected, planned = ordinary_schedule(rows, method["receipt_rule"], method["scope_length"], tokenizer)
    assert len(rows) == method["budget"]["first_answers"] == 500
    assert len(selected) == method["budget"]["purchases"] == method["cycles"] == 100
    comparators = {}
    clock = None
    warm = None
    for arm in PACKED_ARMS:
        run = run_folder(args.study, seed, arm)
        seal = read(run / "training-seal.json")
        trace = checked(run / "training.json", seal["training.json"])
        warmup = checked(run / "warmup.json", seal["warmup.json"])
        assert trace["paid"] == [row["step"] for row in trace["released"]] == selected
        observed_clock = [row["clock"] for row in trace["released"]]
        assert observed_clock == [index + method["delay"] + 1 for index in selected]
        if clock is None:
            clock, warm = observed_clock, warmup["final"]
        assert observed_clock == clock and warm == warmup["final"]
        spent = trace["segments"][-1]["spent"]
        comparators[arm] = {
            "training_seal": file_hash(run / "training-seal.json"),
            "backward_padded": spent["backward_padded"],
            "projected_positions": spent["training_projection_positions"],
            "stream_inference_tokens": spent["forward_tokens"] - spent["train_tokens"],
        }
    assert len({value["backward_padded"] for value in comparators.values()}) == 1
    assert all(planned["backward_padded"] <= value["backward_padded"] for value in comparators.values())
    # The ordinary backend projects one position for each of its two labelled views.
    return {
        "seed": seed, "shared_warm_state": warm, "shared_paid_schedule": canonical_digest([selected, clock]),
        "first_answers": len(rows), "stream_optimizer_steps": len(selected),
        "ordinary_planned_stream_training": dict(planned) | {"projected_positions": 2 * len(selected)},
        "paired_actual_stream": comparators, "registered_primary_audit": canonical_digest(public["windows"]),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("study", "dataset", "earlier", "pilot", "pilot-dataset", "weights", "public-plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    method, registry = inputs(args.study, args.dataset)
    pilot, pilot_registry = inputs(args.pilot, args.pilot_dataset)
    earlier_reg = read(args.earlier / "registration.json")
    earlier = checked(args.earlier / "method.json", earlier_reg["method"])
    assert earlier["dataset"] != method["dataset"]
    assert {row["seed"] for row in earlier_reg["cohorts"]}.isdisjoint(
        {row["seed"] for row in registry["cohorts"]}
    )
    assert pilot["engineering"] and len(pilot_registry["cohorts"]) == 1
    assert not method["engineering"] and len(registry["cohorts"]) == 3
    assert not pilot.get("packed_trace") and not pilot.get("rehearsal")
    for name in ("base", "delay", "receipt_rule", "prior_receipts"):
        assert earlier[name] == pilot[name] == method[name]
    for name in ("worker_timeout", "resident_window"):
        assert pilot[name] == method[name]
    public = read(args.public_plan)
    assert public["study_registration"] == file_hash(args.study / "registration.json")
    assert public["tokenizer"] == file_hash(args.weights / "tokenizer.json")
    budget = {name: value for name, value in method["budget"].items() if name != "training_projection_positions"}
    assert budget == earlier["budget"]
    cfg = {
        "classification": "same histories and authorized feedback, standard two-view classifier loss",
        "implementation": MODE, "source": method["files"], "training_registration": public["study_registration"],
        "parent_dataset": method["dataset"], "ordinary_earlier_registration": file_hash(args.earlier / "registration.json"),
        "ordinary_earlier_dataset": earlier["dataset"], "new_engineering_registration": file_hash(args.pilot / "registration.json"),
        "future_formal_engineering_gate": "a verified actual ordinary pilot under the pinned source", "budget_ceiling": budget,
        "projection_accounting": "record realized positions per implementation; packed pair is the exact tensor control",
        "formal_settings": {
            "worker_timeout": method["worker_timeout"], "resident_window": method["resident_window"],
            "training_segment_stops": training_segment_stops(method), "prior_receipts": method["prior_receipts"],
        },
        "public_plan": file_hash(args.public_plan), "primary_labels_opened": False,
    }
    tokenizer = open_tokenizer(args.weights)
    cfg["histories"] = [
        history(args, method, entry, expected, tokenizer)
        for entry, expected in zip(registry["cohorts"], public["histories"], strict=True)
    ]
    put(args.output, cfg)
    print("Same-history ordinary Online LoRA plan:", file_hash(args.output))


if __name__ == "__main__":
    main()
