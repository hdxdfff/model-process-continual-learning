"""Check that removing the answer hint changes one actual input token per receipt."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from pathlib import Path

from model_process.store import canonical
from scripts.audit_model_process_packed_trace import TRACE_FINAL_PLACEHOLDER, aligned_rows, packed_batch
from scripts.model_process_cycle_workload import file_hash, put
from scripts.run_model_process_paid_lora import PACKED_ARMS, PACKED_HIDDEN_FINAL, checked, packed_context, run_folder
from scripts.run_model_process_paid_neural_retrieval import open_tokenizer
from scripts.verify_model_process_cycle_study import read


def against_frozen_layout(tokenizer, item, receipt, metric, terminal_metric):
    exposed = packed_batch(tokenizer, item, receipt, packed=True)
    hidden = packed_batch(tokenizer, item, receipt, packed=True, hide_final_input=True)
    control = packed_batch(tokenizer, item, receipt, packed=False)
    changed = [(view, i) for view, (a, b) in enumerate(zip(exposed.input_ids, hidden.input_ids, strict=True))
               for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    view, coordinate = exposed.coordinates[0]
    slot = exposed.width - exposed.keep + coordinate + 1
    assert changed == [(view, slot)] and view == 0
    sentinel, = tokenizer.encode(TRACE_FINAL_PLACEHOLDER, add_special_tokens=False)
    assert sentinel not in tokenizer.all_special_ids and hidden.input_ids[view][slot] == sentinel
    assert exposed.input_ids[view][slot] == exposed.targets[0] != sentinel
    assert exposed[1:] == hidden[1:]
    prefixes, plain, full, trace_labels = aligned_rows(tokenizer, item, receipt)
    for inputs, completion in ((control, plain), (exposed, full)):
        for prefix, target, mask, row in zip(prefixes, completion, inputs.attention, inputs.input_ids, strict=True):
            text = prefix + target[:-1]
            offset = inputs.width - len(text)
            assert row == [tokenizer.pad_token_id] * offset + text
            assert mask == [0] * offset + [1] * len(text)
        assert inputs.targets == [token for target in completion for token in target]
        assert inputs.trace_labels == trace_labels
    for model_input, observed in ((exposed, metric), (control, terminal_metric)):
        assert model_input.width == observed["padded"] and len(model_input.targets) == observed["supervised_tokens"]
        assert observed["shape"] == [2, model_input.width] and observed["projection_shape"][:2] == [2, model_input.keep]
        assert [sum(mask) for mask in model_input.attention] == observed["tokens"]
        assert model_input.trace_labels == observed["full_trace_labels_available"]
    assert packed_context(item, PACKED_ARMS[1]) == {"item": item, "packed": True}
    assert packed_context(item, PACKED_HIDDEN_FINAL) == {"item": item, "packed": True, "hide_final_input": True}
    return {"gradient_steps": 1, "changed_tokens": 1, "supervised_tokens": len(exposed.targets),
            "padded_positions": 2 * exposed.width, "projected_positions": 2 * exposed.keep}, slot


def audit(root, dataset, weights):
    registration = read(root / "registration.json")
    method = checked(root / "method.json", registration["method"])
    proof = read(root / "verification.json")
    assert proof["verified"] and proof["matched_tensor_shapes"] and not proof["engineering"]
    assert proof["registration"] == file_hash(root / "registration.json")
    raw_dataset = checked(dataset / "registration.json", method["dataset"])
    assert registration["cohorts"] == raw_dataset["cohorts"][:method["histories"]]
    assert weights.resolve().name == method["base"]
    tokenizer = open_tokenizer(weights)
    histories = []
    for entry in registration["cohorts"]:
        seed = entry["seed"]
        cohort = dataset / "cohorts" / str(seed)
        local = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
        streams = []
        seals = {}
        for arm in PACKED_ARMS:
            folder = run_folder(root, seed, arm)
            seal = read(folder / "training-seal.json")
            traces = checked(folder / "training.json", seal["training.json"])
            ledger = checked(folder / "ledger.json", seal["ledger.json"])
            streams.append((traces["released"], ledger["submissions"]))
            seals[arm] = file_hash(folder / "training-seal.json")
        terminal, full = streams
        total = Counter()
        slots = []
        record = sha256()
        for old, new in zip(terminal[0], full[0], strict=True):
            step = new["step"]
            assert (old["step"], old["clock"]) == (step, new["clock"])
            assert terminal[1][step]["receipt"]["verified_target"] == full[1][step]["receipt"]["verified_target"]
            item = local[step]
            receipt = loads(full[1][step]["receipt"]["verified_target"])
            counts, slot = against_frozen_layout(tokenizer, item, receipt, new["metric"], old["metric"])
            record.update(canonical([step, receipt, slot]))
            total.update(counts)
            slots.append(slot)
        assert total["gradient_steps"] == method["cycles"]
        histories.append({"seed": seed, "source_training_seals": seals, "receipt_and_position_hash": record.hexdigest(),
                          "changed_positions_range": [min(slots), max(slots)], "total": dict(total)})
    return {"purpose": "real-tokenizer structural check on already scored receipts, no new GPU or held scoring",
            "original_registration": proof["registration"], "tokenizer": file_hash(weights / "tokenizer.json"),
            "placeholder": TRACE_FINAL_PLACEHOLDER, "histories": histories}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    put(args.output, audit(args.root, args.dataset, args.weights))
    print("Ordinary and hidden-input token geometry:", file_hash(args.output))


if __name__ == "__main__":
    main()
