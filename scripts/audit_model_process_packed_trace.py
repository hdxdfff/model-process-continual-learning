"""Account for teaching every trace label as a packed suffix on actual paid data."""

from argparse import ArgumentParser
from collections import Counter
from json import loads
from pathlib import Path
from typing import NamedTuple

from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_private_transfer import ORIGIN_SUPPORT, step_observations
from scripts.model_process_protocol_factor import BASE, WIDTH, prompts
from scripts.verify_model_process_cycle_study import read


def checked(path, digest):
    assert file_hash(path) == digest
    return read(path)


def prompt_ids(tokenizer, item):
    number, letter = prompts(item)
    result = []
    for text, prefix in ((number, "Value: "), (letter, "Code:")):
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        result.append(tokenizer.encode(rendered + prefix, add_special_tokens=False))
    return result


def trace_suffix(item, receipt):
    """Use only the authenticated trace. One value per supervised transition."""
    labels = [outcome for _, outcome in step_observations(item, receipt)]
    assert labels
    return "\nSteps: " + " ".join(map(str, labels)), len(labels)


def aligned_rows(tokenizer, item, receipt):
    assert item["task"]["task_id"] == receipt["id"] and item["scope"] == receipt["scope"]
    base = prompt_ids(tokenizer, item)
    number = tokenizer.encode(str(receipt["digit"]), add_special_tokens=False)
    letter = tokenizer.encode(" " + LABELS[receipt["label"]], add_special_tokens=False)
    assert len(number) == len(letter) == 1
    suffix, trace_labels = trace_suffix(item, receipt)
    packed_number = number + tokenizer.encode(suffix, add_special_tokens=False)
    return base, (number, letter), (packed_number, letter), trace_labels


def padded_width(lengths):
    return ((max(lengths) + 15) // 16) * 16


TRACE_FINAL_PLACEHOLDER = "?"


class PackedBatch(NamedTuple):
    input_ids: list[list[int]]
    attention: list[list[int]]
    coordinates: list[tuple[int, int]]
    targets: list[int]
    width: int
    keep: int
    trace_labels: int


def packed_batch(tokenizer, item, receipt, *, packed, hide_final_input=False):
    assert type(packed) is bool and type(hide_final_input) is bool
    assert packed or not hide_final_input
    prefixes, plain, full, trace_labels = aligned_rows(tokenizer, item, receipt)
    width = padded_width([len(prefix) + len(target) - 1 for prefix, target in zip(prefixes, full, strict=True)])
    assert width <= WIDTH
    keep = max(map(len, full))
    selected = full if packed else plain
    pad = tokenizer.pad_token_id
    assert pad is not None
    input_ids, attention, coordinates, targets = [], [], [], []
    for view, (prefix, target) in enumerate(zip(prefixes, selected, strict=True)):
        text = prefix + target[:-1]
        if view == 0 and hide_final_input:
            marker, = tokenizer.encode(TRACE_FINAL_PLACEHOLDER, add_special_tokens=False)
            assert len(target) > 1 and marker != target[0]
            # Keep the terminal label at its causal prediction position. The
            # subsequent trace receives a shared marker in place of that label.
            text[len(prefix)] = marker
        n_pad = width - len(text)
        input_ids.append([pad] * n_pad + text)
        attention.append([0] * n_pad + [1] * len(text))
        start = n_pad + len(prefix) - 1 - (width - keep)
        assert start >= 0 and start + len(target) == keep
        coordinates.extend((view, start + i) for i in range(len(target)))
        targets.extend(target)
    return PackedBatch(input_ids, attention, coordinates, targets, width, keep, trace_labels)


def accounting(tokenizer, rows):
    totals = Counter()
    for item, receipt, measured in rows:
        base, plain, packed, trace_labels = aligned_rows(tokenizer, item, receipt)
        prior_lengths = [len(row) for row in base]
        prior_width = padded_width(prior_lengths)
        assert prior_lengths == measured["tokens"] and prior_width == measured["padded"]
        # In each row the last completion token is a target, not an input.
        posed = [len(row) + len(target) - 1 for row, target in zip(base, packed, strict=True)]
        shared_width = padded_width(posed)
        slots = max(map(len, packed))
        assert shared_width <= WIDTH and slots >= 1
        for length, prefix, targets in zip(posed, base, packed, strict=True):
            shifted = shared_width - length + len(prefix) - 1
            assert shifted >= shared_width - slots
            assert shifted + len(targets) == shared_width
        totals.update({"receipts": 1, "trace_labels": trace_labels,
                       "plain_padded_positions": 2*prior_width, "packed_padded_positions": 2*shared_width,
                       "plain_output_positions": len(plain), "packed_output_positions": 2*slots,
                       "packed_supervised_tokens": sum(map(len, packed))})
        totals["max_packed_width"] = max(totals["max_packed_width"], shared_width)
        totals["max_matched_output_positions_per_row"] = max(totals["max_matched_output_positions_per_row"], slots)
    return dict(totals)


def evaluate(root, dataset, weights):
    from transformers import AutoTokenizer

    assert weights.resolve().name == BASE
    token_file = weights / "tokenizer.json"
    tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
    registry = read(root / "registration.json")
    method = checked(root / "method.json", registry["method"])
    proof = read(root / "verification.json")
    assert proof["verified"] and file_hash(root / "registration.json") == proof["registration"]
    original = checked(dataset / "registration.json", method["dataset"])
    assert registry["cohorts"] == original["cohorts"][:method["histories"]]
    stages = {"prior": [], "online": []}
    for entry in registry["cohorts"]:
        seed = str(entry["seed"])
        run = root / "runs" / seed
        cohort = dataset / "cohorts" / seed
        seal = read(run / "training-seal.json")
        trace = checked(run / "training.json", seal["training.json"])
        warmup = checked(run / "warmup.json", seal["warmup.json"])
        ledger = checked(run / "ledger.json", seal["ledger.json"])
        support = checked(cohort / ORIGIN_SUPPORT, entry["origin"]["files"][ORIGIN_SUPPORT])
        public = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
        assert len(support) == 100 and [i["step"] for i in trace["released"]] == trace["paid"]
        stages["prior"].extend((row["item"], row["receipt"], metric)
                               for row, metric in zip(support, warmup["updates"], strict=True))
        for event in trace["released"]:
            i = event["step"]
            receipt = loads(ledger["submissions"][i]["receipt"]["verified_target"])
            assert ledger["submissions"][i]["release_clock"] <= event["clock"]
            stages["online"].append((public[i], receipt, event["metric"]))
    return {"classification": "tensor shape preflight, no neural learning or outcome estimated",
            "registration": proof["registration"], "base": BASE, "tokenizer_sha256": file_hash(token_file),
            "width_ceiling": WIDTH, "sequences_per_batch": 2,
            "stages": {name: accounting(tokenizer, rows) for name, rows in stages.items()}}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    put(args.output, evaluate(args.root, args.dataset, args.weights))
