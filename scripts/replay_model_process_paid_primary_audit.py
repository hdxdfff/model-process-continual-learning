"""Check the primary paid-LoRA audit request order and replay sealed forecasts."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import batched
from math import ceil
from pathlib import Path

from model_process.store import canonical
from scripts.audit_model_process_packed_trace import padded_width, prompt_ids
from scripts.model_process_cycle_workload import TASKS, file_hash, put
from scripts.model_process_protocol_factor import WIDTH
from scripts.run_model_process_paid_lora import (
    MODE, TRAIN_SEALS, checked, inputs, midpoint_head, run_folder, training_design,
)
from scripts.run_model_process_paid_neural_retrieval import open_tokenizer
from scripts.run_model_process_protocol_factor import observation
from scripts.run_model_process_step_feedback import units
from scripts.verify_model_process_cycle_study import read
from scripts.verify_model_process_paid_lora import worker


CALL_LIMIT = 100
CASE_BATCH = 5


@dataclass(frozen=True)
class Readout:
    endpoint: tuple
    rows: list

    @property
    def calls(self):
        return ceil(len(self.rows) / CASE_BATCH)


def readout_arms(method):
    return tuple(training_design(method).get("arms", (MODE,)))


def public_sections(dataset, method, entry):
    cohort = dataset / "cohorts" / str(entry["seed"])
    panels = checked(cohort / "panel-public.json", entry["objects"]["panel-public"])["panels"]
    held = checked(cohort / "audit-public.json", entry["objects"]["audit-public"])["audit"]
    assert panels and held and method["scope_length"] % TASKS == 0
    prefixes = 1 + method["scope_length"] // TASKS
    before = [case for case in held if case["scope"] < len(panels) // 2]
    return [
        *(Readout(("prefix", scope, prefix), rows) for scope, rows in enumerate(panels)
          for prefix in range(prefixes)),
        Readout(("old_before",), before),
        Readout(("terminal",), held),
    ]


def physical_windows(sections):
    """Rotate only between complete reads from a checkpoint."""
    groups = []
    window = []
    used = 0
    for readout in sections:
        assert 0 < readout.calls <= CALL_LIMIT
        if used + readout.calls > CALL_LIMIT:
            groups.append(window)
            window = []
            used = 0
        window.append(readout)
        used += readout.calls
    if window:
        groups.append(window)
    return groups


def registered_heads(sections, method, trace):
    heads = {}
    for section in sections:
        name, *indices = section.endpoint
        if name == "prefix":
            scope, prefix = indices
            heads[section.endpoint] = trace["prefixes"][str(scope)][prefix]["head"]
        elif name == "old_before":
            heads[section.endpoint] = midpoint_head(trace, method)
        else:
            heads[section.endpoint] = trace["segments"][-1]["head"]
    assert len(heads) == sum(map(len, trace["prefixes"].values())) + 2
    return heads


def budget_and_requests(window, tokenizer, forecasts=None):
    from hashlib import sha256

    @cache
    def lengths(item_id):
        return [len(ids) for ids in prompt_ids(tokenizer, public[item_id])]

    public = {row["task"]["task_id"]: row for section in window for row in section.rows}
    requests = sha256()
    budget = Counter()
    for section in window:
        observed = None if forecasts is None else iter(batched(forecasts[section.endpoint], CASE_BATCH))
        for index, rows in enumerate(batched(section.rows, CASE_BATCH)):
            tokens = [length for row in rows for length in lengths(row["task"]["task_id"])]
            width = padded_width(tokens)
            assert 0 < min(tokens) <= width <= WIDTH
            budget.update(units(tokens, width))
            requests.update(canonical([section.endpoint, index, [observation(row) for row in rows], tokens, width]))
            if observed is not None:
                answers = next(observed)
                assert len(answers) == len(rows)
                assert [n for answer in answers for n in answer["tokens"]] == tokens
                assert all(answer["padded"] == width for answer in answers)
        if observed is not None:
            assert next(observed, None) is None
    return {"request_digest": requests.hexdigest(), "budget": dict(budget)}


def cases_at(predictions, endpoint):
    group, *indices = endpoint
    if group == "prefix":
        scope, prefix = indices
        return predictions[group][scope][prefix]
    return predictions[group]


def reconstruct(heads, windows, artifacts, tokenizer):
    """Refuse misplaced or incomplete sections before returning any forecast groups."""
    result = {"prefix": [], "terminal": [], "old_before": []}
    total = Counter()
    for expected, captured in zip(windows, artifacts, strict=True):
        forecasts = {}
        for section, observed in zip(expected, captured, strict=True):
            key = section.endpoint
            assert tuple(observed["endpoint"]) == key and observed["head"] == heads[key]
            entries = observed["answers"]
            assert len(entries) == len(section.rows)
            forecasts[key] = entries
            group, *indices = key
            if group == "prefix":
                scope, prefix = indices
                if prefix == 0:
                    assert scope == len(result["prefix"])
                    result["prefix"].append([])
                assert prefix == len(result["prefix"][scope])
                result["prefix"][scope].append(entries)
            else:
                result[group] = entries
        total.update(budget_and_requests(expected, tokenizer, forecasts)["budget"])
    return result | {"audit_compute": dict(total)}


def replay_pilot(args, method, reg, tokenizer):
    assert method["engineering"] and len(reg["cohorts"]) == 1
    proof = read(args.study / "verification.json")
    assert proof["verified"] and proof["registration"] == file_hash(args.study / "registration.json")
    entry, = reg["cohorts"]
    sections = public_sections(args.dataset, method, entry)
    windows = physical_windows(sections)
    report = {}
    for arm in readout_arms(method):
        folder = run_folder(args.study, entry["seed"], arm)
        seal = read(folder / "training-seal.json")
        trace = checked(folder / "training.json", seal["training.json"])
        actual = read(folder / "predictions.json")
        assert actual["training"] == file_hash(folder / "training-seal.json")
        worker(folder / "audit", actual["worker"])
        heads = registered_heads(sections, method, trace)
        batches = [
            [{"endpoint": item.endpoint, "head": heads[item.endpoint],
              "answers": cases_at(actual, item.endpoint)} for item in window] for window in windows
        ]
        replay = reconstruct(heads, windows, batches, tokenizer)
        replay.update(training=actual["training"], worker=actual["worker"])
        assert replay == actual
        mirror = run_folder(args.output, entry["seed"], arm)
        mirror.mkdir(parents=True)
        worker_logs = [note["log"] for note in trace["workers"]]
        for name in (*TRAIN_SEALS, "training-seal.json", "state", "audit", *worker_logs):
            (mirror / name).symlink_to((folder / name).resolve())
        put(mirror / "predictions.json", replay)
        assert file_hash(mirror / "predictions.json") == file_hash(folder / "predictions.json")
        report[arm] = {"predictions": file_hash(mirror / "predictions.json"),
                       "audit_compute": replay["audit_compute"], "windows": [sum(job.calls for job in part)
                                                                              for part in windows]}
    for name in ("method.json", "registration.json"):
        (args.output / name).symlink_to((args.study / name).resolve())
    put(args.output / "window-replay.json", {"source_registration": proof["registration"], "arms": report})
    print("Reassembled the original GPU forecast files byte for byte", file_hash(args.output / "window-replay.json"))


def preflight(args, method, reg, tokenizer):
    assert not method["engineering"] and len(reg["cohorts"]) == 3
    forecast = []
    for entry in reg["cohorts"]:
        sections = public_sections(args.dataset, method, entry)
        windows = physical_windows(sections)
        summaries = [budget_and_requests(window, tokenizer) for window in windows]
        verified_training = {}
        for arm in readout_arms(method):
            source = run_folder(args.study, entry["seed"], arm)
            if (source / "training-seal.json").is_file():
                seal = read(source / "training-seal.json")
                trace = checked(source / "training.json", seal["training.json"])
                heads = registered_heads(sections, method, trace)
                verified_training[arm] = {
                    "seal": file_hash(source / "training-seal.json"),
                    "ordered_checkpoints": [heads[item.endpoint] for item in sections],
                }
        forecast.append({"seed": entry["seed"], "windows": summaries, "sealed_training": verified_training})
    args.output.mkdir()
    put(args.output / "plan.json", {
        "study_registration": file_hash(args.study / "registration.json"),
        "tokenizer": file_hash(args.weights / "tokenizer.json"),
        "source": file_hash(Path(__file__)), "forward_limit": CALL_LIMIT,
        "histories": forecast, "scored_endpoints": False,
    })
    print("Checked all public request layouts", file_hash(args.output / "plan.json"))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("preflight", "replay"))
    for name in ("study", "dataset", "weights", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    method, registration = inputs(args.study, args.dataset)
    tokenizer = open_tokenizer(args.weights)
    if args.phase == "preflight":
        preflight(args, method, registration, tokenizer)
    else:
        replay_pilot(args, method, registration, tokenizer)


if __name__ == "__main__":
    main()
