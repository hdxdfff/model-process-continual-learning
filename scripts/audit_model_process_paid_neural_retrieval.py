"""Paired effects of a neural checkpoint and admissible evidence in its context."""

from argparse import ArgumentParser
from itertools import product
from math import ceil, fsum
from pathlib import Path

from scripts.model_process_cycle_workload import file_hash, put
from scripts.run_model_process_paid_neural_retrieval import (
    FROZEN, PACKED_ARMS, STATES, checked, read,
)
from scripts.verify_model_process_paid_lora import score


VIEWS = ("ordinary", "retrieved")


def rates(dataset, root, entry, state, previous):
    cohort = dataset / "cohorts" / str(entry["seed"])
    public = checked(cohort / "audit-public.json", entry["objects"]["audit-public"])["audit"]
    private = checked(cohort / "audit-private.json", entry["objects"]["audit-private"])["audit"]
    kept = [i for i, row in enumerate(public) if row["scope"] < 10]
    path = root / "runs" / str(entry["seed"]) / state / "predictions.json"
    captured = read(path)
    assert captured["registration"] == file_hash(root / "registration.json")
    rows = captured["groups"]["terminal"]
    assert [row["task_id"] for row in rows] == [item["task_id"] for item in private]
    results = {}
    for view in VIEWS:
        values = {}
        for group in ("stream", "transfer"):
            cell = previous[group][view]
            values[f"{group}/code"] = cell["code"] / cell["n"]
            values[f"{group}/digit"] = cell["digit"] / cell["n"]
            values[f"{group}/brier"] = cell["brier_error"] / cell["n"]
        after = score([rows[i][view] for i in kept], [private[i] for i in kept])
        before = previous["old_before"][view]
        assert after["n"] == before["n"] == len(kept)
        for field in ("code", "digit"):
            values[f"old_change/{field}"] = (after[field] - before[field]) / after["n"]
        results[view] = values
    return results


def contrast_specifications():
    specs = {
        f"{mode}/context": ((1, (mode, "retrieved")), (-1, (mode, "ordinary"))) for mode in STATES
    }
    for mode in PACKED_ARMS:
        for view in VIEWS:
            specs[f"{mode}/minus-warm/{view}"] = ((1, (mode, view)), (-1, (FROZEN, view)))
        specs[f"{mode}/context-by-update"] = ((1, (mode, "retrieved")), (-1, (mode, "ordinary")),
                                             (-1, (FROZEN, "retrieved")), (1, (FROZEN, "ordinary")))
    return specs


def paired_summary(values, draws, signs):
    n = len(values)
    observed = fsum(values)
    distribution = sorted(fsum(values[i] for i in sample) / n for sample in draws)
    tail = sum(abs(fsum(sign * value for sign, value in zip(mask, values, strict=True))) >= abs(observed)
               for mask in signs)
    return {
        "difference": observed / n,
        "interval": [distribution[ceil(q * len(distribution)) - 1] for q in (.025, .975)],
        "sign_flip_p_two_sided": tail / len(signs),
        "per_history": values,
    }


def estimates(histories):
    n = len(histories)
    assert n == 3
    draws = list(product(range(n), repeat=n))
    signs = list(product((-1, 1), repeat=n))
    fields = histories[0][FROZEN]["ordinary"].keys()
    effects = {}
    for name, spec in contrast_specifications().items():
        effects[name] = {}
        for field in fields:
            values = [sum(weight * history[mode][view][field] for weight, (mode, view) in spec)
                      for history in histories]
            effects[name][field] = paired_summary(values, draws, signs)
    return effects


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ("output", "dataset", "results"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    registry = read(args.results / "registration.json")
    method = checked(args.results / "method.json", registry["method"])
    assert method["dataset"] == file_hash(args.dataset / "registration.json")
    assert method["effect_analysis"] == file_hash(Path(__file__))
    proof = read(args.results / "verification.json")
    assert proof["verified"] and proof["registration"] == file_hash(args.results / "registration.json")
    histories = []
    for entry, row in zip(registry["cohorts"], proof["histories"], strict=True):
        assert row["seed"] == entry["seed"]
        histories.append({state: rates(args.dataset, args.results, entry, state, row["states"][state])
                          for state in STATES})
    assert len(histories) == 3
    put(args.output, {"registration": proof["registration"], "paired_history_count": len(histories),
                     "rates": histories, "effects": estimates(histories),
                     "units": "accuracy proportions, lower Brier is better",
                     "inference": {
                         "unit": "independent whole history",
                         "percentile_cases": 27,
                         "sign_assignments": 8,
                         "smallest_two_sided_sign_flip_p": 0.25,
                         "sign_flip_assumption": "paired differences are independent and symmetric under a null effect",
                     }})
    print("PAIRED STATE AND RETRIEVAL EFFECTS", file_hash(args.output), flush=True)


if __name__ == "__main__":
    main()
