"""Measure changes outside observed transition rows and independent score effects."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from random import Random

import numpy as np
from safetensors.numpy import load

from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_numeric_cell import EMPTY, inputs
from scripts.model_process_private_transfer import cells_only
from scripts.run_model_process_paid_binding import payload
from scripts.verify_model_process_cycle_study import read


def eligible(receipt):
    row, target = receipt["item"], receipt["receipt"]["trace"]
    domain, parts = inputs(row)
    if domain == "dsl":
        _, program = parts
        return {"cell.arithmetic": {(op, argument, source) for (op, argument), source in
                                    zip(program, target["residues"][:-1], strict=True)}}
    reducer, predicate, records = parts
    return {
        "cell.predicate": {(predicate, delta) for delta, _ in records},
        "cell.reducer": {
            (reducer, 23 if previous == EMPTY else value - previous + 11)
            for (_, value), previous, lit in zip(records, target["previous"], target["selected"], strict=True)
            if lit
        },
    }


def changes(run, support):
    trace = read(run / "training.json")
    _, base = payload(run, trace["stages"]["0"]["head"])
    prior = cells_only(load(base["weights.safetensors"]))
    totals = Counter()
    per_domain = defaultdict(Counter)
    for receipt, step in zip(support, trace["updates"], strict=True):
        assert receipt["receipt"]["id"] == step["metrics"]["source"]
        _, state = payload(run, step["commit"])
        current = cells_only(load(state["weights.safetensors"]))
        allowed = eligible(receipt)
        teacher = receipt["item"]["task"]["domain"]
        untouched, touched = set(), set()
        volume = 0.0
        other = 0
        for name, weights in current.items():
            altered = np.any(weights != prior[name], axis=(0, -1))
            for values in np.argwhere(altered):
                row = tuple(map(int, values))
                location = (name, row)
                if row in allowed.get(name, ()):
                    touched.add(location)
                else:
                    untouched.add(location)
                    other += 1
                    index = (slice(None), *row, slice(None))
                    volume += float(np.max(np.abs(weights[index] - prior[name][index])))
        assert other == len(untouched)
        result = {"observed_rows_changed": len(touched), "unobserved_rows_changed": other,
                  "updates_with_unobserved_change": int(bool(untouched)),
                  "sum_unobserved_max_delta": volume, "steps": 1}
        totals.update(result)
        per_domain[teacher].update(result)
        prior = current
    return {"all": dict(totals), "domain": {name: dict(row) for name, row in per_domain.items()}}


def effects(histories, seed):
    rng = Random(seed)
    n = len(histories)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(20_000)]
    result = {}
    for stage in ("50", "100"):
        for control in ("joint", "trace-only", "archive"):
            comp = {}
            for lane in ("all", "retention", "crossed", "novel", "dsl", "table"):
                values = []
                for history in histories:
                    a = history["arms"]["local"][stage][lane]
                    b = history["arms"][control][stage][lane]
                    assert a["n"] == b["n"]
                    values.append(100 * (a["correct"] - b["correct"]) / a["n"])
                simulations = sorted(fsum(values[i] for i in sample)/n for sample in draws)
                comp[lane] = {"delta_pp": round(fsum(values)/n, 10),
                              "paired_ci_pp": [round(simulations[int((len(draws)-1)*q)], 10) for q in (0.025, 0.975)],
                              "by_history": values}
            result[stage + "/local/" + control] = comp
    return result


def audit(root):
    index = read(root / "registration.json")
    verified = read(root / "verification.json")
    assert verified["verified"] and verified["registration"] == file_hash(root / "registration.json")
    summaries = {}
    by_seed = []
    for entry, record in zip(index["entries"], verified["histories"], strict=True):
        seed = entry["seed"]
        assert record["seed"] == seed
        data = root / "cohorts" / str(seed) / "support.json"
        assert file_hash(data) == entry["support"]
        support = read(data)
        by_seed.append({"seed": seed, "movement": {
            arm: changes(root / "runs" / str(seed) / arm, support) for arm in index["arms"]}})
    for arm in (*index["arms"], "archive"):
        stats = defaultdict(lambda: defaultdict(Counter))
        movement = Counter()
        for history, witness in zip(verified["histories"], by_seed, strict=True):
            if arm in witness["movement"]:
                movement.update(witness["movement"][arm]["all"])
            for stage, values in history["arms"][arm].items():
                for lane, measurements in values.items():
                    stats[stage][lane].update(measurements)
        summaries[arm] = {"stages": {stage: dict(groups) for stage, groups in stats.items()},
                          "movement": dict(movement)}
    assert summaries["local"]["movement"]["unobserved_rows_changed"] == 0
    return {"verification": file_hash(root / "verification.json"), "aggregate": summaries, "history": by_seed,
            "effects": effects(verified["histories"], index["bootstrap_seed"])}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = audit(args.root)
    put(args.output, data)
    print({mode: data["aggregate"][mode]["movement"] for mode in ("joint", "trace-only", "local")})
