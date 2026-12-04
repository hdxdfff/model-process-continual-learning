"""Bound expected first answers with exact digits and future timing but hidden code assignments."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from math import fsum
from pathlib import Path
from random import Random

from scripts.audit_model_process_paid_binding_effects import diff
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import DELAY, PERMUTATIONS, compose, mapping
from scripts.replay_model_process_paid_evidence import pick, read
from scripts.verify_model_process_cycle_study import semantics


# Each step earns 12, 6, 4, or 3 units of expected correctness.
UNIT = 12
WINDOW = 5
SCOPE = 25
SLOTS = (0, 2)


def earned(digit, known):
    return UNIT if known & (1 << digit) else UNIT // (4 - known.bit_count())


def value(cases, purchases, digits):
    release = iter(purchases)
    due = next(release, None)
    known = 0
    result = 0
    for step, digit in cases:
        while due is not None and due + 1 + DELAY <= step:
            known |= 1 << digits[due]
            due = next(release, None)
        result += earned(digit, known)
    return result


def frontiers(stream, digits, scopes):
    grouped = defaultdict(list)
    for step, row in enumerate(stream):
        grouped[row["scope"]].append((step, digits[step]))
    result = []
    for scope in range(scopes):
        start = SCOPE * scope
        windows = [tuple(i for i in range(k, k + WINDOW)
                         if i-k in SLOTS and stream[i]["scope"] == scope)
                   for k in range(start, start + SCOPE, WINDOW)]
        best = [0] * (len(windows)+1)
        for candidate in product(*((None, *window) for window in windows)):
            bought = tuple(i for i in candidate if i is not None)
            size = len(bought)
            best[size] = max(best[size], value(grouped[scope], bought, digits))
        result.append({"scope": scope, "tasks": len(grouped[scope]),
                       "at_most": [max(best[:cap+1]) for cap in range(len(best))]})
    return grouped, result


def retrieval_value(grouped, digits, trace):
    orders, units = defaultdict(list), 0
    predictions = trace["first"]
    for step in trace["purchased"]:
        orders[step//SCOPE].append(step)
    expected = 0.
    for scope, cases in grouped.items():
        purchases = orders[scope]
        units += value(cases, purchases, digits)
        known = set()
        remaining = iter(purchases)
        due = next(remaining, None)
        for step, digit in cases:
            while due is not None and due + 1 + DELAY <= step:
                known.add(digits[due])
                due = next(remaining, None)
            numeric = predictions[step]["answer"]["rag"]["digit"]
            expected += sum(pick(compose(numeric, mapping({d: key[d] for d in known}))) == key[digit]
                            for key in PERMUTATIONS)/len(PERMUTATIONS)
    return units/UNIT, expected


def study(root, *, with_retrieval):
    registry, method = (read(root / name) for name in ("registration.json", "method.json"))
    registration = file_hash(root / "registration.json")
    assert registry["method"] == file_hash(root / "method.json") and method["delay"] == DELAY
    assert method["acquisition_comparison"] and len(registry["cohorts"]) == method["histories"]
    modes = (method["acquisition_comparison"]["retrieval_fixed"], method["acquisition_comparison"]["retrieval_active"])
    proof = read(root / "verification.json") if with_retrieval else None
    if proof:
        assert proof["verified"] and proof["registration"] == registration
    rows = []
    for entry in registry["cohorts"]:
        seed = entry["seed"]
        home = root / "cohorts" / str(seed)
        path = home / "public.json"
        assert file_hash(path) == entry["objects"]["public"]
        stream = read(path)["stream"]
        assert len(stream) == SCOPE*method["scopes"]
        digits = [semantics(row["task"])[0] for row in stream]
        grouped, panels = frontiers(stream, digits, method["scopes"])
        frontier = [sum(panel["at_most"][cap] for panel in panels)/UNIT for cap in range(6)]
        record = {"seed": seed, "tasks": len(stream), "optimum_cap": frontier, "per_scope": panels}
        if proof:
            controls = {}
            for mode in modes:
                run = root / "runs" / str(seed) / mode
                seal = read(run / "training-seal.json")
                path = run / "trace.json"
                assert file_hash(path) == seal["trace.json"]
                match = next(row["arms"][mode] for row in proof["histories"] if row["seed"] == seed)
                trace = read(path)
                assert len(trace["purchased"]) == match["resources"]["purchases"]
                fixed_upper, expected = retrieval_value(grouped, digits, trace)
                assert expected <= fixed_upper + 1.e-6 and fixed_upper <= frontier[-1] + 1.e-6
                controls[mode] = {"purchases": len(trace["purchased"]), "same_schedule_upper": fixed_upper,
                                  "expected_relabelled": expected, "actual": match["scores"]["rag-stream/all"]["code"]}
            record["retrieval"] = controls
        rows.append(record)
    result = {"registration": registration, "unit": UNIT,
              "scope": "Uniform hidden code permutations, exact digits and the complete public task order, "
                       "at most one of two legal slots per five tasks, original delayed feedback.",
              "histories": rows}
    if proof:
        n = len(rows)
        rng = Random(method["bootstrap_seed"])
        draws = [[rng.randrange(n) for _ in range(n)] for _ in range(method["bootstrap_draws"])]
        result["comparisons"] = {}
        for mode in modes:
            tested = [row["retrieval"][mode]["expected_relabelled"]/row["tasks"] for row in rows]
            result["comparisons"][mode] = {
                "same_schedule": diff([row["retrieval"][mode]["same_schedule_upper"]/row["tasks"]
                                       for row in rows], tested, draws),
                "best_schedule": diff([row["optimum_cap"][-1]/row["tasks"] for row in rows], tested, draws),
            }
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--retrieval", action="store_true")
    args = cli.parse_args()
    put(args.output, study(args.root, with_retrieval=args.retrieval))
