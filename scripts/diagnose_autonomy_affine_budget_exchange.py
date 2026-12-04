"""Measure the best phase allocation at a fixed global budget on frozen physical openings."""
from __future__ import annotations

import argparse
from itertools import combinations, permutations
from pathlib import Path

from scripts.diagnose_autonomy_affine_opening_exchange import play
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_contiguous_belief import reuse
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_physical_affine_capacity import decode
from scripts.verify_autonomy_protected_affine_control import start_p

OPEN = (0, 7, 14)


def complete_tape(scene, ticks, parts):
    tape = {}
    for clock, part in zip(ticks, parts, strict=True):
        slope, shift = scene["current"][part]
        tape[clock] = [part, "slope", slope]
        tape[clock + 1] = [part, "sum", (slope + 2 * shift) % 5]
    return tape


def alternatives(count, scene, seed, cycle, memory, opening, record, observed):
    if cycle < 3:
        assert count == 1
        yield observed
        return
    for slots in range(3):
        for ticks in combinations(OPEN, slots):
            for parts in permutations(range(3), slots):
                tape = complete_tape(scene, ticks, parts)
                yield play(seed, cycle, scene, memory, record, False, tape, beliefs=opening)


def portfolio(front, options, budget):
    new = {}
    for (paid, qualified), (correct, route) in front.items():
        for (spent, passed), first in options.items():
            total = paid + spent
            if total <= budget:
                key = total, qualified + passed
                candidate = correct + first
                if key not in new or candidate > new[key][0]:
                    new[key] = candidate, [*route, [spent, passed, first]]
    return new


def check_history(path, truth_file, settings, names):
    runs = read(path)["runs"]
    truth = read(truth_file)
    seed = truth["seed"]
    reports = {}
    for tag in names:
        trial = runs[tag]
        budget = sum("proof" in tick for row in trial["cycles"] for tick in row["ticks"])
        before_memory, past = {}, None
        frontier = {(0, 0): (0, [])}
        actual, alternatives_count = [], 0
        for cycle, (scene, trace) in enumerate(zip(truth["data"], trial["cycles"], strict=True)):
            positions = scene["slots"]
            initial = start_p(positions, before_memory)
            if tag.startswith("bridge-") and past is not None:
                initial, _ = reuse(*past, positions, initial, before_memory, cycle, settings)
            baseline, terminal = play(seed, cycle, scene, before_memory, trace, False,
                                      beliefs=initial, return_beliefs=True)
            assert baseline["first"] == sum(a["answer"] == b["gold"]
                                            for a, b in zip(trace["ticks"], scene["tasks"], strict=True))
            actual.append(baseline)
            options = {}
            for alternative in alternatives(baseline["paid"] // 2, scene, seed, cycle, before_memory, initial,
                                            trace, baseline):
                key = alternative["paid"], alternative["qualified"]
                options[key] = max(options.get(key, -1), alternative["first"])
                alternatives_count += 1
            assert options[baseline["paid"], baseline["qualified"]] >= baseline["first"]
            frontier = portfolio(frontier, options, budget)
            before_memory = {int(key): val for key, val in decode(trace["end"]).items()}
            past = positions, terminal
        attained = sum(x["qualified"] for x in actual)
        result = [{"paid": cost, "qualifications": passes, "first": raw, "path": trail}
                  for (cost, passes), (raw, trail) in sorted(frontier.items()) if cost == budget]
        report = {"first_actual": sum(x["first"] for x in actual), "qualified_actual": attained,
                  "best": max(result, key=lambda x: (x["first"], x["qualifications"])),
                  "best_without_losing_qualifications": max(
                      (r for r in result if r["qualifications"] >= attained),
                      key=lambda x: (x["first"], x["qualifications"])),
                  "budget": budget, "options": alternatives_count, "frontier": result,
                  "achieves_18": any(r["qualifications"] >= 18 for r in result), "true": actual}
        reports[tag] = report
    return {"result_sha": digest(path), "authority_sha": digest(truth_file), "arms": reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("result", "truth", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--bridge", type=Path)
    p.add_argument("--arms", nargs="+", default=["learned-launch:16"])
    a = p.parse_args()
    settings = None if a.bridge is None else read(a.bridge)["chosen"]
    data = check_history(a.result, a.truth, settings, a.arms)
    save_json(a.output, data)
    for tag, row in data["arms"].items():
        print(tag, row["first_actual"], row["best"]["first"], row["qualified_actual"],
              row["best_without_losing_qualifications"]["first"], row["achieves_18"], row["options"])


if __name__ == "__main__":
    main()
