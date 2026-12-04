"""Verify legal receipt timing and score paired and autonomous continuations."""

from argparse import ArgumentParser
from collections import defaultdict
from math import exp, fsum, log
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, DELAY, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_feedback import ANCHORED, HARD, MODELS, REFERENCE, SMOOTH
from scripts.autonomy_composed_rank import TARGET, independent_answer, make_world
from scripts.run_autonomy_composed_feedback import ARCHIVES, INTERVALS
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


def scalar_evidence(point, samples, mode, counts):
    """Independent scalar evaluator for the endpoint's recorded likelihood."""
    votes = []
    for encoded, eligible, exact in samples:
        if exact:
            continue
        _, _, _, fields, _, ties = encoded
        scores = [fsum(a * b for a, b in zip(point, row, strict=True)) - tie
                  for row, tie in zip(fields, ties, strict=True)]
        top = max(scores)
        if mode in (REFERENCE, SMOOTH):
            weight = [exp((x - top) / .45) for x in scores]
            votes.append(fsum(z for z, use in zip(weight, eligible, strict=True) if use) / fsum(weight))
        else:
            votes.append(int(eligible[scores.index(top)]))
    if mode in (REFERENCE, HARD):
        return fsum(log(.1 + .8 * p) for p in votes)
    wrong, right = counts
    rate = (.02, .05, .10, .20, .35)
    prior = (.15, .25, .43, .12, .05)
    weight = [p * r ** wrong * (1. - r) ** right for p, r in zip(prior, rate, strict=True)]
    pieces = [w * exp(fsum(log(r + (1. - 2. * r) * p) for p in votes))
              for w, r in zip(weight, rate, strict=True)]
    return log(fsum(pieces) / fsum(weight))


def control_counts(records, tasks, stop):
    bits = [r[3] for r in records[DELAY:stop] if tasks[r[0] - DELAY]["date"] < 0]
    assert all(isinstance(b, bool) for b in bits)
    return [len(bits) - sum(bits), sum(bits)]


def causal_rows(row, official, faults, menu):
    records = row["records"]
    assert len(records) == STEPS
    cost = 0
    clocks = []
    paid = 0
    for t, (time, said, correct, bit, option, ticket) in enumerate(records):
        assert time == t and correct == official[t]
        if t % PERIOD == 0:
            cost = 0
        if t < DELAY:
            assert bit is None
        else:
            earlier = records[t - DELAY]
            assert bit == ((earlier[1] == official[t - DELAY]) ^ ((t - DELAY) in faults))
            cost += 1
        if t % PERIOD in CLOCK:
            assert option in range(4) and menu[str(t)][option] == ticket
            paid += 1
            cost += 1
        else:
            assert option is None and ticket is None
        clocks.append(cost)
    assert row["cost"]["ordinary"] == STEPS and row["cost"]["paid"] == paid == EPOCHS * len(CLOCK)
    assert sum(r[1] == gold for r, gold in zip(records, official, strict=True)) == row["scores"]["first"]
    for i, outcome in enumerate(row["attainment"]):
        if outcome is not None:
            assert outcome[0] // PERIOD == i and outcome[1] == clocks[outcome[0]]
    return clocks


def audit_history(result, world, truth, archive):
    assert list(sorted(result["arms"])) == sorted(MODELS)
    tasks = world["tasks"]
    official = [independent_answer(q, truth) for q in tasks]
    menu = {t: [independent_answer(q, truth) for q in offers] for t, offers in world["offer"].items()}
    reference = result["arms"][REFERENCE]
    if archive is not None:
        saved = []
        for part in ("first", "last"):
            saved.extend(read(archive / f"{result['seed']}-{part}.json")["arms"][REFERENCE]["records"])
        assert reference["records"] == saved
    faults = set(truth["flipped"])
    assert len(faults) == result["error_count"]
    certs = [q[4:] for q in reference["records"] if q[4] is not None]
    numeric = 0
    for a, arm in result["arms"].items():
        clocks = causal_rows(arm, official, faults, menu)
        assert [q[4:] for q in arm["records"] if q[4] is not None] == certs
        assert arm["physical_peak"] <= 128 * 1024
        state = arm["weights"]
        if a != REFERENCE:
            count = control_counts(arm["records"], tasks, STEPS) if a == ANCHORED else [0, 0]
            assert state["public_controls"] == count
            assert arm["cost"].get("public_control_bits", 0) == sum(count)
            assert arm["resume"] and state["receipt_model"] == a
            for p, v in zip(state["points"], state["likelihood"], strict=True):
                assert abs(scalar_evidence(p, state["samples"], a, count) - v) < 3e-9, (result["seed"], a)
                numeric += 1
    for era, fork in enumerate(result["pairs"]):
        assert era == fork["era"]
        start = era * PERIOD + CLOCK[0]
        assert fork["controls"] == control_counts(reference["records"], tasks, start + 1)
        reach = reference["attainment"][era]
        for a, continuation in fork["branches"].items():
            window = continuation["rows"]
            assert len(window) == PERIOD - CLOCK[0]
            target = reach if reach is not None and reach[0] < start else None
            for time, prediction, gold, panel, cost, probability, bit, option, ticket in window:
                actual = reference["records"][time]
                assert gold == official[time] and [bit, option, ticket] == actual[3:]
                assert clocks[time] == cost and panel in range(25)
                current_receipt = time > start and time >= DELAY and tasks[time - DELAY]["date"] == era
                if current_receipt:
                    assert 0 < probability < 1
                else:
                    assert probability is None
                assert a != REFERENCE or prediction == actual[1]
                if target is None and panel >= TARGET:
                    target = [time, cost]
            assert target == continuation["attainment"], (a, era)
    return numeric


def samples_by_history(rows, seed):
    keys = defaultdict(list)
    for i, row in enumerate(rows):
        keys[row["cohort"], row["error_count"]].append(i)
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.choice(x, size=(20000, len(x))) for x in keys.values()])


def ranges(row, arm):
    found = []
    for low, high in INTERVALS:
        found.append(sum(pred == gold for e in row["pairs"]
                         for t, pred, gold, *_ in e["branches"][arm]["rows"] if low <= t % PERIOD < high))
    return np.array(found)


def pass_probability(row, arm):
    predictions = [(p, y) for e in row["pairs"] for _, _, _, _, _, p, y, _, _ in e["branches"][arm]["rows"]
                   if p is not None]
    brier = fsum((p - y) ** 2 for p, y in predictions)
    cross = -fsum(log(p if y else 1 - p) for p, y in predictions)
    return len(predictions), brier, cross


def eligibility(row, arm, fixed, subset):
    a = row["arms"][arm]["attainment"] if not fixed else [p["branches"][arm]["attainment"] for p in row["pairs"]]
    b = row["arms"][REFERENCE]["attainment"]
    group = [(i, j) for k, (i, j) in enumerate(zip(a, b, strict=True)) if k in subset]
    shared = [(i[1], j[1]) for i, j in group if i is not None and j is not None]
    return [sum(i is not None for i, _ in group), sum(j is not None for _, j in group), len(shared),
            sum(i for i, _ in shared), sum(j for _, j in shared)]


def cost_effect(rows, arm, fixed, focus, indexing):
    vectors = np.array([eligibility(r, arm, fixed, r["layout"] if focus else range(EPOCHS)) for r in rows])
    a, b, joint, c, d = [int(n) for n in vectors.sum(axis=0)]
    draws = vectors[indexing].sum(axis=1)
    valid = draws[:, 4] > 0
    savings = 100. * (d - c) / d if d else None
    return {"attained": [a, b], "common": joint, "feedback": [c, d],
            "savings": None if savings is None else ci(100. * (1 - draws[valid, 3] / draws[valid, 4]), savings)}


def report(rows, index):
    base = np.asarray([r["arms"][REFERENCE]["scores"]["first"] for r in rows])
    window_base = np.stack([ranges(r, REFERENCE) for r in rows])
    brier_base = np.asarray([pass_probability(r, REFERENCE) for r in rows])
    def effect(values, size):
        return ci(100 * values[index].sum(axis=1) / (size * len(rows)), 100 * values.sum() / (size * len(rows)))

    out = {}
    for name in MODELS:
        arm = [r["arms"][name] for r in rows]
        first = np.array([x["scores"]["first"] for x in arm])
        first_diff = first - base
        window = np.stack([ranges(r, name) for r in rows])
        chances = np.asarray([pass_probability(r, name) for r in rows])
        assert chances[:, 0].tolist() == brier_base[:, 0].tolist()
        n, bs, cross = chances.sum(axis=0)
        changes = chances[:, 1] - brier_base[:, 1]
        brier_diff = ci(changes[index].sum(axis=1) / chances[index, 0].sum(axis=1), changes.sum() / n)
        details = {g: int(sum(v for v, r in zip(first_diff, rows, strict=True) if r["cohort"] == g))
                   for g in dict.fromkeys(r["cohort"] for r in rows)}
        old0 = np.array([sum(r["uncompressed"][:-1]) for r in arm])
        old1 = np.array([sum(r["final"][:-1]) for r in arm])
        restored = np.array([sum(r["final"]) for r in arm])
        deleted = np.array([sum(r["erased"]) for r in arm])
        worst = min((j - i, r["seed"], e) for x, r in zip(arm, rows, strict=True)
                    for e, (i, j) in enumerate(zip(x["uncompressed"][:-1], x["final"][:-1], strict=True)))
        full = cost_effect(rows, name, False, False, index)
        advance = (name != REFERENCE and first_diff.sum() > 0 and sum(v > 0 for v in details.values()) >= 2
                   and full["feedback"][0] < full["feedback"][1]
                   and full["attained"][0] >= full["attained"][1])
        out[name] = {
            "first": int(first.sum()), "difference": effect(first_diff, STEPS), "cohort_differences": details,
            "early_fixed": [{"offset": [low, hi], "correct": int(window[:, j].sum()), "total": len(rows)*EPOCHS*(hi-low),
                             "difference": effect(window[:, j] - window_base[:, j], EPOCHS * (hi - low))}
                            for j, (low, hi) in enumerate(INTERVALS)],
            "cost_fixed": cost_effect(rows, name, True, False, index), "cost_closed": full,
            "cost_layout": cost_effect(rows, name, False, True, index),
            "receipt_calibration": {"n": int(n), "brier": round(bs/n, 9), "log_loss": round(cross/n, 9),
                                    "brier_difference_x100": {k:(round(v * 100, 6) if isinstance(v,float) else [round(z*100,6) for z in v])
                                                              for k,v in brier_diff.items()}},
            "no_retrieval": effect(restored - deleted, EPOCHS * 24),
            "old": effect(old1 - old0, (EPOCHS - 1) * 24),
            "worst": [worst[1], worst[2] + 1, round(100 * worst[0] / 24, 6)],
            "old_totals": [int(old0.sum()), int(old1.sum())],
            "closed_totals": [int(restored.sum()), int(deleted.sum())],
            "private_bytes": max(r["physical_peak"] for r in arm),
            "buy_count": sum(r["cost"]["paid"] for r in arm),
            "weak_updates": sum(r["cost"].get("updates", 0) - r["cost"].get("certified_updates", 0) for r in arm),
            "public_control_bits": sum(r["cost"].get("public_control_bits", 0) for r in arm),
            "screen": bool(advance)}
    return out


def audit(study, archives):
    design = read(study / "design.json")
    rows, states = [], 0
    for cohort, archive in zip(ARCHIVES, archives, strict=True):
        for f, digest in design["archives"][cohort].items():
            assert sha(archive / f) == digest
        method = read(archive / "method.json")
        nonce = read(archive / "draw.json")["nonce"]
        for seed in method["seeds"]:
            row = read(study / f"{cohort}-{seed}.json")
            assert (row["seed"], row["cohort"]) == (seed, cohort)
            world, truth = make_world(seed, nonce, method["errors"][str(seed)])
            states += audit_history(row, world, truth, archive)
            rows.append(row)
    index = samples_by_history(rows, design["bootstrap"])
    scores = report(rows, index)
    passed = [a for a, score in scores.items() if score["screen"]]
    choice = max(passed, key=lambda a: (scores[a]["first"], -scores[a]["cost_closed"]["feedback"][0])) if passed else None
    return {"cohorts": len(archives), "histories": len(rows), "forks": len(rows) * EPOCHS,
            "scalar_likelihood_checks": states, "scores": scores, "selected": choice,
            "design": sha(study / "design.json")}


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path, action="append", required=True)
    args = p.parse_args()
    result = audit(args.root, args.archive)
    store(args.out, result)
    for arm, s in result["scores"].items():
        print(arm, s["first"], s["cohort_differences"], s["cost_closed"],
              "receipt Brier", s["receipt_calibration"]["brier"], flush=True)
    print("Screen choice", result["selected"], flush=True)
