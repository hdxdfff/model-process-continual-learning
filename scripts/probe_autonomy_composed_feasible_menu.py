"""Development-only full-menu forks and cross-cohort certificate ranking."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_feasible import certified_value
from scripts.autonomy_composed_rank import example, make_world, stamp
from scripts.diagnose_autonomy_composed_feasible import WINDOW, forced_window, scheduled
from scripts.run_autonomy_composed_feasible import stream
from scripts.run_autonomy_composed_posterior_qwen import calls, committed
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import ci


def feature_matrix(first, future, law):
    entropy = -(law * np.log(np.maximum(law, 1e-15))).sum(axis=1)
    return np.round(np.column_stack((first, future, entropy, law.max(axis=1),
                                     (law == 0).sum(axis=1), (law * law).sum(axis=1))), 10)


def examine(root, cohort):
    ledger, seal = committed(root)
    for seed in ledger["seeds"]:
        world, truth = make_world(seed, seal, ledger["errors"][str(seed)])
        method = {"price": (.010, .015), "target_weight": 0.}
        raw = calls(root, seed, PART) | calls(root, seed, STEPS)
        origin = stream(seed, "exact-fixed", world, truth, method, raw)
        cases = []
        allowed = {clock: scheduled(seed, f"menu:{clock}") for clock in CLOCK}
        for t in range(STEPS):
            origin.begin()
            era, offset = divmod(t, PERIOD)
            if offset in allowed and era in allowed[offset]:
                anchor = origin.snapshot()
                cards = [example(v) for v in world["offer"][str(t)]]
                pre, after, laws, base, pending = certified_value(origin.actor, cards, t, 0.)
                features = feature_matrix(pre, after, laws)
                paid = []
                actions = (-1, 0, 1, 2, 3)
                for a in actions:
                    fixed_next = era * PERIOD + CLOCK[1]
                    forced = ({fixed_next: (fixed_next // 2) % 4} if offset == CLOCK[0] else {}) | {t: a}
                    paid.append(forced_window(origin, method, "exact-fixed", anchor, forced))
                assert all(x["origin"] == t and x["end"] == t + WINDOW for x in paid)
                assert all(x["incurred"] == paid[0]["incurred"] + 1 for x in paid[1:])
                assert [v["pay"][0][1] for v in paid] == list(actions)
                cases.append({"clock": t, "prefix": stamp(anchor), "base": [round(base, 10), round(pending, 10)],
                              "public_value": after.tolist(), "feasible_rows": laws.tolist(),
                              "inputs": features.tolist(), "results": paid})
            origin.move()
        print("All allowable certificates explored on development history", cohort, seed, flush=True)
        yield {"cohort": cohort, "seed": seed, "cases": cases}


def train(rows):
    """A ridge regression on within-menu answer differences uses no option identities."""
    x = np.stack([a["inputs"] for a in rows])
    y = np.asarray([[r["counts"][0] for r in a["results"][1:]] for a in rows])
    centered = x - x.mean(axis=1, keepdims=True)
    width = np.maximum(np.sqrt((centered ** 2).mean(axis=(0, 1))), 1e-9)
    design = (centered / width).reshape(-1, x.shape[-1])
    value = (y - y.mean(axis=1, keepdims=True)).ravel()
    coef = np.linalg.solve(design.T @ design + np.eye(design.shape[-1]) * 4., design.T @ value)
    return coef / width


def evaluate(tracks, clock):
    tables = []
    coef = []
    for test in ("previous", "new"):
        learning = [case for item in tracks if item["cohort"] != test
                    for case in item["cases"] if case["clock"] % PERIOD == clock]
        coef.append([test, np.round(train(learning), 9).tolist()])
    for row in tracks:
        key = row["cohort"]
        current = [case for case in row["cases"] if case["clock"] % PERIOD == clock]
        weights = next(np.asarray(v) for k, v in coef if k == key)
        outcomes = []
        for x in current:
            first = np.asarray([q["counts"][0] for q in x["results"]])
            options = np.asarray(x["inputs"])
            t = x["clock"]
            fixed_index = (t // 2) % 4
            rank_index = int(np.round(options @ weights, 9).argmax())
            value_index = int(np.asarray(x["public_value"]).argmax())
            options_by = (fixed_index, value_index, rank_index)
            ready = [q["attainment"] is not None for q in x["results"]]
            late = [q["attainment"][1] if q["attainment"] else None for q in x["results"]]
            outcomes.append({"clock": t, "choices": list(options_by),
                             "window": first.tolist(), "attained": ready, "confirmations": late})
        tables.append({"seed": row["seed"], "cohort": key, "windows": outcomes})
    named = ("fixed", "public_value", "held_ridge")
    stats = {}
    for cohort in ("previous", "new"):
        just = [row for row in tables if row["cohort"] == cohort]
        outcomes = [case for row in just for case in row["windows"]]
        score = np.asarray([[sum(case["window"][case["choices"][i] + 1] for case in row["windows"])
                             for i in range(3)] for row in just])
        rng = np.random.default_rng(772329 + clock)
        by_fault = [rng.choice(np.arange(i, len(just), 3), size=(20000, len(just) // 3)) for i in range(3)]
        draw = np.hstack(by_fault)
        volume = WINDOW * len(outcomes)
        changes = score[:, 2] - score[:, 1]
        stats[cohort] = {"windows": len(outcomes), "first_total": volume,
                         "cost_matched": dict(zip(named, score.sum(axis=0).tolist(), strict=True)),
                         "held_ridge_vs_value": ci(100 * changes[draw].sum(axis=1) / volume,
                                                   100 * changes.sum() / volume),
                         "hindsight_best_paid": sum(max(x["window"][1:]) for x in outcomes),
                         "wait": sum(x["window"][0] for x in outcomes),
                         "wait_matches_or_beats_value": sum(x["window"][0] >= x["window"][x["choices"][1] + 1]
                                                           for x in outcomes),
                         "all_paid_tied": sum(len(set(x["window"][1:])) == 1 for x in outcomes),
                         "wait_attainment": sum(x["attained"][0] for x in outcomes),
                         "value_attainment": sum(x["attained"][x["choices"][1] + 1] for x in outcomes)}
    return {"summary": stats, "coefficients_by_test_cohort": coef, "validation": tables}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    cases = [*examine(a.previous, "previous"), *examine(a.new, "new")]
    assert len({r["seed"] for r in cases}) == len(cases) == 12
    results = {str(c): evaluate(cases, c) for c in CLOCK}
    store(a.out, {"comparisons": results, "examples": cases, "phase": "post-main-development"})
    print({k: p["summary"] for k, p in results.items()}, flush=True)
