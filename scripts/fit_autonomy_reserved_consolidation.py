"""Fit the two decision levels on independent whole-history folds."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_reserved_consolidation import (
    ALLOCATION_FEATURES, ARMS, MENU, OFFER_FEATURES, PRIMARY, REFERENCE, choose_offer, choose_reserve,
)
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_reserved_consolidation import inputs
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_verified_value_replay import read, sha


OUTCOMES = ("current", "later", "old", "capped_feedback", "coverage")
UTILITY = np.asarray([1., 1., 0., -.25, .50])
FOLDS = 6
RIDGE = 8.


def utility(branch):
    return float(np.asarray(branch["outcome"]) @ UTILITY)


def regress(x, y, intercept):
    scale = np.maximum(np.std(x, axis=0), .02)
    if intercept:
        center = np.mean(x, axis=0)
        design = np.column_stack([np.ones(len(x)), (x - center) / scale])
    else:
        center = np.zeros(x.shape[1])
        design = x / scale
    penalty = RIDGE * np.eye(design.shape[1])
    if intercept:
        penalty[0, 0] = 0.
    estimate = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return {"center": np.round(center, 10).tolist(), "scale": np.round(scale, 10).tolist(),
            "coef": np.round(estimate, 10).tolist()}


def fit_offers(histories):
    x, y = [], []
    for history in histories:
        for node in history["nodes"]:
            for state in node["by_allocation"]:
                base = state["reference"]
                vectors = np.asarray(state["offers"])
                values = np.asarray([utility(branch) for branch in state["branches"]])
                x.extend(vectors - vectors[base])
                y.extend(values - values[base])
    return regress(np.asarray(x), np.asarray(y), False)


def actions(node, offer=None):
    return [state["reference"] if offer is None else choose_offer(state["reference"], state["offers"], offer)[0]
            for state in node["by_allocation"]]


def train(histories):
    # The allocation teacher uses only later decisions estimated from histories
    # outside the one producing the allocation label.
    inner = {f: fit_offers([h for h in histories if h["fold"] != f]) for f in {h["fold"] for h in histories}}
    x, baseline, joint = [], [], []
    for h in histories:
        for node in h["nodes"]:
            x.append(node["state"])
            for offered, output in ((None, baseline), (inner[h["fold"]], joint)):
                value = [utility(s["branches"][a]) for s, a in zip(node["by_allocation"], actions(node, offered), strict=True)]
                output.append(value[1] - value[0])
    features = np.asarray(x)
    return {"allocation": {"fixed-offer": regress(features, np.asarray(baseline), True),
                           "with-offer": regress(features, np.asarray(joint), True)},
            "offer": fit_offers(histories)}


def choose(history, model):
    recipes = (*ARMS, "diagnostic-oracle")
    totals = np.zeros((len(recipes), len(OUTCOMES)), dtype=int)
    changes = np.zeros((len(recipes), 2), dtype=int)
    decisions = []
    for node in history["nodes"]:
        state = node["by_allocation"]
        trace = []
        for i, arm in enumerate(recipes):
            if arm == "diagnostic-oracle":
                b, a = max(((b, a) for b in (0, 1) for a in range(MENU)),
                           key=lambda pair: utility(state[pair[0]]["branches"][pair[1]]))
            else:
                b = int(choose_reserve(arm, node["state"], model, history["seed"], node["clock"])[0])
                a = actions(node, model["offer"] if arm in ("second-only", PRIMARY) else None)[b]
            totals[i] += state[b]["branches"][a]["outcome"]
            changes[i] += [b, int(a != state[b]["reference"])]
            trace.append([b, a])
        decisions.append(trace)
    return {"seed": history["seed"], "error_count": history["error_count"], "cohort": "reserve-crossfit",
            "fold": history["fold"], "values": totals.tolist(), "actions": decisions, "changed": changes.tolist()}


def fold_input(root, draw):
    history = read(root / "capture.json")["history"]
    assert [h["seed"] for h in history] == draw["seeds"]
    strata = {}
    for level in (0, 16, 32):
        seeds = sorted(s for s in draw["seeds"] if draw["errors"][str(s)] == level)
        assert len(seeds) % FOLDS == 0
        strata.update({s: i % FOLDS for i, s in enumerate(seeds)})
    result = []
    for h in history:
        seed = h["seed"]
        path = root / f"run-{seed}.json.gz"
        assert sha(path) == h["file"]
        result.append(load_gzip(path) | {"seed": seed, "error_count": draw["errors"][str(seed)], "fold": strata[seed]})
    return result


def fit(root, profile, report):
    cfg, draw = inputs(root)
    assert cfg["cohort"] == "train"
    all_histories = fold_input(root, draw)
    outer = {i: train([h for h in all_histories if h["fold"] != i]) for i in range(FOLDS)}
    checked = [choose(h, outer[h["fold"]]) for h in all_histories]
    model = {"input": sha(root / "input.json"), "model": train(all_histories),
             "fields": {"allocation": list(ALLOCATION_FEATURES), "offer": list(OFFER_FEATURES)}}
    durable(profile, model)
    indices = samples_by_history(checked, cfg["bootstrap"])
    values = np.asarray([r["values"] for r in checked])
    changes = np.asarray([r["changed"] for r in checked]).sum(axis=0)
    variants = (*ARMS, "diagnostic-oracle")
    result = {}
    for position, arm in enumerate(variants):
        difference = values[:, position] - values[:, 0]
        low, high = np.percentile(difference[indices].sum(axis=1), (2.5, 97.5), axis=0)
        result[arm] = {
            "totals": dict(zip(OUTCOMES, values[:, position].sum(axis=0).tolist(), strict=True)),
            "delta": {key: [int(value), round(float(a), 6), round(float(b), 6)] for key, value, a, b
                      in zip(OUTCOMES, difference.sum(axis=0), low, high, strict=True)},
            "changed": changes[position].tolist(),
        }
    durable(report, {"input": model["input"], "fit": sha(profile), "conditions": result, "histories": checked})
    print({arm: result[arm] for arm in (REFERENCE, "reserve", "learned-reserve", "second-only", PRIMARY,
                                       "diagnostic-oracle")}, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fit", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    fit(a.root, a.fit, a.out)
