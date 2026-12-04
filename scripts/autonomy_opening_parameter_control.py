"""Fit separate legal decisions from realised trajectories of a three-stage fork."""

from functools import lru_cache

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import choices, prior_observations, score_set
from scripts.autonomy_composed_refresh_schedule import MASS, WIDTH
from scripts.autonomy_early_factor_learning import FEE_WEIGHT, RETENTION_WEIGHT, choice_scores


GUARDS = (0., .2, .5, 1., None)
PENALTY = .15
FOLDS = 4
OBSERVATIONS = 32


@lru_cache(maxsize=1)
def training_cards():
    return prior_observations(OBSERVATIONS, "public-opening-write-comparison-v1")


def opening_features(actor, prior, current):
    points, mass, log = prior.view(actor)
    compact = reduced_support(points, mass, WIDTH)
    rows, ties, codes = training_cards()
    ballots = np.take_along_axis(codes, choices(points, rows, ties), axis=1)
    probability = np.column_stack([(ballots == c) @ mass for c in range(6)])
    full = probability.argmax(axis=1)
    approximate = score_set(compact, MASS, rows, ties, codes)
    selected = np.arange(len(full))
    risk = [float(probability[selected, x].mean()) for x in (full, approximate)]
    if current[0] == actor.epoch:
        code = current[4][choices(points, current[3], current[-1])]
        probabilities = np.bincount(code, weights=mass, minlength=6)
        short = int(score_set(compact, MASS, current[3], current[-1], current[4]))
        available = [float(probabilities.max()), float(probabilities[short])]
    else:
        available = [0., 0.]
    different = float((full != approximate).mean())
    state = [np.log1p(log[2]), log[3], float(actor.prior @ actor.rates)]
    return np.round([[0., available[0], risk[0], 0., 0., 0., 0.],
                     [1., available[1], risk[1], different, *state]], 8).tolist()


def acquisition_features(actor, prior, offers, present, clock):
    points, mass, law = prior.view(actor)
    forecast = choice_scores(actor, offers, present, clock, (points, mass))
    physical = -first_passage(actor, offers, clock)[1:, -2]
    observed = []
    for candidate, (value, baseline) in zip(offers, zip(forecast, physical, strict=True), strict=True):
        values = candidate[4][choices(points, candidate[3], candidate[-1])]
        probabilities = np.bincount(values, weights=mass, minlength=6)
        base = candidate[4][choices(actor.points, candidate[3], candidate[-1])]
        other = np.bincount(base, weights=actor.weights(), minlength=6)
        entropy = float(-(probabilities * np.log(probabilities.clip(1e-12))).sum())
        separation = .5 * float(np.abs(probabilities - other).sum())
        observed.append([value, baseline, entropy, probabilities.max(), separation,
                         law[3] * value, law[3] * entropy])
    return int(physical.argmax()), np.round(observed, 8).tolist()


def value(result):
    hits, fee, recall = result
    return hits - FEE_WEIGHT * fee + RETENTION_WEIGHT * recall


def predict(node, fitted):
    x = np.asarray(node["features"])
    x = x - x[node["base"]]
    return (x / fitted["scale"] @ fitted["weights"]).round(8)


def pick(node, fitted):
    if fitted["margin"] is None:
        return node["base"]
    scores = predict(node, fitted)
    best = int(scores.argmax())
    return best if scores[best] > fitted["margin"] else node["base"]


def regress(group):
    xs, ys = [], []
    for node, outcomes in group:
        x = np.asarray(node["features"])
        totals = np.asarray([value(y) for y in outcomes])
        xs.extend(x - x.mean(axis=0))
        ys.extend(totals - totals.mean())
    x = np.asarray(xs)
    scale = np.maximum(x.std(axis=0), 1e-6)
    z = x / scale
    weights = np.linalg.solve(z.T @ z + PENALTY * len(z) * np.eye(z.shape[1]), z.T @ ys)
    return {"scale": scale.round(10).tolist(), "weights": weights.round(10).tolist()}


def fit_stage(sections):
    """Fit on entire histories and choose the abstention margin by held histories."""
    groups = [i // 3 % FOLDS for i in range(len(sections))]
    forecasts = []
    for fold in range(FOLDS):
        train = [node for i, s in enumerate(sections) if groups[i] != fold for node in s]
        forecasts.append(regress(train))
    grid = []
    for margin in GUARDS:
        delta = np.zeros(3, dtype=int)
        changed = 0
        for i, items in enumerate(sections):
            model = forecasts[groups[i]] | {"margin": margin}
            for node, outcomes in items:
                chosen = pick(node, model)
                delta += np.asarray(outcomes[chosen]) - outcomes[node["base"]]
                changed += int(chosen != node["base"])
        grid.append({"margin": margin, "difference": delta.tolist(), "choices": changed,
                     "value": round(value(delta), 8)})
    best = max(grid, key=lambda x: (x["value"], x["difference"][0], -x["difference"][1], -x["choices"]))
    out_of_fold = [forecasts[group] | {"margin": best["margin"]} for group in groups]
    final = regress([node for s in sections for node in s])
    return final | {"margin": best["margin"], "grid": grid}, out_of_fold


def fit_profile(histories):
    second = [[(first["next"], [cell["result"] for cell in first["leaves"]])
              for root in h["roots"] for sched in root["timings"] for first in sched["purchases"]]
              for h in histories]
    final_second, held_second = fit_stage(second)

    def realised(first, model):
        return first["leaves"][pick(first["next"], model)]["result"]

    first = [[(sched["next"], [realised(option, second_model) for option in sched["purchases"]])
             for root in h["roots"] for sched in root["timings"]]
             for h, second_model in zip(histories, held_second, strict=True)]
    final_first, held_first = fit_stage(first)
    timing = [[(root["node"], [realised(s["purchases"][pick(s["next"], first_model)], second_model)
                              for s in root["timings"]]) for root in h["roots"]]
              for h, first_model, second_model in zip(histories, held_first, held_second, strict=True)]
    final_timing, _ = fit_stage(timing)
    return {"open": final_timing, "first": final_first, "second": final_second}


def follow(root, profile):
    t = pick(root["node"], profile["open"])
    timing = root["timings"][t]
    f = pick(timing["next"], profile["first"])
    first = timing["purchases"][f]
    s = pick(first["next"], profile["second"])
    return first["leaves"][s]["result"], [t, f != timing["next"]["base"], s != first["next"]["base"]]


def blocked_profile(histories):
    oof = []
    groups = [i // 3 % FOLDS for i in range(len(histories))]
    for fold in range(FOLDS):
        train = [h for h, group in zip(histories, groups, strict=True) if group != fold]
        test = [h for h, group in zip(histories, groups, strict=True) if group == fold]
        model = fit_profile(train)
        counts = np.zeros(3, dtype=int)
        delta = np.zeros(3, dtype=int)
        for h in test:
            for root in h["roots"]:
                t = root["timings"][0]
                f = t["purchases"][t["next"]["base"]]
                default = f["leaves"][f["next"]["base"]]["result"]
                actual, changed = follow(root, model)
                delta += np.asarray(actual) - default
                counts += changed
        oof.append({"fold": fold, "difference": delta.tolist(), "choices": counts.tolist(),
                    "value": round(value(delta), 8)})
    return {"profile": fit_profile(histories), "out_of_fold": oof}
