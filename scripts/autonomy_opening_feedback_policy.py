"""Summarize the lawful outcomes of a first certificate and its queued weak receipts."""

from functools import lru_cache
from math import comb
from random import Random

import numpy as np

from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_rank import EPOCHS, PERIOD, TARGET
from scripts.autonomy_opening_reissue_prior import MARGIN, REWARD, RIDGE, quantiles
from scripts.autonomy_second_proof_readout import centered, estimate, selected
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS


SIZE = 24
PANEL = 16
OPTIONS = 8
FIELDS = 8
QUALIFICATION = np.array([
    sum(comb(24, k) * (i / PANEL) ** k * (1. - i / PANEL) ** (24 - k) for k in range(TARGET, 25))
    for i in range(PANEL + 1)
])


@lru_cache(maxsize=1)
def public_queries():
    return prior_observations(PANEL, "opening-feedback-mediation-public-v1")


def compress(points, mass):
    mass = np.asarray(mass, dtype=float)
    assert 0 < len(points) == len(mass) and abs(float(mass.sum()) - 1.) < 2e-10
    if len(points) > SIZE:
        select = quantiles(mass, SIZE)
        coordinates, counts = np.unique(np.asarray(points)[select], axis=0, return_counts=True)
        return [coordinates.tolist(), (counts / SIZE).tolist()]
    return [np.asarray(points).tolist(), mass.tolist()]


def codes(points, item):
    return item[4][choices(points, item[3], item[-1])]


def expectations(head, menu, task, waiting, rate):
    """Each weighted leaf retains the probability of its own public outcomes."""
    points, mass = map(np.asarray, head)
    fields, ties, alphabet = public_queries()
    panel = np.take_along_axis(alphabet, choices(points, fields, ties), axis=1)
    assert (PANEL, len(points)) == panel.shape and len(waiting) == 2
    ballots = np.eye(6)[panel.T].reshape(len(points), -1)
    task_labels = None if task is None else np.eye(6)[codes(points, task)]
    weak = np.asarray([np.where(codes(points, item) == answer, 1. - rate, rate) for item, answer in waiting])
    result = []
    for item in menu:
        label = codes(points, item)
        law = mass * (np.arange(6)[:, None] == label)
        seen = law.sum(axis=-1)
        immediate = 0. if task_labels is None else (law @ task_labels).max(axis=-1).sum()
        entropy = -(seen * np.log(np.maximum(seen, 1e-30))).sum()
        peak = np.zeros_like(law)
        forecast = [immediate, entropy]
        for window in range(3):
            vote = (law @ ballots).reshape(-1, PANEL, 6).round(12).argmax(axis=-1)
            hits = (vote[:, :, None] == panel).sum(axis=1)
            peak = np.maximum(peak, QUALIFICATION[hits])
            forecast.extend(((law * hits).sum() / PANEL, (law * peak).sum()))
            if window < len(weak):
                bit = weak[window]
                law = np.concatenate((law * (1. - bit), law * bit))
                peak = np.concatenate((peak, peak))
        assert abs(float(law.sum()) - 1.) < 2e-10
        result.append(forecast)
    table = np.asarray(result).round(10)
    assert table.shape == (4, FIELDS)
    return table


def design(heads, menu, task, waiting, rate, base, era, recurring):
    law = np.array([expectations(head, menu, task, waiting, rate) for head in heads])
    consensus = .5 * (law[0] + law[1])
    gap = np.abs(law[0] - law[1])
    features = []
    for i in range(4):
        data = np.r_[i == base, consensus[i], gap[i], era / (EPOCHS - 1), recurring, rate]
        for use_mask in (False, True):
            features.append(np.r_[data, use_mask * np.r_[1., data]].round(10))
    robustness = np.min(.45 * law[..., 0] + .65 * law[..., 3] + .35 * law[..., 5] + .35 * law[..., 7]
                        + .5 * law[..., 6], axis=0)
    return {"law": law.tolist(), "features": np.asarray(features).tolist(), "robust": robustness.round(10).tolist()}


def decision(arm, base, plan, seed, clock, fitted=None):
    if arm in ("mask-first-write", "forecast-mask"):
        option = base if arm == "mask-first-write" else int(np.argmax(plan["robust"]))
        return 2 * option + 1, []
    if arm == "forecast-pending":
        return 2 * int(np.argmax(plan["robust"])), []
    if arm == "random-certificate-write":
        return Random(f"opening-feedback-action-v1:{seed}:{clock}").randrange(OPTIONS), []
    if arm == "learned-certificate-write":
        scores = (np.asarray(plan["features"]) @ np.asarray(fitted["coefficient"])).round(9)
        best = int(scores.argmax())
        return (best if scores[best] - scores[2 * base] > fitted["margin"] else 2 * base), scores.tolist()
    return 2 * base, []


def fit(histories):
    cases = [case for trace in histories for case in trace["anchors"]]
    group = np.asarray([(i // 3) % 4 for i in range(len(histories)) for _ in histories[i]["anchors"]])
    shift = np.asarray([case["clock"] // PERIOD in SHIFTS for case in cases])
    x = np.asarray([case["record"]["plan"]["features"] for case in cases])
    y = np.asarray([[leaf["value"] for leaf in case["choices"]] for case in cases], dtype=int)
    base = np.asarray([2 * case["record"]["base"] for case in cases])
    xx, yy = centered(x), centered(y[..., :3] @ REWARD)

    def changes(mask, take):
        values = y[np.flatnonzero(mask), take] - y[np.flatnonzero(mask), base[mask]]
        return [*values.sum(axis=0).tolist(), int(values[shift[mask], 1].sum()),
                int((take // 2 != base[mask] // 2).sum()), int((take % 2).sum())]

    def predict(train, test, ridge, margin):
        return selected(x[test], base[test], estimate(xx[train], yy[train], ridge), margin)

    def tune(mask):
        scores = []
        for ridge in RIDGE:
            for margin in MARGIN:
                trial = base.copy()
                for k in sorted(set(group[mask])):
                    held = mask & (group == k)
                    trial[held] = predict(mask & ~held, held, ridge, margin)
                delta = changes(mask, trial[mask])
                rank = [round(float(np.asarray(delta[:3]) @ REWARD), 7),
                        delta[0], -delta[1], -delta[5] - delta[6], ridge, margin]
                scores.append({"ridge": ridge, "margin": margin, "change": delta, "rank": rank})
        return max(scores, key=lambda q: q["rank"]), scores

    full = np.ones(len(group), dtype=bool)
    trial, fold = base.copy(), []
    for k in range(4):
        held = group == k
        chosen, _ = tune(~held)
        take = predict(~held, held, chosen["ridge"], chosen["margin"])
        trial[held] = take
        fold.append({"fold": k, "ridge": chosen["ridge"], "margin": chosen["margin"],
                     "change": changes(held, take)})
    final, grid = tune(full)
    best_quality = y[..., 0].argmax(axis=1)
    best_fee = y[..., 1].argmin(axis=1)
    return {"ridge": final["ridge"], "margin": final["margin"], "grid": grid, "folds": fold,
            "coefficient": estimate(xx, yy, final["ridge"]).round(10).tolist(),
            "out_of_fold": changes(full, trial), "base": y[np.arange(len(y)), base].sum(axis=0).tolist(),
            "hindsight_quality": changes(full, best_quality), "hindsight_fee": changes(full, best_fee)}
