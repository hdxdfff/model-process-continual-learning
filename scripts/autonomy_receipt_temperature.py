"""Train receipt actions from lawful predictors and matched development outcomes."""

from random import Random

import numpy as np


POWERS = (1., .5, 0.)
NAMES = ("full", "half", "keep")
MARGINS = (0., .035, .075, .15)
PENALTIES = (.25, 1., 4.)
FEE = .35
RETENTION = .05


def effective_error(error, power):
    """A Bernoulli channel whose likelihood has the same normalized power update."""
    if power in (0., 1.):
        return float(error)
    assert power == .5 and 0. < error < .5
    odds = np.sqrt(error / (1. - error))
    return float(odds / (1. + odds))


def statistics(mass, mask, numeric, bit, error, offset, conditioned):
    """All inputs refer to the representation and observation at the receipt clock."""
    agreement = float(mass @ mask)
    received = agreement if bit else 1. - agreement
    check = numeric if bit else 1. - numeric
    observed = error + (1. - 2. * error) * received
    shifted = mass * np.where(mask == bit, 1. - error, error)
    shifted /= shifted.sum()
    effective = 1. / float(mass @ mass) / len(mass)
    new_effective = 1. / float(shifted @ shifted) / len(mass)
    return np.round([float(bit), float(conditioned), error, agreement, numeric, observed,
                     effective, new_effective, offset], 10).tolist()


def features(row):
    bit, conditioned, error, matched, numeric, observed, effective, after, offset = row
    agree = matched if bit else 1. - matched
    full = numeric if bit else 1. - numeric
    early = float(offset < 6)
    before_second = float(6 <= offset < 8)
    after_final = float(offset > 17)
    return np.asarray([1., conditioned, early, before_second, after_final, bit,
                       np.clip(-np.log(max(observed, 1e-10)) / 3., 0., 2.), agree, full,
                       full - agree, error * 10., effective, after, after - effective,
                       (full - agree) * early, (after - effective) * early,
                       (full - agree) * after_final])


def predict(row, fit):
    if not fit["enabled"]:
        return 0, [0., 0., 0.]
    x = features(row)
    values = np.r_[0., np.asarray(fit["coef"]) @ x].round(9)
    best = int(values.argmax())
    return (best if values[best] > fit["margin"] else 0), values.tolist()


def decide(mode, row, fit, seed, clock):
    if mode == "learned":
        return predict(row, fit)
    if mode == "random":
        return Random(f"receipt-power-v1:{seed}:{clock}").randrange(len(POWERS)), [0.] * len(POWERS)
    return NAMES.index(mode), [0.] * len(POWERS)


def design(histories):
    x, targets, cohorts = [], [], []
    for h in histories:
        for p in h["anchors"]:
            values = np.asarray([leaf["value"] for leaf in p["branches"]], dtype=float)
            x.append(features(p["receipt"]["signal"]))
            targets.append(values - values[0])
            cohorts.append(h["fold"])
    return np.asarray(x), np.asarray(targets), np.asarray(cohorts)


def net(gain):
    return gain[..., 0] - FEE * gain[..., 1] + RETENTION * gain[..., 2]


def coefficients(x, val, ridge):
    diagonal = np.eye(x.shape[1]) * ridge
    diagonal[0, 0] = .01 * ridge
    fitted = np.linalg.solve(x.T @ x + diagonal, x.T @ net(val[:, 1:, :])).T
    return fitted.round(9).tolist()


def policy_value(x, val, coef, margin):
    v = np.column_stack((np.zeros(len(x)), x @ np.asarray(coef).T)).round(9)
    take = v.argmax(axis=1)
    take[v[np.arange(len(v)), take] <= margin] = 0
    gain = val[np.arange(len(v)), take].sum(axis=0).astype(int)
    return gain.tolist() + np.bincount(take, minlength=len(POWERS)).tolist()


def select(x, val, folds):
    models = []
    for penalty in PENALTIES:
        entries = []
        for fold in np.unique(folds):
            held = folds == fold
            entries.append((x[held], val[held], coefficients(x[~held], val[~held], penalty)))
        for margin in MARGINS:
            outcomes = np.sum([policy_value(a, b, c, margin) for a, b, c in entries], axis=0)
            models.append({"penalty": penalty, "margin": margin, "outcomes": outcomes.tolist()})
    best = max(models, key=lambda q: (round(float(net(np.asarray(q["outcomes"][:3]))), 8),
                                      q["outcomes"][0], -sum(q["outcomes"][4:]), q["margin"], q["penalty"]))
    return best, models


def fit_policy(histories):
    x, val, folds = design(histories)
    assert len(np.unique(folds)) == 4
    outer = []
    for fold in np.unique(folds):
        test = folds == fold
        chosen, _ = select(x[~test], val[~test], folds[~test])
        coef = coefficients(x[~test], val[~test], chosen["penalty"])
        value = policy_value(x[test], val[test], coef, chosen["margin"])
        outer.append({"fold": int(fold), "penalty": chosen["penalty"], "margin": chosen["margin"], "value": value})
    best, grid = select(x, val, folds)
    honest = np.asarray([r["value"] for r in outer]).sum(axis=0)
    return {"enabled": bool(honest[0] > 0 and net(honest[:3]) > 0),
            "honest": honest.tolist(), "folds": outer,
            "penalty": best["penalty"], "margin": best["margin"], "grid": grid,
            "coef": coefficients(x, val, best["penalty"])}
