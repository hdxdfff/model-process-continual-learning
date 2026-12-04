"""Fit a period action from paired development outcomes after the first receipt."""

from random import Random

import numpy as np

from scripts.autonomy_receipt_temperature import MARGINS, features, net


HALF = 1
ACTIONS = 8
PENALTIES = (.25, 1., 4., 16.)


def encode(signal, eligible, age):
    base = features(signal)
    picked = base[[0, 1, 5, 6, 7, 8, 9, 10, 11, 13]]
    return np.r_[picked, float(eligible), age, age * age, float(eligible) * picked[[3, 6, 9]]]


def choices(eligible):
    return tuple(range(ACTIONS if eligible else 2))


def choose(mode, x, eligible, seed, clock, fit):
    legal = choices(eligible)
    if isinstance(mode, int):
        return mode if mode in legal else mode % 2, []
    if mode == "random":
        return Random(f"receipt-cycles-v1:{seed}:{clock}").choice(legal), []
    if mode == "rule":
        return (HALF + 2 * int(eligible and x[6] > 0.12)), []
    assert mode == "learned"
    if not fit["enabled"]:
        return HALF, []
    gains = (np.asarray(fit["coef"])[list(legal)] @ x).round(9)
    high = int(gains.argmax())
    return (high if gains[high] > fit["margin"] else HALF), gains.tolist()


def table(histories):
    design, values, folds = [], [], []
    for h, row in enumerate(histories):
        for anchor in row["anchors"]:
            x = anchor["features"]
            y = np.full((ACTIONS, 3), np.nan)
            for a, leaf in anchor["paths"].items():
                y[int(a)] = leaf["value"]
            design.append(x)
            values.append(y - y[HALF])
            folds.append((h // 3) % 4)
    return np.asarray(design), np.asarray(values), np.asarray(folds)


def regress(x, y, ridge):
    penalty = np.eye(x.shape[1]) * ridge
    penalty[0, 0] *= .01
    fitted = []
    for a in range(ACTIONS):
        good = np.isfinite(y[:, a, 0])
        src = x[good]
        co = np.linalg.solve(src.T @ src + penalty, src.T @ net(y[good, a]))
        fitted.append(co.round(9).tolist())
    return fitted


def grade(x, y, coef, margin):
    gains = (x @ np.asarray(coef).T).round(9)
    gains[~np.isfinite(y[:, :, 0])] = -np.inf
    top = gains.argmax(axis=1)
    idx = np.arange(len(x))
    top[gains[idx, top] <= margin] = HALF
    return np.r_[y[idx, top].sum(axis=0).astype(int), np.bincount(top, minlength=ACTIONS)]


def select(x, y, folds):
    grid = []
    for ridge in PENALTIES:
        splits = []
        for f in np.unique(folds):
            test = folds == f
            splits.append((x[test], y[test], regress(x[~test], y[~test], ridge)))
        for margin in MARGINS:
            out = np.sum([grade(xx, yy, coef, margin) for xx, yy, coef in splits], axis=0)
            grid.append({"ridge": ridge, "margin": margin, "value": out.tolist()})

    def key(row):
        v = row["value"]
        return round(float(net(np.asarray(v[:3]))), 8), v[0], v[3 + HALF], row["margin"], row["ridge"]

    return max(grid, key=key), grid


def fit_policy(histories):
    x, y, folds = table(histories)
    assert len(np.unique(folds)) == 4
    scores = []
    for f in np.unique(folds):
        test = folds == f
        tune, _ = select(x[~test], y[~test], folds[~test])
        coef = regress(x[~test], y[~test], tune["ridge"])
        result = grade(x[test], y[test], coef, tune["margin"])
        scores.append({"fold": int(f), "ridge": tune["ridge"], "margin": tune["margin"], "value": result.tolist()})
    checks = np.sum([a["value"] for a in scores], axis=0)
    full, grid = select(x, y, folds)
    allowed = checks[0] > 0 and checks[1] <= 0 and checks[2] >= 0 and net(checks[:3]) > 0.
    return {"enabled": bool(allowed), "out_of_fold": checks.tolist(), "folds": scores,
            "grid": grid, "margin": full["margin"], "ridge": full["ridge"], "coef": regress(x, y, full["ridge"])}
