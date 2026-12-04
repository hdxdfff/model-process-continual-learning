"""Estimate proof decisions from public outcome laws and conditional branch values."""

from functools import lru_cache
from math import comb
from random import Random

import numpy as np

from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_rank import DIM, EPOCHS, TARGET, stamp


EXPERTS = 4
Q = 24
DRAW = 56
SIGNS = 192
LABELS = 6
EPS = .002
MODELS = ("direct", "conditional")
RIDGES = (.12, 1., 8.)
MARGINS = (0., .04, .10, .20)
REWARD = np.array([1., -.35, .05])
TAIL = np.asarray([sum(comb(Q, k) * (i / Q) ** k * (1. - i / Q) ** (Q - k)
                       for k in range(TARGET, Q + 1)) for i in range(Q + 1)])


@lru_cache(maxsize=1)
def fixed_design():
    a = np.random.default_rng(88219).normal(size=(SIGNS // 2, DIM))
    return np.concatenate((a, -a)), prior_observations(Q, "first-proof-factored-qualification-v1")


def support_labels(points, item):
    return item[4][choices(points, item[3], item[-1])]


def draw_quantiles(points, weights):
    q = (np.arange(DRAW) + .5) / DRAW
    return points[np.searchsorted(np.cumsum(weights), q)]


def candidates(actor, shared):
    points, mass = actor.points, actor.weights()
    center = mass @ points
    relative = points - center
    covariance = relative.T @ (relative * mass[:, None])
    ridge = max(1e-5, float(np.trace(covariance)) * 1e-5)
    design, _ = fixed_design()
    mirrored = center + design @ np.linalg.cholesky(covariance + ridge * np.eye(DIM)).T
    uniform = np.full(len(mirrored), 1. / len(mirrored))
    if shared is None:
        return (points, mass), (points, mass), (mirrored, uniform)
    return (points, mass), shared, (mirrored, uniform)


def forecast(actor, shared, menu, present, t, era, revisiting):
    """Only candidate cards, released belief state and already submitted answers enter here."""
    assert len(menu) == 4
    pending = [(k, item, a) for k, (item, a) in sorted(actor.pending.items())
               if item is not None and item[0] == era]
    assert len(pending) == 2 and all(k < t for k, _, _ in pending)
    sources = candidates(actor, shared)
    law = np.empty((4, EXPERTS, LABELS))
    for a, card in enumerate(menu):
        allowed = np.isin(np.arange(LABELS), card[4]).astype(float)
        allowed /= allowed.sum()
        for j, (pts, w) in enumerate(sources):
            law[a, j] = (1. - EPS) * np.bincount(support_labels(pts, card), weights=w, minlength=6) + EPS * allowed
        law[a, -1] = allowed
    board = np.concatenate([draw_quantiles(p, w) for p, w in sources])
    _, (fields, ties, codes) = fixed_design()
    labels = np.take_along_axis(codes, choices(board, fields, ties), axis=1).astype(np.int8)
    now_labels = support_labels(board, present)
    noise = float(actor.rates @ actor.prior)
    l0, l1 = [np.where(support_labels(board, card) == given, 1. - noise, noise) for _, card, given in pending]
    evidence = np.stack((np.ones(len(board)), l0, 1. - l0, l0 * l1, l0 * (1. - l1),
                         (1. - l0) * l1, (1. - l0) * (1. - l1)))
    damp = np.sqrt(evidence)
    center = board.mean(axis=0)
    norm = float(np.linalg.norm(board.std(axis=0)))
    rows = []
    for a, card in enumerate(menu):
        known = support_labels(board, card)
        blocks = []
        for label in range(LABELS):
            include = known == label
            n = int(include.sum())
            belief = include / n if n else np.full(len(board), 1. / len(board))
            correct, attained = [], []
            for real, tempered in zip(evidence, damp, strict=True):
                weights = belief * tempered
                votes = [np.bincount(row, weights=weights, minlength=LABELS).argmax() for row in labels]
                quality = (np.asarray(votes)[:, None] == labels).sum(axis=0)
                post = belief * real
                correct.append(float(post @ quality) / Q)
                attained.append(float(post @ TAIL[quality]))
            head = np.asarray([correct[0], sum(correct[1:3]), sum(correct[3:]),
                               attained[0], sum(attained[1:3]), sum(attained[3:])])
            immediate = np.bincount(now_labels, weights=belief, minlength=6).max()
            p = law[a, :3, label]
            prevar = float(np.linalg.norm((belief @ board) - center))
            move = min(3., prevar / max(norm, 1e-9))
            possible = float(np.count_nonzero(card[4] == label) > 0)
            block = np.r_[np.sqrt(p), p[1] - p[0], p[2] - p[0], n / len(board), head, immediate, move, possible,
                          head[[0, 3, 5]] * float(shared is not None), head[[0, 3, 5]] * float(revisiting),
                          head[[0, 3]] * era / (EPOCHS - 1), head[[0, 3]] * noise * 10.]
            blocks.append(block.round(9).tolist())
        rows.append(blocks)
    group = 1 if shared is not None else 2 if revisiting else 0
    return {"group": group, "law": law.round(11).tolist(), "features": rows,
            "pending": [[k, given, stamp([card[3].tolist(), card[4].tolist(), card[-1].tolist()])]
                        for k, card, given in pending], "noise": round(noise, 11)}


def mix(law, groups, weights):
    prob = np.einsum("naek,ne->nak", law, weights[groups])
    return prob / prob.sum(axis=-1, keepdims=True)


def calibrate(law, label, group):
    """Constrained mixture likelihood, with a predeclared shared smoothing prior."""
    probs = np.take_along_axis(law, label[:, :, None, None], axis=-1)[..., 0]
    prior = np.array([.36, .36, .24, .04])

    def estimate(rows, center):
        weight = center.copy()
        for _ in range(70):
            terms = rows * weight
            posterior = terms / terms.sum(axis=1, keepdims=True)
            weight = (posterior.sum(axis=0) + 12. * center) / (len(rows) + 12.)
        return weight

    pooled = estimate(probs.reshape(-1, EXPERTS), prior)
    return np.asarray([estimate(probs[group == k].reshape(-1, EXPERTS), pooled) for k in range(3)]).round(9)


def prepared(histories, shifts):
    x, y, labels, bases, laws, groups, folds, newly = [], [], [], [], [], [], [], []
    for i, h in enumerate(histories):
        for o in h["anchors"]:
            f = o["design"]
            x.append(f["features"])
            laws.append(f["law"])
            groups.append(f["group"])
            bases.append(o["base"])
            y.append([k["value"] for k in o["branches"]])
            labels.append([k["label"] for k in o["branches"]])
            folds.append((i // 3) % 4)
            newly.append(o["clock"] // 25 in shifts)
    return tuple(np.asarray(a) for a in (x, y, labels, bases, laws, groups, folds, newly))


def features(x, p):
    return np.einsum("nakf,nak->naf", x, p)


def centered(x):
    return x - x.mean(axis=1, keepdims=True)


def regress(x, y, ridge):
    a = centered(x).reshape(-1, x.shape[-1])
    b = centered(y).reshape(-1, y.shape[-1])
    scale = np.maximum(.04, np.sqrt(np.mean(a * a, axis=0)))
    f = a / scale
    coef = np.linalg.solve(f.T @ f + (ridge * len(x) / 160.) * np.eye(f.shape[1]), f.T @ b)
    return (coef / scale[:, None]).round(8)


def train(data, use, mode, ridge):
    x, y, label, _, laws, group, _, _ = data
    weight = calibrate(laws[use], label[use], group[use])
    if mode == "conditional":
        design = np.take_along_axis(x[use], label[use, :, None, None], axis=2)[:, :, 0, :]
    else:
        design = features(x[use], mix(laws[use], group[use], weight))
    return weight, regress(design, y[use], ridge)


def projected(data, test, weight, coef):
    x, _, _, _, law, group, _, _ = data
    return (features(x[test], mix(law[test], group[test], weight)) @ coef).round(7)


def choose(prediction, base, margin):
    d = prediction - prediction[np.arange(len(base)), base][:, None, :]
    value = (d @ REWARD).round(7)
    k = value.argmax(axis=1)
    delta = value[np.arange(len(k)), k]
    return np.where(delta > margin, k, base)


def measure(data, test, action):
    _, y, _, base, _, _, _, changed = data
    pos = np.arange(len(action))
    original = base[test]
    shift = changed[test]
    delta = y[test][pos, action] - y[test][pos, original]
    first, fee, retained = delta.sum(axis=0)
    return np.asarray([first, fee, retained, delta[shift, 1].sum(), np.count_nonzero(action != original)])


def pick_grid(data, subset, mode):
    folds = data[-2]
    numbers = []
    for ridge in RIDGES:
        parts = []
        for fold in np.unique(folds[subset]):
            test = subset & (folds == fold)
            use = subset & ~test
            p, q = train(data, use, mode, ridge)
            parts.append((test, projected(data, test, p, q)))
        for cutoff in MARGINS:
            v = [measure(data, test, choose(pred, data[3][test], cutoff)) for test, pred in parts]
            numbers.append({"ridge": ridge, "margin": cutoff, "difference": np.sum(v, axis=0).tolist()})

    def quality(item):
        d = item["difference"]
        return round(float(np.asarray(d[:3]) @ REWARD), 8), d[0], -d[4], item["margin"], item["ridge"]

    return max(numbers, key=quality), numbers


def scores(prob, label):
    keep = np.take_along_axis(prob, label[..., None], axis=-1)[..., 0]
    return np.array([-np.log(keep).sum(), np.count_nonzero(prob.argmax(axis=-1) == label)])


def fit(histories, shifts):
    data = prepared(histories, shifts)
    x, _, status, base, laws, groups, folds, _ = data
    whole = np.ones(len(folds), dtype=bool)
    assert len(np.unique(folds)) == 4
    answer = {}
    for mode in MODELS:
        parts = []
        for f in np.unique(folds):
            test = folds == f
            tune, _ = pick_grid(data, ~test, mode)
            p, q = train(data, ~test, mode, tune["ridge"])
            prediction = projected(data, test, p, q)
            actions = choose(prediction, base[test], tune["margin"])
            prob = mix(laws[test], groups[test], p)
            calibration = [scores(w, status[test]).round(8).tolist() for w in
                           (laws[test, :, 0], laws[test, :, 1], laws[test, :, 2], prob)]
            cell = {"fold": int(f), "selection": tune, "outcome": measure(data, test, actions).tolist(),
                    "calibration": calibration}
            if mode == "conditional":
                real = np.take_along_axis(x[test], status[test, :, None, None], axis=2)[:, :, 0, :]
                known = (real @ q).round(7)
                numeric = (features(x[test], laws[test, :, 0]) @ q).round(7)
                cell["known_label"] = measure(data, test, choose(known, base[test], tune["margin"])).tolist()
                cell["numeric_label_law"] = measure(data, test, choose(numeric, base[test], tune["margin"])).tolist()
            parts.append(cell)
        tune, grid = pick_grid(data, whole, mode)
        p, q = train(data, whole, mode, tune["ridge"])
        answer[mode] = {
            "choice": tune, "grid": grid, "outer": parts, "coefficient": q.tolist(), "mix": p.tolist(),
            "difference": np.sum([v["outcome"] for v in parts], axis=0).tolist(),
            "calibration": np.sum([np.asarray(v["calibration"]) for v in parts], axis=0).round(7).tolist(),
        }
    return answer


def decide(mode, fact, base, seed, t, fitted):
    if mode == "base":
        return base, []
    if mode == "uniform":
        return Random(f"first-proof-targeted-opportunity:{seed}:{t}").randrange(4), []
    x, law = np.asarray(fact["features"]), np.asarray(fact["law"])
    if mode == "proxy":
        p = (law[:, 0] + law[:, 1] + law[:, 2]) / 3.
        target = np.sum(p * (.55 * x[:, :, 9] + .45 * x[:, :, 10]), axis=1).round(7)
        return int(target.argmax()), target.tolist()
    if mode == "fixed":
        return (t // 25) % 4, []
    profile = fitted[mode]
    p = np.asarray(profile["mix"])[fact["group"]]
    weighted = np.einsum("aek,e->ak", law, p)
    weighted /= weighted.sum(axis=1, keepdims=True)
    value = (features(x[None], weighted[None])[0] @ np.asarray(profile["coefficient"])).round(7)
    chosen = int(choose(value[None], np.array([base]), profile["choice"]["margin"])[0])
    return chosen, value.tolist()
