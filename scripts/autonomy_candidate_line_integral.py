"""Lawful posterior averaging along query-aligned Gaussian line conditionals."""

from ctypes import CDLL, c_int, c_void_p
from functools import lru_cache
from math import comb
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_rank import CLOCK, DIM, EPOCHS, PERIOD, TARGET
from scripts.autonomy_composed_receipt_model import count_loglaw
from scripts.autonomy_composed_weighted_projection import MIN_WEIGHT, simplex
from scripts.autonomy_opening_reissue_prior import MARGIN, REWARD, RIDGE, quantiles
from scripts.autonomy_second_proof_readout import centered, estimate, probabilities, selected
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS


SIZE = 24
PROBES = 8
LAST = 20
ACTIONS = ("original", "line-proof", "line-vote", "line-joint", "line-write", "line-all")
FLAGS = (0, 1, 2, 3, 4, 7)
WRITE = 17
PRIMARY = "line-adaptive"
RANDOM = "line-random"
RULE = "line-rule"
FIXED = {key: i for i, key in enumerate(ACTIONS)}
LIBRARY = None


@lru_cache(maxsize=1)
def library(path):
    handle = CDLL(str(path))
    handle.conditional_table_law.argtypes = [c_int] * 5 + [c_void_p] * 15
    handle.conditional_table_law.restype = c_int
    return handle


def use(path):
    global LIBRARY
    LIBRARY = Path(path).resolve()
    library(LIBRARY)


@lru_cache(maxsize=1)
def public_probes():
    return prior_observations(PROBES, "candidate-line-segment-proxies-v1")


def unit_direction(item, live):
    fields, codes = item[3:5]
    order = np.argsort(-live[codes], kind="stable")
    distance = fields[order[0]] - fields[order[1:]]
    effective = np.flatnonzero(np.linalg.norm(distance, axis=1) > 1e-12)
    if not len(effective):
        return np.eye(DIM)[0]
    d = distance[effective[0]]
    return d / np.linalg.norm(d)


def packet(actor, item, menu=(), probes=False):
    """The packet includes only an actor's released masks and currently public boards."""
    points, weight = actor.points, actor.weights()
    channel = probabilities(points, weight, item)
    direction = unit_direction(item, channel)
    if len(points) > SIZE:
        indices, counts = np.unique(quantiles(weight, SIZE), return_counts=True)
        weight = counts / SIZE
    else:
        indices = np.arange(len(points))
    points = points[indices]
    mu, chol = actor.prior_for(actor.group[indices])
    whitened = np.linalg.solve(chol, np.broadcast_to(direction, points.shape)[..., None])[..., 0]
    local = np.linalg.solve(chol, (points - mu)[..., None])[..., 0]
    precision = (whitened * whitened).sum(axis=1)
    centers = -(local * whitened).sum(axis=1) / precision
    scale = 1. / np.sqrt(precision)
    known = actor.constraints()
    normal, limit = (np.empty((0, DIM)), np.empty(0)) if known is None else known
    weak = actor.weak_history()
    if weak is None:
        xf, xt, masks, scores = np.empty((0, 6, DIM)), np.empty((0, 6)), np.empty((0, 6), dtype=np.uint8), np.ones(1)
    else:
        xf, xt, masks, _ = weak
        ll, _ = count_loglaw(len(xf), actor.rates, actor.prior)
        scores = np.exp(ll - ll.max())
    current = (item[3][None], item[-1][None], item[4][None])
    if menu or probes:
        x, t, y = public_probes()
        current = tuple(np.concatenate((a, b), axis=0) for a, b in zip(current, (x, t, y), strict=True))
    fx, ft, labels = current
    suffix = (np.empty((0, 6, DIM)), np.empty((0, 6)), np.empty((0, 6), dtype=np.uint8))
    if menu:
        suffix = tuple(np.stack([q[k] for q in menu]) for k in (3, 5, 4))
    mx, mt, my = suffix
    boards = np.concatenate((xf, fx, mx))
    ties = np.concatenate((xt, ft, mt))
    codes = np.concatenate((labels, my))
    arrays = tuple(np.ascontiguousarray(a, dtype=np.float64) for a in
                   (points, direction, centers, scale, weight, normal, limit, boards, ties))
    tail = np.ascontiguousarray(masks, dtype=np.uint8), np.ascontiguousarray(codes, dtype=np.uint8), scores
    return [len(points), len(normal), len(xf), len(fx), len(menu)], (*arrays, *tail)


def integrate(size, arrays):
    assert LIBRARY is not None
    nplots, offers = size[-2:]
    law = np.zeros((nplots, 6))
    joint = np.zeros((offers, nplots, 6, 6))
    bill = np.zeros(3, dtype=np.int32)
    ptr = [c_void_p(a.ctypes.data) for a in (*arrays, law, joint, bill)]
    mode = library(LIBRARY).conditional_table_law(*size, *ptr)
    assert mode in (0, 2)
    assert bill[0] + bill[2] == size[0] and bill[1] >= bill[0]
    if mode:
        assert not bill[0]
        return None, None, bill.tolist()
    np.testing.assert_allclose(law.sum(axis=1), 1., atol=2e-12, rtol=0.)
    if offers:
        np.testing.assert_allclose(joint.sum(axis=2), np.broadcast_to(law, (offers, *law.shape)), atol=2e-12, rtol=0.)
    return law, joint, bill.tolist()


def conditional_law(actor, item, menu=(), probes=False):
    size, arrays = packet(actor, item, menu, probes=probes)
    law, joint, work = integrate(size, arrays)
    return law, joint, work, sum(p.nbytes for p in arrays)


def fit_mass(points, former, target):
    fields, ties, codes = public_probes()
    labels = np.take_along_axis(codes, choices(points, fields, ties), axis=1)
    atoms = np.eye(6)[labels.T].reshape(len(points), -1) / np.sqrt(PROBES)
    target = target.ravel() / np.sqrt(PROBES)
    remainder = 1. - len(points) * MIN_WEIGHT
    matrix = remainder * atoms
    center = target - MIN_WEIGHT * atoms.sum(axis=0)
    start = simplex((former - MIN_WEIGHT) / remainder)
    ridge = .035
    gram = matrix @ matrix.T + ridge * np.eye(len(points))
    rhs = matrix @ center + ridge * start
    step = 1. / np.abs(gram).sum(axis=1).max()
    weights = start.copy()
    for _ in range(48):
        weights = simplex(weights - step * (gram @ weights - rhs))
    fresh = np.round(.4 * former + .6 * (MIN_WEIGHT + remainder * weights), 12)
    fresh[fresh.argmax()] += 1. - fresh.sum()
    loss = [float(np.square(p @ atoms - target).sum()) for p in (former, fresh)]
    safe = loss[1] < loss[0] - 1e-10
    return fresh if safe else former, np.round(loss, 10).tolist(), bool(safe)


def qualification(p):
    return sum(comb(24, j) * p**j * (1. - p)**(24 - j) for j in range(TARGET, 25))


def proof_features(law, joint, baseline, era, recurring, weak, noise):
    # Pairwise joint evidence integrates all outcomes of the four lawful certificates.
    event = joint[:, 0].sum(axis=-1)
    maximum = joint.max(axis=-1)
    current = maximum[:, 0].sum(axis=-1)
    code = maximum[:, 1:].mean(axis=1)
    gain = code.sum(axis=-1)
    post = np.divide(code, event, out=np.zeros_like(code), where=event > 0.).clip(0., 1.)
    reach = (event * qualification(post)).sum(axis=-1)
    accuracy = law[1:].max(axis=-1).mean()
    scores = reach + .35 * gain + .2 * current
    chosen = int(scores.round(10).argmax())
    return scores.round(10).tolist(), chosen, np.array([
        1., era / (EPOCHS - 1), recurring, weak / PERIOD, noise * 10., law[0].max(), accuracy,
        current[chosen] - current[baseline], gain[chosen] - gain[baseline], reach[chosen] - reach[baseline],
        scores[chosen] - scores[baseline], event[baseline].max(), event[chosen].max(), chosen != baseline,
    ]).round(10).tolist()


def choose(arm, source, seed, clock, fit):
    if arm in FIXED:
        return FIXED[arm], []
    if arm == RANDOM:
        return Random(f"candidate-line-policy-v1:{seed}:{clock}").randrange(len(ACTIONS)), []
    if arm == RULE:
        return (3 if source[0][10] >= .025 else 2), []
    if arm != PRIMARY:
        return 0, []
    scores = (np.asarray(source) @ np.asarray(fit["coefficients"])).round(9)
    best = int(scores.argmax())
    return (best if scores[best] > scores[0] + fit["margin"] else 0), scores.tolist()


def design(features):
    return np.kron(np.eye(len(ACTIONS)), np.asarray(features)[None]).round(10).tolist()


def fit(histories):
    cases = [q for h in histories for q in h["anchors"]]
    fold = np.asarray([(i // 3) % 4 for i, h in enumerate(histories) for _ in h["anchors"]])
    x = np.asarray([item["plan"]["features"] for item in cases])
    y = np.asarray([[v["value"] for v in item["branches"]] for item in cases], dtype=int)
    changed = np.asarray([item["plan"]["clock"] // PERIOD in SHIFTS for item in cases])
    xx, yy = centered(x), centered(y[..., :3] @ REWARD)

    def changes(mask, outcome):
        delta = y[np.flatnonzero(mask), outcome] - y[mask, 0]
        return [*delta.sum(axis=0).tolist(), int(delta[changed[mask], 1].sum()), int(np.count_nonzero(outcome))]

    def picks(train, test, ridge, margin):
        return selected(x[test], np.zeros(test.sum(), dtype=int), estimate(xx[train], yy[train], ridge), margin)

    def choose_grid(mask):
        table = []
        for ridge in RIDGE:
            for margin in MARGIN:
                outcome = np.zeros(len(x), dtype=int)
                for g in sorted(set(fold[mask])):
                    trial = mask & (fold == g)
                    outcome[trial] = picks(mask & ~trial, trial, ridge, margin)
                sums = changes(mask, outcome[mask])
                rank = [round(float(np.asarray(sums[:3]) @ REWARD), 8), sums[0], -sums[1], -sums[-1], ridge, margin]
                table.append({"ridge": ridge, "margin": margin, "change": sums, "rank": rank})
        return max(table, key=lambda v: v["rank"]), table

    outer = np.zeros(len(x), dtype=int)
    detail = []
    for g in range(4):
        held = fold == g
        selected_option, _ = choose_grid(~held)
        outer[held] = picks(~held, held, selected_option["ridge"], selected_option["margin"])
        detail.append({"fold": g, "change": changes(held, outer[held]), "recipe": selected_option})
    everyone = np.ones(len(x), dtype=bool)
    recipe, grid = choose_grid(everyone)
    return {"coefficients": estimate(xx, yy, recipe["ridge"]).round(10).tolist(), "margin": recipe["margin"],
            "ridge": recipe["ridge"], "nested": detail, "grid": grid,
            "out_of_fold": changes(everyone, outer), "hindsight_first": changes(everyone, y[..., 0].argmax(axis=1)),
            "hindsight_fees": changes(everyone, y[..., 1].argmin(axis=1)),
            "fixed": [changes(everyone, np.full(len(x), action)) for action in range(len(ACTIONS))]}
