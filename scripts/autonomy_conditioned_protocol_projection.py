"""Compress feasible protocol distributions with matched conditional predictions."""

from functools import lru_cache
from itertools import product
from types import SimpleNamespace

import numpy as np

from scripts.audit_autonomy_composed_projection_freshness import coreset
from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_refresh_schedule import FIXED, MASS, WIDTH
from scripts.autonomy_composed_rank import CLOCK, PERIOD
from scripts.autonomy_composed_weighted_projection import MIN_WEIGHT, simplex
from scripts.autonomy_opening_parameter_control import FOLDS, fit_stage, pick, value


METHODS = ("quantile", "geometry", "coverage", "marginal", "conditioned")
QUANTILE, GEOMETRY, COVERAGE, MARGINAL, CONDITIONED = METHODS
SCHEDULE = tuple(sorted((*CLOCK, *FIXED)))
PREDICTIONS = 24
PUBLIC_BITS = 4
WEIGHT_ITERATIONS = 72
MASS_RIDGE = .03
FEATURE_COUNT = len(METHODS) + 8


@lru_cache(maxsize=2)
def public(fit):
    tag = "fit" if fit else "check"
    return (prior_observations(PREDICTIONS, "conditional-projection-queries:" + tag),
            prior_observations(PUBLIC_BITS, "conditional-projection-receipts:" + tag))


def labels(points, queries):
    fields, offsets, codes = queries
    return np.take_along_axis(codes, choices(points, fields, offsets), axis=-1)


def ballots(points, queries):
    return np.eye(6)[labels(points, queries).T].reshape(len(points), -1)


def lawful_channels(actor, points, mass, fit, submitted=None):
    queries, evidence = public(fit)
    outcome = labels(points, evidence)
    if submitted is None:
        submitted = [int(np.bincount(p, weights=mass, minlength=6).argmax()) for p in outcome]
    agreed = [p == q for p, q in zip(outcome, submitted, strict=True)]
    for item, given in (v for _, v in sorted(actor.pending.items()) if v[0] is not None and v[0][0] == actor.epoch):
        agreed.append(item[4][choices(points, item[3], item[-1])] == given)
    noise = float(actor.rates @ actor.prior)
    masks = [np.where(c, 1. - noise, noise) for c in agreed]
    windows = [np.ones(len(points))]
    for mask in masks:
        windows.extend((mask, 1. - mask))
    for a, b in zip(masks[::2], masks[1::2]):
        windows.extend(x * y for x, y in product((a, 1. - a), (b, 1. - b)))
    return ballots(points, queries), np.asarray(windows), submitted


def angles(points):
    radius = np.linalg.norm(points, axis=1)
    unit = np.divide(points, radius[:, None], out=np.zeros_like(points), where=radius[:, None] > 0.)
    distance = np.clip((1. - unit @ unit.T) / 2., 0., 1.)
    np.fill_diagonal(distance, 0.)
    return distance


def cover(points, mass, queries):
    vote = ballots(points, queries) / np.sqrt(PREDICTIONS)
    positions = .55 * angles(points) + .45 * (1. - vote @ vote.T).clip(0., 1.)
    positions = positions.round(10)
    least = np.ones(len(points))
    importance = .75 * mass + .25 / len(points)
    selected = []
    for i in range(min(WIDTH, len(points))):
        if i < WIDTH // 2:
            scores = (importance @ (least[:, None] - positions).clip(0.)).round(10)
        else:
            # Give low-mass feasible directions coverage along with high-mass modes.
            scores = (least * (.55 + .45 * np.sqrt(mass / mass.max()))).round(10)
        scores[selected] = -np.inf
        j = int(scores.argmax())
        selected.append(j)
        least = np.minimum(least, positions[:, j])
    owned = positions[:, selected].argmin(axis=1)
    weights = np.bincount(owned, weights=mass, minlength=len(selected)).tolist()
    selected += [selected[0]] * (WIDTH - len(selected))
    weights += [0.] * (WIDTH - len(weights))
    return np.asarray(selected, dtype=int), np.asarray(weights)


def positive(mass):
    result = np.round(mass, 12)
    result[result.argmax()] += 1. - result.sum()
    assert (result >= MIN_WEIGHT - 1e-13).all() and abs(float(result.sum()) - 1.) < 2e-14
    return result


def fit_weight(matrix, target, centers, prior):
    atoms = matrix[centers]
    excess = 1. - WIDTH * MIN_WEIGHT
    scaled = excess * atoms
    residual = target - MIN_WEIGHT * atoms.sum(axis=0)
    covariance = scaled @ scaled.T + MASS_RIDGE * np.eye(WIDTH)
    rhs = scaled @ residual + MASS_RIDGE * prior
    step = 1. / float(np.abs(covariance).sum(axis=1).max())
    picked = prior.copy()
    for _ in range(WEIGHT_ITERATIONS):
        picked = simplex(picked - step * (covariance @ picked - rhs))
    return positive(MIN_WEIGHT + excess * picked)


def conditional_error(vote, p, reference, mass):
    lhs = (p @ vote) / p.sum(axis=1)[:, None]
    rhs = (mass @ reference) / mass.sum(axis=1)[:, None]
    TV = np.abs(lhs - rhs).sum(axis=1) / (2 * PREDICTIONS)
    return [float(TV[0]), float(TV[1:].mean())]


def project(actor, full, weight, summary):
    points, index = np.unique(np.round(full, 6), axis=0, return_inverse=True)
    mass = np.bincount(index, weights=weight)
    assert np.isfinite(points).all() and (mass >= 0.).all()
    valid = mass > 0.
    points, mass = points[valid], mass[valid]
    mass /= mass.sum()
    x, likelihood, _ = lawful_channels(actor, points, mass, True)
    centroids, prior = cover(points, mass, public(True)[0])
    angular = points[centroids]
    shares = positive(MIN_WEIGHT + (1. - WIDTH * MIN_WEIGHT) * prior)
    scale = np.sqrt(PREDICTIONS * len(likelihood) * np.maximum(likelihood @ mass, 1. / 32.))
    blocks = np.column_stack([x * y[:, None] / s for y, s in zip(likelihood, scale, strict=True)])
    marginal = x / np.sqrt(PREDICTIONS)
    model = {
        QUANTILE: (reduced_support(full, weight, WIDTH), MASS),
        GEOMETRY: (coreset(SimpleNamespace(points=full, weights=lambda: weight)), MASS),
        COVERAGE: (angular, shares),
        MARGINAL: (angular, fit_weight(marginal, mass @ marginal, centroids, prior)),
        CONDITIONED: (angular, fit_weight(blocks, mass @ blocks, centroids, prior)),
    }
    check, check_windows, submitted = lawful_channels(actor, points, mass, False)
    features = []
    for i, (support, pmass) in enumerate(model.values()):
        vote, windows, _ = lawful_channels(actor, support, pmass, False, submitted)
        present, later = conditional_error(vote, windows * pmass, check, check_windows * mass)
        row = [present, later, float(pmass @ pmass), float(angles(support).mean()), float(summary[3]),
               summary[3] * later, summary[6] * later, summary[6] * present]
        features.append(np.r_[np.eye(len(METHODS))[i], row].round(8).tolist())
    return model, {"base": 0, "features": features}, [len(points), len(likelihood), len(blocks[0])]


def fit_development(data):
    groups = [i // 3 % FOLDS for i in range(len(data))]
    model = {}
    for tick in SCHEDULE:
        cases = [[(q["node"], [v["result"] for v in q["branches"]])
                  for q in h["anchors"] if q["clock"] % PERIOD == tick] for h in data]
        cross = []
        for fold in range(FOLDS):
            fitted, _ = fit_stage([x for x, g in zip(cases, groups, strict=True) if g != fold])
            diff = np.zeros(3, dtype=int)
            moves = 0
            for h, k in zip(cases, groups, strict=True):
                if k != fold:
                    continue
                for record, results in h:
                    selected = pick(record, fitted)
                    moves += int(selected != 0)
                    diff += np.asarray(results[selected]) - results[0]
            cross.append({"fold": fold, "difference": diff.tolist(), "moves": moves, "value": round(value(diff), 8)})
        full, _ = fit_stage(cases)
        model[str(tick)] = {"predictor": full, "outer": cross}
    return model
