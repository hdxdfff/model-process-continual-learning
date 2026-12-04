"""Conditional laws over several independent directions and causal receipt scoring."""

from itertools import combinations

import numpy as np

from scripts.autonomy_candidate_line_integral import SIZE, integrate, public_probes, unit_direction
from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_composed_rank import DIM
from scripts.autonomy_composed_receipt_model import count_loglaw
from scripts.autonomy_composed_weighted_projection import MIN_WEIGHT, simplex
from scripts.autonomy_opening_reissue_prior import quantiles
from scripts.autonomy_second_proof_readout import probabilities


LANES = 3
MIX_BANK = .25
PROOF_MARGIN = .02
DECAY = .96
ANCHOR = .15


def direction_basis(points, mass, item):
    """Select one leading contrast, a second label contrast and a dispersion axis."""
    weights = np.asarray(mass)
    fields, codes, ties = item[3:]
    leading = unit_direction(item, probabilities(points, mass, item))
    winners = choices(points, fields[None], ties[None])[0]
    row_mass = np.bincount(winners, weights=weights, minlength=len(fields))
    pairs = [(i, j) for i, j in combinations(range(len(codes)), 2) if codes[i] != codes[j]]
    center = weights @ points
    residuals = points - center
    covariance = (residuals * weights[:, None]).T @ residuals
    axes = [leading]

    def residual(candidates):
        span = np.stack(axes)
        return candidates - (candidates @ span.T) @ span

    def best(candidates, importance):
        strength = np.sum(candidates**2, axis=1)
        index = int(np.argmax(np.round(strength * importance, 13)))
        if strength[index] < 1e-18:
            remaining = residual(np.eye(DIM))
            index = int(np.argmax(np.round(np.sum(remaining**2, axis=1), 13)))
            return remaining[index] / np.linalg.norm(remaining[index])
        vector = candidates[index]
        return vector / np.linalg.norm(vector)

    if pairs:
        left, right = np.asarray(pairs).T
        alternatives = residual(fields[left] - fields[right])
        emphasis = (.025 + row_mass[left]) * (.025 + row_mass[right])
        axes.append(best(alternatives, emphasis))
    else:
        axes.append(best(residual(covariance), 1.))
    axes.append(best(residual(covariance), 1.))
    return np.stack(axes)


def conditions(actor, item, menu, probes):
    restriction = actor.constraints()
    normal, limit = (np.empty((0, DIM)), np.empty(0)) if restriction is None else restriction
    weak = actor.weak_history()
    if weak is None:
        xf = np.empty((0, 6, DIM))
        xt = np.empty((0, 6))
        masks = np.empty((0, 6), dtype=np.uint8)
        likelihoods = np.ones(1)
    else:
        xf, xt, masks, _ = weak
        likelihood, _ = count_loglaw(len(xf), actor.rates, actor.prior)
        likelihoods = np.exp(likelihood - likelihood.max())

    fields, ties, labels = (item[3][None], item[-1][None], item[4][None])
    if menu or probes:
        fields, ties, labels = (np.concatenate((a, b)) for a, b in
                                zip((fields, ties, labels), public_probes(), strict=True))
    n = len(fields)
    boards = [xf, fields]
    edge = [xt, ties]
    encodings = [labels]
    if menu:
        for values, index in ((boards, 3), (edge, 5), (encodings, 4)):
            values.append(np.stack([card[index] for card in menu]))
    tail = (
        normal, limit, np.concatenate(boards), np.concatenate(edge), masks,
        np.concatenate(encodings), likelihoods,
    )
    arrays = tuple(np.ascontiguousarray(v, dtype=np.uint8 if i in (4, 5) else np.float64)
                   for i, v in enumerate(tail))
    return (len(normal), len(xf), n, len(menu)), arrays


def integrate_lanes(actor, item, menu=(), *, probes=False, single=False):
    points, mass = actor.points, actor.weights()
    direction = unit_direction(item, probabilities(points, mass, item))
    axes = direction[None] if single else direction_basis(points, mass, item)
    lattice = quantiles(mass, SIZE)
    stride = len(axes)
    size, public = conditions(actor, item, menu, probes)
    output = []
    for lane, axis in enumerate(axes):
        where, repeat = np.unique(lattice[lane::stride], return_counts=True)
        selected = points[where]
        means, chol = actor.prior_for(actor.group[where])
        along = np.linalg.solve(chol, np.broadcast_to(axis, selected.shape)[..., None])[..., 0]
        offsets = np.linalg.solve(chol, (selected - means)[..., None])[..., 0]
        precision = np.sum(along**2, axis=1)
        centers = -np.sum(offsets * along, axis=1) / precision
        widths = 1. / np.sqrt(precision)
        leading = tuple(np.ascontiguousarray(x, dtype=np.float64) for x in
                        (selected, axis, centers, widths, repeat / (SIZE // stride)))
        law, joined, work = integrate([len(where), *size], (*leading, *public))
        output.append({
            "law": None if law is None else law.round(12).tolist(),
            "joint": None if joined is None else joined.round(12).tolist(),
            "work": work,
            "bytes": sum(x.nbytes for x in (*leading, *public)),
        })
    return output


def mixture(lanes, preferences):
    available = [i for i, lane in enumerate(lanes) if lane["law"] is not None]
    if not available:
        return None, None, [0.] * len(lanes)
    w = np.zeros(len(lanes))
    pref = np.asarray(preferences)[available]
    w[available] = pref / pref.sum() if pref.sum() > 0. else 1. / len(available)
    law = sum(w[i] * np.asarray(lanes[i]["law"]) for i in available)
    joint = sum(w[i] * np.asarray(lanes[i]["joint"]) for i in available)
    return law.round(12), joint.round(12), w.round(12).tolist()


def receipt_probability(law, reply, error):
    return round(error + (1. - 2. * error) * law[reply], 12)


def update_credit(before, success, bit):
    credited = [i for i, p in enumerate(success) if p is not None]
    if len(credited) < 2:
        return list(before)
    value = np.asarray(before, dtype=float) * DECAY
    seen = np.asarray([success[i] for i in credited])
    observed = seen if bit else 1. - seen
    score = np.log(np.clip(observed, 1.e-6, 1.))
    value[credited] += score - score.mean()
    return np.clip(value, -4., 4.).round(12).tolist()


def confidence(credit):
    x = np.asarray(credit)
    w = np.exp(x - x.max())
    return (ANCHOR / LANES + (1. - ANCHOR) * w / w.sum()).round(12)


def actor_error(actor):
    return round(float(actor.rates @ actor.prior), 12)


def guarded_mass(points, prior, target):
    """Fit on four public probes and require improvement on the other four."""
    fields, ties, codes = public_probes()
    winners = np.take_along_axis(codes, choices(points, fields, ties), axis=1)
    sample = np.eye(6)[winners.T]
    fit_rows = len(fields) // 2
    fitted = sample[:, :fit_rows].reshape(len(points), -1) / np.sqrt(fit_rows)
    desired = target[:fit_rows].ravel() / np.sqrt(fit_rows)
    rest = 1. - len(points) * MIN_WEIGHT
    matrix = rest * fitted
    start = simplex((prior - MIN_WEIGHT) / rest)
    center = desired - MIN_WEIGHT * fitted.sum(axis=0)
    ridge = .035
    normal = matrix @ matrix.T + ridge * np.eye(len(points))
    rhs = matrix @ center + ridge * start
    scale = 1. / np.abs(normal).sum(axis=1).max()
    best = start.copy()
    for _ in range(48):
        best = simplex(best - scale * (normal @ best - rhs))
    new = np.round(.4 * prior + .6 * (MIN_WEIGHT + rest * best), 12)
    new[new.argmax()] += 1. - new.sum()
    error = []
    for mass in (prior, new):
        square = (np.einsum("n,nqb->qb", mass, sample) - target)**2
        error.append([round(float(square[:fit_rows].sum()), 12), round(float(square[fit_rows:].sum()), 12)])
    better = all(error[1][i] < error[0][i] - 1.e-10 for i in range(2))
    return new.tolist(), error, better
