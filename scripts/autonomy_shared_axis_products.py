"""Infer discrete shared directions and transfer uncertain factor products."""

from functools import lru_cache
from itertools import combinations, product

import numpy as np

from scripts.autonomy_composed_rank import DIM, RANK, SIDES
from scripts.autonomy_hard_count_direction import ALPHABET, finite_pattern, shift


PRODUCTS = np.array([-4, -2, -1, 1, 2, 4], dtype=np.int64)
PRODUCT_PRIOR = np.where(np.abs(PRODUCTS) == 2, .25, .125)
COMBINATIONS = np.asarray(list(product(range(len(PRODUCTS)), repeat=RANK)))
OFFSETS = np.array([.5] + [.5 / (2 * DIM)] * (2 * DIM))
RECENT = .04
CERTIFICATE_SOFTENING = .018
AXES_CONSIDERED = 45
TRIPLES_CONSIDERED = 8
MIXED_PRODUCTS = .65


@lru_cache(maxsize=1)
def assignment_design():
    left = np.asarray(list(product(ALPHABET, repeat=SIDES)))
    indic = np.searchsorted(PRODUCTS, left[:, :, None] * np.asarray(ALPHABET)[None, None])
    return indic


def graph_products(keys, evidence, target, *, score=False):
    """Sum over every left assignment, analytically eliminating each right node."""
    states = assignment_design()
    msg = np.ones((RANK, len(states), SIDES, len(ALPHABET)))
    for (i, j), weights in zip(keys, evidence, strict=True):
        msg[:, :, j, :] *= np.take(weights, states[:, i, :], axis=1)
    i, j = target
    omitted = [k for k in range(SIDES) if k != j]
    marginal = (msg[:, :, omitted, :].mean(axis=-1)).prod(axis=2)
    joint = marginal[:, :, None] * msg[:, :, j, :]
    result = []
    for weights in joint:
        table = np.bincount(states[:, i, :].ravel(), weights=weights.ravel(), minlength=len(PRODUCTS))
        assert table.sum() > 0.
        result.append(table / table.sum())
    answer = np.asarray(result)
    if not score:
        return answer
    if not len(evidence):
        return answer, 0.
    norm = joint.mean(axis=(1,2))
    iid = np.prod(np.asarray(evidence) @ PRODUCT_PRIOR, axis=0)
    return answer, float(np.log(norm / iid).sum())


def atom_bank(basis):
    return shift(PRODUCTS[COMBINATIONS] @ np.asarray(basis, dtype=np.int64))


def base_products(factors=None):
    if factors is None:
        factors = np.broadcast_to(PRODUCT_PRIOR, (RANK, len(PRODUCTS)))
    return factors[np.arange(RANK), COMBINATIONS].prod(axis=1)


def row_indices(points, fields, ids):
    dims = points.shape[:-1]
    n, rows = ids.shape
    table = np.ascontiguousarray(fields.reshape(-1, DIM), dtype=np.float64)
    directions = np.ascontiguousarray(points.reshape(-1, DIM), dtype=np.float64)
    value = (directions @ table.T).reshape(*dims, n, rows)
    return (value * 10 - ids).argmax(axis=-1)


def measurements(points, law):
    fields, ids, mask, exact = law
    if not len(fields):
        zero = np.zeros(points.shape[:-1], dtype=int)
        return zero, zero, 0, 0
    top = row_indices(points, fields, ids)
    ok = mask[np.arange(len(fields)), top]
    auth = (~ok[..., exact]).sum(axis=-1)
    weak = (~ok[..., ~exact]).sum(axis=-1)
    return auth, weak, int(exact.sum()), int((~exact).sum())


def past_evidence(points, law):
    bad_cert, bad_bits, nc, nw = measurements(points, law)
    # A softened scoring likelihood permits approximate old directions to compete.
    cert = CERTIFICATE_SOFTENING ** bad_cert * (1. - CERTIFICATE_SOFTENING) ** (nc - bad_cert)
    bits = RECENT ** bad_bits * (1. - RECENT) ** (nw - bad_bits)
    branch = (cert * bits) @ (OFFSETS if points.shape[1] > 1 else np.ones(1))
    base = base_products()
    score = float(branch @ base)
    marginal = []
    for dim in range(RANK):
        # Remove the product prior on the exposed coordinate exactly once.
        mass = np.bincount(COMBINATIONS[:, dim], weights=branch * base, minlength=len(PRODUCTS))
        like = mass / PRODUCT_PRIOR
        marginal.append(like / like.max())
    return score, np.asarray(marginal)


def current_weights(allowed, mismatch, receipts, prior):
    probability = finite_pattern(receipts)
    weighted = probability[mismatch.clip(max=len(probability)-1)] * (mismatch < len(probability))
    return prior[:, None] * OFFSETS * allowed * weighted


def probability_law(points, weight, current):
    n = float(weight.sum())
    if n <= 0.:
        return None
    winners = row_indices(points, current.fields[None], current.ids[None])[..., 0]
    return np.bincount(current.codes[winners].ravel(), weights=weight.ravel(), minlength=6) / n


@lru_cache(maxsize=1)
def lattice():
    # Sign-equivalent axes get a fixed representation.
    atoms = np.asarray([(first, *rest) for first in (1, 2) for rest in product(ALPHABET, repeat=DIM-1)])
    directions = atoms / np.linalg.norm(atoms, axis=1, keepdims=True)
    return atoms, directions


@lru_cache(maxsize=4)
def triple_indices(n):
    return np.asarray(list(combinations(range(n), RANK)))


def snap_basis(continuous):
    """Find nearby integer bases, accounting for redundancy between their axes."""
    atoms, unit = lattice()
    frame, _ = np.linalg.qr(np.asarray(continuous).T)
    scores = np.square(unit @ frame[:, :RANK]).sum(axis=1)
    shortlist = list(np.argsort(-scores.round(12), kind="stable")[:21])
    directions = np.asarray(list(product((-1, 0, 1), repeat=RANK)))
    keep = (directions != 0).any(axis=1)
    directions = directions[keep]
    first = (directions != 0).argmax(axis=1)
    directions = directions[directions[np.arange(len(directions)), first] > 0]
    direction = directions @ frame[:, :RANK].T
    matches = np.abs(unit @ direction.T)
    for column in matches.T:
        for j in np.argsort(-column.round(12), kind="stable")[:2]:
            if j not in shortlist:
                shortlist.append(int(j))
    shortlist = np.asarray(shortlist[:AXES_CONSIDERED])
    index = triple_indices(len(shortlist))
    vectors = unit[shortlist[index]]
    gram = vectors @ vectors.transpose(0, 2, 1)
    det = np.linalg.det(gram).round(12)
    accept = det > .07
    assert np.count_nonzero(accept) >= TRIPLES_CONSIDERED
    index, vectors, gram, det = index[accept], vectors[accept], gram[accept], det[accept]
    projection = vectors @ frame[:, :RANK]
    overlap = np.trace(np.linalg.solve(gram, projection @ projection.transpose(0, 2, 1)), axis1=1, axis2=2)
    rank = (overlap + .035 * np.log(det)).round(11)
    ordering = np.argsort(-rank, kind="stable")
    return atoms[shortlist[index[ordering[:TRIPLES_CONSIDERED]]]]


def canonical_basis(basis):
    items = (row if row[0] > 0 else -row for row in basis)
    return tuple(sorted(tuple(map(int, axis)) for axis in items))


def repair_basis(continuous, groups, former=()):
    """Make one coordinate move using a bounded coarse likelihood screen."""
    guide = snap_basis(continuous)
    seeds = list(dict.fromkeys(canonical_basis(v) for v in (*guide, *former[:2])))
    def rank(item):
        central = PRODUCTS[COMBINATIONS] @ np.asarray(item)
        central[~central.any(axis=1), 0] = 1
        chance = sum(np.log(past_evidence(central[:, None], g)[0]) for g in groups)
        return round(float(chance), 10)

    proposals = {item: rank(item) for item in seeds}
    chosen = max(proposals, key=lambda item: (proposals[item], item))
    for i,j in product(range(RANK), range(DIM)):
        for value in ALPHABET:
            if value == chosen[i][j]:
                continue
            candidate = np.asarray(chosen).copy()
            candidate[i,j] = value
            key = canonical_basis(candidate)
            if key in proposals:
                continue
            unit = candidate / np.linalg.norm(candidate, axis=1, keepdims=True)
            if np.linalg.det(unit @ unit.T) > .07:
                proposals[key] = rank(key)
    ranking = sorted(proposals, key=lambda item: (-proposals[item], item))
    baseline = list(dict.fromkeys([canonical_basis(guide[0]), *seeds[:3], *ranking]))
    final = baseline[:TRIPLES_CONSIDERED]
    return np.asarray(final), len(proposals)


def fit_candidates(axes, groups, keys, target):
    estimates = []
    for direction in axes:
        atoms = atom_bank(direction)
        trial = [past_evidence(atoms, group) for group in groups]
        quality = sum(np.log(p) for p, _ in trial)
        marg, coherence = graph_products(keys, [q for _, q in trial], target, score=True)
        prior = (1. - MIXED_PRODUCTS) * PRODUCT_PRIOR + MIXED_PRODUCTS * marg
        estimates.append((direction, atoms, base_products(prior), round(float(quality), 10), round(coherence, 10)))
    rank = sorted(range(len(estimates)), key=lambda i: (-sum(estimates[i][-2:]), i))
    return estimates, rank


def fitted_span(groups, means):
    """Fit the previous shared-space objective using only the arriving ledger."""
    tag = np.concatenate([np.full(len(g[0]), i, dtype=int) for i, g in enumerate(groups)])
    fields, ids, allowed, exact = (np.concatenate(z) for z in zip(*groups, strict=True))
    fields = fields / 90.
    ties = ids * 1.e-5
    weights = np.where(exact, 4., 1.)
    weights /= weights.sum()
    epsilon = np.where(exact, 0., .04)
    directions = np.array([1., 1., 1., 1., 90./81., 90./81., 90./81.])
    initial = np.asarray(means) * directions
    initial *= 1.5 / np.maximum(np.linalg.norm(initial, axis=1, keepdims=True), 1.e-9)
    _, eigenvectors = np.linalg.eigh(initial.T @ initial)

    def objective(coefficients, axes):
        angles = coefficients @ axes
        x = 5. * np.einsum("nki,ni->nk", fields, angles[tag]) - ties
        p = np.exp(x - x.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        rate = (p * allowed).sum(axis=1)
        probability = epsilon + (1.-2.*epsilon)*rate
        derivative = p * (allowed - rate[:, None]) * (-(1.-2.*epsilon)*weights/probability)[:, None]
        trans = np.zeros_like(angles)
        np.add.at(trans, tag, 5.*np.einsum("nk,nki->ni", derivative, fields))
        residual = axes @ axes.T - np.eye(RANK)
        loss = -weights @ np.log(probability) + .02*np.mean(coefficients**2) + .055*np.sum(residual**2)
        da = trans @ axes.T + .04/coefficients.size*coefficients
        db = coefficients.T @ trans + .22*residual @ axes
        return loss, (da, db)

    candidates = []
    for axes in (eigenvectors[:, -RANK:].T.copy(), np.eye(DIM)[[0, 2, 4]]):
        coefficients = initial @ axes.T
        accum = [np.zeros_like(p) for p in (coefficients, axes)]
        squared = [np.zeros_like(p) for p in (coefficients, axes)]
        for step in range(1, 181):
            _, gradients = objective(coefficients, axes)
            pace = .045 if step <= 120 else .018
            for i, (values, grad) in enumerate(zip((coefficients, axes), gradients, strict=True)):
                accum[i] = .9*accum[i] + .1*grad
                squared[i] = .999*squared[i] + .001*grad**2
                values -= pace*(accum[i]/(1.-.9**step))/(np.sqrt(squared[i]/(1.-.999**step))+1.e-8)
        quality, _ = objective(coefficients, axes)
        candidates.append((float(quality), axes.copy()))
    return min(candidates, key=lambda item: item[0])



def joined_bank(estimates, indices, graph, *, common=False):
    chosen = [estimates[i] for i in indices]
    merit = np.asarray([record[3] + (record[4] if graph or common else 0.) for record in chosen])
    blend = np.exp((merit-merit.max())/4.)
    blend /= blend.sum()
    points = np.concatenate([record[1] for record in chosen])
    mass = np.concatenate([q*(record[2] if graph else base_products()) for q,record in zip(blend,chosen,strict=True)])
    return points,mass
