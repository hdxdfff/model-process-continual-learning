"""Integrate discrete local uncertainties under an unchanged shared-factor sampler."""

import numpy as np

from scripts.autonomy_composed_finite_prior import ALPHABET
from scripts.autonomy_composed_rank import DIM, PERIOD, RANK, SIDES, decode
from scripts.autonomy_composed_receipt_model import LEVELS, WEIGHT, count_loglaw, log_sum
from scripts.autonomy_rank_factor_posterior import (
    COEFFICIENTS, KEPT, LADDERS, PULSES, PULSE_PRIOR, REFITS, SOFT_FLOOR, RankFactors, exact_theta,
)


PULSE = "marginal-pulse"
SELECTOR = "marginal-selector"
NEW = (PULSE, SELECTOR)
SOFT = np.log([SOFT_FLOOR / 6., 1. - SOFT_FLOOR + SOFT_FLOOR / 6.])


def plans(clock, scope, history):
    selectors = [record[0] for record in history.values()]
    episodes = [tuple(e for e, saved in enumerate(selectors) if saved[side] == scope[side])
                for side in (0, 1)]
    counts = [sum(len(history[e][1]) for e in linked) for linked in episodes]
    era, offset = divmod(clock, PERIOD)
    side = min((0, 1), key=lambda j: (counts[j], (j - era) % 2))
    component = (era + REFITS.index(offset)) % RANK
    gene = (decode(scope)[side] + side * SIDES) * RANK + component
    return gene, episodes[side]


def likelihood(points, record, rate):
    """Score ordinary receipts jointly and mark the legal exact comparison region."""
    _, fields, ties, legal, exact = record
    theta = points.reshape(-1, DIM).astype(np.int32)
    ties = np.rint(np.asarray(ties, dtype=np.float64) * 100_000).astype(np.int32)
    misses = np.zeros(len(theta), dtype=int)
    failed = np.zeros(len(theta), dtype=int)
    for x, offset, mask, hard in zip(fields, ties, legal, exact, strict=True):
        selected = (10 * x.astype(np.int32) @ theta.T - offset[:, None]).argmax(axis=0)
        if hard:
            failed += ~mask[selected]
        else:
            misses += ~mask[selected]
    proof = int(exact.sum())
    noise = count_loglaw(len(exact) - proof, LEVELS, rate)[0][misses]
    soft = failed * SOFT[0] + (proof - failed) * SOFT[1]
    shape = points.shape[:-1]
    return noise.reshape(shape), soft.reshape(shape), (failed == 0).reshape(shape)


def integrate_options(joint, record, rate, history, gene=None, linked=()):
    """Reweight every enumerated option from the soft to the exact target law."""
    n = len(joint)
    scope = record[0]
    options = joint[:, None, :]
    if gene is not None:
        options = np.repeat(options, len(ALPHABET), axis=1)
        options[:, :, gene] = ALPHABET
    width = options.shape[1]
    states = options.reshape(n * width, -1)
    evidence = np.zeros((n, width))
    for era in linked:
        old = history[era]
        theta = exact_theta(states, old[0]) + PULSES[states[:, COEFFICIENTS + era]]
        theta[:, 0] += ~theta.any(axis=1)
        weak, certificate, _ = likelihood(theta, old, WEIGHT)
        evidence += (weak + certificate).reshape(n, width)
    mean = exact_theta(states, scope).reshape(n, width, DIM)
    theta = mean[:, :, None, :] + PULSES
    theta[:, :, :, 0] += ~theta.any(axis=3)
    weak, certificate, legal = likelihood(theta, record, rate)
    group = evidence[:, :, None] + np.log(PULSE_PRIOR)[None, None, :] - np.log(width)
    conditional = weak + group
    soft_joint = (conditional + certificate).reshape(n, -1)
    normalizer = log_sum(soft_joint)
    numerator = np.where(legal, conditional - normalizer[:, None, None], -np.inf)
    weights = np.exp(numerator)
    correction = weights.sum(axis=(1, 2))
    ceiling = np.exp(-SOFT[1] * int(record[4].sum()))
    assert np.isfinite(correction).all() and np.all(correction <= ceiling + 1e-10)
    ear = len(history)
    sampled = PULSES[joint[:, COEFFICIENTS + ear]]
    original = exact_theta(joint, scope) + sampled
    original[:, 0] += ~original.any(axis=1)
    _, _, originally_legal = likelihood(original, record, rate)
    return theta, weights, {"n": n, "options": width * len(PULSES),
                            "rows": len(record[1]), "historical_rows": sum(len(history[e][1]) for e in linked),
                            "rescued_samples": int((~originally_legal & (correction > 0.)).sum()),
                            "survived_samples": int((correction > 0.).sum()),
                            "mean_ratio": round(float(correction.mean()), 10)}


def exact_population(theta, weights):
    keep = weights > 0.
    selected = weights[keep]
    if len(selected):
        selected /= selected.sum()
    return theta[keep], selected, int(keep.sum())


class MarginalFactors(RankFactors):
    def integrate(self, clock, joint, active, rate, history):
        assert len(joint) == KEPT * LADDERS
        gene, linked = plans(clock, active[0], history)
        theta, weights, first = integrate_options(joint, active, rate, history)
        all_variants = {PULSE: exact_population(theta, weights)}
        theta, weights, second = integrate_options(joint, active, rate, history, gene, linked)
        all_variants[SELECTOR] = exact_population(theta, weights)
        return all_variants, {"marginal": {PULSE: first, SELECTOR: second} | {"gene": gene, "history": list(linked)}}
