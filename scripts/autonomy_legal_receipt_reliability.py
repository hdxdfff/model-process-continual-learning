"""Use exact public-task receipts to estimate the reliability of delayed ordinary feedback."""

from functools import lru_cache
from math import comb

import numpy as np

from scripts.autonomy_composed_rank import EPOCHS, PERIOD, independent_answer
from scripts.autonomy_hard_count_direction import COUNTS
from scripts.autonomy_shared_axis_products import OFFSETS


HORIZON = EPOCHS * PERIOD
REFERENCE = (1., 1., False)
PROFILES = tuple((p, b, s) for s in (False, True)
                 for p in (.35, .65, 1., 1.6) for b in (.35, .65, 1., 1.5))


def public_error(card, submitted, bit):
    """Return a corruption observation from a matured receipt on a public DSL task."""
    if card["date"] >= 0:
        raise ValueError("A private scoring rule cannot verify its own feedback")
    if type(bit) is not bool:
        raise ValueError("The ordinary receipt must have arrived")
    answer = independent_answer(card, None)
    return int(bit != (submitted == answer))


@lru_cache(maxsize=4096)
def pattern(n, known=0, errors=0, horizon=HORIZON, counts=COUNTS):
    """Likelihood of one observed pattern, and chance of an extra mismatch."""
    if not 0 <= n <= horizon - known or not 0 <= errors <= known:
        raise ValueError("Observed counts outside the horizon")
    tail = horizon - known - n
    size = max(counts) + 1
    law, extra = np.zeros(size), np.zeros(size)
    for total in counts:
        scale = 1. / (len(counts) * comb(horizon, total))
        for mismatches in range(min(n, total - errors) + 1):
            hidden = total - errors - mismatches
            if hidden <= tail:
                value = comb(tail, hidden) * scale
                law[mismatches] += value
                if tail:
                    extra[mismatches] += value * (hidden / tail)
    flip = np.divide(extra, law, out=np.zeros_like(law), where=law > 0.)
    law.setflags(write=False)
    flip.setflags(write=False)
    return law, flip


def conditioned(allowed, mismatch, count, prior, profile, known=0, errors=0):
    power, receipt, sentinel = profile
    if not sentinel:
        known, errors = 0, 0
    law, flip = pattern(count, known, errors)
    peak = law.max()
    if not peak:
        return np.zeros_like(mismatch, dtype=float), np.zeros_like(mismatch, dtype=float)
    index = np.minimum(mismatch, len(law) - 1)
    prior = np.power(prior, power)
    fits = np.power(law[index] / peak, receipt)
    mass = allowed * (mismatch < len(law)) * fits * prior[:, None] * OFFSETS
    total = mass.sum()
    if total:
        mass /= total
    return mass, flip[index]


def adjusted_prediction(former, labels, weight, flip, submitted, mixing, prior_flip):
    """Score a clean label and forecast the receipt for the action actually taken."""
    raw = np.bincount(labels.ravel(), weights=weight.ravel(), minlength=6)
    if not raw.sum():
        mixing = 0.
    value = (1. - mixing) * former + mixing * raw
    old = prior_flip + (1. - 2. * prior_flip) * former[submitted]
    new = (weight * np.where(labels == submitted, 1. - flip, flip)).sum()
    return value, float((1. - mixing) * old + mixing * new)
