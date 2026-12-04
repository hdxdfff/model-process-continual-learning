"""Calibrate private draft confidence on development duties and pace the same budget."""

from bisect import bisect_right
from collections import defaultdict

from scripts.run_autonomy_v2_authored_filings import feature


CONFIDENCE_CUTS = (0.50, 0.75, 0.95)
PRIOR_WEIGHT = 12
CLOCKS_PER_CHECK = 16
VARIANTS = (
    "trained-calibrated",
    "trained-calibrated_peer",
    "trained-own_paced",
    "trained-public_paced",
    "trained-calibrated_paced",
)


def fit_residual(public, author, reviewer, expected, ranked):
    """Fit one evaluator on the same candidate answers used by the other evaluator."""
    counts = defaultdict(lambda: [0, 0])
    for item, candidate, judgment in zip(public, author, reviewer, strict=True):
        if not item["history"].startswith("development-"):
            continue
        answer = ranked(candidate)
        key = (feature(item), bisect_right(CONFIDENCE_CUTS, judgment[answer]))
        counts[key][0] += int(str(answer) == expected(item))
        counts[key][1] += 1
    return dict(counts)


def adjusted(item, probability, public, learned):
    """Shrink sparse confidence groups to the matching public difficulty estimate."""
    key = (feature(item), bisect_right(CONFIDENCE_CUTS, probability))
    correct, seen = learned.get(key, (0, 0))
    return (correct + PRIOR_WEIGHT * public) / (seen + PRIOR_WEIGHT)


def pace(clock, remaining, total):
    spent = total - remaining
    released = 1 + clock // CLOCKS_PER_CHECK
    return min(remaining, max(0, released - spent))
