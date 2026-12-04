"""Interventions on the prior carried into a new public contract."""

import numpy as np

from scripts.autonomy_composed_posterior import BASE_WIDTH
from scripts.autonomy_composed_rank import DIM, EPOCHS, SIDES, stamp
from scripts.autonomy_composed_receipt_model import LEVELS, WEIGHT


GEOMETRIES = ("selector", "shared", "base")
LIKELIHOODS = ("carry", "reset")
MODES = tuple(f"{g}-{r}" for g in GEOMETRIES for r in LIKELIHOODS)
REFERENCE = "selector-carry"


def fresh_scope(learner):
    return not any(scope == learner.scope for scope, *_ in learner.bank.values())


def intervene(learner, mode):
    assert mode in MODES and not learner.samples and not learner.closed
    geometry, likelihood = mode.split("-")
    if geometry != "selector":
        learner.enabled = False
        learner.group.fill(0)
        if geometry == "base":
            learner.prior_mean = np.zeros(DIM)
            learner.chol = BASE_WIDTH * np.eye(DIM)
        noise = learner.rng(0).normal(size=learner.points.shape)
        learner.points = np.round(learner.prior_mean + noise @ learner.chol.T, 8)
    if likelihood == "reset":
        learner.prior = WEIGHT.copy()


def describe(learner):
    shape = [learner.prior_mean.tolist(), learner.chol.tolist(), bool(learner.enabled)]
    if learner.enabled:
        shape += [learner.extra_mean.tolist(), learner.extra_chol.tolist()]
    return {"shape": stamp(shape), "points": stamp(learner.points.tolist()),
            "selector": bool(learner.enabled), "likelihood": learner.prior.tolist()}


def features(learner):
    left, right = learner.scope
    published = [scope for scope, *_ in learner.bank.values()]
    scale = np.diag(learner.chol)
    changed = float(np.linalg.norm(learner.extra_mean)) / (BASE_WIDTH * np.sqrt(DIM)) if learner.enabled else 0.
    return [round(float(v), 9) for v in (
        1., len(published) / EPOCHS, learner.enabled, sum(a == left for a, _ in published) / SIDES,
        sum(b == right for _, b in published) / SIDES, float(scale.max() - scale.min()) / BASE_WIDTH,
        changed, float(learner.prior @ LEVELS) / LEVELS[-1],
        -float(learner.prior @ np.log(learner.prior)) / np.log(len(WEIGHT)),
    )]
