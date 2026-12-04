"""Move transferred protocol candidates into the locally certified feasible set."""

import numpy as np

from scripts.autonomy_composed_feasible import inside
from scripts.autonomy_composed_finite_prior import coordinates
from scripts.autonomy_composed_posterior import choices, stable_prob
from scripts.autonomy_composed_receipt_model import count_loglaw, mismatch
from scripts.autonomy_early_factor_learning import log_values
from scripts.autonomy_opening_parameter_control import FOLDS
from scripts.autonomy_prequential_protocol_calibration import CalibratedFactors, stage


STARTS = 48
REPAIR_PASSES = 12
JITTER = .18
GRID = (0., .12, .25, .4)
MAJOR = .25
FLOOR = 1e-6
MIN_GAIN = .002
CHANNELS = ("certificate", "receipt")
SOURCES = ("numeric", "shared")


def repair(points, normal, limit, center):
    if len(limit) == 0:
        return points.round(6)
    desired = limit + 3e-6
    moved = points.copy()
    slack = np.zeros((len(limit), len(points)))
    for _ in range(REPAIR_PASSES):
        for j, row in enumerate(normal):
            restored = moved + slack[j, :, None] * row
            displacement = np.maximum(desired[j] - restored @ row, 0.)
            moved = restored + displacement[:, None] * row
            slack[j] = -displacement
    bad = ~inside(moved.round(6), normal, limit)
    if bad.any():
        # A convex path to the lawful live center handles unfinished repairs.
        deficit = np.maximum(limit - moved[bad] @ normal.T, 0.)
        margin = center @ normal.T - limit
        assert (margin > 0.).all()
        step = (deficit / (deficit + margin)).max(axis=1)
        step += .25 * (1. - step)
        moved[bad] = (1. - step[:, None]) * moved[bad] + step[:, None] * center
    return moved.round(6)


def reserve(actor, source, mass, directions, numeric=False):
    quantiles = (np.arange(STARTS) + .5) / STARTS
    index = np.minimum(np.searchsorted(np.cumsum(mass), quantiles), len(mass) - 1)
    origin = source[index]
    radius = np.maximum(1., np.linalg.norm(origin, axis=1))
    drift = JITTER * radius[:, None] * directions
    raw = np.vstack((origin, origin + drift, origin - drift))
    visible = actor.constraints()
    norm, limit = visible if visible is not None else (np.empty((0, source.shape[1])), np.empty(0))
    current = actor.weights()
    delta = repair(raw, norm, limit, current @ actor.points)
    measure, exact, _, _ = log_values(delta, actor.samples, actor.rates, actor.prior)
    if numeric:
        reference = log_values(origin, actor.samples, actor.rates, actor.prior)[0]
        measure -= np.tile(reference, 3)
    distance = np.linalg.norm(delta - raw, axis=1) / np.tile(radius, 3)
    legal = inside(delta, norm, limit) & exact
    if not legal.any():
        return np.empty((0, raw.shape[1])), np.empty(0), [len(raw), 0, 0, 0.]
    log_weight = np.clip(measure[legal], -35., 12.) - 5. * distance[legal] ** 2
    points, inverse = np.unique(delta[legal], axis=0, return_inverse=True)
    weights = np.bincount(inverse, weights=stable_prob(log_weight))
    return points, weights / weights.sum(), [
        len(raw), int(legal.sum()), len(points), round(float(distance[legal].mean()), 9),
    ]


class ExpandedFactors(CalibratedFactors):
    def __init__(self, seed, profile, source=None, ratio=None):
        super().__init__(seed, profile)
        self.source = source
        self.ratio = ratio

    def proposals(self, actor, sources):
        size = actor.points.shape[1]
        rng = np.random.default_rng([actor.seed, actor.epoch, len(actor.samples), 81421])
        directions = rng.normal(size=(STARTS, size))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        result = {}
        for source in sources:
            if source == "numeric":
                data, mass = actor.points, actor.weights()
            else:
                assert source == "shared"
                data, mass = coordinates(self.factor), self.mass
            result[source] = reserve(actor, data, mass, directions, numeric=source == "numeric")
        return result

    def full(self, actor):
        points, mass, law = super().view(actor)
        if self.source is None:
            return points, mass, law, [0, 0, 0, 0.]
        proposal, prior, work = self.proposals(actor, (self.source,))[self.source]
        amount = self.ratio[stage(actor)]
        if amount == 0. or len(proposal) == 0:
            return points, mass, law, work
        return np.concatenate((points, proposal)), np.r_[(1. - amount) * mass, amount * prior], law, work

    def view(self, actor):
        return self.full(actor)[:3]


def predictive(actor, points, mass, query, submitted):
    labels = query[4][choices(points, query[3], query[-1])]
    if submitted is None:
        return np.bincount(labels, weights=mass, minlength=6)
    weak = actor.weak_history()
    if weak is None:
        error = float(actor.rates @ actor.prior)
    else:
        _, posterior = count_loglaw(len(weak[0]), actor.rates, actor.prior)
        error = posterior[mismatch(points, weak)] @ actor.rates
    positive = float(mass @ (error + (labels == submitted) * (1. - 2. * error)))
    return np.asarray([1. - positive, positive])


def probabilities(actor, factors, query, submitted=None):
    points, mass, _, _ = factors.full(actor)
    base = predictive(actor, points, mass, query, submitted)
    laws = [base]
    work = factors.proposals(actor, SOURCES)
    for source in SOURCES:
        data, weights, _ = work[source]
        laws.append(predictive(actor, data, weights, query, submitted) if len(weights) else base)
    return {"stage": stage(actor), "law": np.asarray(laws).clip(0., 1.).round(11).tolist(),
            "work": [work[source][2] for source in SOURCES]}


def loss(events, source, amount):
    chosen = np.asarray([np.asarray(x["law"])[[0, source], x["observed"]] for x in events])
    mixed = (1. - amount) * chosen[:, 0] + amount * chosen[:, 1]
    return float(-np.log(mixed.clip(FLOOR)).mean())


def fit(data):
    profile = []
    for seen in range(3):
        groups = [[r for r in data if r["stage"] == seen and r["kind"] == k] for k in CHANNELS]
        eligible = [x for x in groups if x]
        assert eligible
        grid = [float(np.mean([loss(events, 2, a) for events in eligible])) for a in GRID]
        best = int(np.argmin(grid))
        profile.append(GRID[best] if grid[0] - grid[best] >= MIN_GAIN else 0.)
    return profile


def fit_development(histories):
    folds = [i // 3 % FOLDS for i in range(len(histories))]
    report = []
    for i in range(FOLDS):
        train, test = [], []
        for h, f in zip(histories, folds, strict=True):
            (test if i == f else train).extend(h["laws"])
        weights = fit(train)
        scores = {}
        for channel in CHANNELS:
            for stage_index in range(3):
                records = [r for r in test if r["kind"] == channel and r["stage"] == stage_index]
                if records:
                    scores[f"{channel}-{stage_index}"] = [len(records), round(loss(records, 2, 0.), 9),
                                                           round(loss(records, 2, weights[stage_index]), 9)]
        report.append({"fold": i, "profile": weights, "metrics": scores})
    return {"profile": fit([r for h in histories for r in h["laws"]]), "cross_validation": report}
