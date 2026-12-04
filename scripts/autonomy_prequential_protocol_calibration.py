"""Calibrate legal-evidence predictions across candidate protocol distributions."""

from random import Random

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_composed_receipt_model import count_loglaw, mismatch
from scripts.autonomy_early_factor_learning import EarlyFactors
from scripts.autonomy_opening_parameter_control import FOLDS
from scripts.autonomy_posterior_receipt_rollout import DRAWS, branch, forecast_key, hypothesis


EXPERTS = ("original", "current", "more-shared", "diffuse", "concentrated")
EVENTS = ("certificate", "receipt")
PROFILES = ("certificates", "joint")
FLOOR = 1e-6
FIT_ITERATIONS = 128
SHRINK = .08
INITIAL = np.array([.6, .1, .1, .1, .1])


def stage(actor):
    return sum(exact for _, _, exact in actor.samples)


def population(actor, points, original):
    n = len(actor.points)
    current = actor.weights()
    base = float(original[n:].sum())
    if base > 0.:
        shared = original[n:] / base
        blend = min(.9, base * 2.5)
        augmented = np.r_[(1. - blend) * current, blend * shared]
    else:
        augmented = original.copy()
    numeric = np.zeros(len(points))
    numeric[:n] = current
    tempered = np.stack([original ** .5, original ** 1.65])
    tempered /= tempered.sum(axis=1, keepdims=True)
    return np.vstack([original, numeric, augmented, tempered])


class CalibratedFactors(EarlyFactors):
    def __init__(self, seed, profile=None):
        super().__init__(seed)
        self.profile = profile

    def sources(self, actor):
        points, law, summary = super().view(actor)
        return points, population(actor, points, law), summary

    def view(self, actor):
        if self.profile is None:
            return super().view(actor)
        points, components, summary = self.sources(actor)
        coefficients = self.profile[stage(actor)]
        weights = coefficients @ components
        return points, weights / weights.sum(), summary


def case(actor, factors, item, submitted=None):
    points, sources, _ = factors.sources(actor)
    labels = item[4][choices(points, item[3], item[-1])]
    if submitted is None:
        predicted = sources @ np.eye(6)[labels]
    else:
        past = actor.weak_history()
        if past is None:
            noise = float(actor.rates @ actor.prior)
        else:
            _, rates = count_loglaw(len(past[0]), actor.rates, actor.prior)
            noise = rates[mismatch(points, past)] @ actor.rates
        correct = noise + ((labels == submitted) * (1. - 2. * noise))
        p = sources @ correct
        predicted = np.column_stack((1. - p, p))
    return {"stage": stage(actor), "law": predicted.clip(0., 1.).round(11).tolist()}


def fit(cases, mode):
    profile = []
    for condition in range(3):
        eligible = [x for x in cases if x["stage"] == condition]
        partitions = [[x for x in eligible if x["kind"] == k] for k in EVENTS]
        groups = [x for x in (partitions[:1] if mode == "certificates" else partitions) if x]
        if not groups:
            profile.append([1.] + [0.] * (len(EXPERTS) - 1))
            continue
        observed = np.concatenate([np.asarray([np.asarray(x["law"])[:, x["observed"]] for x in part])
                                   for part in groups], axis=0).clip(FLOOR)
        weight = np.concatenate([np.full(len(part), 1. / (len(groups) * len(part))) for part in groups])
        current = INITIAL.copy()
        for _ in range(FIT_ITERATIONS):
            joint = observed * current
            responsibility = joint / joint.sum(axis=1, keepdims=True)
            current = (weight @ responsibility + SHRINK * INITIAL) / (1. + SHRINK)
        profile.append(current.round(10).tolist())
    return profile


def scores(cases, profile):
    """Score the event distributions on the same lawfully observed outcomes."""
    value = np.zeros((2, 3, 4))
    for x in cases:
        row = x["stage"]
        target = x["observed"]
        distribution = np.asarray(profile[row]) @ np.asarray(x["law"])
        value[EVENTS.index(x["kind"]), row] += (
            1., -np.log(max(distribution[target], FLOOR)), int(distribution.argmax() == target),
            np.square(distribution - np.eye(len(distribution))[target]).sum(),
        )
    return value.round(8).tolist()


def fit_development(data):
    training = [h["laws"] for h in data]
    folds = [i // 3 % FOLDS for i in range(len(training))]
    result = {}
    original = [[1.] + [0.] * (len(EXPERTS) - 1)] * 3
    for mode in PROFILES:
        series = []
        for i in range(FOLDS):
            given = [x for history, fold in zip(training, folds, strict=True) if fold != i for x in history]
            observed = [x for history, fold in zip(training, folds, strict=True) if fold == i for x in history]
            model = fit(given, mode)
            series.append({"fold": i, "mix": model, "base": scores(observed, original), "fitted": scores(observed, model)})
        full = fit([x for hist in training for x in hist], mode)
        result[mode] = {"mix": full, "history_folds": series}
    return result


def forecast(actor, proposals, kernel, cards, current, clock):
    points, weights, _ = proposals.view(actor)
    key = forecast_key(actor, clock, cards, current)
    targets = (np.arange(DRAWS) + Random(key).random()) / DRAWS
    select = np.minimum(np.searchsorted(np.cumsum(weights), targets), len(weights) - 1)
    outcomes = []
    for i, j in enumerate(select):
        theta = points[j:j + 1]
        future = hypothesis(actor, theta, f"{key}:{i}", clock, current)
        outcomes.append([branch(actor, kernel, clock, q, theta, future) for q in cards])
    base = int(first_passage(actor, cards, clock)[1:, -2].argmin())
    return {"base": base, "scenarios": outcomes, "visible": key}
