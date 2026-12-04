"""Choose two proofs using legal state, public sketches and a learned continuation."""

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, PERIOD
from scripts.autonomy_composed_feasible import FeasibleLearner, FeasibleStream
from scripts.autonomy_composed_passage import attributes
from scripts.autonomy_composed_posterior import choices, prior_observations


CANDIDATE = "coupled-active"
MODES = (CANDIDATE, "coupled-paid", "first-only-paid", "second-only-paid", "two-menu-rule")
ROBUST = "two-menu-rule"
PROBES = prior_observations(20, "two-certificate-independent-probes-v1")
FUTURE = prior_observations(8, "two-certificate-hypothetical-menus-v1")
EXTENDED_WIDTH = 19


def geometry(actor, by_action):
    """Probability-weighted latent variance resolved in new directions."""
    points = actor.points
    weights = actor.weights()
    center = weights @ points
    centered = points - center
    variance = float(weights @ (centered**2).sum(axis=1))
    direction = None
    for raw, chosen, exact in actor.samples:
        if exact:
            winner = int(np.flatnonzero(chosen)[0])
            scores = raw[3] @ center - raw[-1]
            scores[winner] = -np.inf
            direction = raw[3][winner] - raw[3][int(scores.argmax())]
            norm = float(np.linalg.norm(direction))
            direction = direction / norm if norm > 1e-12 else None
            break
    output = []
    for outcomes in by_action:
        p = outcomes.sum(axis=1)
        vector = outcomes @ centered
        use = np.maximum(p, 1e-15)
        total = float(((vector**2).sum(axis=1) / use).sum()) / max(variance, 1e-15)
        parallel = float(((vector @ direction)**2 / use).sum()) / max(variance, 1e-15) if direction is not None else 0.
        s = (outcomes**2).sum(axis=1)
        effective = np.divide(p**2, np.maximum(s, 1e-20))
        tail = float(p[effective < 12.].sum())
        output.append([total, max(0., total - parallel), tail])
    return np.asarray(output)


def shadow_continuation(actor, by_action):
    """Approximate conditional selection on two non-private hypothetical menus."""
    fields, ties, values = PROBES
    point = actor.points
    predicted = np.take_along_axis(values, choices(point, fields, ties), axis=1).T
    ballots = np.eye(6)[predicted].reshape(len(point), -1)
    future_fields, future_ties, _ = FUTURE
    candidate = choices(point, future_fields, future_ties)
    membership = (np.arange(6)[None, :, None] == candidate[:, None, :])

    def correctness(weight):
        original = weight.shape[:-1]
        table = (weight.reshape(-1, len(point)) @ ballots).reshape(*original, len(fields), 6)
        return table.max(axis=-1).mean(axis=-1)

    answer = []
    for initial in by_action:
        before = float(correctness(initial).sum())
        joint = (initial[None, :, None, :] * membership[:, None, :, :])
        earned = correctness(joint).sum(axis=-1).reshape(2, 4, len(initial))
        responsive = float(earned.max(axis=1).sum(axis=1).mean())
        fixed = float(earned.sum(axis=-1).max(axis=1).mean())
        answer.append([responsive, max(0., responsive - before), max(0., responsive - fixed)])
    return np.asarray(answer)


def features(actor, raw, now, forecast):
    base = attributes(actor, raw, now, forecast)
    p = actor.weights()
    groups = [p[None, :]]
    for card in raw:
        rank = choices(actor.points, card[3], card[-1])
        groups.append((np.arange(6)[:, None] == rank[None, :]) * p)
    geometry_rows = geometry(actor, groups)
    plan = shadow_continuation(actor, groups) if now % PERIOD == CLOCK[0] else np.zeros((len(groups), 3))
    table = np.round(np.column_stack((base, geometry_rows, plan)), 10)
    assert table.shape == (5, EXTENDED_WIDTH) and np.isfinite(table).all()
    return table


def rule_score(fields, offset, second):
    base = -fields[:, 11]
    return fields[:, 16] + .3 * fields[:, 18] + .075 * base if (offset == CLOCK[0] and second) else base


def learned_score(fields, weights, rate):
    quality = np.asarray(weights["quality"])
    feedback = np.asarray(weights["feedback"])
    return np.round(fields @ (quality + rate * feedback), 9)


def choose_score(scores, allow_wait, margin):
    best = int(scores[1:].argmax())
    return -1 if allow_wait and scores[best + 1] <= scores[0] + margin else best


def scores_for(fields, offset, arm, recipe):
    if arm == ROBUST or arm == "second-only-paid" and offset == CLOCK[0]:
        return rule_score(fields, offset, arm == ROBUST)
    if arm == "first-only-paid" and offset == CLOCK[1]:
        return rule_score(fields, offset, False)
    label = "second" if offset == CLOCK[1] else "first_separate" if arm == "first-only-paid" else (
        "first_active" if arm == CANDIDATE else "first_paid")
    return learned_score(fields, recipe[label], recipe["rate"])


class CoupledLearner(FeasibleLearner):
    def __init__(self, seed, name, method):
        super().__init__(seed, "active-paid", method["price"], 0.)
        self.name = name
        self.recipe = method["coupled_recipe"]
        self.decision = None

    def buy(self, cards, t):
        super().buy(cards, t)
        basis = features(self, self.raw_menu, t, self.last_forecast)
        phase = t % PERIOD
        score = scores_for(basis, phase, self.name, self.recipe)
        allow_wait = self.name == CANDIDATE and phase == CLOCK[1]
        pick = choose_score(score, allow_wait, self.recipe["margin"])
        self.decision = [t, pick, basis.tolist(), np.round(score, 10).tolist()]
        self.stats["coupled_forecasts"] += len(basis)
        return pick


class CoupledStream(FeasibleStream):
    def __init__(self, seed, name, world, truth, method, raw):
        super().__init__(seed, "exact-paid", world, truth, method["price"], 0., raw)
        self.name = name
        self.actor = CoupledLearner(seed, name, method)
        self.coupled = []

    def move(self, option=None):
        label = super().move(option)
        if self.actor.decision is not None:
            self.coupled.append(self.actor.decision)
            self.actor.decision = None
        return label

    def finish(self):
        return super().finish() | {"coupled": self.coupled}
