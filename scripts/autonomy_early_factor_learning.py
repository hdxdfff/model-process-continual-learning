"""Pre-certificate factor inference and valued comparisons using released evidence."""

from types import SimpleNamespace

import numpy as np

from scripts.autonomy_blocked_factor_posterior import BudgetLane
from scripts.autonomy_composed_finite_prior import coordinates
from scripts.autonomy_composed_posterior import choices, stable_prob
from scripts.autonomy_composed_rank import CLOCK
from scripts.autonomy_composed_receipt_model import count_loglaw, log_sum
from scripts.autonomy_composed_receipt_planning import receipt_passage
from scripts.autonomy_rank_factor_posterior import distinct_population


POSTERIOR_POINTS = 384
THRESHOLDS = (0., .025, .06, .12, .24, None)
FEE_WEIGHT = .35
RETENTION_WEIGHT = .05


def log_values(points, samples, rate, prior):
    proof_wrong = np.zeros(len(points), dtype=int)
    weak_wrong = np.zeros(len(points), dtype=int)
    exact, weak = 0, 0
    for card, known, certain in samples:
        found = known[choices(points, card[3], card[-1])]
        if certain:
            proof_wrong += ~found
            exact += 1
        else:
            weak_wrong += ~found
            weak += 1
    likelihood = count_loglaw(weak, rate, prior)[0][weak_wrong]
    soft = likelihood + (exact - proof_wrong) * np.log(.9875) + proof_wrong * np.log(.0025)
    return likelihood, proof_wrong == 0, soft, weak


class EarlyFactors:
    """A bounded old-contract proposal with cautious lawful evidence updates."""

    def __init__(self, seed):
        self.lane = BudgetLane(seed, True)
        self.factor = None
        self.reference = None
        self.mass = None
        self.maximum = 0

    @property
    def active(self):
        return self.lane.active

    def open(self, actor, history):
        assert self.factor is None and not actor.samples
        mark = self.lane.start(actor.epoch, actor.scope, history)
        points, mass, _, _ = self.lane.prior
        grid = (np.arange(POSTERIOR_POINTS) + .5) / POSTERIOR_POINTS
        selected = np.searchsorted(np.cumsum(mass), grid)
        self.factor, mass, _ = distinct_population(points[selected], np.full(len(grid), 1. / len(grid)))
        self.mass = mass
        self.reference = actor.points.copy()
        self.maximum = max(self.maximum, self.lane.peak + sum(x.nbytes for x in
                                                            (self.factor, self.mass, self.reference)))
        self.lane.prior = None
        return mark | {"prior_particles": POSTERIOR_POINTS, "distinct": len(self.factor)}

    def view(self, actor):
        assert self.active == (actor.epoch, tuple(actor.scope))
        old = coordinates(self.factor)
        weight = actor.weights()
        likelihood, feasible, soft, weak = log_values(old, actor.samples, actor.rates, actor.prior)
        reference = log_values(self.reference, actor.samples, actor.rates, actor.prior)[2]
        departure = float(log_sum(soft + np.log(self.mass)) - log_sum(reference) + np.log(len(reference)))
        if feasible.any():
            probability = stable_prob(likelihood[feasible] + np.log(self.mass[feasible]))
            ess = 1. / float(probability @ probability)
            trust = 1. / (1. + np.exp(-np.clip(departure, -8., 8.)))
            blend = .65 * trust * min(1., np.sqrt(ess / 32.))
            points = np.concatenate((actor.points, old[feasible]))
            weight = np.r_[(1. - blend) * weight, blend * probability]
        else:
            points, ess, blend = actor.points, 0., 0.
        return points, weight, [len(old), int(feasible.sum()), round(ess, 9), round(float(blend), 9),
                                round(departure, 9), len(actor.samples), weak]

    def close(self):
        self.lane.close()
        self.factor = None
        self.mass = None
        self.reference = None

    def save(self):
        return {"lane": self.lane.save(), "working_peak": self.maximum}

    def restore(self, state):
        self.lane.restore(state["lane"])
        self.maximum = state["working_peak"]


def choice_scores(actor, offers, present, clock, full):
    points, mass = full
    surrogate = SimpleNamespace(points=points, weights=lambda: mass, weak_history=actor.weak_history,
                                prior=actor.prior, rates=actor.rates, pending=actor.pending, epoch=actor.epoch)
    fees = receipt_passage(surrogate, offers, clock)[:, -1]
    accuracy = np.zeros(len(offers))
    if present[0] == actor.epoch:
        current = present[4][choices(points, present[3], present[-1])]
        ballots = np.eye(6)[current]
        for i, item in enumerate(offers):
            verdict = item[4][choices(points, item[3], item[-1])]
            cases = mass[None] * (verdict == np.arange(6)[:, None])
            accuracy[i] = (cases @ ballots).max(axis=1).sum()
    return np.round(-fees + 1.25 * accuracy, 9)


def choose(base, values, threshold):
    if threshold is None:
        return base
    best = int(np.argmax(values))
    return best if values[best] - values[base] > threshold else base


def fit_thresholds(histories, period):
    """Choose the two purchase thresholds using history-grouped development splits."""
    def measure(items, offset, threshold):
        hits = feedback = recall = changes = 0
        for history in items:
            for state in history["anchors"]:
                if state["clock"] % period != offset:
                    continue
                base = state["original"]
                b = state["branches"][base]
                i = choose(base, state["scores"], threshold)
                a = state["branches"][i]
                hits += a["first"] - b["first"]
                feedback += a["fee"] - b["fee"]
                recall += a["recall"] - b["recall"]
                changes += i != base
        return [round(hits - FEE_WEIGHT * feedback + RETENTION_WEIGHT * recall, 8),
                hits, feedback, recall, changes]

    def fit(items, offset):
        grid = [{"threshold": x, "value": measure(items, offset, x)} for x in THRESHOLDS]
        ranking = lambda a: (a["value"][0], a["value"][1], -a["value"][2], -a["value"][-1])
        return max(grid, key=ranking), grid

    groups = [i // 3 % 4 for i in range(len(histories))]
    profile = {}
    for offset in CLOCK:
        fitted, grid = fit(histories, offset)
        held = []
        for g in range(4):
            train = [h for i, h in zip(groups, histories, strict=True) if i != g]
            test = [h for i, h in zip(groups, histories, strict=True) if i == g]
            best, _ = fit(train, offset)
            held.append({"threshold": best["threshold"], "value": measure(test, offset, best["threshold"])})
        profile[str(offset)] = {"threshold": fitted["threshold"], "grid": grid, "fold": held}
    return profile
