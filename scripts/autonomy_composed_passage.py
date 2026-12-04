"""Value certificate actions by the first crossing of the common proficiency target."""

from math import comb

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, DELAY, PERIOD
from scripts.autonomy_composed_calibrated import row_law
from scripts.autonomy_composed_feasible import FeasibleLearner, FeasibleStream
from scripts.autonomy_composed_posterior import AIR, choices, prior_observations
from scripts.autonomy_composed_rank import TARGET
from scripts.probe_autonomy_composed_feasible_menu import feature_matrix
from scripts.probe_autonomy_composed_feasible_rank_policy import Ranked


POPULATION = 60
EXAM = 24
CLOCKS = 4
PUBLIC = prior_observations(POPULATION, "composed-passage-independent-public-probes-v1")
MISS = PERIOD + 2
CANDIDATE = "passage-active"
PREVIOUS = ("ranker-paid", "ranker-stop")
POLICIES = ("passage-rule", "passage-accuracy", "passage-paid", CANDIDATE)


def binomial_tail():
    p = np.arange(POPULATION + 1, dtype=float) / POPULATION
    return sum(comb(EXAM, k) * p ** k * (1. - p) ** (EXAM - k) for k in range(TARGET, EXAM + 1))


TAIL = binomial_tail()


def public_queue(actor, now):
    """Every arrived receipt is chargeable; only current-rule rows alter its posterior."""
    queue = []
    for stamp, (item, answer) in sorted(actor.pending.items()):
        assert stamp < now < stamp + DELAY
        if item is None or item[0] != actor.epoch:
            queue.append(None)
            continue
        eligible = item[4] == answer
        correct = row_law(item, actor.points)[:, eligible].sum(axis=1)
        queue.append(AIR + (1. - 2. * AIR) * correct)
    assert len(queue) < CLOCKS
    return queue


def first_passage(actor, cards, now):
    """Forecast crossing as exact and queued weak evidence arrives in order."""
    fields, tie, codes = PUBLIC
    points = actor.points
    labels = np.take_along_axis(codes, choices(points, fields, tie), axis=1).T
    ballots = np.eye(6)[labels].reshape(len(points), -1)
    base = actor.weights()
    evidence = public_queue(actor, now)

    def through(joint):
        peak = np.zeros_like(joint)
        reached, mean = [], []
        for t in range(len(evidence) + 1):
            prediction = (joint @ ballots).reshape(-1, POPULATION, 6).argmax(axis=2)
            sample_result = (prediction[:, None, :] == labels[None, :, :]).sum(axis=2)
            # The same held panel is reused. Couple the binomial tails with
            # one threshold per latent state, so repetitions cannot add hits.
            peak = np.maximum(peak, TAIL[sample_result])
            reached.append(float((peak * joint).sum()))
            mean.append(float((sample_result * joint).sum() / POPULATION))
            if t < len(evidence) and evidence[t] is not None:
                signal = evidence[t]
                joint = np.concatenate((joint * (1. - signal), joint * signal), axis=0)
                peak = np.concatenate((peak, peak), axis=0)
        np.testing.assert_allclose(joint.sum(), 1., atol=2e-12, rtol=0.)
        assert np.min(np.diff(reached), initial=0.) >= -2e-12
        return reached, mean[-1]

    laws = [base[None, :]]
    for card in cards:
        label = choices(points, card[3], card[-1])
        laws.append((np.arange(6)[:, None] == label) * base)
    rows = []
    for action, weights in enumerate(laws):
        h, final_accuracy = through(weights)
        # Includes the charge for the certificate and the expected weak
        # receipts up to the horizon. A residual penalty covers unresolved cases.
        residual = float(action != 0) + sum(1. - p for p in h[:-1]) + 4. * (1. - h[-1])
        rows.append([*h, *([h[-1]] * (CLOCKS - len(h))), final_accuracy, residual, int(action != 0)])
    return np.round(np.asarray(rows), 10)


def attributes(actor, raw, now, forecast):
    initial, delay, law = forecast[:3]
    a = np.vstack(([0., 0., 0., 1., 5., 1.], feature_matrix(initial, delay, law)))
    return np.column_stack((a, first_passage(actor, raw, now)))


def local_choice(features, definition, clock, by, rate, margin):
    """Return a valid menu index; -1 reserves the receipt budget."""
    weighted = np.asarray(definition["quality"][str(clock)]) + rate * np.asarray(
        definition["feedback"][str(clock)])
    forecast = np.round(features @ weighted, 9)
    if by == "passage-rule":
        # The no-purchase value is retained for logging, but the rule pays.
        forecast = -features[:, -2]
    best = int(forecast[1:].argmax())
    take = clock == CLOCK[0] or by != CANDIDATE or (
        margin is not None and forecast[best + 1] > forecast[0] + margin)
    return best if take else -1, forecast


class PassageLearner(FeasibleLearner):
    def __init__(self, seed, disposition, recipe):
        super().__init__(seed, "active-paid", recipe["price"], 0.)
        self.disposition = disposition
        self.recipe = recipe
        self.details = None

    def buy(self, cards, t):
        super().buy(cards, t)
        fields = attributes(self, self.raw_menu, t, self.last_forecast)
        rate = 0. if self.disposition == "passage-accuracy" else self.recipe["rate"]
        choice, forecast = local_choice(fields, self.recipe["fit"], t % PERIOD,
                                        self.disposition, rate, self.recipe["margin"])
        self.details = [t, choice, fields.tolist(), forecast.tolist()]
        self.stats["forecast_tables"] += len(fields)
        return choice


class PassageStream(FeasibleStream):
    def __init__(self, seed, name, world, truth, method, raw):
        super().__init__(seed, "exact-paid", world, truth, method["price"], 0., raw)
        self.name = name
        if name in PREVIOUS:
            prior = {"price": method["price"], "target_weight": 0.}
            self.actor = Ranked(seed, prior, method["rank_recipe"], name == "ranker-stop")
        else:
            self.actor = PassageLearner(seed, name, method)
        self.first_passage = []

    def move(self, option=None):
        result = super().move(option)
        if isinstance(self.actor, PassageLearner) and self.actor.details is not None:
            self.first_passage.append(self.actor.details)
            self.actor.details = None
        return result

    def finish(self):
        return super().finish() | {"passage": self.first_passage}
