"""Check that a late write can use evidence computed before support compression."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import stable_prob
from scripts.autonomy_composed_rank import PERIOD
from scripts.autonomy_composed_receipt_model import log_sum
from scripts.autonomy_early_factor_learning import POSTERIOR_POINTS, log_values
from scripts.autonomy_prequential_protocol_calibration import population, stage
from scripts.autonomy_rank_factor_posterior import distinct_population
from scripts.run_autonomy_receipt_temperature import CONDITIONED, Driver, SCHEDULE, STEPS, binding, transport_inputs


def proposal(early, actor):
    extra, prior = early.lane.enumerate()
    weak, feasible, soft, count = log_values(extra, actor.samples, actor.rates, actor.prior)
    evidence = float(log_sum(soft + np.log(prior)))
    local = log_values(early.reference, actor.samples, actor.rates, actor.prior)[2]
    departure = evidence - float(log_sum(local)) + float(np.log(len(local)))
    if not feasible.any():
        return None, [len(extra), 0, round(float(departure), 8), 0.]
    initial = stable_prob(weak[feasible] + np.log(prior[feasible]))
    support, initial, _ = distinct_population(extra[feasible], initial)
    ess = 1. / float(initial @ initial)
    trust = 1. / (1. + np.exp(-np.clip(departure, -8., 8.)))
    blend = .65 * trust * min(1., np.sqrt(ess / 32.))
    targets = (np.arange(POSTERIOR_POINTS) + .5) / POSTERIOR_POINTS
    indices = np.searchsorted(np.cumsum(initial), targets).clip(max=len(initial) - 1)
    support, mass, _ = distinct_population(support[indices], np.full(len(indices), 1. / len(indices)))
    assert log_values(support, actor.samples, actor.rates, actor.prior)[1].all()
    points = np.concatenate((actor.points, support))
    original = np.r_[(1. - blend) * actor.weights(), blend * mass]
    adjusted = np.asarray(early.profile[stage(actor)]) @ population(actor, points, original)
    assert adjusted.shape == (len(points),) and min(adjusted) > 0.
    law = [len(extra), int(feasible.sum()), round(ess, 9), round(float(blend), 9),
           round(float(departure), 9), len(actor.samples), count]
    value = points, adjusted / adjusted.sum(), law
    return value, [len(extra), int(feasible.sum()), round(float(departure), 8), round(float(adjusted[len(actor.points):].sum() / adjusted.sum()), 8)]


class Preflight(Driver):
    def __init__(self, seed, world, truth, faults, cfg):
        super().__init__(seed, CONDITIONED, world, truth, faults, cfg)
        self.checks = []

    def train(self, t, evidence, points, **detail):
        if not self.use_head or t % PERIOD not in (8, 17):
            return super().train(t, evidence, points, **detail)
        current = self.early.view(self.learner)
        alternate, stats = proposal(self.early, self.learner)
        if alternate is None:
            return super().train(t, evidence, points, **detail)
        fixed = len(self.learner.points)
        baseline = float(current[1][fixed:].sum())
        self.checks.append([t, round(baseline, 8), stats])
        self.early.conditional = alternate
        try:
            return super().train(t, evidence, points, **detail)
        finally:
            self.early.conditional = None


def archived(parent, library):
    cfg, draw = transport_inputs(parent, "held", library)
    seed = draw["seeds"][0]
    assert 8 in SCHEDULE and 17 in SCHEDULE
    world, truth, faults = binding(draw, seed)
    original = Driver(seed, CONDITIONED, world, truth, faults, cfg)
    candidate = Preflight(seed, world, truth, faults, cfg)
    for t in range(STEPS):
        original.step(t)
        candidate.step(t)
    assert len({q[0] for q in candidate.checks}) == len(candidate.checks) <= 20
    assert [r[0] for r in original.rows] == [r[0] for r in candidate.rows] == list(range(STEPS))
    for t, previous, (nodes, live, departure, updated) in candidate.checks:
        print(t, nodes, live, departure, previous, updated)
    print("Eligible archived writes", len(candidate.checks))
    print("Proof budgets",*[len(x.actions) for x in (original,candidate)])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("library", type=Path)
    a = p.parse_args()
    archived(a.parent, a.library)
