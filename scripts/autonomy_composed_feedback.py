"""Alternate weak receipt likelihoods with the original acquisition budget."""

import numpy as np

from scripts.autonomy_composed_acquisition import CAP
from scripts.autonomy_composed_feasible import FeasibleLearner, WEAK_SWEEPS, inside
from scripts.autonomy_composed_passage import PassageLearner
from scripts.autonomy_composed_posterior import AIR, DIM, PARTICLES, TEMPERATURE, choices, stable_prob


REFERENCE = "passage-rule"
HARD = "rank-constant"
SMOOTH = "smooth-reliability"
ADAPTIVE = "rank-reliability"
ANCHORED = "rank-public-controls"
MODELS = (REFERENCE, HARD, SMOOTH, ADAPTIVE, ANCHORED)
RATE = np.asarray([.02, .05, .10, .20, .35])
PRIOR = np.asarray([.15, .25, .43, .12, .05])
SUPPORTED = .48
EMPTY = np.empty((0, DIM)), np.empty(0)


def mask_mass(points, fields, ties, masks, smooth):
    """Probability that a row selected under each parameter agrees with a bit."""
    if not smooth:
        winner = choices(points, fields, ties)
        return masks[np.arange(len(fields))[:, None], winner]
    logits = (fields @ points.T - ties[..., None]).transpose(0, 2, 1)
    rows = stable_prob(logits / TEMPERATURE)
    return (rows * masks[:, None, :]).sum(axis=2)


def receipt_likelihood(points, history, model, public_controls):
    if history is None:
        return np.zeros(len(points))
    fields, ties, masks, _ = history
    smooth = model in (REFERENCE, SMOOTH)
    belief = mask_mass(points, fields, ties, masks, smooth)
    if model in (REFERENCE, HARD):
        return np.log(AIR + (1 - 2 * AIR) * belief).sum(axis=0)
    failed, passed = public_controls
    rate_prior = stable_prob(np.log(PRIOR) + failed * np.log(RATE) + passed * np.log1p(-RATE))
    log_evidence = np.stack([np.log(r + (1 - 2 * r) * belief).sum(axis=0) for r in RATE])
    peak = log_evidence.max(axis=0)
    return peak + np.log(rate_prior @ np.exp(log_evidence - peak))


def next_receipt_probability(actor, clock, model):
    """Predict the already-submitted answer's pass bit before its release."""
    item, answer = actor.pending[clock]
    if item is None or item[0] != actor.epoch or actor.closed:
        return None
    mask = item[4] == answer
    if model in (REFERENCE, HARD):
        share = mask_mass(actor.points, item[3][None, :, :], item[-1][None, :],
                          mask[None, :], model == REFERENCE)[0]
        return float(actor.weights() @ (AIR + (1 - 2 * AIR) * share))
    data = actor.weak_history()
    recent = item[3][None, :, :], item[-1][None, :], mask[None, :], np.asarray([False])
    if data is not None:
        recent = tuple(np.concatenate((old, new)) for old, new in zip(data, recent, strict=True))
    numerator = actor.weak_likelihood(actor.points, recent)
    return float(actor.weights() @ np.exp(numerator - actor.likelihood))


class ReceiptLearner(PassageLearner):
    def __init__(self, seed, recipe, model):
        super().__init__(seed, REFERENCE, recipe)
        assert model in MODELS[1:]
        self.observation_model = model
        # Public controls are tasks whose six-way table rule is irrelevant and
        # whose answer was determined locally from the disclosed DSL semantics.
        self.public_controls = [0, 0]

    def weak_likelihood(self, particles, legal):
        return receipt_likelihood(particles, legal, self.observation_model, self.public_controls)

    def update_weak(self, legal, constraints):
        score = self.weak_likelihood(self.points, legal)
        self.log_weight += score - self.likelihood
        self.likelihood = score
        probability = self.weights()
        if 1. / float(probability @ probability) < SUPPORTED * PARTICLES:
            self.resample(self.points, self.group, self.likelihood, probability)
            self.rejuvenate(WEAK_SWEEPS, *constraints, legal)
        if constraints is not EMPTY:
            assert inside(self.points, *constraints).all()
        self.cost()

    def learn(self, item, mask, exact):
        if exact:
            # The received certificate is still a physical half-space constraint.
            return super().learn(item, mask, exact)
        if not mask.any() or mask.all():
            self.stats["uninformative"] += 1
            if self.observation_model == HARD:
                return
        self.samples.append((item, mask, exact))
        self.update_weak(self.weak_history(), self.constraints() or EMPTY)
        self.stats["updates"] += 1

    def observe(self, clock, bit):
        item, _ = self.pending[clock]
        super().observe(clock, bit)
        if self.observation_model == ANCHORED and item is None:
            self.public_controls[int(bit)] += 1
            self.stats["public_control_bits"] += 1
            legal = self.weak_history()
            if not self.closed and legal is not None:
                self.update_weak(legal, self.constraints() or EMPTY)

    def cost(self):
        super().cost()
        # Two counters in the checkpoint and the inherited live arrays.
        assert self.bytes + self.group.nbytes + self.extra_mean.nbytes + self.extra_chol.nbytes + 16 <= CAP

    def save(self):
        return super().save() | {"receipt_model": self.observation_model,
                                 "public_controls": self.public_controls.copy()}

    def restore(self, state):
        super().restore(state)
        if "receipt_model" in state:
            assert state["receipt_model"] == self.observation_model
        else:
            assert not self.samples, "a shared checkpoint precedes all current-phase observations"
        self.public_controls = state.get("public_controls", [0, 0]).copy()
