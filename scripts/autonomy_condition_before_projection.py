"""Use the released first certificate before resampling the old factor prior."""

from functools import lru_cache

import numpy as np

from scripts.autonomy_blocked_factor_posterior import BudgetLane
from scripts.autonomy_composed_finite_prior import coordinates
from scripts.autonomy_composed_posterior import choices, prior_observations, stable_prob
from scripts.autonomy_early_factor_learning import POSTERIOR_POINTS, log_values
from scripts.autonomy_prequential_protocol_calibration import CalibratedFactors
from scripts.autonomy_rank_factor_posterior import PULSES, PULSE_PRIOR, anchor_modes, distinct_population, exact_theta


PROBES = 24


class CompactMeans(BudgetLane):
    """Store only direction means and multiplicities during one active period."""

    def __init__(self, seed):
        super().__init__(seed, True)
        self.means = None
        self.counts = None

    def start(self, era, scope, history):
        assert self.means is self.counts is None
        info = super().start(era, scope, history)
        draws = self.prior[3]
        means = exact_theta(anchor_modes(draws, history, scope), scope)
        means, counts = np.unique(means, axis=0, return_counts=True)
        assert np.max(counts) <= np.iinfo(np.uint16).max
        self.means = means
        self.counts = counts.astype(np.uint16)
        return info

    @property
    def interim_bytes(self):
        if self.means is None:
            return 0
        return self.means.nbytes + self.counts.nbytes

    def enumerate(self):
        sources = self.means[:, None, :] + PULSES
        sources[:, :, 0] += ~sources.any(axis=2)
        mass = self.counts[:, None] * PULSE_PRIOR
        flat = sources.reshape(-1, sources.shape[2])
        mass = mass.ravel() / mass.sum()
        return coordinates(flat), mass

    def close(self):
        super().close()
        self.means = self.counts = None


class FullBeforeProjection(CalibratedFactors):
    def __init__(self, seed, profile):
        super().__init__(seed, profile)
        self.lane = CompactMeans(seed)
        self.source = None
        self.conditional = None

    def open(self, actor, history):
        info = super().open(actor, history)
        temporary = self.lane.peak + sum(x.nbytes for x in (self.factor, self.mass, self.reference)) + self.lane.interim_bytes
        self.maximum = max(self.maximum, temporary)
        return info | {"mean_count": len(self.lane.means), "interim_bytes": self.lane.interim_bytes}

    def expanded_view(self, actor, *, compact, original=None):
        points, weights, law = super().view(actor) if original is None else original
        size = len(actor.points)
        extra, strength = self.lane.enumerate()
        evidence, exact, _, _ = log_values(extra, actor.samples, actor.rates, actor.prior)
        kept = int(exact.sum())
        used = kept > 0 and float(weights[size:].sum()) > 0.
        validity = float(strength[exact].sum())
        if not used:
            return (points, weights, law), [len(extra), kept, 0, round(validity, 10), False]
        extra = extra[exact]
        strength = stable_prob(np.log(strength[exact]) + evidence[exact])
        extra, strength, _ = distinct_population(extra, strength)
        if compact:
            threshold = (np.arange(POSTERIOR_POINTS) + .5) / POSTERIOR_POINTS
            region = np.searchsorted(np.cumsum(strength), threshold).clip(max=len(strength) - 1)
            extra, strength, _ = distinct_population(extra[region], np.full(len(region), 1. / len(region)))
        old_share = float(weights[size:].sum())
        return (np.concatenate((points[:size], extra)), np.r_[weights[:size], old_share * strength], law), [
            len(exact), kept, len(extra), round(validity, 10), True]

    def view(self, actor):
        if self.conditional is not None:
            return self.conditional
        return super().view(actor)

    def full(self, actor):
        return (*self.view(actor), [0, 0, 0, 0.])


def forecast(points, mass, item):
    labels = item[4][choices(points, item[3], item[-1])]
    return np.bincount(labels, weights=mass, minlength=6)


@lru_cache(maxsize=1)
def study_queries():
    return prior_observations(PROBES, "first-proof-deferred-prior-probes-v1")


def first_certificate_values(posterior, offers, task):
    """Estimate correct answers to the current question and legal template probes."""
    points, weights = posterior[:2]
    fields, tie, codes = study_queries()
    observed = [np.take_along_axis(codes, choices(points, fields, tie), axis=1)]
    importance = [np.full(PROBES, 1. / PROBES)]
    if task is not None:
        observed.append(task[4][choices(points, task[3], task[-1])][None, :])
        importance.append(np.ones(1))
    outcomes = np.concatenate(observed)
    q_weights = np.concatenate(importance)
    q_weights /= q_weights.sum()
    answer_bins = outcomes + 6 * np.arange(len(outcomes))[:, None]
    expected = []
    for menu in offers:
        result = menu[4][choices(points, menu[3], menu[-1])]
        collection = answer_bins + (len(outcomes) * 6 * result)[None, :]
        counts = np.bincount(collection.ravel(), weights=np.tile(weights, len(outcomes)),
                             minlength=6 * len(outcomes) * 6).reshape(6, len(outcomes), 6)
        expected.append(float(counts.max(axis=-1).sum(axis=0) @ q_weights))
    return np.round(expected, 10)
