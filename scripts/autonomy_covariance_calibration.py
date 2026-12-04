"""Transfer covariance using only forecasts scored on released past receipts."""

import numpy as np

from scripts.autonomy_composed_joint_prior import pack_history, summary_source
from scripts.autonomy_composed_posterior import BASE_WIDTH, choices, stable_prob
from scripts.autonomy_composed_rank import CAP, DIM, decode, stamp
from scripts.autonomy_composed_receipt_model import LEVELS, count_loglaw, log_sum
from scripts.autonomy_composed_sign_transfer import EvidenceHistory
from scripts.autonomy_composed_transfer import trace_match
from scripts.autonomy_contract_prior_ablation import intervene
from scripts.autonomy_shared_direction_fit import deployment_shape, fitted_plane


ORIGINAL = "selector-reference"
BASELINE = "fitted-reference"
AXES = "factor-axes"
VARIANCES = "factor-variances"
COMBINED = "factor-moment"
SHAPES = (BASELINE, AXES, VARIANCES, COMBINED)
CERTIFIED = "calibrated-certificates"
PRIMARY = "calibrated-all"
ADAPTIVE = (CERTIFIED, PRIMARY)
PROJECTED = (ORIGINAL, *SHAPES, *ADAPTIVE)
DIRECTIONS_PER_SHAPE = 768
FLOOR = .015
DECAY = .85
MARGIN = .08


def factor_moment(fitted, past):
    """Average the covariance of composed rank products in normalized field units."""
    left, right, basis, loss, _ = fitted
    used = [decode(s[0]) for s in past.values()]
    l, r = zip(*used, strict=True)
    a = left[:, sorted(set(l))]
    b = right[:, sorted(set(r))]
    a = (a.transpose(0, 2, 1) @ a) / a.shape[1]
    b = (b.transpose(0, 2, 1) @ b) / b.shape[1]
    moment = basis.transpose(0, 2, 1) @ (a * b) @ basis
    traces = np.trace(moment, axis1=1, axis2=2)
    moment /= np.maximum(traces[:, None, None], 1e-9)
    return np.sum(moment * stable_prob(-9. * loss)[:, None, None], axis=0)


def shape_candidates(actor, book):
    if book.factors is None:
        return None
    fitted = deployment_shape(actor, fitted_plane(book.factors))
    trace = float(np.trace(fitted))
    structure = trace_match(factor_moment(book.factors, book.history), trace)
    joint = trace_match(.20 * actor.shared + .80 * (.94 * structure + .06 * BASE_WIDTH ** 2 * np.eye(DIM)),
                        trace)
    eig0, axes0 = np.linalg.eigh(fitted)
    eig1, axes1 = np.linalg.eigh(joint)
    same_variance = (axes1 * eig0) @ axes1.T
    same_axes = (axes0 * eig1) @ axes0.T
    return np.round(np.stack((fitted, same_variance, same_axes, joint)), 8)


def angular_density(shapes, samples):
    inverse = np.linalg.solve(shapes, np.broadcast_to(samples.T, (len(shapes), DIM, len(samples))))
    squared = np.einsum("sd,kds->ks", samples, inverse)
    sign, log_det = np.linalg.slogdet(shapes)
    assert np.all(sign > 0) and np.all(squared > 0)
    return (-.5 * log_det[:, None]) - .5 * DIM * np.log(squared)


def importance_points(seed, era, shapes):
    covariance = np.concatenate((np.eye(DIM)[None] * BASE_WIDTH ** 2, shapes))
    rng = np.random.default_rng([seed, era, 25816935])
    draws = rng.normal(size=(len(covariance), DIRECTIONS_PER_SHAPE, DIM))
    raw = (draws @ np.linalg.cholesky(covariance).transpose(0, 2, 1)).reshape(-1, DIM)
    directions = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    density = angular_density(covariance, directions)
    mixture = log_sum(density.T) - np.log(len(covariance))
    ratios = density[1:] - mixture
    mass = ratios - log_sum(ratios)[:, None]
    return directions * (BASE_WIDTH * np.sqrt(DIM)), mass


def replay_scores(seed, era, shapes, rate_prior, samples):
    """Score opening forecasts in delivery order with the opening state held fixed."""
    points, initial = importance_points(seed, era, shapes)
    log_exact = np.zeros(len(points))
    log_weak = np.zeros(len(points))
    misses = np.zeros(len(points), dtype=np.int32)
    last = np.zeros(len(shapes))
    proof, events = 0, 0
    score = np.zeros((len(ADAPTIVE), len(shapes)))
    increments = []
    for item, mask, exact in samples:
        allowed = mask[choices(points, item[3], item[-1])]
        if exact:
            log_exact += np.log(np.where(allowed, 1. - FLOOR + FLOOR / 6., FLOOR / 6.))
            proof += 1
        else:
            events += 1
            misses += ~allowed
            log_weak = count_loglaw(events, LEVELS, rate_prior)[0][misses]
        now = log_sum(initial + log_exact + log_weak)
        delta = now - last
        assert np.all(delta <= 1e-10)
        if exact:
            score[0] += delta
        score[1] += delta
        increments.append([bool(exact), np.round(delta, 10).tolist()])
        last = now
    assert proof == 2
    score /= np.asarray([proof, proof + events])[:, None]
    return np.round(score, 10), increments, [len(points), proof, events, len(points) * (proof + events)]


def trust_update(trust, score):
    difference = score - score[:, :1]
    return np.round(DECAY * trust + np.clip(difference, -.5, .5), 10)


def preferred(trust, arm):
    if arm not in ADAPTIVE:
        return arm
    scores = trust[ADAPTIVE.index(arm)]
    best = int(scores.argmax())
    return SHAPES[best] if scores[best] > MARGIN else BASELINE


def install(actor, covariance):
    intervene(actor, "shared-carry")
    if covariance is not None:
        actor.chol = np.linalg.cholesky(covariance)
        noise = actor.rng(0).normal(size=actor.points.shape)
        actor.points = np.round(actor.prior_mean + noise @ actor.chol.T, 8)


class Calibration(EvidenceHistory):
    def __init__(self, seed):
        super().__init__(seed)
        self.trust = np.zeros((len(ADAPTIVE), len(SHAPES)))
        self.pending = None
        self.archive_bytes = 0

    def open(self, actor, fresh):
        assert self.pending is None and len(self.history) == actor.epoch
        if not fresh:
            return None
        shapes = shape_candidates(actor, self)
        if shapes is not None:
            prior = actor.prior.copy()
            self.pending = (actor.epoch, shapes, prior)
            self.archive_bytes = max(self.archive_bytes, self.maximum_private)
        return shapes

    def close(self, actor):
        evaluated = None
        if self.pending is not None:
            era, shapes, prior = self.pending
            assert actor.epoch == era and np.array_equal(prior, actor.prior)
            scores, steps, work = replay_scores(self.seed, era, shapes, prior, actor.samples)
            before = self.trust.tolist()
            self.trust = trust_update(self.trust, scores)
            sample_proof = stamp(pack_history({era: summary_source(actor.scope, actor.samples)}))
            evaluated = {"clock": era, "shape": stamp(shapes.tolist()), "law": prior.tolist(),
                         "before": before, "after": self.trust.tolist(), "evidence": sample_proof,
                         "scores": scores.tolist(), "steps": steps, "work": work}
            self.pending = None
        super().add(actor)
        self.archive_bytes = max(self.archive_bytes, self.maximum_private)
        return evaluated

    @property
    def maximum_private(self):
        temporary_opening = sum(x.nbytes for x in self.pending[1:]) if self.pending is not None else 0
        current = self.peak_bytes + self.trust.nbytes + temporary_opening
        assert current <= CAP
        return current

    def save(self):
        assert self.pending is None
        return super().save() | {"trust": self.trust.tolist(), "calibration_peak": self.archive_bytes}

    def restore(self, state):
        super().restore(state)
        self.trust = np.asarray(state["trust"])
        self.archive_bytes = state["calibration_peak"]
        assert self.maximum_private <= self.archive_bytes <= CAP
