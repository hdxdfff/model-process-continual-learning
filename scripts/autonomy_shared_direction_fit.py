"""Estimate opening covariance from released comparisons in completed contracts."""

import numpy as np

from scripts.autonomy_composed_joint_prior import FIELD_UNITS
from scripts.autonomy_composed_posterior import BASE_WIDTH, choices, stable_prob
from scripts.autonomy_composed_rank import CAP, DIM, RANK, stamp
from scripts.autonomy_composed_receipt_model import LEVELS, WEIGHT, count_loglaw
from scripts.autonomy_composed_sign_transfer import STARTS, EvidenceHistory
from scripts.autonomy_composed_transfer import trace_match
from scripts.autonomy_contract_prior_ablation import intervene


SHARED = "shared-reference"
FACTOR = "factor-directions"
PRIMARY = "conditional-directions"
PERMUTED = "permuted-directions"
NOVEL = (FACTOR, PRIMARY, PERMUTED)
REFERENCE = "selector-reference"
PROJECTED = (REFERENCE, SHARED, *NOVEL)
POOL = 4096
PASSES = 5
FIT_CLOCKS = tuple(x for x in STARTS if x < 15)


def observations(history, directions):
    """Generate likelihood vectors asking only whether released masks are obeyed."""
    points = directions * (BASE_WIDTH * np.sqrt(DIM))
    weights = []
    proof_checks = weak_checks = 0
    for _, fields, offsets, masks, certificates in history.values():
        scores = fields.astype(float) / FIELD_UNITS
        exact = scores[certificates]
        hits = choices(points, exact, offsets[certificates])
        proof_mask = masks[certificates]
        legal = np.flatnonzero(np.take_along_axis(proof_mask, hits, axis=1).all(axis=0))
        proof_checks += len(directions) * len(exact)
        if not len(legal):
            continue
        selected = points[legal]
        misses = np.zeros(len(legal), dtype=np.int16)
        for feature, tie, mask in zip(scores[~certificates], offsets[~certificates], masks[~certificates],
                                      strict=True):
            misses += ~mask[choices(selected, feature, tie)]
            weak_checks += len(legal)
        law = count_loglaw(len(scores) - len(exact), LEVELS, WEIGHT)[0]
        weights.append((legal, law[misses]))
    return weights, proof_checks, weak_checks


def angular_step(shape, directions, observations):
    """A normalized angular moment update with each contract supplying equal mass."""
    inverse = np.linalg.solve(shape, directions.T).T
    quadratic = np.sum(directions * inverse, axis=1)
    log_density = -.5 * DIM * np.log(quadratic)
    reweighted = np.zeros(len(directions))
    for supported, likelihood in observations:
        posterior = stable_prob(likelihood + log_density[supported])
        reweighted[supported] += posterior / quadratic[supported]
    moment = (directions.T * reweighted) @ directions
    shape = .82 * trace_match(moment, float(DIM)) + .18 * np.eye(DIM)
    return shape, sum(len(p) for p, _ in observations)


def learn_angles(history, seed):
    rng = np.random.default_rng([seed, len(history), 40112463])
    directions = rng.normal(size=(POOL, DIM))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    masked, exact_work, weak_work = observations(history, directions)
    shape = np.eye(DIM)
    integrations = 0
    if masked:
        for _ in range(PASSES):
            shape, examined = angular_step(shape, directions, masked)
            integrations += examined
    values, vectors = np.linalg.eigh(shape)
    rank = (vectors[:, -RANK:] * values[-RANK:]) @ vectors[:, -RANK:].T
    return np.round(rank, 8) if masked else None, [len(masked), exact_work, weak_work, integrations]


def fitted_plane(factors):
    """Combine bases over fits while damping poorly determined local directions."""
    basis, loss = factors[2:4]
    _, singular, axes = np.linalg.svd(basis, full_matrices=False)
    strength = singular ** 2 / (singular ** 2 + .25)
    shapes = (axes.transpose(0, 2, 1) * strength[:, None, :]) @ axes
    weight = stable_prob(-9. * loss)
    return np.sum(shapes * weight[:, None, None], axis=0)


def deployment_shape(actor, plane):
    if plane is None:
        return actor.shared
    core = trace_match(plane, DIM * BASE_WIDTH ** 2)
    proposal = .8 * core + .2 * BASE_WIDTH ** 2 * np.eye(DIM)
    return np.round(.45 * actor.shared + .55 * proposal, 8)


def configured_shape(actor, mode, book):
    if mode == FACTOR and book.factors is not None:
        return deployment_shape(actor, fitted_plane(book.factors))
    if mode in (PRIMARY, PERMUTED) and book.angle is not None:
        plane = book.angle
        if mode == PERMUTED:
            indexes = book.order
            plane = plane[np.ix_(indexes, indexes)]
        return deployment_shape(actor, plane)
    return actor.shared


def apply_shape(actor, mode, book):
    """Hold the mean and present evidence fixed and change the opening covariance."""
    assert mode in PROJECTED and len(book.history) == actor.epoch
    if mode != REFERENCE:
        shape = configured_shape(actor, mode, book)
        intervene(actor, "shared-carry")
        actor.chol = np.linalg.cholesky(shape)
        noise = actor.rng(0).normal(size=actor.points.shape)
        actor.points = np.round(actor.prior_mean + noise @ actor.chol.T, 8)
    return stamp(actor.chol.tolist())


class DirectionBook(EvidenceHistory):
    def __init__(self, seed):
        super().__init__(seed)
        self.order = np.random.default_rng([seed, 41987123]).permutation(DIM)
        self.angle = None
        self.angular = []

    def add(self, actor):
        super().add(actor)
        if len(self.history) in FIT_CLOCKS:
            self.angle, volume = learn_angles(self.history, self.seed)
            self.angular.append([len(self.history), volume,
                                 None if self.angle is None else stamp(self.angle.tolist())])
        assert self.maximum_private <= CAP

    @property
    def maximum_private(self):
        angular_bytes = sum(48 + (32 if sha is not None else 0) for _, _, sha in self.angular)
        return self.peak_bytes + self.order.nbytes + angular_bytes + (
            0 if self.angle is None else self.angle.nbytes)

    def save(self):
        return super().save() | {"angle": None if self.angle is None else self.angle.tolist(),
                                  "angular": self.angular.copy(), "private": self.maximum_private}

    def restore(self, state):
        super().restore(state)
        self.angle = None if state["angle"] is None else np.asarray(state["angle"])
        self.angular = state["angular"].copy()
        assert self.maximum_private == state["private"]
