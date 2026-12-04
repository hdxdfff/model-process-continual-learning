"""Fixed-budget inference on released ordinal inequalities across contracts."""

from ctypes import CDLL, POINTER, c_double, c_int, c_uint64, c_void_p
from functools import lru_cache
from itertools import product

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_finite_prior import ALPHABET, coordinates
from scripts.autonomy_composed_joint_prior import FIELD_UNITS, pack_history, summary_source
from scripts.autonomy_composed_posterior import stable_prob
from scripts.autonomy_composed_rank import DIM, PERIOD, RANK, SIDES, decode, stamp
from scripts.autonomy_composed_receipt_model import LEVELS, WEIGHT, count_loglaw
from scripts.autonomy_composed_refresh_schedule import MASS, WIDTH
from scripts.autonomy_composed_sign_transfer import components


LADDERS, TEMPERATURES, KEPT = 4, 8, 48
COEFFICIENTS = 2 * SIDES * RANK + RANK * DIM
CALENDAR = 15
STATE = COEFFICIENTS + CALENDAR
OPEN_STEPS, JOINT_STEPS = 2304, 1728
MATCHED_DRAWS = LADDERS * KEPT * (1 + 2 * DIM)
SOFT_FLOOR = .015
MIX = .65
MODES = ("moment-matched", "old-factor", "joint-factor")
SIGNS = np.asarray(list(product((-1, 1), repeat=RANK)), dtype=np.int16)
PULSES = np.zeros((1 + DIM * 2, DIM), dtype=np.int16)
PULSES[1:].reshape(DIM, 2, DIM)[np.arange(DIM), :, np.arange(DIM)] = (-6, 6)
PULSE_PRIOR = np.full(len(PULSES), .5 / (2 * DIM))
PULSE_PRIOR[0] = .5
REFITS = (8, 17)
_libpath = None


def use(path):
    global _libpath
    _libpath = path


@lru_cache(maxsize=1)
def library(path):
    native = CDLL(str(path))
    native.fit_rank_factors.argtypes = [c_int, *([c_void_p] * 7), c_uint64, c_int, c_int,
                                        c_void_p, c_void_p, c_void_p, c_void_p, POINTER(c_double)]
    native.fit_rank_factors.restype = c_int
    native.rank_factor_score.argtypes = [c_int, *([c_void_p] * 8)]
    native.rank_factor_score.restype = c_double
    return native


def pointer(array):
    assert array.flags.c_contiguous
    return array.ctypes.data_as(c_void_p)


def tape(history, active_prior=None):
    scopes = [decode(v[0]) for v in history.values()]
    assert 0 < len(scopes) <= CALENDAR and list(history) == list(range(len(scopes)))
    assert len(scopes) == len(set(scopes))
    values = list(history.values())
    phases = np.asarray(scopes, dtype=np.int32)
    starts = np.array([0, *np.cumsum([len(v[1]) for v in values])], dtype=np.int32)
    fields = np.concatenate([v[1] for v in values])
    ids = np.rint(np.concatenate([v[2] for v in values]) * 100_000).astype(np.uint8)
    masks = np.packbits(np.concatenate([v[3] for v in values]), axis=1, bitorder="little").ravel()
    exact = np.concatenate([v[4] for v in values]).astype(np.uint8)
    expectation = np.zeros((len(phases), 26))
    for i, row in enumerate(values):
        length = int((~row[4]).sum())
        belief = active_prior if i == len(phases) - 1 and active_prior is not None else WEIGHT
        expectation[i, :length + 1] = count_loglaw(length, LEVELS, belief)[0]
    return phases, starts, fields, ids, masks, exact, expectation


def seed_for(seed, clock, splice):
    rng = np.random.default_rng([seed, clock, splice, 7270131])
    return int(rng.integers(0, 1 << 62))


def fit(data, seed, steps, initial=None):
    assert _libpath is not None
    if initial is not None:
        assert initial.dtype == np.int8 and initial.shape == (LADDERS * TEMPERATURES, STATE)
    end = np.empty((LADDERS * TEMPERATURES, STATE), dtype=np.int8)
    draws = np.empty((LADDERS * KEPT, STATE), dtype=np.int8)
    counters = np.zeros((TEMPERATURES, 5), dtype=np.uint64)
    opening = c_double()
    result = library(_libpath).fit_rank_factors(len(data[0]), *(pointer(x) for x in data), seed, steps, KEPT,
                                               None if initial is None else pointer(initial), pointer(end),
                                               pointer(draws), pointer(counters), opening)
    assert result == 0 and np.isin(draws[:, :COEFFICIENTS], ALPHABET).all()
    assert np.all((draws[:, COEFFICIENTS:] >= 0) & (draws[:, COEFFICIENTS:] < len(PULSES)))
    return end, draws, counters.tolist(), round(opening.value, 10)


def exact_theta(draws, scope):
    a, b = decode(scope)
    left = draws[:, a * RANK:(a + 1) * RANK].astype(np.int16)
    right = draws[:, (b + SIDES) * RANK:(b + 1 + SIDES) * RANK].astype(np.int16)
    atoms = draws[:, (2 * SIDES * RANK):COEFFICIENTS].reshape(-1, RANK, DIM).astype(np.int16)
    return np.einsum("nr,nrd->nd", left * right, atoms)


def opposite_component(scope, history):
    cl = components(history)
    a, b = decode(scope)
    return cl, cl[a] if cl[a] != cl[b + SIDES] else None


def anchor_modes(draws, history, scope):
    cl, component = opposite_component(scope, history)
    if component is None:
        return draws
    # These sign modes leave the score of every observed old comparison unchanged.
    rotated = np.broadcast_to(draws[:, None, :], (len(draws), len(SIGNS), STATE)).copy()
    for i, label in enumerate(cl):
        if label == component:
            rotated[:, :, i * RANK:(i + 1) * RANK] *= SIGNS.astype(np.int8)
    return rotated.reshape(-1, STATE)


def stratified_prior(draws, history, scope):
    lifted = anchor_modes(draws, history, scope)
    means = exact_theta(lifted, scope)
    points = means[:, None, :] + PULSES
    points[:, :, 0] += ~points.any(axis=2)
    law = np.broadcast_to(PULSE_PRIOR / len(means), points.shape[:2]).ravel()
    return points.reshape(-1, DIM), law


def summarize_prior(points, mass):
    average = mass @ points
    delta = points - average
    shape = delta.T @ (delta * mass[:, None])
    return average, shape


def condition(points, law, active, rate, *, use_weak=True, gaussian=False):
    """Mask exact observed winners and, when needed, weight weak observations."""
    _, fields, ties, allowed, exact = active
    offset = 90. * ties if gaussian else np.rint(ties.astype(float) * 100_000).astype(np.int32)
    # Process rows in order so the implementation also covers tight exact regions.
    keep = np.ones(len(points), dtype=bool)
    for x, y, mask, e in zip(fields, offset, allowed, exact, strict=True):
        if e:
            score = x.astype(float) @ points.T if gaussian else 10 * x.astype(np.int32) @ points.T
            keep &= mask[(score - y[:, None]).argmax(axis=0)]
    if not keep.any():
        return points[keep], law[keep], 0
    points, law = points[keep], law[keep]
    if use_weak:
        misses = np.zeros(len(points), dtype=np.int32)
        for x, y, mask, e in zip(fields, offset, allowed, exact, strict=True):
            if not e:
                score = x.astype(float) @ points.T if gaussian else 10 * x.astype(np.int32) @ points.T
                misses += ~mask[(score - y[:, None]).argmax(axis=0)]
        weights = stable_prob(np.log(law) + count_loglaw(int((~exact).sum()), LEVELS, rate)[0][misses])
    else:
        weights = law / law.sum()
    return points, weights, int(keep.sum())


def distinct_population(points, law):
    if len(points) == 0:
        return points, law, 0.
    unique, index = np.unique(points, axis=0, return_inverse=True)
    weights = np.bincount(index, weights=law, minlength=len(unique))
    return unique, weights, 1. / float(weights @ weights)


class RankFactors:
    """Chapter-ordered sampler with no access to unreleased rows or labels."""

    def __init__(self, seed):
        self.seed = seed
        self.chains = None
        self.prior = None
        self.active = None
        self.peak = 0

    def start(self, era, scope, history):
        assert self.active is None and len(history) == era and era >= 5 and era < CALENDAR
        seed = seed_for(self.seed, era, 1)
        self.chains, old, work, energy = self.sample(tape(history), seed, OPEN_STEPS, self.chains)
        points, mass = stratified_prior(old, history, scope)
        mean, shape = summarize_prior(points, mass)
        rng = np.random.default_rng([self.seed, era, 28386141])
        # A small diagonal floor keeps the matched Gaussian usable when all chains agree.
        z = np.linalg.cholesky(shape + np.eye(DIM) * .05 ** 2)
        continuous = mean + rng.normal(size=(MATCHED_DRAWS, DIM)) @ z.T
        self.prior = (points, mass, continuous, old)
        self.active = (era, tuple(scope))
        self.peak = max(self.peak, self.chains.nbytes)
        return {"clock": era * PERIOD, "history": stamp(pack_history(history)), "initial_score": energy,
                "work": work, "center": np.round(mean, 8).tolist(), "shape": np.round(shape, 8).tolist(),
                "disconnected": opposite_component(scope, history)[1] is not None,
                "prior_hash": stamp(old.tolist()), "seed": seed}

    def refit(self, clock, actor, history):
        era = actor.epoch
        assert self.active == (era, tuple(actor.scope)) and len(history) == era
        active = summary_source(actor.scope, actor.samples)
        data = tape(history | {era: active}, actor.prior)
        seed = seed_for(self.seed, clock, 2)
        candidates = anchor_modes(self.chains, history, actor.scope)
        rng = np.random.default_rng([self.seed, clock, 38107777])
        first = self.chains
        if len(candidates) != len(self.chains):
            rows = np.arange(len(self.chains))
            reflected = candidates.reshape(len(self.chains), len(SIGNS), STATE)
            first = np.ascontiguousarray(reflected[rows, rng.integers(len(SIGNS), size=len(rows))])
        _, joint, work, energy = self.sample(data, seed, JOINT_STEPS, first)
        predictive = exact_theta(joint, actor.scope) + PULSES[joint[:, COEFFICIENTS + era]]
        predictive[:, 0] += ~predictive.any(axis=1)
        factor, mass, gaussian, _ = self.prior
        variants = dict(zip(MODES, (
            condition(gaussian, np.full(len(gaussian), 1. / len(gaussian)), active, actor.prior, gaussian=True),
            condition(factor, mass, active, actor.prior),
            condition(predictive, np.full(len(predictive), 1. / len(predictive)), active, actor.prior, use_weak=False),
        ), strict=True))
        extra, additional_trace = self.integrate(clock, joint, active, actor.prior, history)
        variants.update(extra)
        output, audit = {}, {}
        for route, (pts, mass, valid) in variants.items():
            unique, probability, ess = distinct_population(pts, mass)
            shape = (unique * (FIELD_UNITS / 90.)) if route == MODES[0] else coordinates(unique)
            blend = MIX * min(1., float(np.sqrt(ess / 24.)))
            merged = np.concatenate((actor.points, shape))
            weight = np.concatenate(((1. - blend) * actor.weights(), blend * probability))
            result = reduced_support(merged, weight, WIDTH)
            output[route] = ((merged, weight), (result, MASS.copy()))
            audit[route] = [int(valid), len(unique), round(ess, 9), round(blend, 9)]
        return output, {"clock": clock, "samples": stamp(pack_history({era: active})), "work": work,
                        "initial_score": energy, "support": audit,
                        "state": stamp(joint.tolist()), "seed": seed} | additional_trace

    def sample(self, data, seed, steps, initial):
        return fit(data, seed, steps, initial)

    def integrate(self, clock, joint, active, rate, history):
        return {}, {}

    def close(self):
        self.active = None
        self.prior = None

    def save(self):
        assert self.active is None
        return {"chains": None if self.chains is None else self.chains.tolist(), "bytes": self.peak}

    def restore(self, state):
        assert self.active is None
        self.chains = None if state["chains"] is None else np.asarray(state["chains"], dtype=np.int8)
        self.peak = state["bytes"]
        assert self.chains is None or self.chains.shape == (LADDERS * TEMPERATURES, STATE)
        assert self.peak == (0 if self.chains is None else self.chains.nbytes)
