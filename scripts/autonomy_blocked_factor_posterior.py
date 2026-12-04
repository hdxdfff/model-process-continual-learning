"""Compare cost-matched factor sampling and receive-aware 24-point writes."""

from ctypes import POINTER, c_double, c_int, c_uint64, c_void_p
from functools import lru_cache

import numpy as np

from scripts import autonomy_rank_factor_posterior as native
from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_refresh_schedule import MASS, WIDTH
from scripts.autonomy_composed_weighted_projection import MIN_WEIGHT, RIDGE, STEPS as FIT_STEPS, simplex
from scripts.autonomy_marginal_factor_posterior import PULSE, SELECTOR, MarginalFactors


MODES = ("single-quantile", "single-margin", "block-quantile", "block-margin")
PAIRS = (MODES[:2], MODES[2:])
PROBES = 40
STATS = 8
REST = native.LADDERS * native.TEMPERATURES


@lru_cache(maxsize=1)
def solver(path):
    link = native.library(path)
    link.fit_budgeted_factors.argtypes = [c_int, *([c_void_p] * 7), c_uint64, c_int, c_int, c_int,
                                         c_void_p, c_void_p, c_void_p, c_void_p, POINTER(c_double)]
    link.fit_budgeted_factors.restype = c_int
    link.budgeted_conditional_law.argtypes = [c_int, *([c_void_p] * 8), c_int, c_int, c_int, c_double, c_void_p]
    link.budgeted_conditional_law.restype = None
    return link


def fit_budgeted(data, seed, steps, initial, grouped):
    assert native._libpath is not None
    end = np.empty((REST, native.STATE), dtype=np.int8)
    draws = np.empty((native.LADDERS * native.KEPT, native.STATE), dtype=np.int8)
    stats = np.zeros((native.TEMPERATURES, STATS), dtype=np.uint64)
    value = c_double()
    p = native.pointer
    n = len(data[0])
    result = solver(native._libpath).fit_budgeted_factors(
        n, *(p(x) for x in data), seed, steps, native.KEPT, int(grouped),
        None if initial is None else p(initial), p(end), p(draws), p(stats), value)
    assert result == 0
    return end, draws, {"grouped": grouped, "counter": stats.tolist()}, round(value.value, 10)


@lru_cache(maxsize=1)
def probes():
    return prior_observations(PROBES, "public-ranked-margin-design-v1")


def margin_features(actor, points, mass):
    fields, ties, labels = probes()
    codes = np.take_along_axis(labels, choices(points, fields, ties), axis=1).T
    rates = float(actor.rates @ actor.prior)
    paths = np.ones((len(points), 1))
    pending = 0
    for _, (item, answer) in sorted(actor.pending.items()):
        if item is not None and item[0] == actor.epoch:
            matching = item[4][choices(points, item[3], item[-1])] == answer
            probability = np.where(matching, 1. - rates, rates)
            paths = np.column_stack((paths * probability[:, None], paths * (1. - probability[:, None])))
            pending += 1
    assert pending <= 3
    groups = np.column_stack((np.ones(len(points)), paths)) if pending else paths
    columns = []
    for weights in groups.T:
        joint = weights * mass
        denominator = float(joint.sum())
        raw = np.stack([joint @ (codes == c) for c in range(6)], axis=1)
        ordering = np.argsort(-raw, axis=1, kind="stable")
        winner, runner = ordering[:, 0], ordering[:, 1]
        margin = (raw[np.arange(PROBES), winner] - raw[np.arange(PROBES), runner]) / denominator
        scale = weights[:, None] / np.sqrt(PROBES * denominator * (.06 + margin))
        comparison = (codes == winner).astype(float) - (codes == runner)
        columns.append(comparison * scale)
    return np.column_stack(columns), pending


def weighted_margin(actor, full, quantile):
    points, mass = full
    reference, _ = quantile
    combined = np.concatenate((points, reference))
    enlarged = np.r_[mass, np.zeros(WIDTH)]
    representation, pending = margin_features(actor, combined, enlarged)
    target = enlarged @ representation
    square = (representation ** 2).sum(axis=1)
    current = np.zeros_like(target)
    selected = []
    for k in range(WIDTH):
        gain = np.round(representation @ ((k + 1) * target - current) - .5 * square, 10)
        gain[selected] = -np.inf
        pick = int(gain.argmax())
        selected.append(pick)
        current += representation[pick]
    slots = representation[selected]
    available = 1. - WIDTH * MIN_WEIGHT
    design = available * slots
    center = target - MIN_WEIGHT * slots.sum(axis=0)
    gram = design @ design.T + RIDGE * np.eye(WIDTH)
    rhs = design @ center + RIDGE / WIDTH
    step = 1. / float(np.abs(gram).sum(axis=1).max())
    w = MASS.copy()
    for _ in range(FIT_STEPS):
        w = simplex(w - step * (gram @ w - rhs))
    achieved = np.round(MIN_WEIGHT + available * w, 12)
    achieved[int(achieved.argmax())] += 1. - achieved.sum()
    old_error = float(np.sum((MASS @ representation[-WIDTH:] - target) ** 2))
    new_error = float(np.sum((achieved @ slots - target) ** 2))
    chosen = new_error + 1e-10 < old_error
    design_trace = {"pending": pending, "columns": len(target), "candidates": len(combined), "iterations": FIT_STEPS,
                    "old_error": round(old_error, 10), "new_error": round(new_error, 10), "used": bool(chosen)}
    return (np.round(combined[selected], 6), achieved) if chosen else quantile, design_trace


class BudgetLane(MarginalFactors):
    def __init__(self, seed, grouped):
        super().__init__(seed)
        self.grouped = grouped

    def sample(self, data, seed, steps, initial):
        return fit_budgeted(data, seed, steps, initial, self.grouped)


class PairedFactors:
    """Keep two identical-format banks with independent budget-matched proposals."""

    def __init__(self, seed):
        self.lanes = (BudgetLane(seed, False), BudgetLane(seed, True))

    @property
    def active(self):
        return self.lanes[-1].active

    @property
    def peak(self):
        return sum(lane.peak for lane in self.lanes)

    def start(self, era, scope, history):
        single, blocked = [lane.start(era, scope, history) for lane in self.lanes]
        return blocked | {"scalar": single}

    def refit(self, clock, actor, history):
        alternatives, summaries, writes = {}, {}, {}
        for lane, routes in zip(self.lanes, PAIRS, strict=True):
            forecast, log = lane.refit(clock, actor, history)
            full, quantile = forecast[SELECTOR]
            fitted, fit_log = weighted_margin(actor, full, quantile)
            alternatives[routes[0]] = full, quantile
            alternatives[routes[1]] = full, fitted
            writes[routes[1]] = fit_log
            summaries[routes[0]] = log
        single, blocked = [summaries[r[0]] for r in PAIRS]
        support = {name: trace["support"][SELECTOR] for pair, trace in zip(PAIRS, (single, blocked), strict=True)
                   for name in pair}
        return alternatives, blocked | {"support": support, "scalar": single, "projections": writes,
                                        "block_pulse_support": blocked["support"][PULSE]}

    def close(self):
        for lane in self.lanes:
            lane.close()

    def save(self):
        parts = [lane.save() for lane in self.lanes]
        across = [part["chains"] for part in parts]
        return {"chains": None if across[0] is None else across[0] + across[1], "bytes": self.peak}

    def restore(self, state):
        for i, lane in enumerate(self.lanes):
            portion = None if state["chains"] is None else state["chains"][i * REST:(i + 1) * REST]
            lane.restore({"chains": portion, "bytes": state["bytes"] // len(self.lanes)})
