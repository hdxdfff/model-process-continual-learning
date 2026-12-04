"""Infer reusable table-rule directions from purchased labels and arrived bits."""

from dataclasses import dataclass
from itertools import product
from random import Random

import numpy as np

from scripts.autonomy_composed_rank import DIM, RANK, SIDES
from scripts.autonomy_hidden_table_live import basis


TEMPERATURE = .8
LOCAL_PENALTY = .06
RESTARTS = 3
ITERATIONS = 44
MIN_HISTORY = 4
ERROR = .045
PULSE = np.r_[np.zeros((1, DIM)), 6. * np.eye(DIM), -6. * np.eye(DIM)]
PULSE_MASS = np.r_[.5, np.full(2 * DIM, .5 / (2 * DIM))]
MODEL_SIZE = 2 * SIDES * RANK + RANK * DIM
SIGNS = np.asarray(tuple(product((-1., 1.), repeat=RANK)))
MODES = ("unshifted", "marginal", "permuted")
STEP = .09


@dataclass(frozen=True)
class Observation:
    era: int
    rows: np.ndarray
    ranked_id: np.ndarray
    matches: np.ndarray
    bit: bool
    exact: bool


def read_axes(table):
    return basis(table).astype(np.float64) / 90., np.asarray(table["ids"], dtype=float) / 900.


def observation(card, label, bit, exact):
    table = card["table"]
    if card["date"] < 0 or type(bit) is not bool or exact and not bit:
        raise ValueError("Expected an arrived binary report or a purchased row label")
    codes = [row[-1] for row in table["rows"]]
    rows, ids = read_axes(table)
    matches = np.asarray(codes) == label
    if exact and not matches.any():
        raise ValueError("Missing certified code")
    return Observation(card["date"], rows, ids, matches, bit, exact)


class Likelihood:
    """A per-version latent pulse is shared across all reports for that version."""

    def __init__(self, records, eras, integrate):
        records = tuple(records)
        if not records:
            raise ValueError("A fit needs observations")
        self.x = np.stack([r.rows for r in records]) / TEMPERATURE
        ids = np.stack([r.ranked_id for r in records]) / TEMPERATURE
        self.observed = np.stack([r.matches for r in records])[:, None, :]
        self.sign = np.where([r.bit for r in records], 1., -1.)
        err = np.where([r.exact for r in records], 0., ERROR)
        self.base = np.where(self.sign > 0, err, 1. - err)
        self.signal = (1. - 2. * err) * self.sign
        self.era = np.asarray([r.era for r in records])
        self.eras = eras
        # The unshifted arm executes the same arithmetic with zero offsets.
        offsets = PULSE if integrate else np.zeros_like(PULSE)
        self.intercept = np.einsum("nrd,pd->npr", self.x, offsets) - ids[:, None, :]

    def value_gradient(self, heads):
        z = np.einsum("nrd,nd->nr", self.x, heads[self.era])
        logits = z[:, None, :] + self.intercept
        logits -= logits.max(axis=2, keepdims=True)
        probability = np.exp(logits)
        probability /= probability.sum(axis=2, keepdims=True)
        pick = (probability * self.observed).sum(axis=2)
        emitted = self.base[:, None] + self.signal[:, None] * pick
        emitted = emitted.clip(min=1.e-100)
        log_joint = np.broadcast_to(np.log(PULSE_MASS), (self.eras, len(PULSE))).copy()
        np.add.at(log_joint, self.era, np.log(emitted))
        max_log = log_joint.max(axis=1)
        posterior = np.exp(log_joint - max_log[:, None])
        mass = posterior.sum(axis=1)
        loss = -float((max_log + np.log(mass)).sum())
        posterior /= mass[:, None]
        scale = posterior[self.era] * (self.signal[:, None] / emitted)
        delta = (probability * scale[:, :, None] * (pick[:, :, None] - self.observed)).sum(axis=1)
        gradient = np.zeros_like(heads)
        np.add.at(gradient, self.era, np.einsum("nr,nrd->nd", delta, self.x))
        return loss, gradient


def unpack(theta):
    left, right, latent = np.split(theta, [SIDES * RANK, 2 * SIDES * RANK])
    return left.reshape(SIDES, RANK), right.reshape(SIDES, RANK), latent.reshape(RANK, DIM)


def objective(theta, legal, schedule):
    left, right, latent = unpack(theta)
    i, j = schedule.T
    u, v = left[i], right[j]
    loss, c = legal.value_gradient((u * v) @ latent)
    a, b = np.zeros_like(left), np.zeros_like(right)
    common = c @ latent.T
    np.add.at(a, i, common * v)
    np.add.at(b, j, common * u)
    grad = np.r_[a.ravel(), b.ravel(), (u * v).T.dot(c).ravel()]
    return loss + .5 * LOCAL_PENALTY * float(theta @ theta), grad + LOCAL_PENALTY * theta


def settle(theta, legal, schedule):
    first, second = np.zeros_like(theta), np.zeros_like(theta)
    best_loss, best = float("inf"), theta.copy()
    for step in range(1, ITERATIONS + 1):
        loss, vec = objective(theta, legal, schedule)
        if round(loss, 9) < round(best_loss, 9):
            best_loss, best = loss, theta.copy()
        first = .9 * first + .1 * vec
        second = .98 * second + .02 * np.square(vec)
        scale = STEP * (.95 if step <= ITERATIONS // 2 else .55)
        theta = theta - scale * (first / (1. - .9**step)) / (np.sqrt(second / (1. - .98**step)) + 1.e-8)
    loss, _ = objective(theta, legal, schedule)
    if round(loss, 9) < round(best_loss, 9):
        return theta.round(10), round(loss, 9)
    return best.round(10), round(best_loss, 9)


def modeled_schedule(context, mode):
    physical = np.asarray(context, dtype=int)
    if mode != "permuted":
        return physical
    order = list(range(len(context)))
    for index in range(0, len(order) - 1, 2):
        order[index:index + 2] = (index + 1, index)
    return physical[order]


def fit(records, context, mode, previous=()):
    eras = len(context)
    legal = Likelihood(records, eras, integrate=mode != "unshifted")
    schedule = modeled_schedule(context, mode)
    fits = []
    for restart in range(RESTARTS):
        generator = Random(f"prepulse-direction-start-v1:{eras}:{restart}")
        point = np.asarray([generator.uniform(-1.7, 1.7) for _ in range(MODEL_SIZE)])
        if restart < len(previous):
            point = np.asarray(previous[restart], dtype=float)
        mode_fit, loss = settle(point, legal, schedule)
        fits.append((mode_fit, loss))
    return fits


def coverage(context, target):
    graph = [set() for _ in range(2 * SIDES)]
    for i, j in context:
        graph[i].add(j + SIDES)
        graph[j + SIDES].add(i)
    i, j = target[0], target[1] + SIDES
    reached, stack = {i}, [i]
    while stack:
        outside = graph[stack.pop()] - reached
        reached.update(outside)
        stack.extend(sorted(outside))
    return bool(graph[i] and graph[j]), j in reached


def hypotheses(fits, context, target):
    """Use symmetry for unidentified signs and keep equal mass across fitted modes."""
    i, j = target
    supported, glued = coverage(context, target)
    if not supported:
        return None
    signs = np.ones((1, RANK)) if glued else SIGNS
    centers = []
    for theta, _ in fits:
        left, right, latent = unpack(theta)
        centers.append(((left[i] * right[j])[None, :] * signs) @ latent)
    return np.concatenate(centers).round(9)


def expanded(centers):
    points = (centers[:, None, :] + PULSE[None, :, :]).reshape(-1, DIM)
    return points, np.tile(PULSE_MASS / len(centers), len(centers))


def rank_rows(points, x, ids):
    return np.round(points @ x.T - ids, 11).argmax(axis=1)


def condition(points, prior, arrivals):
    """Apply exact purchased labels and the emitted bit to the current law."""
    weight = prior.copy()
    for obs in arrivals:
        equal = obs.matches[rank_rows(points, obs.rows, obs.ranked_id)]
        if obs.exact:
            weight *= equal
        else:
            weight *= np.where(equal == obs.bit, 1. - ERROR, ERROR)
        total = float(weight.sum())
        if total <= 0.:
            return None
        weight /= total
    return weight


def probabilities(points, weight, card):
    x, ids = read_axes(card["table"])
    labels = np.asarray([r[-1] for r in card["table"]["rows"]])
    return np.bincount(labels[rank_rows(points, x, ids)], weights=weight, minlength=6).round(10)


ENTRY_BYTES = 40


def encode(card, label, report):
    """Store a public six-row card, its submitted label and the emitted report."""
    table = card["table"]
    if len(table["rows"]) != 6 or report not in (0, 1, 2):
        raise ValueError("Expected a six-row table and a binary bit or a certificate")
    public = [card["date"], label, report, 6]
    for key, row in zip(table["ids"], table["rows"], strict=True):
        public.extend([int(key), *row])
    assert len(public) == ENTRY_BYTES
    return bytes(public)


def decode(entry):
    assert len(entry) == ENTRY_BYTES and entry[3] == 6
    fields = np.frombuffer(entry[4:], dtype=np.uint8).reshape(6, 6)
    table = {"ids": fields[:, 0].tolist(), "rows": fields[:, 1:].tolist()}
    card = {"date": entry[0], "table": table}
    return observation(card, entry[1], entry[2] != 0, entry[2] == 2)


def unpack_ledger(data):
    assert len(data) % ENTRY_BYTES == 0
    return tuple(decode(data[index:index + ENTRY_BYTES])
                 for index in range(0, len(data), ENTRY_BYTES))
