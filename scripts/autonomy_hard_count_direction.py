"""Exact certificate support and a shared finite-history bad-bit likelihood."""

from ctypes import CDLL, c_int, c_uint64, c_void_p
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_composed_rank import DIM, EPOCHS, PERIOD, RANK, SIDES
from scripts.autonomy_hidden_table_live import basis
from scripts.autonomy_prepulse_direction import ENTRY_BYTES, MODEL_SIZE, PULSE, PULSE_MASS, unpack


ALPHABET = (-2, -1, 1, 2)
COUNTS = (0, 16, 32)
HORIZON = EPOCHS * PERIOD
IID = sum(COUNTS) / (len(COUNTS) * HORIZON)
POOL = 48
RESTARTS = 6
SWEEPS = 4
LAW_NAMES = ("iid", "count")
PRIOR_ROOM = max(COUNTS)


@dataclass(frozen=True)
class Card:
    fields: np.ndarray
    ids: np.ndarray
    codes: np.ndarray


def from_table(table):
    return Card(basis(table).astype(np.int64), np.asarray(table["ids"], dtype=np.int64),
                np.asarray([r[-1] for r in table["rows"]], dtype=np.int64))


def lawful_groups(data, n):
    assert len(data) % ENTRY_BYTES == 0
    records = np.frombuffer(data, dtype=np.uint8).reshape(-1, ENTRY_BYTES)
    ledger = []
    for e in range(n):
        entries = records[records[:, 0] == e]
        assert np.all(entries[:, 3] == 6)
        bits = entries[:, 2]
        cube = entries[:, 4:].reshape(-1, 6, 6).astype(np.int64)
        a, b, c, d = cube[:, :, 1:5].transpose(2, 0, 1)
        fields = np.stack([10*a, 10*b, 10*c, 10*d, a*b, b*c, (2*d-9)**2], axis=-1)
        matching = cube[:, :, 5] == entries[:, 1, None]
        consistent = matching == (bits != 0)[:, None]
        ledger.append((fields, cube[:, :, 0], consistent, bits == 2))
    return ledger


def design(keys, data):
    groups = lawful_groups(data, len(keys))
    offsets = np.array([0, *np.cumsum([len(g[0]) for g in groups])], dtype=np.int32)
    fields, ids, mask, exact = (np.concatenate(values) for values in zip(*groups, strict=True))
    mask = np.packbits(mask, axis=1, bitorder="little")[:, 0]
    return (np.asarray(keys, dtype=np.int32), offsets, np.ascontiguousarray(fields, dtype=np.int16),
            np.ascontiguousarray(ids, dtype=np.uint8), np.ascontiguousarray(mask, dtype=np.uint8),
            np.ascontiguousarray(exact, dtype=np.uint8)), groups


@lru_cache(maxsize=2)
def library(path):
    native = CDLL(str(Path(path).resolve()))
    native.search_hard_count.argtypes = [
        c_int, *([c_void_p] * 6), c_int, c_int, c_void_p, c_int, c_int, c_uint64, c_void_p, c_void_p, c_void_p,
    ]
    native.search_hard_count.restype = c_int
    return native


def ptr(a):
    assert a.flags.c_contiguous
    return a.ctypes.data_as(c_void_p)


def amplitude(point):
    return np.where(point < 0., -1, 1) * np.where(np.abs(point) < 1.5, 1, 2)


def discretize(theta, keys):
    left, right, latent = unpack(np.asarray(theta))
    bounded = [np.empty_like(x, dtype=np.int8) for x in (left, right, latent)]
    i, j = np.asarray(keys).T
    grid = (1., .55, .75, 1.35, 1.8)
    for rank in range(RANK):
        a, b, g = left[:, rank], right[:, rank], latent[rank]
        reference = (a[i] * b[j])[:, None] * g[None, :]
        best, choice = float("inf"), None
        for s, t in product(grid, repeat=2):
            p, q, h = amplitude(a * s), amplitude(b * t), amplitude(g / (s * t))
            proposed = (p[i] * q[j])[:, None] * h[None, :]
            cost = float(np.square(proposed - reference).sum())
            if round(cost, 8) < round(best, 8):
                best, choice = cost, (p, q, h)
        bounded[0][:, rank], bounded[1][:, rank], bounded[2][rank] = choice
    return np.concatenate([x.ravel() for x in bounded])


def search(path, keys, tape, target, smooth, previous):
    packed, groups = design(keys, tape)
    until = len(keys)
    random = Random(f"strict-legal-pool-v1:{until}:{target}")
    tag = random.randrange(1, 1 << 63)
    starts = [discretize(theta, keys) for theta in smooth]
    starts.extend(np.asarray(q, dtype=np.int8) for q in previous[:2])
    while len(starts) < RESTARTS:
        starts.append([random.choice(ALPHABET) for _ in range(MODEL_SIZE)])
    assert len(starts) == RESTARTS
    starts = np.asarray(starts, dtype=np.int8)
    states = np.empty((POOL + 1, MODEL_SIZE), dtype=np.int8)
    minim = np.empty(POOL, dtype=np.int32)
    usage = np.empty(4, dtype=np.uint64)
    count = library(path).search_hard_count(until, *(ptr(q) for q in packed), *target,
                                           ptr(starts), RESTARTS, SWEEPS, tag,
                                           ptr(states), ptr(minim), ptr(usage))
    assert 0 <= count <= POOL and np.isin(states[:count], ALPHABET).all()
    return groups, states[:count], minim[:count].tolist(), usage.tolist(), states[-1].tolist()


def vectors(states, key):
    i, j = key
    a = states[:, i*RANK:i*RANK+RANK].astype(np.int64)
    b = states[:, (SIDES+j)*RANK:(SIDES+j)*RANK+RANK].astype(np.int64)
    g = states[:, 2*SIDES*RANK:].reshape(-1,RANK,DIM).astype(np.int64)
    return np.einsum("nr,nrd->nd", a*b, g)


def shift(centers):
    candidates = centers[:, None, :] + PULSE.astype(np.int64)[None, :, :]
    candidates[~candidates.any(axis=2), 0] = 1
    return candidates


def winners(points, fields, ids):
    score = np.einsum("...d,nrd->...nr", points, fields) * 10 - ids
    return score.argmax(axis=-1)


def support(groups, keys, states):
    """Marginalize each episode's 15 possible pulses under exact winner masks."""
    tensor = np.zeros((len(states), PRIOR_ROOM + 1))
    tensor[:, 0] = 1.
    iid = np.ones(len(states))
    lower = np.zeros(len(states), dtype=int)
    n = 0
    for key, group in zip(keys, groups, strict=True):
        fields, ids, passmask, exact = group
        basis = shift(vectors(states, key))
        index = winners(basis, fields, ids)
        match = passmask[np.arange(len(fields))[None, None, :], index]
        compatible = match[:, :, exact].all(axis=2)
        bad = (~match[:, :, ~exact]).sum(axis=2)
        no_agreement = len(fields) + PRIOR_ROOM + 1
        lower += np.where(compatible, bad, no_agreement).min(axis=1)
        q = int((~exact).sum())
        n += q
        mass = compatible * PULSE_MASS[None, :]
        iid *= (mass * (IID ** bad) * (1.-IID) ** (q-bad)).sum(axis=1)
        merged = np.zeros_like(tensor)
        for d in np.unique(bad):
            if d <= PRIOR_ROOM:
                m = (mass * (bad == d)).sum(axis=1)
                merged[:, d:] += tensor[:, :PRIOR_ROOM+1-d] * m[:, None]
        tensor = merged
    return tensor, iid, n, lower


@lru_cache(maxsize=HORIZON + 1)
def finite_pattern(n, horizon=HORIZON, counts=COUNTS):
    """Likelihood of one particular ordered mismatch pattern, not of any d-subset."""
    if not 0 <= n <= horizon:
        raise ValueError("Observed count outside the horizon")
    bound = max(counts)
    tail = horizon - n
    a = np.zeros(bound + 1, dtype=float)
    for total in counts:
        denom = len(counts) * comb(horizon, total)
        for observed in range(min(n, total) + 1):
            hidden = total - observed
            if hidden <= tail:
                a[observed] += comb(tail, hidden) / denom
    a.setflags(write=False)
    return a


@lru_cache(maxsize=HORIZON + 1)
def current_join(n):
    pattern = finite_pattern(n)
    index = np.add.outer(np.arange(PRIOR_ROOM + 1), np.arange(PRIOR_ROOM + 1))
    extension = np.r_[pattern, np.zeros(PRIOR_ROOM)]
    joint = extension[index]
    joint.setflags(write=False)
    return joint


def updated_weights(past, iid, n, allowed, bad, q):
    """Condition all modes on one version's exact certificates and arrived bits."""
    probability = allowed * PULSE_MASS
    counts = past @ current_join(n + q)
    evidence = np.take_along_axis(counts, bad.clip(max=PRIOR_ROOM), axis=1)
    count_mass = evidence * probability * (bad <= PRIOR_ROOM)
    iid_mass = iid[:, None] * (IID**bad) * ((1.-IID)**(q-bad)) * probability
    return {"count": count_mass, "iid": iid_mass}


def hard_posterior(states, key, tensor, iid, historical, current):
    points = shift(vectors(states, key))
    fields, ids, passmask, exact = current
    if not len(fields):
        mask = np.ones(points.shape[:2], dtype=bool)
        bad = np.zeros(points.shape[:2], dtype=int)
    else:
        index = winners(points, fields, ids)
        lawful = passmask[np.arange(len(fields))[None, None, :], index]
        mask = lawful[:, :, exact].all(axis=2)
        bad = (~lawful[:, :, ~exact]).sum(axis=2)
    return points, updated_weights(tensor, iid, historical, mask, bad, int((~exact).sum()))


def label_law(points, weight, current):
    total = float(weight.sum())
    if total <= 0.:
        return None
    labels = current.codes[winners(points, current.fields[None], current.ids[None])[...,0]]
    return np.bincount(labels.ravel(), weights=(weight/total).ravel(), minlength=6).round(10).tolist()
