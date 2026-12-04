"""Build opening priors from bounded, legally observed joint likelihood factors."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, HELD, LOOKUP, STATES
from scripts.run_autonomy_protected_affine_control import CLEAN, HAZARD, NOISY

SIZE = len(ATOMS)
INDEX = {atom: index for index, atom in enumerate(ATOMS)}
FORMS = (*DEV, *HELD)
LABELS = {word: index for index, word in enumerate(FORMS)}
WINDOW = 7
COLD = 10
FACTOR_BYTES = 5760


class Receipts:
    """The reusable bytes are clock, identities, and three bytes per legal receipt."""

    def __init__(self):
        self.phases = []
        self.packet = bytearray()
        self.peak = 0

    def reopen(self, phase, ports):
        if phase in (0, COLD):
            self.phases.clear()
        else:
            if len(self.packet) > 4:
                self.phases.append(bytes(self.packet))
            self.phases = [entry for entry in self.phases if phase - entry[0] <= WINDOW]
        self.packet = bytearray((phase, *ports))
        self.account()

    def account(self):
        amount = len(self.packet) + sum(map(len, self.phases))
        self.peak = max(amount, self.peak)
        assert amount <= FACTOR_BYTES

    def ordinary(self, form, x, symbol):
        self.packet.extend((LABELS[form], x, symbol))
        self.account()

    def certificate(self, role, atom):
        self.packet.extend((len(FORMS), role, INDEX[tuple(atom)]))
        self.account()


def likelihood(packet, age, survival):
    """Integrate independent component changes since the recorded phase."""
    phase = packet[0]
    loss = CLEAN if phase < COLD else NOISY
    ratio = loss / (4 * (1 - loss))
    result = np.ones(len(STATES))
    for start in range(4, len(packet), 3):
        proof, query, value = packet[start:start + 3]
        if proof == len(FORMS):
            result[STATES[:, query] != value] = 0.
        else:
            result[LOOKUP[FORMS[proof], query] != value] *= ratio
    assert result.sum() > 0
    tensor = (result / result.mean()).reshape((SIZE,) * 3)
    stay = survival ** age
    for axis in range(3):
        tensor = stay * tensor + (1 - stay) * tensor.mean(axis=axis, keepdims=True)
    return tensor


def anchor(part, retained):
    mass = np.full(SIZE, HAZARD / SIZE if part in retained else 1 / SIZE)
    if part in retained:
        mass[INDEX[tuple(retained[part])]] += 1 - HAZARD
    return mass


def restrict(tensor, ids, active, retained, common=None):
    """Project the historical factor to current states, optionally retaining one latent."""
    keep = list(ids)
    for axis in reversed(range(3)):
        part = ids[axis]
        if part not in active and part != common:
            tensor = np.tensordot(tensor, anchor(part, retained), axes=(axis, 0))
            keep.pop(axis)
    if common is None:
        return tensor[tuple(STATES[:, active.index(part)] for part in keep)]
    axis = keep.index(common)
    tensor = np.moveaxis(tensor, axis, -1)
    keep.pop(axis)
    return tensor[tuple(STATES[:, active.index(part)] for part in keep)]


def opening(prior, packets, phase, ports, retained, survival, joint):
    """Close one shared latent exactly before projecting its two receipt factors."""
    active = tuple(ports)
    missing = set(active).difference(retained)
    factors = []
    result = prior.copy()
    for packet in packets:
        keys = tuple(packet[1:4])
        if missing.intersection(keys):
            full = likelihood(packet, phase - packet[0], survival)
            independent = restrict(full, keys, active, retained)
            result *= independent
            factors.append((keys, full, independent))
    result /= result.sum()
    if not joint or len(factors) < 2:
        return result, None, len(factors)
    best = None
    for (i, first), (j, second) in combinations(enumerate(factors), 2):
        a, b = first[0], second[0]
        shared = set(a).intersection(b).difference(active)
        if len(shared) != 1 or not (missing.intersection(a).difference(b) and
                                    missing.intersection(b).difference(a)):
            continue
        latent = next(iter(shared))
        left = restrict(first[1], a, active, retained, latent)
        right = restrict(second[1], b, active, retained, latent)
        mixture = (left * right) @ anchor(latent, retained)
        amended = result * (mixture / (first[2] * second[2]))
        amended /= amended.sum()
        distance = float(np.abs(amended - result).sum())
        if distance > 1e-9 and (best is None or distance > best[0]):
            best = distance, amended, (i, j, latent)
    if best is None:
        return result, None, len(factors)
    return best[1], best[2], len(factors)
