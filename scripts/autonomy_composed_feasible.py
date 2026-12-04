"""Fit local rank parameters on the support of legally received certificates."""

from itertools import combinations

import numpy as np

from scripts.autonomy_composed_acquisition import CAP, CLOCK, PERIOD
from scripts.autonomy_composed_calibrated import DISCOUNT, waiting_laws
from scripts.autonomy_composed_posterior import (
    DIM, PARTICLES, PROXIES, choices, posterior_numbers, sample_indices, stable_prob,
)
from scripts.autonomy_composed_rank import example
from scripts.autonomy_composed_transfer import TransferLearner, TransferStream


CERT_SWEEPS = 4
WEAK_SWEEPS = 2
MIN_SUPPORT = PARTICLES // 8
PRIOR_DRAWS = 8 * PARTICLES

CONTROLS = ("mix-fixed", "mix-random", "mix-entropy", "mix-active-paid", "mix-active",
            "old-fixed", "old-entropy", "scope-fixed", "rank-fixed")
MODES = {
    "exact-fixed": "fixed",
    "exact-random": "random",
    "exact-entropy": "entropy",
    "exact-paid": "active-paid",
    "exact-active": "active",
}
CANDIDATE = "exact-active"


def exact_rows(item, mask):
    """An authenticated top row supplies five differences in the public field basis."""
    winner = int(np.flatnonzero(mask)[0])
    use = ~mask
    fields, tie = item[3], item[-1]
    normals = fields[winner] - fields[use]
    bounds = tie[winner] - tie[use]
    length = np.linalg.norm(normals, axis=1)
    assert np.all(bounds[length == 0] < 0), "certificate violates the known row tie rule"
    useful = length > 0
    return normals[useful] / length[useful, None], bounds[useful] / length[useful]


def inside(points, normal, limit):
    return ((points @ normal.T) > limit).all(axis=1)


def closest_feasible(normal, limit, center):
    """Recover a strictly interior state even if every current particle misses it."""
    target = limit + 2e-7
    current = center.copy()
    for _ in range(192):
        gap = target - normal @ current
        worst = int(gap.argmax())
        if gap[worst] <= 1e-9:
            return current
        current += gap[worst] * normal[worst]

    # At the Euclidean projection there is an independent active set of size
    # at most DIM. A cycle can have at most two certificates, hence ten rows.
    for count in range(1, min(DIM, len(limit)) + 1):
        for active in combinations(range(len(limit)), count):
            rows = normal[list(active)]
            rhs = target[list(active)] - rows @ center
            move, _, rank, _ = np.linalg.lstsq(rows, rhs, rcond=1e-11)
            if rank == count and np.all(normal @ (center + move) >= target - 1e-9):
                return center + move
    raise ValueError("no strictly feasible state found for the certified rows")


def chord_proposal(points, centers, factors, normal, limit, rng):
    """One Gaussian slice step on a random line, constrained by all certificates."""
    direction = rng.normal(size=points.shape)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    standardized = np.linalg.solve(factors, (points - centers)[:, :, None])[:, :, 0]
    at = np.sum(standardized * direction, axis=1)
    radius = np.sqrt(at ** 2 - 2 * np.log(rng.random(len(points))))
    travel = np.einsum("nij,nj->ni", factors, direction)
    slope = travel @ normal.T
    slack = limit - points @ normal.T
    edge = np.divide(slack, slope, out=np.zeros_like(slack), where=slope != 0)
    low = np.maximum(-radius - at, np.where(slope > 0, edge, -np.inf).max(axis=1, initial=-np.inf))
    high = np.minimum(radius - at, np.where(slope < 0, edge, np.inf).min(axis=1, initial=np.inf))
    assert np.all(low <= high + 1e-10)
    position = low + rng.random(len(points)) * np.maximum(high - low, 0)
    return np.round(points + position[:, None] * travel, 8)


def certified_value(actor, menu, now, target_weight):
    """Forecast next-answer utility with an exact purchased row and weak in-flight bits."""
    fields, tie, codes = PROXIES
    points = actor.points
    mass = actor.weights()
    labels = np.take_along_axis(codes, choices(points, fields, tie), axis=1)
    probes = np.eye(6)[labels].transpose(1, 0, 2).reshape(len(points), -1)
    branches, _ = waiting_laws(actor, now)
    history = mass[None, :] * branches

    def utility(joint):
        branch_mass = joint.sum(axis=1)
        expect_correct = (joint @ probes).reshape(-1, len(fields), 6).max(axis=-1).mean(axis=1)
        success = np.divide(expect_correct, branch_mass, out=np.zeros_like(expect_correct),
                            where=branch_mass > 0)
        near_target = np.clip((success - .65) / .16, 0., 1.)
        return float(expect_correct.sum() + target_weight * (branch_mass @ near_target))

    no_query = (utility(mass[None, :]), utility(history))
    immediate, pending, probabilities = [], [], []
    for item in menu:
        winner = choices(points, item[3], item[-1])
        outcome = (winner[None, :] == np.arange(6)[:, None])
        probabilities.append(outcome @ mass)
        immediate.append(utility(outcome * mass) - no_query[0])
        with_weak = (outcome[:, None, :] * history).reshape(-1, len(points))
        pending.append(utility(with_weak) - no_query[1])
    before = np.round(immediate, 10)
    after = np.round((1 - DISCOUNT) * before + DISCOUNT * np.asarray(pending), 10)
    return before, after, np.round(np.asarray(probabilities), 10), no_query[0], no_query[1]


class FeasibleLearner(TransferLearner):
    def __init__(self, seed, planner, price, target_weight):
        super().__init__(seed, "mix", planner, price, 0.)
        self.target_weight = target_weight
        self.raw_menu = None
        self.readout_menu = None
        self.last_forecast = None

    def certify(self, item, answer):
        """Use the original row order and tie rule of the selected public card."""
        assert self.raw_menu is not None and self.readout_menu is not None
        slot = next(i for i, observed in enumerate(self.readout_menu) if observed is item)
        self.certify_raw(self.raw_menu[slot], answer)

    def certify_raw(self, item, answer):
        super().certify(item, answer)

    def constraints(self):
        present = [exact_rows(item, mask) for item, mask, exact in self.samples if exact]
        if not present:
            return None
        return np.vstack([x[0] for x in present]), np.concatenate([x[1] for x in present])

    def weak_likelihood(self, particles, legal):
        if legal is None:
            return np.zeros(len(particles))
        return posterior_numbers(particles, *legal)

    def weak_history(self):
        weak = [(q, mask) for q, mask, exact in self.samples if not exact]
        if not weak:
            return None
        return (np.stack([q[3] for q, _ in weak]), np.stack([q[-1] for q, _ in weak]),
                np.stack([mask for _, mask in weak]), np.zeros(len(weak), dtype=bool))

    def prior_for(self, group):
        if len(group) == 0:
            raise ValueError("empty conditional population")
        active = group > 0
        centers = np.where(active[:, None], self.extra_mean, self.prior_mean)
        factors = np.where(active[:, None, None], self.extra_chol, self.chol)
        return centers, factors

    def resample(self, points, group, score, weights):
        which = sample_indices(weights)
        self.points = points[which]
        self.group = group[which]
        self.likelihood = score[which]
        self.log_weight = np.zeros(PARTICLES)
        self.stats["resampled"] += 1
        self.refreshes += 1

    def refill(self, normal, limit, legal):
        rng = self.rng(24)
        group = np.arange(PRIOR_DRAWS, dtype=np.int16) % (2 if self.enabled else 1)
        centers, factors = self.prior_for(group)
        z = rng.normal(size=(PRIOR_DRAWS, DIM))
        points = np.round(centers + np.einsum("nij,nj->ni", factors, z), 8)
        good = inside(points, normal, limit)
        self.stats["recovery_draws"] += PRIOR_DRAWS
        self.stats["recovery_support"] += int(good.sum())
        if good.sum() >= MIN_SUPPORT:
            legal_points, groups = points[good], group[good].astype(np.int8)
            score = self.weak_likelihood(legal_points, legal)
            # The ordinary systematic resampler produces one index per input.
            # Here the pool is variable-size and the active cloud is always 192.
            u = (np.arange(PARTICLES) + .5) / PARTICLES
            selected = np.searchsorted(np.cumsum(stable_prob(score)), u)
            self.points = legal_points[selected]
            self.group = groups[selected]
            self.likelihood = score[selected]
            self.log_weight = np.zeros(PARTICLES)
            self.stats["resampled"] += 1
            self.refreshes += 1
            return CERT_SWEEPS

        self.group = self.group.copy()
        for k in range(2 if self.enabled else 1):
            active = self.group == k
            anchors = points[good & (group == k)]
            center = self.extra_mean if k else self.prior_mean
            if not active.any():
                active[k] = True
                self.group[k] = k
            if len(anchors):
                self.points[active] = anchors[np.arange(active.sum()) % len(anchors)]
            else:
                self.points[active] = closest_feasible(normal, limit, center)
        assert inside(self.points, normal, limit).all()
        self.likelihood = self.weak_likelihood(self.points, legal)
        self.log_weight = np.zeros(PARTICLES)
        self.stats["interior_restarts"] += 1
        self.stats["resampled"] += 1
        self.refreshes += 1
        return 3 * CERT_SWEEPS

    def rejuvenate(self, sweeps, normal, limit, legal):
        rng = self.rng(25)
        prior = ((self.prior_mean, self.chol), (self.extra_mean, self.extra_chol))
        for _ in range(sweeps):
            if self.enabled:
                density = []
                for center, chol in prior:
                    x = np.linalg.solve(chol, (self.points - center).T).T
                    density.append(-.5 * (x ** 2).sum(axis=1) - np.log(np.diag(chol)).sum())
                mixture = stable_prob(np.stack(density, axis=1))
                self.group = (rng.random(len(self.points)) < mixture[:, 1]).astype(np.int8)
            mu, chol = self.prior_for(self.group)
            move = chord_proposal(self.points, mu, chol, normal, limit, rng)
            evidence = self.weak_likelihood(move, legal)
            accepted = inside(move, normal, limit) & (
                np.log(rng.random(len(move))) < np.minimum(0., evidence - self.likelihood))
            self.points[accepted] = move[accepted]
            self.likelihood[accepted] = evidence[accepted]
            self.stats["chord_proposals"] += len(move)
            self.stats["chord_accepted"] += int(accepted.sum())

    def learn(self, item, mask, exact):
        existing = self.constraints()
        if not exact and existing is None:
            super().learn(item, mask, exact)
            return
        if not mask.any() or mask.all():
            assert not exact
            self.stats["uninformative"] += 1
            return

        self.samples.append((item, mask, exact))
        legal = self.weak_history()
        if exact:
            normal, limit = self.constraints()
            supported = inside(self.points, normal, limit)
            self.stats["incoming_support"] += int(supported.sum())
            if supported.sum() < MIN_SUPPORT:
                sweeps = self.refill(normal, limit, legal)
            else:
                score = self.weak_likelihood(self.points, legal)
                weight = self.weights() * supported
                self.resample(self.points, self.group, score, weight / weight.sum())
                sweeps = CERT_SWEEPS
        else:
            normal, limit = existing
            score = posterior_numbers(self.points, item[3][None, :, :], item[-1][None, :],
                                      mask[None, :], np.asarray([False]))
            self.log_weight += score
            self.likelihood += score
            probability = self.weights()
            sweeps = 0
            if 1. / float(probability @ probability) < .48 * PARTICLES:
                self.resample(self.points, self.group, self.likelihood, probability)
                sweeps = WEAK_SWEEPS

        self.rejuvenate(sweeps, normal, limit, legal)
        assert inside(self.points, normal, limit).all()
        self.stats["updates"] += 1
        self.stats["certified_updates"] += int(exact)
        self.cost()

    def buy(self, cards, t):
        assert self.raw_menu is not None and len(self.raw_menu) == len(cards)
        self.readout_menu = cards
        detail = certified_value(self, self.raw_menu, t, self.target_weight)
        self.last_forecast = detail
        if self.planner in ("fixed", "random"):
            return super().buy(cards, t)
        self.stats["decisions"] += 1
        _, value, probability, _, _ = detail
        if self.planner == "entropy":
            entropy = -(probability * np.log(np.maximum(1e-15, probability))).sum(axis=1)
            return int(np.round(entropy, 10).argmax())
        best = int(value.argmax())
        cap = self.price[CLOCK.index(t % PERIOD)]
        return -1 if self.planner == "active" and value[best] <= cap else best

    def publish(self):
        shape = self.constraints()
        super().publish()
        if shape is not None:
            _, quantized, scale, mass = self.bank[self.epoch]
            self.stats["published_certified_heads"] += 1
            self.stats["published_consistent_mass"] += int(mass @ inside(quantized * scale, *shape))


class FeasibleStream(TransferStream):
    def __init__(self, seed, name, world, truth, price, target_weight, readouts):
        super().__init__(seed, "mix-active", world, truth, price, 0., readouts)
        self.name = name
        self.actor = FeasibleLearner(seed, MODES[name], price, target_weight)
        self.exact_forecasts = []

    def move(self, option=None):
        raw = self.world["offer"].get(str(self.t))
        if raw is not None:
            self.actor.raw_menu = [example(q) for q in raw]
        # The calibration stream estimates the readout reliability on the same
        # observations. The certificate itself uses the public physical fields.
        assert self.actor.raw_menu is None or raw is not None
        result = super().move(option)
        if raw is not None:
            first, later, law, base, pending = self.actor.last_forecast
            self.exact_forecasts.append([self.t - 1, first.tolist(), later.tolist(), law.tolist(),
                                         round(base, 10), round(pending, 10)])
            self.actor.raw_menu = None
            self.actor.readout_menu = None
            self.actor.last_forecast = None
        return result

    def finish(self):
        return super().finish() | {"exact_forecasts": self.exact_forecasts}
