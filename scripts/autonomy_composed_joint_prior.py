"""Fit a shared rank-three prior directly to completed lawful comparisons."""

import numpy as np

from scripts.autonomy_composed_acquisition import CAP
from scripts.autonomy_composed_passage import PassageLearner, PassageStream
from scripts.autonomy_composed_posterior import AIR, BASE_WIDTH, DIM, PARTICLES, stable_prob
from scripts.autonomy_composed_rank import EPOCHS, RANK, SIDES, decode
from scripts.autonomy_composed_transfer import BASE, normalized_outer, particle_cloud


REFERENCE = "passage-rule"
LOCATION = "evidence-location"
SCATTER = "evidence-location-scatter"
PERMUTED = "permuted-selectors"
ARMS = REFERENCE, LOCATION, SCATTER
CONDITIONS = *ARMS, PERMUTED
CONDITIONED = 8
WIDTH = 4
STEPS = 96
FIELD_UNITS = np.asarray([90, 90, 90, 90, 81, 81, 81])
REGULARIZATION = (.01, .01, .014, .19)


def summary_source(scope, samples):
    """Keep exact public fields, applied public tie offsets and released masks."""
    fields = np.rint(np.stack([q[3] for q, _, _ in samples]) * FIELD_UNITS).astype(np.uint8)
    ties = np.asarray([q[-1] for q, _, _ in samples], dtype="<f4")
    masks = np.asarray([m for _, m, _ in samples], dtype=bool)
    certificate = np.asarray([b for _, _, b in samples], dtype=bool)
    assert fields.shape[1:] == (6, DIM) and np.all(fields <= FIELD_UNITS)
    assert np.all(masks[certificate].sum(axis=1) == 1)
    return list(scope), fields, ties, masks, certificate


def weight_cost(history):
    return sum(sum(part.nbytes for part in record[1:]) + 8 for record in history.values())


def pack_history(history):
    return [[era, scope.copy(), fields.tobytes().hex(), ties.tobytes().hex(),
             np.packbits(mask, axis=1, bitorder="little").tobytes().hex(),
             np.packbits(cert, bitorder="little").tobytes().hex()]
            for era, (scope, fields, ties, mask, cert) in history.items()]


def unpack_history(history):
    records = {}
    for era, scope, fields, ties, mask, cert in history:
        x = np.frombuffer(bytes.fromhex(fields), dtype=np.uint8).reshape(-1, 6, DIM)
        y = np.frombuffer(bytes.fromhex(ties), dtype="<f4").reshape(-1, 6)
        mask = np.frombuffer(bytes.fromhex(mask), dtype=np.uint8)
        cert = np.frombuffer(bytes.fromhex(cert), dtype=np.uint8)
        allowed = np.unpackbits(mask[:, None], axis=1, count=6, bitorder="little").astype(bool)
        exact = np.unpackbits(cert, count=len(x), bitorder="little").astype(bool)
        assert len(x) == len(y) == len(allowed) == len(exact)
        records[era] = scope.copy(), x, y, allowed, exact
    return records


def assemble(history, seed, permute=False):
    cases = list(history.values())
    selectors = np.asarray([decode(row[0]) for row in cases], dtype=np.int64)
    if permute:
        indices = np.random.default_rng([seed, len(cases), 31885]).permutation(len(cases))
        selectors = selectors[indices]
    left, right = selectors.T
    phase = np.repeat(np.arange(len(cases)), [len(r[1]) for r in cases])
    fields = np.concatenate([r[1] for r in cases]) / FIELD_UNITS
    ties = np.concatenate([r[2] for r in cases]).astype(float)
    masks = np.concatenate([r[3] for r in cases])
    exact = np.concatenate([r[4] for r in cases])
    strength = np.where(exact, 2.4, 1.)
    return left, right, phase, fields, ties, masks, exact, strength / strength.sum()


def observation_loss(logits, mask, exact, weights):
    centered = logits - logits.max(axis=-1, keepdims=True)
    terms = np.exp(centered)
    total = terms.sum(axis=-1, keepdims=True)
    row = terms / total
    selected = (row * mask).sum(axis=-1)
    weak = AIR + (1 - 2 * AIR) * selected
    # Exact rows are singletons. This stable loss remains finite when their
    # probability under the current factors is too small for an exp call.
    certificate = np.log(total[:, :, 0]) - (centered * mask).sum(axis=-1)
    loss = np.where(exact, certificate, -np.log(weak)) @ weights
    grad_exact = row - mask
    grad_weak = (1 - 2 * AIR) * row * (selected[..., None] - mask) / weak[..., None]
    grad = np.where(exact[None, :, None], grad_exact, grad_weak) * weights[None, :, None]
    return loss, grad


def evaluate(model, track):
    left, right, phase, fields, ties, masks, exact, weight = track
    u, v, basis, delta = model
    mixed = u[:, left] * v[:, right]
    local = (mixed @ basis + delta) * BASE_WIDTH
    logits = np.einsum("mix,tmx->tmi", fields, local[:, phase]) - ties
    loss, loss_grad = observation_loss(logits, masks, exact, weight)
    on_sample = np.einsum("tmi,mix->tmx", loss_grad, fields) * BASE_WIDTH
    on_phase = np.zeros_like(delta)
    for era in range(delta.shape[1]):
        on_phase[:, era] = on_sample[:, phase == era].sum(axis=1)
    features = on_phase @ basis.transpose(0, 2, 1)
    left_g = np.einsum("es,ter->tsr", np.eye(SIDES)[left], features * v[:, right])
    right_g = np.einsum("es,ter->tsr", np.eye(SIDES)[right], features * u[:, left])
    basis_g = mixed.transpose(0, 2, 1) @ on_phase
    gs = (left_g, right_g, basis_g, on_phase)
    for p, g, coeff in zip(model, gs, REGULARIZATION, strict=True):
        loss += coeff * (p * p).mean(axis=(1, 2))
        g += (2 * coeff / (p.shape[1] * p.shape[2])) * p
    return loss, gs


def fit(history, seed, permute=False):
    data = assemble(history, seed, permute)
    random = np.random.default_rng([1261499, seed, len(history)])
    model = (
        random.normal(0., .65, (WIDTH, SIDES, RANK)),
        random.normal(0., .65, (WIDTH, SIDES, RANK)),
        random.normal(0., .6, (WIDTH, RANK, DIM)),
        np.zeros((WIDTH, len(history), DIM)),
    )
    m = [np.zeros_like(x) for x in model]
    v = [np.zeros_like(x) for x in model]
    for clock in range(1, STEPS + 1):
        _, grad = evaluate(model, data)
        for p, g, a, b in zip(model, grad, m, v, strict=True):
            a[:] = .9 * a + .1 * g
            b[:] = .99 * b + .01 * g * g
            p -= .055 * (a / (1 - .9 ** clock)) / (np.sqrt(b / (1 - .99 ** clock)) + 1e-7)
            np.clip(p, -3., 3., out=p)
    loss, _ = evaluate(model, data)
    u, v, basis, delta = model
    left, right = data[:2]
    local = ((u[:, left] * v[:, right]) @ basis + delta) * BASE_WIDTH
    return u, v, basis, np.round(loss, 10), np.round(local, 8)


def proposal(model, scope, shape, name):
    if model is None:
        return None
    i, j = decode(scope)
    u, v, basis, loss, local = model
    # Weight all fits and attenuate the mean if equally plausible solutions disagree.
    # This is the same disagreement scale as the old least-square transfer.
    weight = stable_prob(-9 * loss)
    proposals = np.einsum("tr,trd->td", u[:, i] * v[:, j], basis) * BASE_WIDTH
    mean = weight @ proposals
    spread = np.sqrt(weight @ np.sum((proposals - mean) ** 2, axis=1)) / BASE_WIDTH
    shifted = np.round(np.clip(.64 / (1 + .46 * spread) * mean, -10., 10.), 8)
    if name == SCATTER:
        rows = local.reshape(-1, DIM)
        shape = .65 * shape + .35 * (.78 * normalized_outer(rows) + .22 * BASE * np.eye(DIM))
    return shifted, np.round(shape, 8), round(float(spread), 9)


def apply_prior(actor, fitted, name):
    """Only the transferred half of an opening particle cloud changes."""
    if not actor.enabled or not bool(actor.open_log[-1][2]):
        return None
    assert actor.log_weight.sum() == 0. and not actor.samples
    out = proposal(fitted, actor.scope, actor.extra_chol @ actor.extra_chol.T, name)
    if out is None:
        return None
    mean, scatter, spread = out
    actor.extra_mean = mean
    actor.extra_chol = np.linalg.cholesky(scatter)
    n = PARTICLES // 2
    assert np.all(actor.group[:n] == 0) and np.all(actor.group[n:] == 1)
    actor.points[n:] = particle_cloud(actor.seed, actor.epoch, mean, scatter)[n:]
    return [actor.epoch, mean.tolist(), spread, float(np.linalg.norm(mean))]


class JointLearner(PassageLearner):
    def __init__(self, seed, method, name):
        assert name in (LOCATION, SCATTER)
        super().__init__(seed, REFERENCE, method)
        self.joint_name = name
        self.history = {}
        self.fitted = None
        self.study_rows = 0
        self.maximum_private = 0
        self.training_rows = 0
        self.uses = []

    def open(self, era, selectors):
        super().open(era, selectors)
        if self.enabled and bool(self.open_log[-1][2]):
            assert self.fitted is not None
            self.uses.append(apply_prior(self, self.fitted, self.joint_name))
        self.cost()

    def publish(self):
        assert self.epoch not in self.history
        if self.samples:
            self.history[self.epoch] = summary_source(self.scope, self.samples)
            self.study_rows += len(self.samples)
        super().publish()
        if len(self.history) >= CONDITIONED and self.epoch + 1 < EPOCHS:
            self.fitted = fit(self.history, self.seed)
            self.training_rows += WIDTH * STEPS * self.study_rows
            self.cost()

    def cost(self):
        super().cost()
        durable = weight_cost(self.history)
        private = self.bytes + self.group.nbytes + self.extra_mean.nbytes + self.extra_chol.nbytes
        learned = sum(x.nbytes for x in self.fitted) if self.fitted is not None else 0
        private += durable + learned + 32 * len(self.open_log) + 80 * len(self.uses) + 128
        self.maximum_private = max(self.maximum_private, private)
        assert self.maximum_private <= CAP

    def save(self):
        return super().save() | {"joint_name": self.joint_name, "lawful": pack_history(self.history),
                                 "study_rows": self.study_rows, "training_rows": self.training_rows,
                                 "fitted": None if self.fitted is None else [p.tolist() for p in self.fitted],
                                 "joint_bytes": self.maximum_private, "joint_openings": self.uses.copy()}

    def restore(self, state):
        super().restore(state)
        assert state["joint_name"] == self.joint_name
        self.history = unpack_history(state["lawful"])
        self.fitted = None if state["fitted"] is None else tuple(np.asarray(p) for p in state["fitted"])
        self.study_rows, self.training_rows = state["study_rows"], state["training_rows"]
        self.maximum_private = state["joint_bytes"]
        self.uses = state["joint_openings"].copy()


class JointStream(PassageStream):
    def __init__(self, seed, name, world, truth, method, raw):
        super().__init__(seed, REFERENCE, world, truth, method, raw)
        if name in (LOCATION, SCATTER):
            self.actor = JointLearner(seed, method, name)

    def cost_state(self):
        super().cost_state()
        if isinstance(self.actor, JointLearner):
            self.max_bytes = max(self.max_bytes, self.actor.maximum_private)
