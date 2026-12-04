"""Fit the original and regenerated parameter supports to the same lawful target."""

from ctypes import CDLL, c_int, c_void_p
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_candidate_line_integral import packet
from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_rank import CLOCK, PERIOD
from scripts.autonomy_composed_weighted_projection import MIN_WEIGHT, simplex
from scripts.autonomy_opening_reissue_prior import MARGIN, REWARD, RIDGE
from scripts.autonomy_second_proof_readout import probabilities
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS


CHOICES = ("support-parent", "support-mass", "support-coordinates", "support-joint", "support-retain")
RANDOM = "support-random"
RULE = "support-rule"
PRIMARY = "support-adaptive"
PENALTY = .04
MAX_MOVES = 12
PROBES = 8
WIDTH = 24
LIBRARY = None


@lru_cache(maxsize=1)
def library(path):
    loaded = CDLL(str(path))
    loaded.conditional_support.argtypes = [c_int] * 4 + [c_void_p] * 15
    loaded.conditional_support.restype = c_int
    return loaded


def use(path):
    global LIBRARY
    LIBRARY = Path(path).resolve()
    library(LIBRARY)


def representatives(actor, item):
    shape, arrays = packet(actor, item)
    n, exact, weak = shape[:3]
    points, direction = arrays[:2]
    leading = int(probabilities(actor.points, actor.weights(), item).round(11).argmax())
    where = np.zeros((n, 2))
    mass = np.zeros((n, 2))
    work = np.zeros(4, dtype=np.int32)
    assert LIBRARY is not None
    args = [c_void_p(x.ctypes.data) for x in (*arrays, where, mass, work)]
    code = library(LIBRARY).conditional_support(n, exact, weak, leading, *args)
    assert code == 0 and work[0] + work[2] == n and work[3] <= work[0]
    fresh = np.round(points[:, None, :] + where[..., None] * direction, 6)
    valid = mass > 0.
    limits = actor.constraints()
    if limits is not None:
        normals, thresholds = limits
        valid &= ((fresh @ normals.T) > thresholds).all(axis=-1)
    boards, labels, ties = item[3:]
    assigned = labels[choices(fresh.reshape(-1, 7), boards, ties)].reshape(n, 2)
    valid &= (assigned != leading) == np.arange(2)[None, :]
    slots = np.argwhere(valid)
    coords = fresh[valid]
    weights = mass[valid]
    if len(coords):
        weights /= weights.sum()
    definite = assigned[valid]
    return coords, weights, {"lines": work.tolist(), "accepted": len(coords), "leading": leading,
                             "side_counts": [int(sum(definite == leading)), int(sum(definite != leading))],
                             "slots": slots.tolist(), "packet_bytes": sum(x.nbytes for x in arrays)}


@lru_cache(maxsize=2)
def questions(training):
    name = "fit" if training else "validate"
    return prior_observations(PROBES, "certified-support-public-" + name)


def boards(item, training):
    if not training:
        return questions(False)
    return tuple(np.concatenate((a[None], b)) for a, b in zip((item[3], item[5], item[4]), questions(True), strict=True))


def pending(actor):
    return [value for _, value in sorted(actor.pending.items()) if value[0] is not None and value[0][0] == actor.epoch]


def representation(points, design, wait, error):
    fields, ties, codes = design
    verified = np.take_along_axis(codes, choices(points, fields, ties), axis=1)
    ballot = np.eye(6)[verified.T].reshape(len(points), -1)
    predict = [ballot]
    for item, submitted in wait:
        expected = item[4][choices(points, item[3], item[5])] == submitted
        chance = np.where(expected, 1. - error, error)
        predict.append(.6 * ballot * chance[:, None])
    return np.column_stack(predict) / np.sqrt(len(fields) * len(predict))


def reweight(matrix, target, former):
    remainder = 1. - len(former) * MIN_WEIGHT
    design = remainder * matrix
    center = target - MIN_WEIGHT * matrix.sum(axis=0)
    start = simplex((former - MIN_WEIGHT) / remainder)
    gram = design @ design.T + PENALTY * np.eye(len(former))
    rhs = design @ center + PENALTY * start
    step = 1. / np.abs(gram).sum(axis=1).max()
    weights = start.copy()
    for _ in range(52):
        weights = simplex(weights - step * (gram @ weights - rhs))
    mass = np.round(MIN_WEIGHT + remainder * weights, 12)
    mass[mass.argmax()] += 1. - mass.sum()
    return mass


def relocate(original, matrix, former, target, pool, proposed):
    changed = original.copy()
    views = matrix.copy()
    residual = former @ matrix - target
    displacement = (np.square(matrix).sum(axis=1)[:, None] + np.square(proposed).sum(axis=1)
                    - 2. * matrix @ proposed.T).clip(0.)
    valid = np.ones(displacement.shape, dtype=bool)
    applied = []
    for _ in range(MAX_MOVES):
        gain = (2. * former[:, None] * ((matrix @ residual)[:, None] - proposed @ residual)
                - np.square(former[:, None]) * displacement)
        gain[~valid] = -np.inf
        gain = gain.round(11)
        slot, q = np.unravel_index(gain.argmax(), gain.shape)
        if gain[slot, q] <= 1e-9:
            break
        residual += former[slot] * (proposed[q] - matrix[slot])
        changed[slot] = pool[q]
        views[slot] = proposed[q]
        applied.append([int(slot), int(q)])
        valid[slot] = False
        valid[:, q] = False
    return changed, views, applied


def construct(actor, item, original, former, kept, epoch, clock):
    original, former = np.asarray(original), np.asarray(former)
    assert original.shape == (WIDTH, 7) and former.shape == (WIDTH,)
    assert (former > 0.).all() and abs(float(former.sum()) - 1.) < 2e-12
    pool, prior, work = representatives(actor, item)
    wait = pending(actor)
    error = float(actor.rates @ actor.prior)
    training = boards(item, True)
    check = boards(item, False)
    live, belief = actor.points, actor.weights()

    def design(query):
        standard = representation(original, query, wait, error)
        teacher = belief @ representation(live, query, wait, error)
        if len(pool):
            packed = representation(pool, query, wait, error)
            # Preserve the released numerical law when the two conditional strata collapse.
            teacher = .5 * teacher + .5 * (prior @ packed)
        else:
            packed = np.empty((0, len(teacher)))
        return standard, packed, teacher

    matrix, extra, target = design(training)
    other, dispersed, witness = design(check)
    if len(pool):
        geometry, aligned, moved = relocate(original, matrix, former, target, pool, extra)
    else:
        geometry, aligned, moved = original.copy(), matrix.copy(), []
    holdout = other.copy()
    for slot, q in moved:
        holdout[slot] = dispersed[q]
    tuned = reweight(matrix, target, former)
    mixed = reweight(aligned, target, former)
    heads = [(original, former), (original, tuned), (geometry, former), (geometry, mixed)]
    scores = [(matrix, other), (matrix, other), (aligned, holdout), (aligned, holdout)]
    if kept is not None and actor.constraints() is not None:
        normal, threshold = actor.constraints()
        if not ((np.asarray(kept[0]) @ normal.T) > threshold).all():
            kept = None
    if kept is not None:
        support, mass = map(np.asarray, kept)
        heads.append((support, mass))
        scores.append(tuple(representation(support, b, wait, error) for b in (training, check)))
    else:
        heads.append(None)
        scores.append(None)
    metrics = []
    for head, candidate in zip(heads, scores, strict=True):
        if head is None:
            metrics.append(None)
            continue
        weights = head[1]
        fit, test = (weights @ v for v in candidate)
        metrics.append([round(float(np.square(fit - target).sum()), 10),
                        round(float(np.square(test - witness).sum()), 10),
                        round(float(np.abs(weights - former).sum()), 10), round(float(weights @ weights), 10),
                        sum(bool(np.any(x != y)) for x, y in zip(head[0], original, strict=True))])
    shape = np.array([1., epoch / 19., clock % PERIOD / PERIOD, error * 10.,
                      sum(not v[2] for v in actor.samples) / PERIOD, len(wait) / 3.,
                      work["accepted"] / (2 * WIDTH), work["lines"][3] / WIDTH])
    bank = [None if x is None else [a.tolist() for a in x] for x in heads]
    shape = shape.round(10).tolist()
    table = features(shape, metrics)
    # Record the simultaneous collect/copy workspace apart from the retained 24 slots.
    size = sum(x.nbytes for x in (matrix, extra, target, other, dispersed, witness, pool, prior, aligned, holdout))
    return {"clock": clock, "target": shape, "options": bank, "metrics": metrics,
            "pool": pool.tolist(), "mass": prior.tolist(), "error": error,
            "estimands": [target.tolist(), witness.tolist()],
            "work": work, "moves": moved, "features": table, "workspace": size}


def features(base, metrics):
    source = np.asarray(base)
    initial = np.asarray(metrics[0])
    array = []
    for i, m in enumerate(metrics):
        if m is None:
            array.append(None)
            continue
        delta = np.asarray(m) - initial
        packed = np.r_[source, np.asarray(m) * [5., 5., .5, 1., 1. / WIDTH],
                        delta * [5., 5., .5, 1., 1. / WIDTH], np.eye(len(CHOICES))[i]]
        array.append(packed.round(9).tolist())
    return array


def choose_policy(arm, record, seed, fit=None):
    legal = [i for i, head in enumerate(record["options"]) if head is not None]
    if arm in CHOICES:
        index = CHOICES.index(arm)
        return index if index in legal else 0, []
    if arm == RANDOM:
        return Random(f"certified-support-v1:{seed}:{record['clock']}").choice(legal), []
    if arm == RULE:
        outcome = min(legal, key=lambda k: (record["metrics"][k][1], k))
        return (outcome if record["metrics"][0][1] - record["metrics"][outcome][1] >= .002 else 0), []
    assert arm == PRIMARY and fit is not None
    score = [float(np.asarray(record["features"][k]) @ np.asarray(fit["coef"][k])) for k in legal]
    score = np.round(score, 9).tolist()
    best = int(np.argmax(score))
    return (legal[best] if score[best] - score[0] > fit["margin"] else 0), score


def fit(records, schedule):
    histories = [item["anchors"] for item in records]
    model = {}
    for offset in schedule:
        x, y, rounds, layouts = [], [], [], []
        for i, history in enumerate(histories):
            for anchor in history:
                if anchor["record"]["clock"] % PERIOD != offset:
                    continue
                v = np.full((len(CHOICES), 3), np.nan)
                for action, branch in anchor["branches"].items():
                    v[int(action)] = branch["value"][:3]
                x.append(anchor["record"]["features"])
                y.append(v - v[0])
                rounds.append((i // 3) % 4)
                layouts.append(anchor["record"]["clock"] // PERIOD in SHIFTS)
        values = np.asarray(y)
        legal = np.isfinite(values[:, :, 0])
        # The keep action is unavailable after a differently certified state.
        nx = len(next(item for batch in x for item in batch if item is not None))
        matrix = np.asarray([[p if p is not None else [0.] * nx for p in row] for row in x])
        fold, shift = np.asarray(rounds), np.asarray(layouts)
        index = np.arange(len(matrix))

        def estimate(mask, penalty):
            reg = penalty * np.eye(nx)
            coefficients = []
            for k in range(len(CHOICES)):
                choose = mask & legal[:, k]
                state, reward = matrix[choose, k], values[choose, k] @ REWARD
                weights = np.linalg.solve(state.T @ state + reg, state.T @ reward)
                coefficients.append(weights.round(9))
            return np.stack(coefficients)

        def predict(co, margin, use):
            score = (matrix[use] * co).sum(axis=2).round(9)
            score[~legal[use]] = -np.inf
            best = score.argmax(axis=1)
            return np.where(score[np.arange(len(best)), best] - score[:, 0] > margin, best, 0)

        def contrast(mask, policy):
            diff = values[index[mask], policy].astype(int)
            return [*diff.sum(axis=0).tolist(), int(diff[shift[mask], 1].sum()),
                    int((policy != 0).sum()), *np.bincount(policy, minlength=len(CHOICES)).tolist()]

        def tune(mask):
            table = []
            for ridge in RIDGE:
                for margin in MARGIN:
                    chosen = np.zeros(len(matrix), dtype=int)
                    for j in sorted(set(fold[mask])):
                        test = mask & (fold == j)
                        chosen[test] = predict(estimate(mask & ~test, ridge), margin, test)
                    report = contrast(mask, chosen[mask])
                    order = [round(float(np.asarray(report[:3]) @ REWARD), 8),
                             report[0], -report[1], -report[4], margin, ridge]
                    table.append({"ridge": ridge, "margin": margin, "contrast": report, "rank": order})
            return max(table, key=lambda r: r["rank"]), table

        all_rows = np.ones(len(matrix), dtype=bool)
        hold = np.zeros(len(matrix), dtype=int)
        audits = []
        for q in range(4):
            test = fold == q
            picked, _ = tune(~test)
            hold[test] = predict(estimate(~test, picked["ridge"]), picked["margin"], test)
            audits.append({"fold": q, "contrast": contrast(test, hold[test]), "margin": picked["margin"], "ridge": picked["ridge"]})
        best, table = tune(all_rows)
        model[str(offset)] = {"fixed": [contrast(all_rows, np.where(legal[:, k], k, 0)) for k in range(len(CHOICES))],
                              "cohort": len(matrix), "nested": audits, "out_of_fold": contrast(all_rows, hold),
                              "margin": best["margin"], "ridge": best["ridge"], "grid": table,
                              "coef": estimate(all_rows, best["ridge"]).tolist(),
                              "hindsight_first": contrast(all_rows, np.nanargmax(values[..., 0], axis=1)),
                              "hindsight_fees": contrast(all_rows, np.nanargmin(values[..., 1], axis=1))}
    return model
