"""Optimize a fixed-width head for votes after lawful pending receipts."""

from itertools import product
from random import Random

import numpy as np

from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD
from scripts.autonomy_composed_weighted_projection import MIN_WEIGHT, simplex
from scripts.autonomy_conditioned_protocol_projection import ballots, positive, public
from scripts.autonomy_opening_parameter_control import FOLDS, fit_stage, pick, value


WRITES = (CLOCK[0], 6)
METHODS = ("reference", "conditional-mean", "conditional-margin", "retained-margin")
RIDGE = .06
MARGIN_WEIGHT = .60
ITERATIONS = 64
MIN_PATH = .005
NEAR_TIE = .22
WIDTH = 24


def due_receipts(actor, clock):
    batch = []
    for source, (item, answer) in sorted(actor.pending.items()):
        if item is not None and item[0] == actor.epoch:
            assert source < clock < source + DELAY
            batch.append((source, item, answer))
    assert len(batch) < DELAY
    return batch


def outcome_columns(points, waiting):
    return np.asarray([
        item[4][choices(points, item[3], item[-1])] == answer for _, item, answer in waiting
    ], dtype=bool).reshape(len(waiting), len(points))


def likelihoods(correct, rate):
    k, n = correct.shape
    actual, update, depth = [], [], []
    for depth_index in range(k + 1):
        for result in product((False, True), repeat=depth_index):
            matches = correct[:depth_index] == np.asarray(result, dtype=bool)[:, None]
            likelihood = np.where(matches, 1. - rate, rate).prod(axis=0).reshape(n)
            actual.append(likelihood)
            update.append(np.sqrt(likelihood))
            depth.append(depth_index)
    return np.asarray(actual), np.asarray(update), np.asarray(depth)


def conditional_vote(ballot, paths, mass):
    path_mass = paths * mass[None]
    return (path_mass @ ballot) / path_mass.sum(axis=1)[:, None]


def system(teacher_vote, student_vote, teacher_paths, student_paths, actual, depth, source_mass):
    columns = teacher_vote.shape[1]
    questions = columns // 6
    assert teacher_vote.shape == (len(source_mass), columns) and columns % 6 == 0
    space = teacher_paths @ source_mass
    weight = np.sqrt((actual @ source_mass).clip(MIN_PATH) / (1 + int(depth[-1])))
    targets = conditional_vote(teacher_vote, teacher_paths, source_mass)
    paths = student_paths / space[:, None]
    # Zero linear residual represents exact conditional predictive probabilities.
    discrepancy = (student_vote[None] - targets[:, None]) * paths[:, :, None]
    linear = (discrepancy * (weight / np.sqrt(questions))[:, None, None])
    linear = linear.transpose(0, 2, 1).reshape(-1, len(student_vote))
    # Match overall branch odds as well as the response law within every branch.
    linear = np.vstack((linear, .20 * (paths - 1.) * weight[:, None]))

    best_two = np.argsort(-targets.reshape(-1, questions, 6).round(11),
                          axis=2, kind="stable")[:, :, :2]
    branch, board = np.indices(best_two.shape[:2])
    first, second = (6 * board + best_two[:, :, q] for q in range(2))
    lead = targets[branch, first] - targets[branch, second]
    scale = np.sqrt(MARGIN_WEIGHT / questions) * weight[:, None]
    use = (lead >= 1.e-6) & (lead <= NEAR_TIE)
    contrast = student_vote[:, first] - student_vote[:, second]
    hinges = (contrast.transpose(1, 2, 0) * paths[:, None] * scale[:, :, None])[use]
    goals = (np.minimum(.12, lead) * scale)[use]
    return linear, hinges, goals


def fit(linear, hinges, goals, original, with_margin):
    count = len(original)
    assert count == WIDTH and linear.shape[1] == count
    floor = MIN_WEIGHT
    free = 1. - count * floor
    prior = simplex((original - floor) / free)
    free_design = free * linear
    affine = floor * linear.sum(axis=1)
    smooth = free_design.T @ free_design + RIDGE * np.eye(count)
    rhs = RIDGE * prior - free_design.T @ affine
    curvature = smooth
    if with_margin:
        active = free * hinges
        target = goals - floor * hinges.sum(axis=1)
        curvature = smooth + active.T @ active
    step = 1. / float(np.abs(curvature).sum(axis=1).max())
    q = prior.copy()
    for _ in range(ITERATIONS):
        gradient = smooth @ q - rhs
        if with_margin:
            gradient += active.T @ np.minimum(active @ q - target, 0.)
        q = simplex(q - step * gradient)
    return positive(floor + free * q)


def score(source, target, weights, actual, depth, mass):
    n = len(depth)
    reference = conditional_vote(source[0], source[1], mass).reshape(n, -1, 6)
    got = conditional_vote(target[0], target[1], weights).reshape(reference.shape)
    answers = got.round(11).argmax(axis=2)
    truth_mass = np.take_along_axis(reference, answers[:, :, None], axis=2)[:, :, 0]
    regret = (reference.max(axis=2) - truth_mass).mean(axis=1)
    distance = .5 * np.abs(reference - got).sum(axis=2).mean(axis=1)
    importance = actual @ mass
    k = int(depth[-1])
    # Report present and expected deepest-prefix error on separate public probes.
    return [float(distance[0]), float(importance[depth == k] @ distance[depth == k]),
            float(regret[0]), float(importance[depth == k] @ regret[depth == k])]


def legal_retention(actor, head):
    if head is None:
        return False
    for item, allowed, exact in actor.samples:
        if exact and not allowed[item[4][choices(head, item[3], item[-1])]].all():
            return False
    return True


def construct(actor, full, full_mass, current_head, old_head, clock):
    tick = clock % PERIOD
    assert tick in WRITES
    source_mass = np.asarray(full_mass)
    assert abs(float(source_mass.sum()) - 1.) < 1e-9 and (source_mass >= 0).all()
    rate = float(np.clip(actor.rates @ actor.prior, 1e-4, .4999))
    waiting = due_receipts(actor, clock)
    full_actual, full_update, depth = likelihoods(outcome_columns(full, waiting), rate)
    fit_queries, check_queries = (public(stage)[0] for stage in (True, False))
    full_fit, full_check = ballots(full, fit_queries), ballots(full, check_queries)
    supported = tick == WRITES[1] and old_head is not None and legal_retention(actor, old_head[0])
    options = [current_head]
    metrics = []
    work = []
    for choice, (theta, original_mass) in enumerate(
            (current_head, old_head) if supported else (current_head,)):
        _, update, tested = likelihoods(outcome_columns(theta, waiting), rate)
        assert np.array_equal(tested, depth)
        fit_board, check_board = ballots(theta, fit_queries), ballots(theta, check_queries)
        linear, hinge, bound = system(full_fit, fit_board, full_update, update, full_actual, depth, source_mass)
        work.append([len(theta), len(linear), len(hinge)])
        targets = ((original_mass, fit(linear, hinge, bound, original_mass, False),
                    fit(linear, hinge, bound, original_mass, True)) if choice == 0 else
                   (fit(linear, hinge, bound, original_mass, True),))
        for fitted in targets:
            metrics.append(score((full_check, full_update), (check_board, update), fitted,
                                 full_actual, depth, source_mass))
        options.extend((theta, fitted) for fitted in targets[int(choice == 0):])
    rows = np.asarray(metrics).round(9)
    p = full_actual @ source_mass
    vector = np.c_[rows, rows - rows[0], np.repeat([[rate, len(waiting) / DELAY,
                                                    actor.epoch / 19, float(p.max())]], len(rows), axis=0)]
    feature = np.column_stack((np.eye(len(METHODS))[:len(rows)], vector))
    record = {"clock": clock, "base": 0, "features": feature.round(9).tolist(),
              "metrics": rows.tolist(), "rate": round(rate, 12), "sources": [s for s, _, _ in waiting],
              "paths": len(depth), "teacher": len(full), "retention": supported, "work": work}
    return options, record


def preferred(name, record, seed, trained):
    count = len(record["metrics"])
    if name in METHODS:
        option = METHODS.index(name)
        return option if option < count else 2
    if name == "margin-random":
        return Random(f"conditional-margin-v1:{seed}:{record['clock']}").randrange(count)
    if name == "margin-rule":
        scores = np.asarray(record["metrics"]) @ np.array([.25, .35, 1., 2.])
        target = int(scores.round(10).argmin())
        return target if scores[0] - scores[target] > .0025 else 0
    assert name == "margin-learned" and trained is not None
    return pick(record, trained[str(record["clock"] % PERIOD)]["predictor"])


def train(histories):
    folds = [j // 3 % FOLDS for j in range(len(histories))]
    result = {}
    for tick in WRITES:
        data = [[(r["design"], [p["score"] for p in r["paths"]])
                 for r in hist["pairs"] if r["design"]["clock"] % PERIOD == tick] for hist in histories]
        outer = []
        for fold in range(FOLDS):
            recipe, _ = fit_stage([p for p, j in zip(data, folds, strict=True) if j != fold])
            diff = np.zeros(3, dtype=int)
            changed = 0
            for history, j in zip(data, folds, strict=True):
                if j != fold:
                    continue
                for design, scores in history:
                    action = pick(design, recipe)
                    changed += int(action != 0)
                    diff += np.asarray(scores[action]) - scores[0]
            outer.append({"fold": fold, "changes": changed, "delta": diff.tolist(), "utility": round(value(diff), 8)})
        recipe, _ = fit_stage(data)
        result[str(tick)] = {"predictor": recipe, "outer": outer}
    return result
