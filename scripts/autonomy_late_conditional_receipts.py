"""Predict the value of an answer and of its delayed, lawful weak feedback."""

from functools import lru_cache
from hashlib import sha256
from itertools import product

import numpy as np

from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD
from scripts.autonomy_second_proof_readout import decoder_weights


REFERENCE = "late-parent"
FIXED = "late-fixed-mixture"
RANDOM = "late-random-label"
PUBLIC = "late-public-forecast"
MARGINAL = "late-marginal-receipt"
CONDITIONAL = "late-conditional-receipt"
DIRECT = "late-learned-answer"
PRIMARY = "late-learned-full"
CURRENT = (REFERENCE, FIXED, RANDOM, PUBLIC, MARGINAL, CONDITIONAL, DIRECT, PRIMARY)
PROBES = 12
RIDGES = (.5, 2., 12.)
MARGINS = (.02, .09, .22)
COST = np.array([1., 1., 1., -.35, .05])
PROXY_COEFFICIENT = .65


@lru_cache(maxsize=1)
def questions():
    return prior_observations(PROBES, "late-conditional-receipt-rehearsal-v1")


def portfolio(opinion):
    law = np.asarray(opinion["laws"])
    blend = decoder_weights(opinion["odds"])
    mixtures = ((1. - blend[:, None])*law[0] + blend[:, None]*law[1]).round(12)
    roots = sorted(set(opinion["candidates"]))
    viable = set(roots)
    for p in mixtures[[0, 1, 3]]:
        top, runner = np.argsort(-p, kind="stable")[:2]
        if p[runner] >= .08 and p[runner] >= .21*p[top]:
            viable.add(int(runner))
    return roots, sorted(viable), mixtures


def labels(points, item):
    return item[4][choices(points, item[3], item[-1])]


def waiting(actor, clock):
    return [(t, item, answer) for t, (item, answer) in sorted(actor.pending.items())
            if item is not None and item[0] == actor.epoch and clock < t + DELAY]


@lru_cache(maxsize=4)
def outcomes(width):
    return np.array(list(product((False, True), repeat=width)), dtype=bool)


def table(votes, probes, prior, pending, error):
    """Expected public rehearsal accuracy under actual channel likelihood."""
    ops = pending.shape[0]
    cases = outcomes(ops)
    chance = np.where(pending, 1.-error, error)
    likelihood = np.prod(np.where(cases[..., None], chance, 1.-chance), axis=1)
    joint = likelihood * prior
    one = np.eye(6)[votes]
    then = joint @ one
    rehearsal = joint @ probes
    selected = (joint[:, None, :] * one.T[None, ...]).reshape(-1, len(prior))
    chosen = (selected @ probes).reshape(len(cases), 6, PROBES, 6)
    rehearsal = rehearsal.reshape(len(cases), 1, PROBES, 6)
    event = error * rehearsal + (1.-2.*error) * chosen
    absent = rehearsal - event
    before = rehearsal.max(axis=-1).sum(axis=0).mean(axis=-1)
    conditional = (event.max(axis=-1) + absent.max(axis=-1)).sum(axis=0).mean(axis=-1) - before
    marginal = (event.sum(axis=0).max(axis=-1) + absent.sum(axis=0).max(axis=-1)).mean(axis=-1)
    marginal -= rehearsal.sum(axis=0).max(axis=-1).mean(axis=-1)
    case_mass = joint.sum(axis=1)
    p = then.sum(axis=0)
    centered = then - case_mass[:, None]*p
    spread = (np.square(centered) / np.maximum(case_mass[:, None], 1e-40)).sum(axis=0)
    return np.r_[p[None, :], np.maximum(0., marginal)[None, :],
                 np.maximum(0., conditional)[None, :], np.sqrt(spread)[None, :]], joint.nbytes + selected.nbytes


def packet_form(item, opinion, before, actor, item_history):
    clock, base = opinion["clock"], before
    parents, legal, laws = portfolio(opinion)
    head, mass = item_history
    points = np.concatenate((head, actor.points))
    proportions = decoder_weights(opinion["odds"])[3]
    prior = np.concatenate(((1.-proportions)*np.asarray(mass), proportions*actor.weights()))
    votes = labels(points, item)
    fields, ties, codes = questions()
    expects = np.take_along_axis(codes, choices(points, fields, ties), axis=1)
    probe_matrix = np.eye(6)[expects.T].reshape(len(points), -1)
    queue = waiting(actor, clock)
    masks = np.asarray([labels(points, doc) == answer for _, doc, answer in queue]).reshape(-1, len(points))
    forecast, temporary = table(votes, probe_matrix, prior, masks, opinion["error"])
    forecast = forecast.round(10)
    work = [len(head), len(points)-len(head), len(queue), temporary + points.nbytes + probe_matrix.nbytes]
    return context(opinion, base, parents, legal, laws, forecast, work, [p[0] for p in queue])


def context(opinion, base, parents, legal, laws, forecast, work, queue):
    steps = max(0, PERIOD - 1 - opinion["clock"] % PERIOD - DELAY + 1)
    entries = []
    for code in legal:
        p, m, c, v = forecast[:, code]
        model_bank, model_live = laws[:2, code]
        weight = laws[3, code]
        support_count = opinion["candidates"].count(code)
        entries.append(np.array([
            1., model_bank, model_live, laws[2, code], weight,
            abs(model_bank-model_live), p, m*20., c*20., (m-c)*20., v,
            float(code in parents), support_count/4., p*steps/PERIOD,
            c*steps*8., p*opinion["error"]*10., v*steps/PERIOD,
            float(code == base), weight*steps/PERIOD,
        ]))
    data = np.vstack(entries)
    data -= data[legal.index(base)]
    return {"clock": opinion["clock"], "base": base, "roots": parents, "legal": legal,
            "forecast": forecast.tolist(), "work": work, "waiting": queue, "features": data.round(10).tolist()}


def pick(arm, record, opinion, seed, fitted):
    base = record["base"]
    options = record["legal"]
    if arm == REFERENCE or len(options)==1:
        return base, []
    if arm == RANDOM:
        h = sha256(f"late-conditional-receipt-action-v1:{seed}:{record['clock']}".encode()).digest()
        return options[int.from_bytes(h[:8],"big") % len(options)], []
    _, _, laws = portfolio(opinion)
    if arm == FIXED:
        scores = .25* laws[0, options] + .75* laws[1, options]
        margin = 0.
    elif arm == PUBLIC:
        scores = np.asarray(record["forecast"])[0, options]
        margin = .02
    elif arm in (MARGINAL, CONDITIONAL):
        estimates = np.asarray(record["forecast"])
        horizon = max(0, PERIOD - (record["clock"] % PERIOD + DELAY))
        index = 1 if arm == MARGINAL else 2
        scores = estimates[0, options] + PROXY_COEFFICIENT*horizon*estimates[index, options]
        margin = .02
    else:
        assert arm in (DIRECT, PRIMARY) and fitted is not None
        policy = fitted[arm]
        scores = np.asarray(record["features"]) @ np.asarray(policy["coefficients"])
        margin = policy["margin"]
    scores = np.asarray(scores).round(9)
    k = int(scores.argmax())
    return (options[k] if scores[k] > scores[options.index(base)] + margin else base), scores.tolist()


def ranking(seed, clock):
    return sha256(f"late-receipt-fork-v1:{seed}:{clock}".encode()).hexdigest()


def group(record):
    return int(len(record["roots"]) > 1)


def fit(histories):
    cases = [c for history in histories for c in history["anchors"]]
    design = []
    masks = []
    targets = []
    for case in cases:
        record = case["record"]
        actions = record["legal"]
        zero = actions.index(record["base"])
        x = np.zeros((6,len(record["features"][0])))
        y = np.zeros((6,len(COST)))
        x[actions] = np.asarray(record["features"])
        value = [case["values"][str(code)] for code in actions]
        y[actions] = np.asarray(value) - value[zero]
        design.append(x)
        targets.append(y)
        masks.append(np.isin(np.arange(6), actions))
    x, y, legal = np.asarray(design), np.asarray(targets), np.asarray(masks)
    folds = np.array([(k//3)%4 for k,h in enumerate(histories) for _ in h["anchors"]])
    base = np.array([c["record"]["base"] for c in cases])
    ii = np.arange(len(cases))
    root_alt = np.asarray([len(c["record"]["roots"])>1 for c in cases])

    def train(indices, penalty, weights):
        v = x[indices][legal[indices]]
        d = (y[indices] @ weights)[legal[indices]]
        return np.linalg.solve(v.T @ v + penalty*np.eye(v.shape[1]), v.T @ d).round(9)

    def apply(coef, j, margin):
        scores = (x[j] * coef).sum(axis=-1).round(9)
        scores[~legal[j]] = -np.inf
        idx = scores.argmax(axis=-1)
        return np.where(scores[np.arange(len(idx)),idx] > margin, idx, base[j])

    def effect(indices, mode):
        value = y[ii[indices],mode].astype(int)
        opportunities = mode != base[indices]
        return [int(np.sum(opportunities)), *value.sum(axis=0).tolist(),
                int(np.sum(opportunities & root_alt[indices]))]

    def grid(train_set, reward):
        cells = []
        for penalty in RIDGES:
            predictions = [(train_set & (folds==k), train(train_set & (folds!=k), penalty, reward))
                           for k in range(4) if np.any(train_set & (folds==k))]
            for margin in MARGINS:
                action = base.copy()
                for choice, coef in predictions:
                    action[choice] = apply(coef, choice, margin)
                result = effect(train_set, action[train_set])
                order = [round(float(np.asarray(result[1:-1]) @ reward),8),
                         result[1], -result[4], -result[0], margin, penalty]
                cells.append((order, penalty, margin, result))
        return max(cells), cells

    all_rows = np.ones(len(cases), dtype=bool)
    model = {}
    for arm, reward in ((DIRECT, np.array([1.,0.,0.,0.,0.])), (PRIMARY,COST)):
        outs = base.copy()
        nested = []
        for k in range(4):
            chosen = folds==k
            (_, penalty, margin, _), _ = grid(~chosen, reward)
            outs[chosen] = apply(train(~chosen, penalty, reward), chosen, margin)
            nested.append({"fold": k, "ridge": penalty, "margin": margin, "effect": effect(chosen, outs[chosen])})
        (_, penalty, margin, _), fitted = grid(all_rows, reward)
        model[arm] = {"ridge": penalty, "margin": margin, "coefficients": train(all_rows, penalty, reward).tolist(),
                      "nested": nested, "out_of_fold": effect(all_rows, outs), "grid": fitted, "cases": len(cases)}
    return model
