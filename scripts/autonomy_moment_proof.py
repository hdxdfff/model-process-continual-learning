"""Forecast the actual compact first write with two observer populations."""

import numpy as np

from scripts.autonomy_composed_passage import PUBLIC, TAIL
from scripts.autonomy_composed_posterior import choices, matrix_support
from scripts.autonomy_composed_receipt_model import MIXED, ReceiptLearner
from scripts.autonomy_composed_refresh_schedule import MASS, support


OBSERVER_POINTS = 768
OBSERVER_KEY = 91420381
FEATURES = ("current", "early_accuracy", "target", "residual")
FEE_WEIGHT = .25
REGULARIZATION = (.01, .1, 1.)
MARGINS = (0., .25, .5)
FOLDS = 4


def labels(points, item):
    return item[4][choices(points, item[3], item[-1])]


def compact_forecast(actor, menu, card, price):
    """Use public probes and only the receipt identities already in the queue."""
    assert not actor.enabled and not actor.samples and not actor.closed
    queue = [None if row is None or row[0] != actor.epoch else (row, answer)
             for _, (row, answer) in sorted(actor.pending.items())]
    assert len(queue) <= 3
    rng = np.random.default_rng([actor.seed, actor.epoch, OBSERVER_KEY])
    external = actor.prior_mean + rng.normal(size=(OBSERVER_POINTS, actor.points.shape[1])) @ actor.chol.T
    points = np.concatenate((actor.points, external))
    n = len(actor.points)
    weights = np.zeros((2, len(points)))
    weights[0, :n] = actor.weights()
    weights[1, n:] = 1. / OBSERVER_POINTS
    truth_probes = np.take_along_axis(PUBLIC[2], choices(points, *PUBLIC[:2]), axis=1).T
    current = card is not None and card[0] == actor.epoch
    truth_card = labels(points, card) if current else None
    pending = [None if pair is None else labels(points, pair[0]) == pair[1] for pair in queue]
    rate = float(actor.rates @ actor.prior)
    base = weights[..., None] * actor.prior
    start = actor.save()
    matrix = []
    hypothetical_writes = 0
    for offer in menu:
        outcomes = labels(points, offer)
        first = np.zeros(2)
        means = np.zeros((len(queue) + 1, 2))
        targets = np.zeros_like(means)
        for verdict in np.unique(outcomes):
            trial = ReceiptLearner(actor.seed, price, MIXED)
            trial.restore(start)
            trial.certify_raw(offer, verdict)
            head = support(trial)
            hypothetical_writes += 1
            if current:
                answer = matrix_support(labels(head, card), MASS).round(11).argmax()
                first += weights @ ((outcomes == verdict) & (truth_card == answer))
            readout = np.take_along_axis(PUBLIC[2], choices(head, *PUBLIC[:2]), axis=1)
            paths = [(MASS, base * (outcomes == verdict)[None, :, None], np.zeros(len(points)))]
            for phase in range(len(queue) + 1):
                following = []
                for mass, joint, past in paths:
                    predicted = matrix_support(readout, mass).round(11).argmax(axis=1)
                    correct = (truth_probes == predicted).sum(axis=1)
                    peak = np.maximum(past, TAIL[correct])
                    state = joint.sum(axis=-1)
                    means[phase] += state @ (correct / PUBLIC[0].shape[0])
                    targets[phase] += state @ peak
                    if phase == len(queue):
                        continue
                    if pending[phase] is None:
                        following.append((mass, joint, peak))
                        continue
                    row, answer = queue[phase]
                    head_correct = labels(head, row) == answer
                    for bit in (False, True):
                        update = mass * np.where(head_correct == bit, 1. - rate, rate)
                        chance = np.where((pending[phase] == bit)[:, None], 1. - actor.rates, actor.rates)
                        following.append((update / update.sum(), joint * chance, peak))
                paths = following
        assert np.isfinite(means).all() and np.isfinite(targets).all()
        assert np.min(np.diff(targets, axis=0), initial=0.) >= -2e-12
        residual = (1. - targets[:-1]).sum(axis=0) + 4. * (1. - targets[-1])
        matrix.append(np.stack((first, means.mean(axis=0), targets[-1], residual), axis=1))
    return np.round(np.stack(matrix, axis=1), 10), [n, OBSERVER_POINTS, hypothetical_writes, len(queue)]


def policy_choice(mode, original, forecast, fit):
    if mode == "branch-fit":
        if fit["margin"] is None:
            return original
        data = forecast.transpose(1, 0, 2).reshape(len(forecast[0]), -1)
        strength = (data @ np.asarray(fit["weights"])).round(10)
        margin = fit["margin"]
    else:
        data = forecast[("same-observer", "fresh-observer").index(mode)]
        strength = (data @ np.array([1., 4., 0., -.35])).round(10)
        margin = 0.
    nominated = int(strength.argmax())
    return nominated if strength[nominated] > strength[original] + margin else original


def fit_branches(histories):
    """Select the ridge penalty and switch margin using history-level holdouts."""
    windows = [window for history in histories for window in history["windows"]]
    groups = np.asarray([i // 3 % FOLDS for i, history in enumerate(histories) for _ in history["windows"]])
    raw = np.asarray([w["forecast"] for w in windows])
    assert raw.shape == (len(windows), 2, 4, len(FEATURES))
    x = raw.transpose(0, 2, 1, 3).reshape(len(windows), 4, -1)
    x -= x.mean(axis=1, keepdims=True)
    hits = np.asarray([[result["hits"] for result in w["results"]] for w in windows])
    fees = np.asarray([[result["fee"] for result in w["results"]] for w in windows])
    y = hits - FEE_WEIGHT * fees
    y -= y.mean(axis=1, keepdims=True)
    original = np.asarray([window["original"] for window in windows])
    row = np.arange(len(x))

    def regression(mask, penalty):
        columns = x[mask].reshape(-1, x.shape[-1])
        target = y[mask].ravel()
        scale = np.maximum(columns.std(axis=0), 1e-9)
        z = columns / scale
        return np.linalg.solve(z.T @ z + penalty * len(z) * np.eye(len(scale)), z.T @ target) / scale

    def totals(picks):
        dh = int((hits[row, picks] - hits[row, original]).sum())
        df = int((fees[row, picks] - fees[row, original]).sum())
        switches = int((picks != original).sum())
        return [dh - FEE_WEIGHT * df, dh, df, switches]

    comparisons = [{"penalty": None, "margin": None, "result": totals(original)}]
    for penalty in REGULARIZATION:
        scores = np.zeros_like(y)
        for fold in range(FOLDS):
            mask = groups == fold
            scores[mask] = (x[mask] @ regression(~mask, penalty)).round(10)
        picks = scores.argmax(axis=1)
        for margin in MARGINS:
            selected = np.where(scores[row, picks] > scores[row, original] + margin, picks, original)
            comparisons.append({"penalty": penalty, "margin": margin, "result": totals(selected)})
    rule = max(comparisons, key=lambda c: (c["result"][0], c["result"][1], -c["result"][2], -c["result"][3]))
    final = (np.zeros(x.shape[-1]) if rule["penalty"] is None
             else regression(np.ones(len(x), dtype=bool), rule["penalty"]))
    return {"windows": len(windows), "folds": FOLDS, "fee_weight": FEE_WEIGHT, "rule": rule,
            "margin": rule["margin"], "weights": final.round(10).tolist(), "comparisons": comparisons}
