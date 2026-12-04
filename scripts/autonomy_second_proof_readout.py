"""Compare the two legal answer laws and choose a second-proof/decoder pair."""

from math import exp, log

import numpy as np

from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_condition_before_projection import forecast, study_queries


MODES = ("bank", "live", "half", "receipt-weighted")
RIDGES = (.3, 1.5, 8.)
MARGINS = (0., .05, .12, .24)
REWARD = np.array([1., -.35, .05])
DISCOUNT = .76
SCALE = .7
CLIP = 3.5
EPS = .04


def probabilities(points, weights, item):
    return forecast(points, weights, item).round(12)


def decoder_weights(odds):
    return np.array([0., 1., .5, 1. / (1. + exp(-odds))])


def answer(laws, mode, odds):
    w = decoder_weights(odds)[mode]
    return int(np.round((1. - w) * laws[0] + w * laws[1], 11).argmax())


def observed(laws, value, error, bit=None):
    """Probability under each forecaster of a paid label or an arrived bit."""
    p = np.clip(np.asarray(laws)[:, value], 0., 1.)
    if bit is None:
        return (1. - EPS) * p + EPS / 6.
    p = error + (1. - 2. * error) * p
    return p if bit else 1. - p


def advance(odds, likelihood):
    ratio = log(float(likelihood[1] / likelihood[0]))
    return round(max(-CLIP, min(CLIP, DISCOUNT * odds + SCALE * ratio)), 11)


def measurements(points, weights, menu, queries):
    table, ties, codes = queries
    votes = np.take_along_axis(codes, choices(points, table, ties), axis=1)
    rows = len(table)
    encoded = votes + 6 * np.arange(rows)[:, None]
    histograms = []
    for card in menu:
        label = card[4][choices(points, card[3], card[-1])]
        bins = encoded + 6 * rows * label
        counts = np.bincount(bins.ravel(), weights=np.tile(weights, rows),
                             minlength=36 * rows).reshape(6, rows, 6)
        histograms.append(counts)
    return np.asarray(histograms)


def offer_features(bank, live, menu, item, noise, odds, age, recurring):
    """Use only the current board, legal offers and the two released beliefs."""
    faces, offsets, codes = study_queries()
    queries = (np.concatenate((item[3][None], faces)),
               np.concatenate((item[-1][None], offsets)),
               np.concatenate((item[4][None], codes)))
    bb, nn = [measurements(*z, menu, queries) for z in (bank, live)]
    p, q = (x[:, :, 0].sum(axis=-1) for x in (bb, nn))
    laws = np.stack((p, q), axis=1)
    existing = [np.stack([x.sum(axis=0) for x in src]) for src in (bb, nn)]
    marginals, other = [x.max(axis=-1) for x in existing]
    mean_marginal = ((existing[0] + existing[1]) * .5).max(axis=-1)
    risk = []
    values = []
    context = np.array([odds / CLIP, noise * 10., age, float(recurring)])
    for k in range(len(menu)):
        pb, pn = p[k], q[k]
        a = np.abs(pb - pn).sum() * .5
        ent = -np.array([z @ np.log(np.maximum(z, 1e-12)) for z in (pb, pn)])
        # Joint distributions integrate the proof result before taking the answer.
        modes = []
        for d, weight in enumerate(decoder_weights(odds)):
            joint = (1. - weight) * bb[k] + weight * nn[k]
            reach = joint.max(axis=-1).sum(axis=0)
            anchor = ((1. - weight) * existing[0][k] + weight * existing[1][k]).max(axis=-1)
            delta = reach - anchor
            f = np.r_[1., reach[0], reach[1:].mean(), delta[0], delta[1:].mean(),
                      marginals[k, 0], other[k, 0], mean_marginal[k, 0], a,
                      ent, pb.max(), pn.max(), context, delta[1:].mean() * context]
            # Mode-specific coefficients allow different utilities at the same option.
            z = np.zeros((len(MODES), len(f)))
            z[d] = f
            modes.append(z.ravel().round(10).tolist())
            if d == 2:
                risk.append(round(float((reach[0] + reach[1:].mean()) * .5), 10))
        values.append(modes)
    return {"features": values, "law": laws.round(12).tolist(), "risk": risk,
            "odds": odds, "error": round(noise, 12), "recurring": recurring}


def pick(base, data, fitted):
    mat = np.asarray(data["features"]).reshape(4 * len(MODES), -1)
    score = (mat @ np.asarray(fitted["coefficient"])).round(9)
    anchor = base * len(MODES)
    best = int(score.argmax())
    chosen = best if score[best] - score[anchor] > fitted["margin"] else anchor
    return (*divmod(chosen, len(MODES)), score.tolist())


def stage_arrays(histories):
    records, grades, anchor, groups, changed = [], [], [], [], []
    from scripts.verify_autonomy_hidden_rank_bank import SHIFTS

    for i, trace in enumerate(histories):
        for case in trace["anchors"]:
            matrix = case["plan"]["design"]["features"]
            records.append(np.asarray(matrix).reshape(4 * len(MODES), -1))
            grades.append([q["value"] for q in case["branches"]])
            anchor.append(case["plan"]["base"] * len(MODES))
            groups.append((i // 3) % 4)
            changed.append(case["plan"]["clock"] // 25 in SHIFTS)
    return (np.asarray(records), np.asarray(grades), np.asarray(anchor), np.asarray(groups),
            np.asarray(changed))


def centered(array):
    return array - array.mean(axis=1, keepdims=True)


def estimate(x, y, ridge):
    shape = x.reshape(-1, x.shape[-1])
    return np.linalg.solve(shape.T @ shape + ridge * np.eye(shape.shape[-1]), shape.T @ y.ravel())


def selected(x, base, coef, margin):
    scores = (x @ np.asarray(coef)).round(9)
    rows = np.arange(len(scores))
    best = scores.argmax(axis=1)
    take = np.where(scores[rows, best] - scores[rows, base] > margin, best, base)
    return take


def log_value(raw, base, choice, shift):
    ix = np.arange(len(base))
    delta = raw[ix, choice] - raw[ix, base]
    return [*delta.sum(axis=0).tolist(), int(delta[shift, 1].sum()),
            int((choice // 4 != base // 4).sum()), int((choice % 4 != base % 4).sum())]


def fit(histories):
    records, raw, anchors, groups, shift = stage_arrays(histories)
    px, py = centered(records), centered(raw @ REWARD)
    ix = np.arange(len(anchors))
    trials = tuple((a, b) for a in RIDGES for b in MARGINS)

    def optimize(mask):
        table = []
        for ridge, margin in trials:
            predictions = np.zeros(len(anchors), dtype=np.int64)
            for fold in sorted(set(groups[mask])):
                train, held = mask & (groups != fold), mask & (groups == fold)
                co = estimate(px[train], py[train], ridge)
                predictions[held] = selected(records[held], anchors[held], co, margin)
            totals = log_value(raw[mask], anchors[mask], predictions[mask], shift[mask])
            rank = [round(float(np.asarray(totals[:3]) @ REWARD), 8), totals[0],
                    -totals[1], -totals[4] - totals[5], ridge, margin]
            table.append({"ridge": ridge, "margin": margin, "difference": totals, "rank": rank})
        return max(table, key=lambda a: a["rank"]), table

    nested = []
    choice = np.zeros(len(anchors), dtype=np.int64)
    for fold in range(4):
        train = groups != fold
        config, _ = optimize(train)
        coef = estimate(px[train], py[train], config["ridge"])
        choice[~train] = selected(records[~train], anchors[~train], coef, config["margin"])
        nested.append({"fold": fold, "ridge": config["ridge"], "margin": config["margin"],
                       "difference": log_value(raw[~train], anchors[~train], choice[~train], shift[~train])})
    config, table = optimize(np.ones(len(groups), dtype=bool))
    coef = estimate(px, py, config["ridge"])
    base_mode = [[x["plan"]["base"] * 4 + k for q in histories for x in q["anchors"]] for k in range(4)]
    risk_mode = np.asarray([int(np.argmax(x["plan"]["design"]["risk"])) * 4 + 3
                            for q in histories for x in q["anchors"]])
    best_net = (raw @ REWARD).argmax(axis=-1)
    # Conditional on a recorded fixed prefix, solely for diagnosing headroom.
    ceiling = raw[:, :, 0].argmax(axis=-1)
    measures = {"fixed": [log_value(raw, anchors, np.asarray(a), shift) for a in base_mode],
                "risk": log_value(raw, anchors, risk_mode, shift),
                "hindsight_net": log_value(raw, anchors, best_net, shift),
                "hindsight_first": log_value(raw, anchors, ceiling, shift),
                "reference": raw[ix, anchors].sum(axis=0).tolist()}
    return {"coefficient": coef.round(10).tolist(), "ridge": config["ridge"], "margin": config["margin"],
            "folds": nested, "difference": log_value(raw, anchors, choice, shift),
            "grid": table, "measures": measures}
