"""Transfer released version predictions through the public reissue law."""

from functools import lru_cache
from math import comb

import numpy as np

from scripts.autonomy_composed_finite_prior import coordinates, fresh
from scripts.autonomy_composed_posterior import choices, prior_observations, stable_prob
from scripts.autonomy_composed_rank import DIM, EPOCHS, PERIOD, TARGET
from scripts.autonomy_composed_receipt_model import log_sum
from scripts.autonomy_early_factor_learning import log_values
from scripts.autonomy_rank_factor_posterior import PULSES, PULSE_PRIOR
from scripts.autonomy_second_proof_readout import centered, estimate, selected


OPTIONS = ("parent", "opening", "matched", "transfer", "planned")
RIDGE = (.3, 1.5, 8.)
MARGIN = (0., .12, .3)
REWARD = np.array([1., -.35, .05])
SAMPLE = 192
DESIGN = 20
QUALIFY = np.array([sum(comb(24, r) * (i / DESIGN) ** r * (1. - i / DESIGN) ** (24 - r)
                       for r in range(TARGET, 25)) for i in range(DESIGN + 1)])
SHARE = .65
PHYSICAL_WRITES = (2, 6)


@lru_cache(maxsize=1)
def public_design():
    rng = np.random.default_rng(16330313)
    basis = rng.normal(size=(SAMPLE // 2, DIM))
    basis = np.concatenate((basis, -basis))
    basis = np.linalg.solve(np.linalg.cholesky(basis.T @ basis / SAMPLE), basis.T).T
    lattice = fresh(rng, SAMPLE // 2)
    probes = prior_observations(DESIGN + 1, "opening-reissue-public-proxies-v1")
    return basis, np.concatenate((lattice, -lattice)), probes


def quantiles(weights, n):
    cdf = np.cumsum(weights)
    return np.searchsorted(cdf, (np.arange(n) + .5) / n).clip(max=len(weights) - 1)


def proposals(old):
    """One symmetric sparse pulse after the most recent published rule."""
    sketch, lattice, _ = public_design()
    if old is None:
        prior, law = coordinates(lattice), np.full(SAMPLE, 1. / SAMPLE)
    else:
        prior, law = old
    weights = (law[:, None] * PULSE_PRIOR).ravel()
    ancestor, pulse = divmod(quantiles(weights, SAMPLE), len(PULSES))
    points = prior[ancestor] + coordinates(PULSES)[pulse]
    points[~points.any(axis=1), 0] = 1.
    origin = points.mean(axis=0)
    relative = points - origin
    shape = relative.T @ relative / SAMPLE
    matched = origin + sketch @ np.linalg.cholesky(shape + np.eye(DIM) * 1e-5).T
    spread = np.array([np.linalg.norm(origin), np.trace(shape), 1. / float(law @ law)])
    prior_mass = np.full(SAMPLE, 1. / SAMPLE)
    return ((points, prior_mass), (matched, prior_mass)), spread


def forecast(points, weights, item):
    code = item[4][choices(points, item[3], item[-1])]
    return np.bincount(code, weights=weights, minlength=6).round(12)


def mixture(actor, origin, alternative, baseline):
    """Reweight a carried law using only the current learner's released masks."""
    points, weights = alternative
    safe = weights > 0
    points, weights = points[safe], weights[safe]
    assert np.isclose(weights.sum(), 1., atol=2e-12)
    ll, eligible, soft, _ = log_values(points, actor.samples, actor.rates, actor.prior)
    seed_ll = log_values(origin, actor.samples, actor.rates, actor.prior)[2]
    ratio = float(log_sum(soft + np.log(weights)) - log_sum(seed_ll) + np.log(len(seed_ll)))
    blended, strength, ess = baseline, 0., 0.
    if eligible.any():
        law = stable_prob(ll[eligible] + np.log(weights[eligible]))
        ess = 1. / float(law @ law)
        strength = min(SHARE, 1. / (1. + np.exp(-np.clip(ratio, -8., 8.)))) * min(1., np.sqrt(ess / 18.))
        cells = points[eligible]
        index = quantiles(law, SAMPLE)
        blended = np.concatenate((baseline[0], cells[index])), np.r_[
            baseline[1] * (1. - strength), np.full(SAMPLE, strength / SAMPLE)]
    return blended, [int(eligible.sum()), round(ess, 9), round(ratio, 9), round(float(strength), 9)]


def plan(data, item, previous, noise):
    """Trade immediate probability against diagnostic value of the queued bit."""
    points, weights = data
    maximum = 2 * SAMPLE
    if len(points) > maximum:
        points, weights = points[quantiles(weights, maximum)], np.full(maximum, 1. / maximum)
    current = item[4][choices(points, item[3], item[-1])]
    p = np.bincount(current, weights=weights, minlength=6)
    rows, ties, codes = public_design()[2]
    public = np.take_along_axis(codes, choices(points, rows, ties), axis=1)
    certificate, queries = public[-1], public[:-1]
    a = np.eye(6)[queries.T].reshape(len(points), -1)
    conditioning = weights * (np.arange(6)[:, None] == certificate)
    if previous is not None:
        card, given = previous
        predicted = card[4][choices(points, card[3], card[-1])]
        earlier = np.where(predicted == given, 1. - noise, noise)
        conditioning = np.concatenate((conditioning * earlier, conditioning * (1. - earlier)))
    values = np.zeros((6, 2))
    for label in sorted(set(map(int, item[4]))):
        signal = np.where(current == label, 1. - noise, noise)
        law = np.concatenate((conditioning * signal, conditioning * (1. - signal)))
        winning = (law @ a).reshape(-1, DESIGN, 6).argmax(axis=-1)
        count = (winning[:, :, None] == queries).sum(axis=1)
        values[label] = [(QUALIFY[count] * law).sum(), (count * law).sum() / DESIGN]
    law, values = p.round(12), values.round(10)
    return response_choice(law, values, item[4]), values.tolist(), law.tolist()


def response_choice(law, values, valid):
    gain = np.asarray(law) + np.asarray(values) @ np.array([1.75, 1.])
    gain[~np.isin(np.arange(6), valid)] = -1.
    return int(gain.round(10).argmax())


def features(prior, matching, reference, spread, item, choice, era, rate, source):
    p = [forecast(*data, item) for data in (reference, prior, matching)]
    f = np.r_[1., era / (EPOCHS - 1), source[0] is not None, source[1] / EPOCHS, rate * 10.,
              np.log1p(spread) / 5., [q.max() for q in p],
              [np.sum(np.abs(p[k] - p[0])) * .5 for k in (1, 2)],
              [q[choice] for q in p], p[1].argmax() != choice, p[2].argmax() != choice]
    return np.kron(np.eye(len(OPTIONS)), f[None]).round(10).tolist(), [q.tolist() for q in p]


def predict(features, fitted):
    scores = (np.asarray(features) @ np.asarray(fitted["coefficient"])).round(9)
    i = int(scores.argmax())
    return (i if scores[i] - scores[0] > fitted["margin"] else 0), scores.tolist()


def fit(histories):
    from scripts.verify_autonomy_hidden_rank_bank import SHIFTS

    design, rows, fold, shifts = [], [], [], []
    for i, item in enumerate(histories):
        for case in item["anchors"]:
            design.append(case["plan"]["features"])
            rows.append([x["value"] for x in case["branches"]])
            fold.append((i // 3) % 4)
            shifts.append(case["plan"]["clock"] // PERIOD in SHIFTS)
    x, y, groups, shift = map(np.asarray, (design, rows, fold, shifts))
    xx, yy = centered(x), centered(y[..., :3] @ REWARD)
    anchor = np.zeros(len(x), dtype=np.int64)
    ids = np.arange(len(x))

    def delta(mask, choice):
        marked = y[ids[mask], choice] - y[mask, 0]
        return [*marked.sum(axis=0).tolist(), int(marked[shift[mask], 1].sum()), int((choice != 0).sum())]

    def choose(use):
        trials = []
        for ridge in RIDGE:
            for margin in MARGIN:
                pick = anchor.copy()
                for j in sorted(set(groups[use])):
                    train = use & (groups != j)
                    test = use & ~train
                    pick[test] = selected(x[test], anchor[test], estimate(xx[train], yy[train], ridge), margin)
                d = delta(use, pick[use])
                rank = [round(float(np.asarray(d[:3]) @ REWARD), 8), d[0], -d[1], -d[-1], ridge, margin]
                trials.append({"ridge": ridge, "margin": margin, "difference": d, "rank": rank})
        return max(trials, key=lambda z: z["rank"]), trials

    full = np.ones(len(x), dtype=bool)
    pick, folds = anchor.copy(), []
    for j in range(4):
        train = groups != j
        data, _ = choose(train)
        pick[~train] = selected(x[~train], anchor[~train], estimate(xx[train], yy[train], data["ridge"]), data["margin"])
        folds.append({"fold": j, "ridge": data["ridge"], "margin": data["margin"], "difference": delta(~train, pick[~train])})
    chosen, grid = choose(full)
    coefficient = estimate(xx, yy, chosen["ridge"]).round(10).tolist()
    return {"coefficient": coefficient, "margin": chosen["margin"], "ridge": chosen["ridge"], "folds": folds,
            "out_of_fold": delta(full, pick), "grid": grid,
            "matched": [delta(full, np.full(len(x), i)) for i in range(len(OPTIONS))],
            "hindsight_first": delta(full, y[:, :, 0].argmax(axis=1)),
            "hindsight_new_fee": delta(full, y[:, :, 1].argmin(axis=1))}
