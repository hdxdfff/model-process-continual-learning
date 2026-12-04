"""Receipt-calibrated confidence and within-state causal readout selection."""

from functools import lru_cache
from random import Random

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, PERIOD
from scripts.autonomy_opening_reissue_prior import MARGIN, REWARD, RIDGE
from scripts.autonomy_second_proof_readout import MODES, centered, decoder_weights, estimate, selected


LAST = 20
PRIMARY = "causal-disagreement"
CALIBRATED = "calibrated-confidence"
RAW = "raw-confidence"
PUBLIC = "receipt-mixture"
EQUAL = "fixed-equal-readout"
NUMERIC = "fixed-numeric-readout"
RANDOM = "random-readout"
RULES = (NUMERIC, EQUAL, PUBLIC, RAW, CALIBRATED, RANDOM, PRIMARY)
CAL_RIDGE = 4.
EPS = .015


def deadline(clock):
    return CLOCK[0] <= clock % PERIOD <= LAST


def context(item, opinion, recurrence, samples):
    # All features are available before the current answer is submitted.
    geometry = np.asarray(item[3])
    dispersion = np.linalg.norm(geometry - geometry.mean(axis=0), axis=1)
    period = opinion["clock"] % PERIOD
    return np.array([
        1., period / LAST, float(period >= CLOCK[1]), float(recurrence),
        opinion["error"] * 10., samples / PERIOD,
        min(float(dispersion.mean()) / 2., 2.),
        min(float(dispersion.max()) / 3., 2.),
        abs(opinion["odds"]) / 3.5,
    ]).round(10)


def confidence_arrays(opinion, context):
    law = np.asarray(opinion["laws"])
    modes = decoder_weights(opinion["odds"])[:, None]
    mixtures = law[0] + modes * (law[1] - law[0])
    mode = np.arange(len(MODES))
    label = opinion["candidates"]
    confidence = mixtures[mode, label]
    sorted_mass = np.sort(mixtures, axis=-1)
    margin = sorted_mass[:, -1] - sorted_mass[:, -2]
    entropy = -np.sum(mixtures * np.log(np.clip(mixtures, 1e-16, 1.)), axis=1) / np.log(6.)
    primary = confidence[:2]
    pool = np.array([
        primary.mean(), abs(primary[0] - primary[1]), float(np.abs(law[0] - law[1]).sum() / 2.),
        float(label[0] == label[1]), float(margin[:2].mean()), float(entropy[:2].mean())
    ])
    public = np.asarray(context)
    common = np.r_[public, pool]
    features = np.stack([
        np.r_[common, confidence[k], margin[k], entropy[k], law[:, c].mean(),
              confidence[k] - law[:, c].mean(), (confidence[k] - .5) * context[2]]
        for k, c in enumerate(label)
    ])
    return {"raw": confidence.round(10), "shared": common.round(10), "public": public,
            "own": features.round(10), "mixture": mixtures}


def calibration_table(cases):
    own, shared, public, target = [], [], [], []
    for entry in cases:
        row, data = entry["opinion"], entry["features"]
        arrays = confidence_arrays(row, data)
        error = row["error"]
        assert 0. < error < .5 and all(type(bit) is bool for bit in entry["bits"])
        target.append((np.asarray(entry["bits"]) - error) / (1. - 2. * error))
        own.append(arrays["own"])
        shared.append(np.tile(arrays["shared"], (len(MODES), 1)))
        public.append(np.tile(arrays["public"], (len(MODES), 1)))
    return {name: np.asarray(rows) for name, rows in
            (("own", own), ("shared", shared), ("public", public), ("target", target))}


def calibrate_fit(table, mask):
    out = {}
    target = table["target"][mask].ravel()
    for name in ("own", "shared", "public"):
        features = table[name][mask]
        design = features.reshape(-1, features.shape[-1])
        gram = design.T @ design
        regularization = CAL_RIDGE * np.eye(gram.shape[0])
        regularization[0, 0] = 0.
        out[name] = np.linalg.solve(gram + regularization, design.T @ target).round(10).tolist()
    out["constant"] = float(np.clip(np.mean(target), EPS, 1. - EPS).round(10))
    out["train_predictions"] = len(target)
    return out


def forecasts(opinion, features, params):
    design = confidence_arrays(opinion, features)
    result = {"raw": design["raw"].tolist(),
              "pooled_raw": float(design["raw"][:2].mean().round(10))}
    if params is not None:
        for name in ("own", "shared", "public"):
            prediction = design[name] @ np.asarray(params[name])
            value = np.clip(prediction, EPS, 1. - EPS).round(10)
            result[name] = value.tolist()
        result["constant"] = params["constant"]
    return result


def action_design(opinion, features, predicted, base):
    model = confidence_arrays(opinion, features)
    p = np.asarray(predicted["own"])
    raw = np.asarray(predicted["raw"])
    odds = opinion["odds"] / 3.5
    mode = decoder_weights(opinion["odds"])
    labels = opinion["candidates"]
    return np.stack([
        np.r_[k == base, mode[k], p[k], p[k] - p[base], raw[k], raw[k] - raw[base], odds * mode[k],
              mode[k] * features[2], mode[k] * features[3], p[k] * features[2],
              model["own"][k, -3], model["own"][k, -2], features[1] * (p[k] - p[base])]
        for k in range(len(MODES))
    ]).round(10)


def action_map(candidates, base):
    # A route label has no effect on future evidence when the submitted answer is unchanged.
    reps = {}
    for k in (base, *range(len(MODES))):
        reps.setdefault(candidates[k], k)
    return [reps[k] for k in candidates]


def decide(arm, opinion, data, base, predicted, fitted, seed):
    label = opinion["candidates"]
    representatives = action_map(label, base)
    if len(set(label)) == 1 or not deadline(opinion["clock"]):
        return base, []
    scores = []
    if arm == NUMERIC:
        outcome = 1
    elif arm == EQUAL:
        outcome = 2
    elif arm == PUBLIC:
        outcome = 3
    elif arm == RANDOM:
        outcome = Random(f"disagreement-readout-v1:{seed}:{opinion['clock']}").choice(sorted(set(representatives)))
    elif arm in (RAW, CALIBRATED):
        values = np.asarray(predicted["raw" if arm == RAW else "own"])
        outcome = int(values.argmax())
        outcome = outcome if values[outcome] > values[base] + .015 else base
        scores = values.tolist()
    elif arm == PRIMARY:
        matrix = action_design(opinion, data, predicted, base)
        values = (matrix @ np.asarray(fitted["coefficients"])).round(9)
        outcome = int(values.argmax())
        outcome = outcome if values[outcome] > values[base] + fitted["margin"] else base
        scores = values.tolist()
    else:
        outcome = base
    return representatives[outcome], scores


def weights(cases):
    # Ridge sees centered contrasts in matched action values, with equal history-level folds.
    values = np.asarray([q["value"] for q in cases], dtype=int)
    return values, centered(values[..., :3] @ REWARD)


def fit(histories):
    every = [list(item["training"]) for item in histories]
    group = np.array([(i // 3) % 4 for i, row in enumerate(every) for _ in row])
    cases = [q for row in every for q in row]
    active = np.asarray([len(q["branches"]) > 1 for q in cases])
    base = np.asarray([q["base"] for q in cases])
    maps = np.asarray([action_map(q["opinion"]["candidates"], q["base"]) for q in cases])
    values, centered_value = weights(cases)
    clock = np.asarray([q["opinion"]["clock"] for q in cases])
    actions = np.arange(len(cases))

    table = calibration_table(cases)

    @lru_cache(maxsize=None)
    def fit_groups(groups):
        return calibrate_fit(table, np.isin(group, groups))

    def calibrate(mask):
        return fit_groups(tuple(sorted(set(group[mask]))))

    def matrix(indices, cal):
        return np.stack([
            action_design(cases[j]["opinion"], cases[j]["features"],
                          forecasts(cases[j]["opinion"], cases[j]["features"], cal), cases[j]["base"])
            for j in indices
        ])

    def summaries(mask, pick):
        ix = actions[mask]
        decisions = maps[ix, pick.flat]
        diff = values[ix, decisions] - values[ix, base[mask]]
        return [*diff.sum(axis=0).tolist(), int((decisions != base[mask]).sum()),
                int(diff[clock[mask] % PERIOD >= CLOCK[1], 0].sum())]

    def design_split(mask):
        splits = {}
        for k in sorted(set(group[mask])):
            test = mask & (group == k)
            train = mask & ~test
            prediction = calibrate(train)
            # Cross-fit the features on the action training partition itself.
            cross = {}
            for j in sorted(set(group[train])):
                local = train & (group == j) & active
                indices = actions[local]
                cross[j] = (indices, matrix(indices, calibrate(train & (group != j))))
            ix = np.concatenate([v[0] for v in cross.values()])
            xx = np.concatenate([v[1] for v in cross.values()])
            splits[k] = (ix, centered(xx), actions[test & active], matrix(actions[test & active], prediction))
        return splits

    def tune(mask):
        splits = design_split(mask)
        trials = []
        for ridge in RIDGE:
            for margin in MARGIN:
                result = base.copy()
                for ix, x, target, data in splits.values():
                    result[target] = selected(data, base[target], estimate(x, centered_value[ix], ridge), margin)
                delta = summaries(mask, result[mask])
                score = [round(float(np.asarray(delta[:3]) @ REWARD), 7), delta[0], -delta[1], -delta[-2], ridge, margin]
                trials.append({"ridge": ridge, "margin": margin, "delta": delta, "rank": score})
        return max(trials, key=lambda q: q["rank"]), trials

    def train(mask, ridge):
        xs, ys = [], []
        for k in sorted(set(group[mask])):
            test = mask & (group == k)
            sub = actions[test & active]
            xs.append(centered(matrix(sub, calibrate(mask & ~test))))
            ys.append(centered_value[sub])
        return estimate(np.concatenate(xs), np.concatenate(ys), ridge).round(10)

    path, outer, calibration = base.copy(), [], []
    for k in range(4):
        which = group == k
        chosen, _ = tune(~which)
        coefficient = train(~which, chosen["ridge"])
        indices = actions[which & active]
        fitted = calibrate(~which)
        path[indices] = selected(matrix(indices, fitted), base[indices], coefficient, chosen["margin"])
        calibration.append(fitted)
        outer.append({"fold": k, "ridge": chosen["ridge"], "margin": chosen["margin"],
                      "delta": summaries(which, path[which])})
    everything = np.ones(len(cases), dtype=bool)
    chosen, trials = tune(everything)
    return {
        "calibration": calibrate(everything),
        "selection": {"coefficients": train(everything, chosen["ridge"]).tolist(), "margin": chosen["margin"],
                      "ridge": chosen["ridge"]},
        "outer_calibration": calibration, "nested": outer, "nested_total": summaries(everything, path), "grid": trials,
        "eligible": int(active.sum()), "cases": len(cases),
        "hindsight_first": summaries(everything, values[:, :, 0].argmax(axis=1)),
        "hindsight_fees": summaries(everything, values[:, :, 1].argmin(axis=1)),
    }
