"""Audit the four-card receipt experiments independently and fit their development selector."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_causal_refresh import predicted, regress
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_hidden_rank_bank import binding
from scripts.run_autonomy_weight_receipt_forks import (
    CARDS, FEATURES, MODES, inputs, play_forks, play_prefixes, selected_phases,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


CENSOR = PERIOD + len(CLOCK)
RIDGES = (1., 8., 32., 128.)
MARGINS = (.025, .15, .35, .60)
FEEDBACK_WEIGHTS = (.15, .35, .65)


def grade(part, view, main, world, truth, errors):
    begin = view["clock"]
    end = (begin // PERIOD + 1) * PERIOD
    rows = part["rows"]
    history = {j: tuple(main[j][1:3]) for j in range(max(0, begin - DELAY), begin)}
    assert len(rows) == end - begin
    future_buys, uses, same_numeric, first = 0, [], 0, 0
    achieved = view["already_attained"]
    fees = view["receipts_before"]
    paid = {}
    for tick, record in zip(range(begin, end), rows, strict=True):
        t, answer, target, received, bought, response, panel, route, numeric = record
        assert t == tick and target == independent_answer(world["tasks"][t], truth)
        matched = history.get(t - DELAY)
        assert received is None if matched is None else received == ((matched[0] == matched[1]) ^ (t - DELAY in errors))
        fees += int(received is not None)
        history[t] = answer, target
        if t % PERIOD in CLOCK:
            card = world["offer"][str(t)][bought]
            assert response == independent_answer(card, truth)
            if t == begin:
                assert bought == part["choice"]
            paid[t] = (bought, response)
            future_buys += 1
            fees += 1
        else:
            assert bought is None and response is None
        if panel >= TARGET and achieved is None:
            achieved = [t, fees]
        assert 0 <= panel <= 24 and route in ("numeric", "parameters", "dsl")
        if route == "parameters":
            uses.append(int(numeric == target) - int(answer == target))
        first += int(answer == target)
        same_numeric += int(numeric == target)
    assert first == sum(a == y for a, y in (history[k] for k in range(begin, end)))
    assert achieved == part["milestone"] and future_buys == sum(q >= begin % PERIOD for q in CLOCK)
    assert paid == {p[0]: (p[2], independent_answer(world["offer"][str(p[0])][p[2]], truth))
                    for p in part["actions"]}
    writes = [p for p in part["events"] if "write" in p]
    assert [p["clock"] for p in writes] == [p for p in range(begin, end) if p % PERIOD in (2, 6, 8, 17)]
    assert (part["weights_used"] > 0) == part["mode"].endswith("-fast")
    cost = CENSOR if achieved is None else achieved[-1]
    return {"first": first, "numeric_same_state": same_numeric, "parameter_count": len(uses),
            "numeric_delta": sum(uses), "cost": cost, "attained": achieved is not None, "rows": len(rows),
            "weight_changes": part["weights_used"]}


def one(root, cfg, draw, captured, replay):
    seed = captured["seed"]
    view_path, run_path = root / f"forecast-{seed}.json", root / f"run-{seed}.json.gz"
    assert (sha(view_path), sha(run_path)) == (captured["forecast"], captured["branches"])
    views, result = read(view_path), load_gzip(run_path)
    assert views["seed"] == result["seed"] == seed
    if replay:
        anchors, fresh, main = play_prefixes(cfg, draw, seed)
        assert fresh == views and play_forks(anchors, fresh, main) == result
    world, truth, errors = binding(draw, seed)
    main = result["main"]["rows"]
    total, milestones = tally(main, world, truth, errors)
    assert milestones == result["main"]["milestones"]
    assert views["phases"] == selected_phases(seed)
    assert [v["clock"] for v in views["anchors"]] == [e * PERIOD + o for e in views["phases"] for o in CLOCK]
    output = []
    for pose, view in zip(result["forks"], views["anchors"], strict=True):
        clock, ref = view["clock"], view["reference"]
        assert (pose["clock"], pose["prefix"]) == (clock, view["prefix"])
        cards = world["offer"][str(clock)]
        assert view["offers"] == [stamp(card) for card in cards]
        probabilities = np.asarray(view["likelihood"])
        features = np.asarray(view["features"])
        assert probabilities.shape == (CARDS, 6) and features.shape == (CARDS, len(FEATURES))
        assert (probabilities >= 0.).all() and np.allclose(probabilities.sum(axis=1), 1., atol=1e-9, rtol=0.)
        assert np.isfinite(features).all() and ref == int(features[:, 0].argmin())
        winners = [int(np.flatnonzero(example(card)[4] == independent_answer(card, truth))[0]) for card in cards]
        assert [(p["mode"], p["choice"]) for p in pose["branches"]] == [
            (mode, card) for mode in MODES for card in range(CARDS)]
        judged = [grade(p, view, main, world, truth, errors) for p in pose["branches"]]
        assert pose["branches"][ref]["rows"] == main[clock:clock + judged[ref]["rows"]]
        output.append({"clock": clock, "reference": ref, "metrics": judged, "features": view["features"],
                       "winners": winners, "probabilities": view["likelihood"], "prefix": view["prefix"]})
    print("Scored immutable forecast and branches", seed, flush=True)
    return {"seed": seed, "cohort": cfg["name"], "error_count": len(errors), "first": total["first"], "anchors": output}


def candidate(profile, reference, x):
    if not profile["eligible"]:
        return reference, [0.] * len(x)
    design = np.asarray(x) - x[reference]
    score = predicted(profile["fit"], design)
    score = np.round(score[:, 0] + profile["price"] * score[:, 1], 8)
    score = score - score[reference]
    best = int(score.argmax())
    return (best if score[best] >= profile["margin"] else reference), score.tolist()


def fit_stage(rows, offset):
    data = [(r["seed"], a) for r in rows for a in r["anchors"] if a["clock"] % PERIOD == offset]
    histories = np.asarray([seed for seed, _ in data])
    ref = np.asarray([a["reference"] for _, a in data])
    x = np.asarray([a["features"] for _, a in data])
    cases = np.arange(len(ref))
    design = x - x[cases, ref, None]
    outcomes = np.asarray([[[p["first"], -p["cost"]] for p in a["metrics"][:CARDS]] for _, a in data])
    true = outcomes - outcomes[cases, ref, None]
    options = []
    for ridge in RIDGES:
        forecasts = np.empty_like(true, dtype=float)
        for key in sorted(set(histories)):
            mask = histories == key
            params = regress(design[~mask].reshape(-1, len(FEATURES)), true[~mask].reshape(-1, 2), ridge)
            forecasts[mask] = predicted(params, design[mask])
        for price in FEEDBACK_WEIGHTS:
            score = np.round(forecasts[:, :, 0] + price * forecasts[:, :, 1], 8)
            score -= score[cases, ref, None]
            guess = score.argmax(axis=1)
            for margin in MARGINS:
                choice = np.where(score[cases, guess] >= margin, guess, ref)
                first, fee = true[cases, choice].sum(axis=0)
                rank = round(float(first + price * fee), 9)
                options.append((rank, int(first), int(fee), -int((choice != ref).sum()),
                                ridge, price, margin, choice.tolist()))
    gain, correct, feedback, negative_changes, ridge, price, margin, choices = max(options)
    return {"eligible": gain > 0 and correct >= 0 and feedback >= 0, "ridge": ridge, "price": price,
            "margin": margin, "cases": len(ref), "cv_gain": gain, "cv_first": correct, "cv_feedback": feedback,
            "cv_choices": choices, "cv_changes": -negative_changes,
            "fit": regress(design.reshape(-1, len(FEATURES)), true.reshape(-1, 2), ridge)}


def aggregate(rows, clock, indices):
    by_history = [[q for q in r["anchors"] if q["clock"] % PERIOD == clock] for r in rows]
    forecasts = [[q["probabilities"] for q in part] for part in by_history]
    winners = np.asarray([[q["winners"] for q in part] for part in by_history])
    odds = np.asarray(forecasts)
    encoded = np.eye(6)[winners]
    n_suffix = sum(q["metrics"][0]["rows"] for part in by_history for q in part)

    def add(part):
        count, default, changed, free, regret, oracle, best_half, predicted_numeric, same, alternative_fees = (0,) * 10
        for q in part:
            r = q["reference"]
            fast = q["metrics"][:CARDS]
            slow = q["metrics"][CARDS:]
            top = max(fast, key=lambda m: (m["first"], -m["cost"]))
            cross = max(range(CARDS), key=lambda i: (q["features"][i][4], i == r))
            count += fast[r]["rows"]
            default += fast[r]["first"]
            changed += sum(p["first"] for p in fast)
            free += sum(p["first"] for p in slow)
            oracle += top["first"]
            alternative_fees += fast[cross]["cost"] - fast[r]["cost"]
            regret += fast[r]["cost"] - top["cost"]
            best_half += fast[cross]["first"]
            predicted_numeric += sum(p["numeric_same_state"] for p in fast)
            same += sum(p["parameter_count"] for p in fast)
        return count, default, changed, free, oracle, regret, best_half, alternative_fees, predicted_numeric, same

    study = np.asarray([add(p) for p in by_history], dtype=int)
    _, default, fast, fixed, ceiling, fees, cross, cv_fees, numeric, parameter_rows = study.sum(axis=0)
    boot = study[indices].sum(axis=1)
    variance = {
        "fast_vs_fixed": ci(100 * (boot[:, 2] - boot[:, 3]) / (boot[:, 0] * CARDS), 100 * (fast-fixed)/(n_suffix*CARDS)),
        "numerical_shadow_vs_fast": ci(100 * (boot[:, 8] - boot[:, 2]) / boot[:, 9], 100 * (numeric-fast)/parameter_rows),
        "cross_split_vs_rule": ci(100 * (boot[:, 6] - boot[:, 1]) / boot[:, 0], 100 * (cross-default)/n_suffix),
    }
    return {"suffix_rows": int(n_suffix), "fixed_first": int(fixed), "fast_first": int(fast),
            "first_per_mode": int(n_suffix*CARDS), "reference": int(default), "best_hindsight": int(ceiling),
            "best_hindsight_feedback_saved": int(fees), "split_choice": int(cross), "split_choice_extra_feedback": int(cv_fees),
            "numerical_shadow": int(numeric), "parameter_rows": int(parameter_rows),
            "paired": variance, "card_observations": int(winners.size),
            "card_brier": round(float(((encoded-odds)**2).sum(axis=-1).mean()), 9),
            "card_log_loss": round(float(-np.log(np.maximum(1e-8, (encoded*odds).sum(axis=-1))).mean()), 9)}


def verify(root, output, trained, replay, jobs):
    cfg, draw = inputs(root)
    entries = read(root / "capture.json")["history"]
    assert [e["seed"] for e in entries] == draw["seeds"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(one, [root]*len(entries), [cfg]*len(entries), [draw]*len(entries),
                             entries, [replay]*len(entries)))
    indices = samples_by_history(rows, cfg["bootstrap"])
    summary = {str(clock): aggregate(rows, clock, indices) for clock in CLOCK}
    model = {str(clock): fit_stage(rows, clock) for clock in CLOCK}
    durable(trained, {"parent": sha(root/"input.json"), "features": list(FEATURES), "model": model})
    report = {"parent": sha(root/"input.json"), "main_first": [sum(r["first"] for r in rows), len(rows)*cfg["tasks"]],
              "windows": summary, "histories": rows, "aggregate_worker_time": round(sum(e["seconds"] for e in entries), 6),
              "fit": {k: {i:j for i,j in m.items() if i not in ("fit","cv_choices")} for k,m in model.items()}}
    durable(output, report)
    print(summary, report["fit"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=lambda path: Path(path).resolve())
    p.add_argument("--out", type=lambda path: Path(path).resolve(), required=True)
    p.add_argument("--fit", type=lambda path: Path(path).resolve(), required=True)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--jobs", default=4, type=int)
    q = p.parse_args()
    verify(q.root, q.out, q.fit, q.replay, q.jobs)
