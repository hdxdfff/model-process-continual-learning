"""Regrade first certificate experiments and verify matched budgets."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, independent_answer, stamp
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_moment_proof import FEATURES, OBSERVER_POINTS, fit_branches, policy_choice
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_covariance_calibration import CONTROLS, inputs as parent_inputs
from scripts.run_autonomy_hidden_rank_bank import STEPS, binding
from scripts.run_autonomy_moment_proof import (
    ARMS, FEE_CAP, PRIMARY, WINDOW, development_history, evaluate, inputs,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


def totals(rows, begin, end):
    return sum(answer == gold for _, answer, gold, *_ in rows[begin:end])


def verify_development(prior, development, cfg, *, replay, jobs):
    previous, draw = parent_inputs(prior)
    records = read(prior / "capture.json")["history"]
    source = read(development)
    assert source["previous"] == cfg["parent"] == sha(prior / "input.json")
    assert cfg["development"] == sha(development)
    histories = source["histories"]
    assert [h["seed"] for h in histories] == draw["seeds"]
    assert [h["source"] for h in histories] == [m["file"] for m in records]
    assert fit_branches(histories) == cfg["fit"]
    reference = np.zeros(3, dtype=int)
    optimistic = np.zeros((3, 3), dtype=int)
    first_gains, window_count, switches = [], 0, np.zeros(2, dtype=int)
    for history in histories:
        seed = history["seed"]
        world, truth, faults = binding(draw, seed)
        assert history["error_count"] == len(faults)
        archived = prior / f"run-{seed}.json.gz"
        assert sha(archived) == history["source"]
        original = load_gzip(archived)[COMBINED]
        openings = {d["clock"] // PERIOD for d in original["events"] if d.get("fresh")}
        expected = [e * PERIOD + CLOCK[0] for e in sorted(openings) if WINDOW[0] <= e < WINDOW[1]]
        windows = history["windows"]
        assert [w["clock"] for w in windows] == expected
        world_gain = 0
        for window in windows:
            t, base = window["clock"], window["original"]
            era = t // PERIOD
            start, stop = era * PERIOD, (era + 1) * PERIOD
            actual = original["rows"]
            assert actual[t][4] == base and len(window["open"]) == 64
            prefix = actual[start:t]
            assert len(prefix) == CLOCK[0]
            assert window["prefix_fee"] == sum(r[3] is not None for r in prefix)
            old_target = original["milestones"][era]
            assert window["prefix_target"] == (old_target if old_target is not None and old_target[0] < t else None)
            forecast = np.asarray(window["forecast"])
            assert forecast.shape == (2, 4, len(FEATURES)) and np.isfinite(forecast).all()
            assert window["work"][:2] == [192, OBSERVER_POINTS]
            values = []
            for pick, result in enumerate(window["results"]):
                branch = result["rows"]
                assert [r[0] for r in branch] == list(range(t, stop))
                assert branch[0][4] == pick
                assert branch[CLOCK[1] - CLOCK[0]][4] == result["second"]
                assert stamp(branch) == result["trajectory"]
                assert branch[-1][6] == result["panel"]
                joined = actual[:t] + branch
                target = None
                fees = 0
                for clock in range(start, stop):
                    _, answer, gold, receipt, selected, exact, panel, _, _ = joined[clock]
                    assert gold == independent_answer(world["tasks"][clock], truth)
                    if clock < DELAY:
                        assert receipt is None
                    else:
                        source_time, guess, label, *_ = joined[clock - DELAY]
                        assert receipt is ((guess == label) ^ (source_time in faults))
                    if clock % PERIOD in CLOCK:
                        assert selected in range(4)
                        assert exact == independent_answer(world["offer"][str(clock)][selected], truth)
                    else:
                        assert selected is None and exact is None
                    fees += int(receipt is not None) + int(exact is not None)
                    if target is None and panel >= TARGET:
                        target = [clock, fees]
                assert fees == FEE_CAP and target == result["target"]
                assert result["fee"] == (FEE_CAP if target is None else target[1])
                assert result["hits"] == totals(branch, 0, len(branch))
                assert result["early"] == totals(branch, 0, CLOCK[1] - CLOCK[0])
                if pick == base:
                    assert branch == actual[t:stop] and target == old_target
                values.append([result["hits"], result["fee"], result["early"]])
            assert len(values) == 4
            reference += values[base]
            choices = [max(values, key=lambda v: (v[0], -v[1])),
                       min((v for v in values if v[0] >= values[base][0]), key=lambda v: (v[1], -v[0])),
                       max((v for v in values if v[1] <= values[base][1]), key=lambda v: (v[0], -v[1]))]
            optimistic += choices
            world_gain += choices[0][0] - values[base][0]
            for i, policy in enumerate(("same-observer", "fresh-observer")):
                switches[i] += policy_choice(policy, base, forecast, cfg["fit"]) != base
            window_count += 1
        first_gains.append(world_gain)
    if replay:
        args = ([prior] * len(records), [previous] * len(records), [draw] * len(records),
                [r["seed"] for r in records], [r["file"] for r in records])
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for rebuilt, saved in zip(pool.map(development_history, *args), histories, strict=True):
                assert {k: v for k, v in rebuilt.items() if k != "seconds"} == {
                    k: v for k, v in saved.items() if k != "seconds"}
    return {"windows": window_count, "choices": window_count * 4,
            "sizes": [window_count * (PERIOD - CLOCK[0]), window_count * (CLOCK[1] - CLOCK[0])],
            "original": reference.tolist(), "most_hits": optimistic[0].tolist(),
            "least_fee_at_same_hits": optimistic[1].tolist(), "most_hits_at_same_fee": optimistic[2].tolist(),
            "histories_with_available_first_gain": sum(gain > 0 for gain in first_gains),
            "direct_action_changes": switches.tolist()}


def check_history(root, cfg, draw, item, replay):
    seed = item["seed"]
    path = root / f"run-{seed}.json.gz"
    assert sha(path) == item["file"]
    records = load_gzip(path)
    assert set(records) == set(ARMS)
    world, truth, faults = binding(draw, seed)
    arms = {}
    for arm in ARMS:
        saved = records[arm]
        if replay:
            assert evaluate(cfg, draw, seed, arm) == saved
        rows = saved["rows"]
        counts, target = tally(rows, world, truth, faults)
        assert target == saved["milestones"]
        late = sum(r[1] == r[2] and card["date"] == r[0] // PERIOD and r[0] % PERIOD >= CLOCK[1]
                   for r, card in zip(rows, world["tasks"], strict=True))
        update = {"tally": counts, "milestone": target, "late": late}
        if arm not in CONTROLS:
            update |= audit_archive(COMBINED, saved, draw, seed, world, truth, replay)
            opening = [d["clock"] + CLOCK[0] for d in saved["events"]
                       if d.get("fresh") and WINDOW[0] <= d["clock"] // PERIOD < WINDOW[1]]
            decisions = saved["decisions"]
            assert [d["clock"] for d in decisions] == ([] if arm == COMBINED else opening)
            widths = np.zeros(4, dtype=int)
            for d in decisions:
                f = np.asarray(d["forecast"])
                assert f.shape == (2, 4, len(FEATURES)) and np.isfinite(f).all()
                assert d["work"][:2] == [192, OBSERVER_POINTS] and 4 <= d["work"][2] <= 24
                choice = policy_choice(arm, d["original"], f, cfg["fit"])
                assert choice == rows[d["clock"]][4] == d["choice"]
                widths += d["work"]
            update |= {"changed": sum(d["choice"] != d["original"] for d in decisions),
                       "decisions": len(decisions), "forecast_work": widths.tolist()}
        windows = [e * PERIOD + CLOCK[0] for e in range(*WINDOW)]
        update["inside_early"] = sum(totals(rows, t, t + CLOCK[1] - CLOCK[0]) for t in windows)
        update["inside_all"] = sum(totals(rows, t, (t // PERIOD + 1) * PERIOD) for t in windows)
        arms[arm] = update
    print("Verified new first-certificate history", seed, flush=True)
    return {"seed": seed, "error_count": len(faults), "cohort": "matched-first-certificate", "arms": arms}


def audit(root, prior, development, out, mechanism, *, jobs, replay):
    cfg, draw = inputs(root)
    developed = verify_development(prior, development, cfg, replay=replay, jobs=jobs)
    meta = read(root / "capture.json")["history"]
    assert [m["seed"] for m in meta] == draw["seeds"]
    assert not set(draw["seeds"]) & set(read(prior / "draw.json")["seeds"])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        n = len(meta)
        records = list(pool.map(check_history, [root] * n, [cfg] * n, [draw] * n, meta, [replay] * n))
    report(root, cfg, records, out, arms=ARMS, primary=PRIMARY, reference=COMBINED)
    stratified = samples_by_history(records, cfg["bootstrap"])
    direct = {}
    for arm in ARMS:
        data = [r["arms"][arm] for r in records]
        ref = [r["arms"][COMBINED] for r in records]
        result = {}
        for key, width in (("inside_early", CLOCK[1] - CLOCK[0]), ("inside_all", PERIOD - CLOCK[0])):
            hits = np.asarray([r[key] for r in data])
            gains = hits - [r[key] for r in ref]
            denom = len(meta) * (WINDOW[1] - WINDOW[0]) * width
            result[key] = [int(hits.sum()), denom, ci(100. * gains[stratified].sum(axis=1) / denom,
                                                      100. * gains.sum() / denom)]
        if arm not in CONTROLS:
            result |= {key: sum(r[key] for r in data) for key in ("changed", "decisions")}
            result["forecast_work"] = np.asarray([r["forecast_work"] for r in data]).sum(axis=0).tolist()
        direct[arm] = result
    durable(mechanism, {"input": sha(root / "input.json"), "development": developed,
                        "degrees": direct, "fit": cfg["fit"], "scored_rows": len(records) * STEPS * len(ARMS)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("development", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mechanism", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    audit(args.root, args.prior, args.development, args.out, args.mechanism, jobs=args.jobs, replay=args.replay)
