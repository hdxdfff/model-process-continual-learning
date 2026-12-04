"""Independently grade the factorial branches and frozen closed controller."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from scripts.autonomy_composed_joint_prior import unpack_history
from scripts.autonomy_composed_rank import CAP, CLOCK, DELAY, PERIOD, TARGET, independent_answer
from scripts.autonomy_composed_refresh_schedule import FIXED, WIDTH
from scripts.autonomy_consolidation_timing import AUDIT_SIZE
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_factor_learning import choose
from scripts.autonomy_opening_parameter_control import blocked_profile, pick, value
from scripts.autonomy_rank_factor_posterior import LADDERS, STATE, TEMPERATURES
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import CONTROLS
from scripts.run_autonomy_hidden_rank_bank import STEPS, binding
from scripts.run_autonomy_opening_parameter_control import (
    ARMS, BUY, EARLY, FEE_CAP, OPEN, PREVIOUS, PRIMARY, RANDOM, ROOTS, STAGES, TIMING,
    develop, development_rows, evaluate, inputs, reference,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_early_factor_learning import lawful_view, live_counts, verify_open
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_rank_factor_posterior import validate_kernel
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def verify_features(node, alternatives):
    features = np.asarray(node["features"])
    assert node["base"] in range(alternatives)
    assert features.shape == (alternatives, 7) and np.isfinite(features).all()


def grade_branch(rows, beginning, world, truth, faults):
    reached, charged = None, 0
    for t in range(beginning, beginning + PERIOD):
        clock, answer, gold, received, ticket, verdict, level, _, _ = rows[t]
        past = rows[t - DELAY]
        assert clock == t and gold == independent_answer(world["tasks"][t], truth)
        assert answer in range(6) or world["tasks"][t]["date"] < 0
        assert received is ((past[1] == past[2]) ^ (past[0] in faults))
        if t % PERIOD in CLOCK:
            assert ticket in range(4)
            assert verdict == independent_answer(world["offer"][str(t)][ticket], truth)
        else:
            assert ticket is None and verdict is None
        charged += int(received is not None) + int(ticket is not None)
        if reached is None and level >= TARGET:
            reached = [t, charged]
    assert charged == FEE_CAP
    return reached


def dev_history(cfg, draw, archive, replay):
    seed = archive["seed"]
    world, truth, faults = binding(draw, seed)
    factual = archive["rows"]
    _, milestones = tally(factual, world, truth, faults)
    assert milestones == archive["milestones"] and archive["error_count"] == len(faults)
    assert len(archive["mid"]) == len(archive["terminal"]) == 64
    roots = archive["roots"]
    assert [r["clock"] for r in roots] == [era * PERIOD for era in ROOTS]
    totals = np.zeros((4, 3), dtype=int)
    for root in roots:
        begin = root["clock"]
        era = begin // PERIOD
        end = begin + PERIOD
        target = witness(draw, seed, era, world["tasks"][begin])
        verify_features(root["node"], 2)
        assert root["node"]["base"] == 0 and len(root["prefix"]) == 64
        assert len(root["timings"]) == 2
        factual_branch, leaf = reference(root)
        assert factual_branch == factual[begin:end] and leaf["target"] == milestones[era]
        checked = []
        factual_choices = []
        for writing, timing in enumerate(root["timings"]):
            verify_features(timing["next"], 4)
            assert len(timing["purchases"]) == 4
            assert [r[0] for r in timing["opening"]] == list(range(begin, begin + CLOCK[0]))
            for t, row in enumerate(timing["opening"], begin):
                if world["tasks"][t]["date"] == era:
                    assert row[7] == ("parameters" if writing else "inference")
            for first, buy in enumerate(timing["purchases"]):
                verify_features(buy["next"], 4)
                assert len(buy["leaves"]) == 4 and buy["middle"][0][4] == first
                assert [r[0] for r in buy["middle"]] == list(range(begin + CLOCK[0], begin + CLOCK[1]))
                for second, candidate in enumerate(buy["leaves"]):
                    tail = candidate["tail"]
                    assert [r[0] for r in tail] == list(range(begin + CLOCK[1], end))
                    assert tail[0][4] == second
                    expected = sorted(begin + step for step in (*CLOCK, 0 if writing else FIXED[0], FIXED[-1]))
                    assert candidate["writes"] == expected
                    part = timing["opening"] + buy["middle"] + tail
                    reached = grade_branch(factual[:begin] + part, begin, world, truth, faults)
                    assert reached == candidate["target"]
                    points, mass = np.asarray(candidate["points"]), np.asarray(candidate["mass"])
                    assert points.shape == (WIDTH, 7) and mass.shape == (WIDTH,)
                    assert np.isfinite(points).all() and (mass >= 0.).all() and abs(mass.sum() - 1.) < 2e-9
                    result = [sum(r[1] == r[2] for r in part), FEE_CAP if reached is None else reached[1],
                              assess(target, points, mass, truth)]
                    assert result == candidate["result"]
                    checked.append(result)
                    if first == timing["next"]["base"] and second == buy["next"]["base"]:
                        factual_choices.append(result)
        assert len(checked) == 32 and len(factual_choices) == 2
        totals += np.asarray([*factual_choices, max(checked[:16], key=value), max(checked, key=value)])
    if replay:
        with TemporaryDirectory() as d:
            box = Path(d)
            develop(box, cfg, draw, seed)
            assert load_gzip(box / f"branch-{seed}.json.gz") == archive
    return totals.tolist()


def decisions(arm, record, cfg, seed, rows, opened):
    opening, purchase = {}, [0, 0]
    if arm == PREVIOUS:
        for d in record["decisions"]:
            t = d["clock"]
            step = t % PERIOD
            assert d["choice"] == rows[t][4] == choose(d["original"], d["scores"], cfg["previous_fit"][str(step)]["threshold"])
            purchase[CLOCK.index(step)] += int(d["choice"] != d["original"])
        assert [d["clock"] for d in record["decisions"]] == [t + step for t in opened for step in CLOCK]
        return dict.fromkeys(opened, 0), purchase
    clocks = []
    for d in record["choices"]:
        t, stage = d["clock"], d["clock"] % PERIOD
        assert t not in clocks
        clocks.append(t)
        if stage == 0:
            if arm in (TIMING, PRIMARY):
                verify_features(d["open"], 2)
                expected = pick(d["open"], cfg["fit"]["profile"]["open"])
            else:
                assert d["open"] is None
                expected = Random(f"opening-budget:{seed}:{t // PERIOD}").randrange(2) if arm == RANDOM else int(arm == OPEN)
            assert d["selected"] == expected
            opening[t] = expected
        else:
            ix = CLOCK.index(stage)
            name = ("first", "second")[ix]
            verify_features(d[name], 4)
            assert d["selected"] == rows[t][4] == pick(d[name], cfg["fit"]["profile"][name])
            purchase[ix] += int(d["selected"] != d[name]["base"])
    offsets = (0, *CLOCK) if arm in (BUY, PRIMARY) else (0,)
    assert clocks == [t + s for t in opened for s in offsets]
    return opening, purchase


def test_history(root, cfg, draw, meta, replay):
    seed = meta["seed"]
    p = root / f"run-{seed}.json.gz"
    assert sha(p) == meta["file"]
    results = load_gzip(p)
    assert set(results) == set(ARMS)
    world, truth, faults = binding(draw, seed)
    target = [t for t, card in enumerate(world["tasks"]) if t // PERIOD in STAGES and card["date"] == t // PERIOD]
    windows = ([t for t in target if t % PERIOD < CLOCK[0]],
               [t for t in target if CLOCK[0] <= t % PERIOD < CLOCK[1]],
               [t for t in target if t % PERIOD >= CLOCK[1]])
    output = {}
    for arm, record in results.items():
        if replay:
            assert record == evaluate(cfg, draw, seed, arm)
        rows = record["rows"]
        counts, milestones = tally(rows, world, truth, faults)
        assert milestones == record["milestones"]
        late = sum(row[1] == row[2] and t % PERIOD >= CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD
                   for t, row in enumerate(rows))
        item = {"tally": counts, "milestone": milestones, "late": late,
                "windows": [[sum(rows[t][1] == rows[t][2] for t in group), len(group)] for group in windows]}
        if arm not in CONTROLS:
            end = record["terminal"]
            prior = unpack_history(end["covariance"]["history"])
            state = end["early"]
            opens = {e["clock"]: e["early_open"] for e in record["events"] if "early_open" in e}
            writes = {e["clock"]: e for e in record["events"] if "early_write" in e}
            predicts = {e["clock"]: e["prior_live"] for e in record["events"] if "prior_live" in e}
            phases = [] if arm == COMBINED else [era * PERIOD for era in STAGES]
            assert list(opens) == phases
            chosen, purchases = decisions(arm, record, cfg, seed, rows, phases)
            times = {t for t in range(STEPS) if t % PERIOD in (*CLOCK, *FIXED)}
            for t, start in chosen.items():
                if start:
                    times.remove(t + FIXED[0])
                    times.add(t)
            item |= audit_archive(COMBINED, record, draw, seed, world, truth, replay, expected_writes=times)
            if arm == COMBINED:
                assert not writes and not predicts and state["working_peak"] == 0
            else:
                _, post = live_counts(rows, world)
                assert np.asarray(state["lane"]["chains"]).shape == (LADDERS * TEMPERATURES, STATE)
                assert state["working_peak"] + item["bytes"] <= CAP
                source = sum(verify_open(o, prior, seed, t // PERIOD) for t, o in opens.items())
                assert list(predicts) == [t for t in windows[0] if not chosen[t // PERIOD * PERIOD]]
                for t in windows[0]:
                    assert rows[t][7] == ("parameters" if chosen[t // PERIOD * PERIOD] else "inference")
                assert set(writes) == {t + offset for t, start in chosen.items()
                                       for offset in (*CLOCK, 0 if start else FIXED[0], FIXED[-1])}
                for t, law in predicts.items():
                    lawful_view(law, post[t])
                for t, write in writes.items():
                    lawful_view(write["early_write"], post[t])
                item |= {"opening_writes": sum(chosen.values()), "purchases": purchases,
                         "opening_scores": source, "private_peak": state["working_peak"] + item["bytes"]}
        output[arm] = item
    print("Verified matched writes, resumed histories, and legal receipts", seed, flush=True)
    return {"seed": seed, "cohort": "held-opening-control", "error_count": len(faults), "arms": output}


def audit(development, held, out, causal, lib, jobs):
    initial, old = inputs(development, "development", lib)
    method, new = inputs(held, "held", lib)
    assert not set(old["seeds"]) & set(new["seeds"])
    for field in ("files", "parent", "previous_fit", "previous_fit_sha256", "library"):
        assert initial[field] == method[field]
    assert method["development"] == sha(development / "input.json") and method["branches"] == sha(development / "capture.json")
    if lib is not None:
        validate_kernel(lib)
    raw = development_rows(development, old)
    assert method["fit"] == blocked_profile(raw)
    ledger = read(held / "capture.json")["history"]
    assert [r["seed"] for r in ledger] == new["seeds"]
    n, m = len(raw), len(ledger)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        branches = list(pool.map(dev_history, [initial] * n, [old] * n, raw, [lib is not None] * n))
        verified = list(pool.map(test_history, [held] * m, [method] * m, [new] * m, ledger, [lib is not None] * m))
    report(held, method, verified, out, arms=ARMS, primary=PRIMARY, reference=EARLY)
    index = samples_by_history(verified, method["bootstrap"])
    contrasts = {}
    base = np.asarray([v["arms"][EARLY]["windows"] for v in verified])
    for arm in ARMS:
        cells = [v["arms"][arm] for v in verified]
        learn = np.asarray([v["windows"] for v in cells])
        assert np.array_equal(learn[:, :, 1], base[:, :, 1])
        diff, count = learn[:, :, 0] - base[:, :, 0], learn[:, :, 1]
        contrasts[arm] = {"total": learn.sum(axis=0).tolist(), "versus_early": [
            ci(100. * diff[:, j][index].sum(axis=1) / count[:, j][index].sum(axis=1),
               100. * diff[:, j].sum() / count[:, j].sum()) for j in range(3)]}
        if "opening_writes" in cells[0]:
            contrasts[arm] |= {"opening_writes": sum(v["opening_writes"] for v in cells),
                               "purchases": np.asarray([v["purchases"] for v in cells]).sum(axis=0).tolist(),
                               "opening_scores": sum(v["opening_scores"] for v in cells),
                               "private_peak": max(v["private_peak"] for v in cells)}
    families = defaultdict(lambda: np.zeros(3, dtype=int))
    for v in verified:
        a, b = (v["arms"][key] for key in (EARLY, PRIMARY))
        for scope, initial_score, learned in zip(a["keys"][:-1], a["probes"][:-1], b["probes"][:-1], strict=True):
            families[scope.split(":")[0]] += (initial_score, learned, AUDIT_SIZE)
    durable(causal, {"input": sha(held / "input.json"), "fit": method["fit"],
                     "dev_order": ["original", "fixed_open", "best_purchases", "best_both"],
                     "dev_totals": np.asarray(branches).sum(axis=0).tolist(), "dev_histories": branches,
                     "held": contrasts, "families": {k: v.tolist() for k, v in families.items()}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("held", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--causal", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    audit(args.development, args.held, args.out, args.causal, args.library, args.jobs)
