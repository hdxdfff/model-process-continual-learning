"""Regrade the interventions, future comparisons, and unseen closed histories."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.autonomy_composed_joint_prior import unpack_history
from scripts.autonomy_composed_rank import CAP, CLOCK, PERIOD
from scripts.autonomy_composed_refresh_schedule import FIXED, WIDTH
from scripts.autonomy_consolidation_timing import AUDIT_SIZE
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_opening_parameter_control import pick, value
from scripts.autonomy_receipt_path_learning import CHECK, OFFER_FEATURES, TRAIN, WRITE_FEATURES, choose_probe, fit_development
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_hidden_rank_bank import STEPS, binding
from scripts.run_autonomy_receipt_path_learning import (
    ARMS, BUY, CONTROLS, EARLY, EVSI, FEE_CAP, FIXED_WRITE, MATRIX, PREVIOUS, PRIMARY, ROOTS, STAGES, TAILS, WRITE,
    develop, evaluate, inputs, records, suffix_world,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_early_factor_learning import lawful_view, live_counts, verify_open
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_opening_parameter_control import decisions as previous_decisions, grade_branch
from scripts.verify_autonomy_rank_factor_posterior import validate_kernel
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def verify_features(node, choices, columns):
    x = np.asarray(node["features"])
    assert x.shape == (choices, columns) and np.isfinite(x).all()
    assert node["base"] in range(choices)


def compare_leaf(leaf, factual, clock, world, truth, faults, witness_cards, schedule):
    era = clock // PERIOD
    begin, end = era * PERIOD, (era + 1) * PERIOD
    rows = leaf["rows"]
    assert [r[0] for r in rows] == list(range(clock, end))
    assert leaf["writes"] == sorted(begin + t for t in schedule if begin + t >= clock)
    target = grade_branch(factual[:clock] + rows, begin, world, truth, faults)
    assert target == leaf["target"]
    theta, mass = np.asarray(leaf["points"]), np.asarray(leaf["mass"])
    assert theta.shape == (WIDTH, 7) and mass.shape == (WIDTH,)
    assert np.isfinite(theta).all() and (mass >= 0).all() and abs(mass.sum() - 1.) < 2e-9
    recall = assess(witness_cards, theta, mass, truth)
    assert rows[-1][6] == assess(world["panel"][era], theta, mass, truth)
    assert leaf["result"] == [sum(r[1] == r[2] for r in rows), FEE_CAP if target is None else target[1], recall]
    return leaf["result"]


def dev_history(cfg, draw, data, replay):
    seed = data["seed"]
    world, truth, faults = binding(draw, seed)
    factual = data["rows"]
    _, target = tally(factual, world, truth, faults)
    assert target == data["milestones"] and len(faults) == data["error_count"]
    assert len(data["mid"]) == len(data["terminal"]) == 64
    assert [r["clock"] for r in data["roots"]] == [e * PERIOD for e in ROOTS]
    results = np.zeros((len(MATRIX), 3), dtype=int)
    windows = np.zeros((len(MATRIX), 3), dtype=int)
    transfer = {str(c): np.zeros((5, 3), dtype=int) for c in CLOCK}
    rankings = {str(c): np.zeros(5, dtype=int) for c in CLOCK}
    for root in data["roots"]:
        begin = root["clock"]
        end = begin + PERIOD
        era = begin // PERIOD
        panel = witness(draw, seed, era, world["tasks"][begin])
        nominal = factual[begin:end]
        verify_features(root["write"], 2, WRITE_FEATURES)
        assert root["write"]["base"] == 0 and len(root["prefix"]) == 64 and len(root["matrix"]) == len(MATRIX)
        assert root["matrix"][0]["rows"] == nominal and root["matrix"][0]["target"] == target[era]
        for i, (cell, (moved, compact, _)) in enumerate(zip(root["matrix"], MATRIX, strict=True)):
            schedule = (*CLOCK, 0 if moved else FIXED[0], FIXED[-1])
            results[i] += compare_leaf(cell, factual, begin, world, truth, faults, panel, schedule)
            rows = cell["rows"]
            assert [rows[t][4] for t in CLOCK] == [nominal[t][4] for t in CLOCK]
            assert [r[7] for r in rows[:CLOCK[0]]] == [("compact-intervention" if compact else "inference")] * CLOCK[0]
            windows[i] += [sum(r[1] == r[2] for r in rows[left:right])
                           for left, right in zip((0, *CLOCK), (*CLOCK, PERIOD), strict=True)]
            if moved:
                assert rows[:FIXED[0]] == root["matrix"][i - 4]["rows"][:FIXED[0]]
            if compact:
                assert rows[CLOCK[0]:4] == root["matrix"][i - 2]["rows"][CLOCK[0]:4]
        assert [m["clock"] for m in root["menus"]] == [begin + c for c in CLOCK]
        for menu in root["menus"]:
            t = menu["clock"]
            offset = str(t % PERIOD)
            time = menu["decision"]
            verify_features(time, 4, OFFER_FEATURES)
            base = time["base"]
            assert base == factual[t][4] and len(menu["tails"]) == len(TAILS)
            sums = []
            for tail, branches in zip(TAILS, menu["tails"], strict=True):
                assert len(branches) == 4
                twin, flips = suffix_world(world, faults, draw, seed, t, tail)
                assert twin["tasks"][:t + 1] == world["tasks"][:t + 1] and twin["offer"] == world["offer"]
                assert len(flips) == len(faults) and all(k in faults for k in flips if k < t)
                entries = []
                for option, leaf in enumerate(branches):
                    assert leaf["rows"][0][4] == option
                    entries.append(compare_leaf(leaf, factual, t, twin, truth, flips, panel, (*CLOCK, *FIXED)))
                sums.append(entries)
            assert menu["tails"][0][base]["rows"] == factual[t:end]
            train, check = (np.asarray([sums[i] for i in group]).sum(axis=0) for group in (TRAIN, CHECK))
            best_train, best_check = (max(range(4), key=lambda k: (value(array[k]), k == base))
                                      for array in (train, check))
            check_delta = round(value(check[best_train]) - value(check[base]), 8)
            rankings[offset] += (best_train == best_check, best_train != base,
                                 check_delta > 0., check_delta == 0., check_delta < 0.)
            transfer[offset] += np.asarray([train[base], train[best_train], check[base], check[best_train],
                                            check[best_check]])
    if replay:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            develop(root, cfg, draw, seed)
            assert load_gzip(root / f"branch-{seed}.json.gz") == data
    print("Verified matched interventions and legal alternate receipts", seed, flush=True)
    return {"cohort": "development", "seed": seed, "error_count": len(faults),
            "results": results.tolist(), "windows": windows.tolist(),
            "repeat": {t: v.tolist() for t, v in transfer.items()},
            "rankings": {t: v.tolist() for t, v in rankings.items()}}


def check_decisions(cfg, arm, record, phases):
    clocks, moves = [], [0, 0, 0]
    for cell in record["decisions"]:
        t = cell["clock"]
        step = t % PERIOD
        if "buy" in cell:
            assert arm in BUY and step in CLOCK
            node = cell["buy"]
            verify_features(node, 4, OFFER_FEATURES)
            want = choose_probe(node) if arm == EVSI else pick(node, cfg["fit"]["profile"][str(step)])
            assert want == cell["selected"] == record["rows"][t][4]
            moves[CLOCK.index(step)] += int(want != node["base"])
            clocks.append((t, "buy"))
        else:
            assert arm in WRITE and step == CLOCK[1]
            node = cell["write"]
            verify_features(node, 2, WRITE_FEATURES)
            want = 1 if arm == FIXED_WRITE else pick(node, cfg["fit"]["profile"]["write"])
            assert node["base"] == 0 and want == cell["selected"]
            moves[2] += want
            clocks.append((t, "write"))
    expected = [(t + step, "buy") for t in phases for step in CLOCK] if arm in BUY else []
    if arm in WRITE:
        expected += [(t + CLOCK[1], "write") for t in phases]
    assert clocks == sorted(expected)
    return moves


def held_history(root, cfg, draw, meta, replay):
    seed = meta["seed"]
    path = root / f"run-{seed}.json.gz"
    assert sha(path) == meta["file"]
    runs = load_gzip(path)
    assert set(runs) == set(ARMS)
    world, truth, faults = binding(draw, seed)
    groups = [[t for t, card in enumerate(world["tasks"]) if t // PERIOD in STAGES and card["date"] == t // PERIOD
               and left <= t % PERIOD < right] for left, right in zip((0, *CLOCK), (*CLOCK, PERIOD), strict=True)]
    arms = {}
    for arm, record in runs.items():
        if replay:
            assert record == evaluate(cfg, draw, seed, arm)
        rows = record["rows"]
        tally_data, milestones = tally(rows, world, truth, faults)
        assert milestones == record["milestones"]
        item = {"tally": tally_data, "milestone": milestones,
                "late": sum(r[1] == r[2] and t % PERIOD >= CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD
                            for t, r in enumerate(rows)),
                "windows": [[sum(rows[t][1] == rows[t][2] for t in group), len(group)] for group in groups]}
        if arm not in CONTROLS:
            state = record["terminal"]
            prior = unpack_history(state["covariance"]["history"])
            opens = {e["clock"]: e["early_open"] for e in record["events"] if "early_open" in e}
            writes = {e["clock"]: e["early_write"] for e in record["events"] if "early_write" in e}
            predictions = {e["clock"]: e["prior_live"] for e in record["events"] if "prior_live" in e}
            phases = [] if arm == COMBINED else [e * PERIOD for e in STAGES]
            assert list(opens) == phases
            _, post = live_counts(rows, world)
            if arm == PREVIOUS:
                chosen, buys = previous_decisions(arm, record, cfg | {"fit": cfg["previous_fit"]}, seed, rows, phases)
                changes = [*buys, 0]
            else:
                chosen = dict.fromkeys(phases, 0)
                changes = check_decisions(cfg, arm, record, phases)
            schedule = {t for t in range(STEPS) if t % PERIOD in (*CLOCK, *FIXED)}
            for t, early in chosen.items():
                if early:
                    schedule.remove(t + FIXED[0])
                    schedule.add(t)
            item |= audit_archive(COMBINED, record, draw, seed, world, truth, replay, expected_writes=schedule)
            assert set(writes) == set(t for t in schedule if t // PERIOD * PERIOD in chosen)
            early_queries = [t for t in groups[0] if t // PERIOD * PERIOD in chosen and not chosen[t // PERIOD * PERIOD]]
            assert list(predictions) == early_queries
            for t, law in (*predictions.items(), *writes.items()):
                lawful_view(law, post[t])
            source = sum(verify_open(o, prior, seed, t // PERIOD) for t, o in opens.items())
            total_private = state["early"]["working_peak"] + item["bytes"]
            assert total_private <= CAP
            item |= {"decisions_changed": changes, "opening_scores": source, "private_peak": total_private}
        arms[arm] = item
    print("Verified 500 first answers per arm, four writes, and cold reload", seed, flush=True)
    return {"seed": seed, "cohort": "held-receipt-path", "error_count": len(faults), "arms": arms}


def summarize_dev(rows, cfg):
    index = samples_by_history(rows, cfg["bootstrap"])
    x = np.asarray([h["results"] for h in rows])
    windows = np.asarray([h["windows"] for h in rows])
    effects = {}
    for dimension, label in enumerate(("move_refresh", "compact_open", "current_only_write")):
        left = [i for i, a in enumerate(MATRIX) if not a[dimension]]
        right = [i for i, a in enumerate(MATRIX) if a[dimension]]
        diff = (x[:, right, 0] - x[:, left, 0]).sum(axis=1)
        denom = len(rows) * len(ROOTS) * PERIOD * len(left)
        effects[label] = ci(100. * diff[index].sum(axis=1) / denom, 100. * diff.sum() / denom)
    stable = {}
    for clock in map(str, CLOCK):
        values = np.asarray([h["repeat"][clock] for h in rows])
        r = np.asarray([h["rankings"][clock] for h in rows]).sum(axis=0)
        repeat = values[:, 3, 0] - values[:, 2, 0]
        denom = len(rows) * len(ROOTS) * len(CHECK) * (PERIOD - int(clock))
        stable[clock] = {"total": values.sum(axis=0).tolist(), "ranks": r.tolist(),
                         "transfer_first": ci(100. * repeat[index].sum(axis=1) / denom, 100. * repeat.sum() / denom)}
    return {"matrix": x.sum(axis=0).tolist(), "windows": windows.sum(axis=0).tolist(),
            "marginal": effects, "future": stable, "histories": rows}


def audit(development, held, out, causal, lib, jobs):
    cfg, old = inputs(development, "development", lib)
    model, new = inputs(held, "held", lib)
    assert set(old["seeds"]).isdisjoint(new["seeds"])
    for k in ("files", "parent", "previous_fit_sha256", "library"):
        assert cfg[k] == model[k]
    assert model["development"] == sha(development / "input.json") and model["branches"] == sha(development / "capture.json")
    if lib is not None:
        validate_kernel(lib)
    raw = records(development, old, "branch")
    assert model["fit"] == fit_development(raw)
    ledger = read(held / "capture.json")["history"]
    assert [r["seed"] for r in ledger] == new["seeds"]
    n, m = len(raw), len(ledger)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        dev = list(pool.map(dev_history, [cfg] * n, [old] * n, raw, [lib is not None] * n))
        checked = list(pool.map(held_history, [held] * m, [model] * m, [new] * m, ledger, [lib is not None] * m))
    report(held, model, checked, out, arms=ARMS, primary=PRIMARY, reference=EARLY)
    families = defaultdict(lambda: np.zeros(3, dtype=int))
    for h in checked:
        a, b = (h["arms"][arm] for arm in (EARLY, PRIMARY))
        for scope, first, second in zip(a["keys"][:-1], a["probes"][:-1], b["probes"][:-1], strict=True):
            families[scope.split(":")[0]] += (first, second, AUDIT_SIZE)
    held_rows = {}
    for arm in ARMS:
        items = [h["arms"][arm] for h in checked]
        held_rows[arm] = {"windows": np.asarray([r["windows"] for r in items]).sum(axis=0).tolist()}
        if arm not in CONTROLS:
            held_rows[arm] |= {"changes": np.asarray([r["decisions_changed"] for r in items]).sum(axis=0).tolist(),
                               "opening_scores": sum(r["opening_scores"] for r in items),
                               "private_peak": max(r["private_peak"] for r in items)}
    durable(causal, {"input": sha(held / "input.json"), "development": summarize_dev(dev, model),
                     "fit": model["fit"], "held": held_rows, "families": {k: v.tolist() for k, v in families.items()}})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("development", type=Path)
    p.add_argument("held", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--causal", type=Path, required=True)
    p.add_argument("--library", type=Path)
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    audit(args.development, args.held, args.out, args.causal, args.library, args.jobs)
