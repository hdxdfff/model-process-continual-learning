"""Regrade real branches and check the forecast-controlled unseen histories."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from scripts.autonomy_composed_joint_prior import unpack_history
from scripts.autonomy_composed_rank import CAP, CLOCK, DELAY, PERIOD, example
from scripts.autonomy_composed_refresh_schedule import FIXED
from scripts.autonomy_consolidation_timing import AUDIT_SIZE
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_opening_parameter_control import pick, value
from scripts.autonomy_posterior_receipt_rollout import (
    CHECK_TAILS, DRAWS, FEATURES, FEE_CAP, FIRST_WINDOW, RECALL, TAILS, TRAIN_TAILS, direct, forecast_key, node, train,
)
from scripts.autonomy_receipt_path_learning import OFFER_FEATURES
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_hidden_rank_bank import STEPS, binding
from scripts.run_autonomy_posterior_receipt_rollout import (
    ARMS, CONTROLS, DIRECT, EARLY, EVSI, PLANNERS, PREVIOUS, PRIMARY, ROOTS, SHADOW, SHORT, STAGES, develop, evaluate,
    inputs, records, suffix_world,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_early_factor_learning import lawful_view, live_counts, verify_open
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_rank_factor_posterior import validate_kernel
from scripts.verify_autonomy_receipt_path_learning import check_decisions, compare_leaf, verify_features
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


ORDER = ("rule", "short", "long", "best_on_training_tails", "best_on_check_tails")


def check_forecast(forecast, clock, world, rows):
    verify_features(forecast, 4, FEATURES)
    tape = np.asarray(forecast["scenarios"])
    assert tape.shape == (DRAWS, 4, 4) and tape.dtype.kind in ("i", "u")
    assert (tape >= 0).all()
    assert (tape[:, :, 0] <= PERIOD - clock % PERIOD).all()
    assert (tape[:, :, 1] >= clock % PERIOD + 2).all() and (tape[:, :, 1] <= FEE_CAP).all()
    assert (tape[:, :, 2] <= RECALL).all()
    assert (tape[:, :, 3] <= FIRST_WINDOW).all() and (tape[:, :, 3] <= tape[:, :, 0]).all()
    present = world["tasks"][clock]
    pending = {}
    for t in range(clock - DELAY + 1, clock):
        raw = world["tasks"][t]
        pending[t] = (None if raw["date"] < 0 else example(raw), rows[t][1])
    vis = SimpleNamespace(scope=present["selectors"], pending=pending)
    menu = [example(x) for x in world["offer"][str(clock)]]
    key = forecast_key(vis, clock, menu, example(present))
    for row in forecast["features"]:
        assert len(row) == FEATURES
    assert forecast == node(forecast["base"], [r[:OFFER_FEATURES] for r in forecast["features"]],
                            forecast["scenarios"], key)
    return tape


def dev_history(cfg, draw, raw, replay):
    seed = raw["seed"]
    world, truth, faults = binding(draw, seed)
    factual = raw["rows"]
    _, milestones = tally(factual, world, truth, faults)
    assert milestones == raw["milestones"] and len(faults) == raw["error_count"]
    assert len(raw["mid"]) == len(raw["terminal"]) == 64
    assert [m["clock"] for m in raw["menus"]] == [e * PERIOD + c for e in ROOTS for c in CLOCK]
    totals = {str(c): np.zeros((len(ORDER), 3), dtype=int) for c in CLOCK}
    change = {str(c): np.zeros((len(ORDER), 3), dtype=int) for c in CLOCK}
    pairs = {str(c): [] for c in CLOCK}
    for menu in raw["menus"]:
        clock = menu["clock"]
        era, slot = divmod(clock, PERIOD)
        begin, end = era * PERIOD, (era + 1) * PERIOD
        q = witness(draw, seed, era, world["tasks"][begin])
        forecast = menu["forecast"]
        base = forecast["base"]
        sampled = check_forecast(forecast, clock, world, factual)
        assert len(menu["origin"]) == 64 and base == factual[clock][4]
        assert len(menu["tails"]) == len(TAILS)
        outcomes = []
        for tail, leaves in zip(TAILS, menu["tails"], strict=True):
            trace, flips = suffix_world(world, faults, draw, seed, clock, tail)
            assert trace["tasks"][:clock + 1] == world["tasks"][:clock + 1] and trace["offer"] == world["offer"]
            assert len(flips) == len(faults) and {t for t in flips if t < clock} == {t for t in faults if t < clock}
            assert len(leaves) == 4
            assert [r["rows"][0][4] for r in leaves] == list(range(4))
            outcomes.append([compare_leaf(r, factual, clock, trace, truth, flips, q, (*CLOCK, *FIXED)) for r in leaves])
        assert menu["tails"][0][base]["rows"] == factual[clock:end]
        search, check = (np.asarray([outcomes[x] for x in group]).sum(axis=0) for group in (TRAIN_TAILS, CHECK_TAILS))
        best_search, best_check = (max(range(4), key=lambda j: (value(x[j]), j == base)) for x in (search, check))
        selections = (base, direct(forecast, short=True), direct(forecast), best_search, best_check)
        for i, selected in enumerate(selections):
            totals[str(slot)][i] += check[selected]
            delta = round(value(check[selected]) - value(check[base]), 8)
            change[str(slot)][i] += (selected != base, delta > 0., delta < 0.)
        simulated = [value(x[:3]) for x in sampled.mean(axis=0)]
        realized = [value(x / len(CHECK_TAILS)) for x in check]
        pairs[str(slot)].extend([round(simulated[i] - simulated[base], 8), round(realized[i] - realized[base], 8)]
                                for i in range(4) if i != base)
    if replay:
        with TemporaryDirectory() as name:
            root = Path(name)
            develop(root, cfg, draw, seed)
            assert load_gzip(root / f"branch-{seed}.json.gz") == raw
    print("Verified legal branch receipts and observable prediction keys", seed, flush=True)
    return {"seed": seed, "cohort": "posterior-rollout-development", "error_count": len(faults), "pairs": pairs,
            "totals": {k: v.tolist() for k, v in totals.items()}, "changes": {k: v.tolist() for k, v in change.items()}}


def forecast_decisions(record, cfg, arm, world, phases):
    actions = record["decisions"]
    assert [d["clock"] for d in actions] == [t + c for t in phases for c in CLOCK]
    moves = [0, 0]
    for d in actions:
        t = d["clock"]
        cell = d["rollout"]
        check_forecast(cell, t, world, record["rows"])
        if arm == SHADOW:
            selected = cell["base"]
        elif arm in (SHORT, DIRECT):
            selected = direct(cell, short=arm == SHORT)
        else:
            selected = pick(cell, cfg["fit"]["profile"][str(t % PERIOD)])
        assert d["selected"] == selected == record["rows"][t][4] and len(d["learner_sha256"]) == 64
        moves[CLOCK.index(t % PERIOD)] += int(selected != cell["base"])
    return moves, len(actions) * DRAWS * 4, sum((PERIOD - d["clock"] % PERIOD) * DRAWS * 4 for d in actions)


def held_history(root, cfg, draw, meta, replay):
    seed = meta["seed"]
    path = root / f"run-{seed}.json.gz"
    assert sha(path) == meta["file"]
    runs = load_gzip(path)
    assert set(runs) == set(ARMS)
    assert all(v == runs[SHADOW][k] for k, v in runs[EARLY].items() if k != "decisions")
    world, truth, faults = binding(draw, seed)
    arms = {}
    for arm, record in runs.items():
        if replay:
            assert record == evaluate(cfg, draw, seed, arm)
        rows = record["rows"]
        summary, milestones = tally(rows, world, truth, faults)
        assert milestones == record["milestones"]
        item = {"tally": summary, "milestone": milestones,
                "late": sum(r[1] == r[2] and t % PERIOD >= CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD
                            for t, r in enumerate(rows))}
        if arm not in CONTROLS:
            item |= audit_archive(COMBINED, record, draw, seed, world, truth, replay)
            opens = {e["clock"]: e["early_open"] for e in record["events"] if "early_open" in e}
            writes = {e["clock"]: e["early_write"] for e in record["events"] if "early_write" in e}
            predictions = {e["clock"]: e["prior_live"] for e in record["events"] if "prior_live" in e}
            phases = [] if arm == COMBINED else [era * PERIOD for era in STAGES]
            assert list(opens) == phases
            assert set(writes) == {t + c for t in phases for c in (*CLOCK, *FIXED)}
            assert list(predictions) == [t + c for t in phases for c in range(CLOCK[0])]
            _, post = live_counts(rows, world)
            for t, law in (*writes.items(), *predictions.items()):
                lawful_view(law, post[t])
            if arm in PLANNERS:
                moves, forecasts, synthetic = forecast_decisions(record, cfg, arm, world, phases)
            else:
                inherited = cfg | {"fit": cfg["previous_fit"]} if arm == PREVIOUS else cfg
                changes = check_decisions(inherited, arm, record, phases)
                moves, forecasts, synthetic = changes[:2], 0, 0
            final = record["terminal"]
            past = unpack_history(final["covariance"]["history"])
            scores = sum(verify_open(x, past, seed, t // PERIOD) for t, x in opens.items())
            private = final["early"]["working_peak"] + item["bytes"]
            assert private <= CAP
            item |= {"moves": moves, "forecast_branches": forecasts, "synthetic_steps": synthetic, "private": private,
                     "opening_scores": scores}
        arms[arm] = item
    print("Verified equal-budget forecasts, purchases, writes and recovery", seed, flush=True)
    return {"seed": seed, "cohort": "held-posterior-rollout", "error_count": len(faults), "arms": arms}


def summarize_dev(developments, seed):
    index = samples_by_history(developments, seed)
    stage = {}
    for c in CLOCK:
        key = str(c)
        values = np.asarray([h["totals"][key] for h in developments])
        diffs = values[:, :, 0] - values[:, [0], 0]
        horizon = len(developments) * len(ROOTS) * len(CHECK_TAILS) * (PERIOD - c)
        estimates = np.asarray([xy for h in developments for xy in h["pairs"][key]])
        stage[key] = {"totals": values.sum(axis=0).tolist(),
                      "choices": np.asarray([h["changes"][key] for h in developments]).sum(axis=0).tolist(),
                      "first": [ci(100. * d[index].sum(axis=1) / horizon, 100. * d.sum() / horizon) for d in diffs.T],
                      "correlation": round(float(np.corrcoef(estimates, rowvar=False)[0, 1]), 8)}
    return {"order": list(ORDER), "timing": stage, "histories": developments}


def audit(development, held, out, causal, lib, jobs):
    cfg, old = inputs(development, "development", lib)
    method, new = inputs(held, "held", lib)
    assert set(old["seeds"]).isdisjoint(new["seeds"])
    for k in ("files", "parent", "previous_fit_sha256", "library"):
        assert cfg[k] == method[k]
    assert method["development"] == sha(development / "input.json") and method["branches"] == sha(development / "capture.json")
    if lib is not None:
        validate_kernel(lib)
    raw = records(development, old, "branch")
    assert train(raw) == method["fit"]
    ledger = read(held / "capture.json")["history"]
    assert [n["seed"] for n in ledger] == new["seeds"]
    n, m = len(raw), len(ledger)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        dev = list(pool.map(dev_history, [cfg] * n, [old] * n, raw, [lib is not None] * n))
        paired = list(pool.map(held_history, [held] * m, [method] * m, [new] * m, ledger, [lib is not None] * m))
    report(held, method, paired, out, arms=ARMS, primary=PRIMARY, reference=EARLY)
    costs, families = {}, defaultdict(lambda: np.zeros(3, dtype=int))
    for arm in ARMS:
        if arm in CONTROLS:
            continue
        samples = [x["arms"][arm] for x in paired]
        costs[arm] = {k: sum(r[k] for r in samples) for k in ("forecast_branches", "synthetic_steps", "opening_scores")}
        costs[arm] |= {"moves": np.asarray([r["moves"] for r in samples]).sum(axis=0).tolist(),
                       "private_peak": max(r["private"] for r in samples)}
    for row in paired:
        a, b = (row["arms"][key] for key in (EARLY, PRIMARY))
        for scope, old, now in zip(a["keys"][:-1], a["probes"][:-1], b["probes"][:-1], strict=True):
            families[scope.split(":")[0]] += (old, now, AUDIT_SIZE)
    durable(causal, {"input": sha(held / "input.json"), "development": summarize_dev(dev, method["bootstrap"]),
                     "fit": method["fit"], "costs": costs, "families": {k: v.tolist() for k, v in families.items()}})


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
