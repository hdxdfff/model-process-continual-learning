"""Audit the legal prediction tape and frozen calibrated action comparisons."""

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
from scripts.autonomy_opening_parameter_control import value
from scripts.autonomy_posterior_receipt_rollout import DRAWS, FEE_CAP, FIRST_WINDOW, RECALL, direct, forecast_key
from scripts.autonomy_prequential_protocol_calibration import EXPERTS, fit_development, scores
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_hidden_rank_bank import binding
from scripts.run_autonomy_prequential_protocol_calibration import (
    ARMS, AUDIT_STAGES, AUDIT_TAILS, CONTROLS, EARLY, PLANNERS, PREVIOUS, PRIMARY, STAGES, develop, evaluate, inputs,
    matched, records, suffix_world,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_early_factor_learning import lawful_view, live_counts, verify_open
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_posterior_receipt_rollout import forecast_decisions as previous_decisions
from scripts.verify_autonomy_rank_factor_posterior import validate_kernel
from scripts.verify_autonomy_receipt_path_learning import compare_leaf
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


BASE_MIX = [[1.] + [0.] * (len(EXPERTS) - 1)] * 3


def check_laws(records, rows, world):
    expected = []
    for t, row in enumerate(rows):
        era, offset = divmod(t, PERIOD)
        if era not in STAGES:
            continue
        if t >= DELAY and world["tasks"][t - DELAY]["date"] == era:
            expected.append((t, "receipt", int(row[3])))
        if offset in CLOCK:
            expected.append((t, "certificate", row[5]))
    assert [(x["clock"], x["kind"], x["observed"]) for x in records] == expected
    for x in records:
        t, kind = x["clock"], x["kind"]
        assert x["stage"] == sum(c < t % PERIOD for c in CLOCK)
        prob = np.asarray(x["law"])
        assert prob.shape == (len(EXPERTS), 6 if kind == "certificate" else 2)
        assert (prob >= 0.).all() and (prob <= 1.).all()
        np.testing.assert_allclose(prob.sum(axis=1), 1., atol=8e-11, rtol=0.)
        if kind == "certificate":
            assert x["action"] == rows[t][4]


def dev_history(cfg, draw, raw, replay):
    seed = raw["seed"]
    world, truth, faults = binding(draw, seed)
    _, target = tally(raw["rows"], world, truth, faults)
    assert len(raw["mid"]) == 64 and target == raw["milestones"] and len(faults) == raw["error_count"]
    check_laws(raw["laws"], raw["rows"], world)
    if replay:
        with TemporaryDirectory() as d:
            folder = Path(d)
            develop(folder, cfg, draw, seed)
            assert load_gzip(folder / f"branch-{seed}.json.gz") == raw
    print("Verified development chronology", seed, flush=True)


def check_plan(plan, t, rows, world):
    result = np.asarray(plan["scenarios"])
    assert result.shape == (DRAWS, 4, 4) and result.dtype.kind in ("i", "u") and (result >= 0).all()
    assert (result[:, :, 0] <= PERIOD - t % PERIOD).all()
    assert (result[:, :, 1] >= t % PERIOD + 2).all() and (result[:, :, 1] <= FEE_CAP).all()
    assert (result[:, :, 2] <= RECALL).all()
    assert (result[:, :, 3] <= FIRST_WINDOW).all() and (result[:, :, 3] <= result[:, :, 0]).all()
    q = world["tasks"][t]
    pending = {}
    for clock in range(t - DELAY + 1, t):
        card = world["tasks"][clock]
        pending[clock] = (None if card["date"] < 0 else example(card), rows[clock][1])
    menu = [example(c) for c in world["offer"][str(t)]]
    visible = SimpleNamespace(scope=q["selectors"], pending=pending)
    assert plan["visible"] == forecast_key(visible, t, menu, example(q)) and plan["base"] in range(4)
    return result


def action_check(history, factual, seed, draw, world, truth, faults):
    assert [mark["clock"] for mark in history] == [e * PERIOD + c for e in AUDIT_STAGES for c in CLOCK]
    totals = {str(c): np.zeros((3, 3), dtype=int) for c in CLOCK}
    coordinates = {str(c): [] for c in CLOCK}
    for mark in history:
        clock = mark["clock"]
        era, offset = divmod(clock, PERIOD)
        panel = witness(draw, seed, era, world["tasks"][era * PERIOD])
        original, tuned = (mark[key] for key in ("original", "adjusted"))
        base = original["base"]
        assert base == tuned["base"] == factual[clock][4] and len(mark["origin"]) == 64
        simulations = tuple(check_plan(x, clock, factual, world) for x in (original, tuned))
        assert len(mark["paths"]) == len(AUDIT_TAILS)
        experience = []
        for tail, paths in zip(AUDIT_TAILS, mark["paths"], strict=True):
            branch, errors = suffix_world(world, faults, draw, seed, clock, tail)
            assert branch["tasks"][:clock + 1] == world["tasks"][:clock + 1] and branch["offer"] == world["offer"]
            assert len(errors) == len(faults) and {t for t in errors if t < clock} == {t for t in faults if t < clock}
            assert [path["rows"][0][4] for path in paths] == list(range(4))
            measurements = [compare_leaf(x, factual, clock, branch, truth, errors, panel, (*CLOCK, *FIXED)) for x in paths]
            if tail:
                experience.append(measurements)
            else:
                assert paths[base]["rows"] == factual[clock:(era + 1) * PERIOD]
        actual = np.asarray(experience).sum(axis=0)
        selected = (base, direct(original), direct(tuned))
        totals[str(offset)] += actual[list(selected)]
        scores = [[value(v[:3]) for v in result.mean(axis=0)] for result in simulations]
        scores.append([value(y / len(experience)) for y in actual])
        coordinates[str(offset)].extend([[round(float(x[i] - x[base]), 8) for x in scores] for i in range(4) if i != base])
    return {"actions": {c: v.tolist() for c, v in totals.items()}, "pairs": coordinates}


def held_history(root, cfg, draw, meta, replay):
    seed = meta["seed"]
    path = root / f"run-{seed}.json.gz"
    assert sha(path) == meta["file"]
    record = load_gzip(path)
    runs = record["arms"]
    assert set(runs) == set(ARMS)
    world, truth, faults = binding(draw, seed)
    arms = {}
    for arm, life in runs.items():
        if replay:
            assert evaluate(cfg, draw, seed, arm) == life
        rows = life["rows"]
        count, milestones = tally(rows, world, truth, faults)
        assert milestones == life["milestones"]
        h = {"tally": count, "milestone": milestones,
             "late": sum(row[1] == row[2] and t % PERIOD >= CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD
                         for t, row in enumerate(rows))}
        if arm not in CONTROLS:
            h |= audit_archive(COMBINED, life, draw, seed, world, truth, replay)
            opened = {e["clock"]: e["early_open"] for e in life["events"] if "early_open" in e}
            writes = {e["clock"]: e["early_write"] for e in life["events"] if "early_write" in e}
            predicts = {e["clock"]: e["prior_live"] for e in life["events"] if "prior_live" in e}
            stages = [] if arm == COMBINED else [e * PERIOD for e in STAGES]
            assert list(opened) == stages
            assert set(writes) == {t + c for t in stages for c in (*CLOCK, *FIXED)}
            assert list(predicts) == [t + c for t in stages for c in range(CLOCK[0])]
            _, post = live_counts(rows, world)
            for t, law in (*writes.items(), *predicts.items()):
                lawful_view(law, post[t])
            private = life["terminal"]["early"]["working_peak"] + h["bytes"]
            assert private <= CAP
            past = unpack_history(life["terminal"]["covariance"]["history"])
            work = sum(verify_open(x, past, seed, t // PERIOD) for t, x in opened.items())
            h |= {"opening_scores": work, "private_peak": private}
            if arm == PREVIOUS:
                moves, branches, steps = previous_decisions(life, {"fit": cfg["previous_fit"]}, arm, world, stages)
            else:
                if arm == COMBINED:
                    assert not life["laws"]
                else:
                    check_laws(life["laws"], rows, world)
                decisions = life["decisions"]
                assert [d["clock"] for d in decisions] == ([t + c for t in stages for c in CLOCK] if arm in PLANNERS else [])
                moves = [0, 0]
                for d in decisions:
                    t = d["clock"]
                    plan = d["plan"]
                    check_plan(plan, t, rows, world)
                    applied = direct(plan)
                    assert d["selected"] == applied == rows[t][4] and len(d["origin"]) == 64
                    moves[CLOCK.index(t % PERIOD)] += int(applied != plan["base"])
                branches = len(decisions) * DRAWS * 4
                steps = sum((PERIOD - d["clock"] % PERIOD) * DRAWS * 4 for d in decisions)
            h |= {"moves": moves, "branches": branches, "synthetic_steps": steps}
        arms[arm] = h
    result = action_check(record["matched"], runs[EARLY]["rows"], seed, draw, world, truth, faults)
    if replay:
        assert matched(cfg, draw, seed, runs[EARLY]) == record["matched"]
    facts = runs[EARLY]["laws"]
    valid = {"original": scores(facts, BASE_MIX)}
    valid |= {mode: scores(facts, fit["mix"]) for mode, fit in cfg["fit"].items()}
    print("Independently audited lawful calibration and closed scores", seed, flush=True)
    return {"seed": seed, "cohort": "held-prequential-calibration", "error_count": len(faults),
            "arms": arms, "calibration": valid} | result


def summarize(rows, bootstrap):
    index = samples_by_history(rows, bootstrap)
    original = np.asarray([r["calibration"]["original"] for r in rows])
    calibration = {}
    for mode in rows[0]["calibration"]:
        field = np.asarray([r["calibration"][mode] for r in rows])
        denom = original[:, :, :, 0].sum(axis=0)
        gaps = field[:, :, :, 1] - original[:, :, :, 1]
        detail = {}
        for kind, name in enumerate(("certificate", "receipt")):
            for stage in range(3):
                if denom[kind, stage]:
                    x = gaps[:, kind, stage]
                    n = denom[kind, stage]
                    detail[f"{name}-{stage}"] = ci(x[index].sum(axis=1) / n, x.sum() / n)
        calibration[mode] = {"totals": field.sum(axis=0).round(8).tolist(), "log_loss_differences": detail}
    actions = {}
    for c in map(str, CLOCK):
        data = np.asarray([x["actions"][c] for x in rows])
        delta = data[:, 2, 0] - data[:, 1, 0]
        n = len(rows) * len(AUDIT_STAGES) * (len(AUDIT_TAILS) - 1) * (PERIOD - int(c))
        points = np.asarray([z for row in rows for z in row["pairs"][c]])
        association = np.corrcoef(points, rowvar=False)[:2, 2].round(8)
        actions[c] = {"totals": data.sum(axis=0).tolist(), "association": association.tolist(),
                      "first": ci(100. * delta[index].sum(axis=1) / n, 100. * delta.sum() / n)}
    return calibration, actions


def audit(development, held, out, causal, library, jobs):
    cfg, old = inputs(development, "development", library)
    now, draw = inputs(held, "held", library)
    assert set(old["seeds"]).isdisjoint(draw["seeds"])
    for k in ("files", "previous_fit_sha256", "parent", "library"):
        assert cfg[k] == now[k]
    assert now["development"] == sha(development / "input.json") and now["branches"] == sha(development / "capture.json")
    if library is not None:
        validate_kernel(library)
    raw = records(development, old, "branch")
    assert now["fit"] == fit_development(raw)
    ledger = read(held / "capture.json")["history"]
    assert [d["seed"] for d in ledger] == draw["seeds"]
    n, m = len(raw), len(ledger)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(dev_history, [cfg] * n, [old] * n, raw, [library is not None] * n))
        pairs = list(pool.map(held_history, [held] * m, [now] * m, [draw] * m, ledger, [library is not None] * m))
    report(held, now, pairs, out, arms=ARMS, primary=PRIMARY, reference=EARLY)
    calibration, actions = summarize(pairs, now["bootstrap"])
    families = defaultdict(lambda: np.zeros(3, dtype=int))
    for row in pairs:
        a, b = (row["arms"][k] for k in (EARLY, PRIMARY))
        for scope, first, second in zip(a["keys"][:-1], a["probes"][:-1], b["probes"][:-1], strict=True):
            families[scope.split(":")[0]] += (first, second, AUDIT_SIZE)
    costs = {}
    for arm in ARMS:
        if arm not in CONTROLS:
            samples = [r["arms"][arm] for r in pairs]
            costs[arm] = {k: sum(q[k] for q in samples) for k in ("branches", "synthetic_steps", "opening_scores")}
            costs[arm] |= {"moves": np.asarray([r["moves"] for r in samples]).sum(axis=0).tolist(),
                           "private_peak": max(r["private_peak"] for r in samples)}
    durable(causal, {"input": sha(held / "input.json"), "calibration": calibration, "actions": actions,
                     "costs": costs, "families": {k: v.tolist() for k, v in families.items()}})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("development", type=Path)
    p.add_argument("held", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--causal", type=Path, required=True)
    p.add_argument("--library", type=Path)
    p.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    audit(a.development, a.held, a.out, a.causal, a.library, a.jobs)
