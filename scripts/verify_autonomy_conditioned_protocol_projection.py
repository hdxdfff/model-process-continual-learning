"""Independently verify projection placement, lawful outcomes, and stored mass."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.audit_autonomy_prequential_candidate_coverage import direction
from scripts.autonomy_composed_finite_prior import coordinates
from scripts.autonomy_composed_joint_prior import unpack_history
from scripts.autonomy_composed_rank import CAP, CLOCK, PERIOD
from scripts.autonomy_composed_refresh_schedule import WIDTH
from scripts.autonomy_composed_weighted_projection import MIN_WEIGHT
from scripts.autonomy_conditioned_protocol_projection import FEATURE_COUNT, METHODS, PREDICTIONS, QUANTILE, SCHEDULE, fit_development
from scripts.autonomy_consolidation_timing import AUDIT_SIZE
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_opening_parameter_control import pick
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_conditioned_protocol_projection import (
    ARMS, CONTROLS, PRIMARY, PROJECTORS, ROOTS, STAGES, develop, evaluate, inputs, records,
)
from scripts.run_autonomy_hidden_rank_bank import binding
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_early_factor_learning import lawful_view, live_counts, verify_open
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_rank_factor_posterior import validate_kernel
from scripts.verify_autonomy_receipt_path_learning import compare_leaf
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


def check_node(node, work):
    assert node["base"] == 0 and len(work) == 3
    x = np.asarray(node["features"])
    assert x.shape == (len(METHODS), FEATURE_COUNT) and np.isfinite(x).all()
    np.testing.assert_array_equal(x[:, :len(METHODS)], np.eye(len(METHODS)))
    assert (x[:, len(METHODS):len(METHODS) + 2] >= 0.).all()
    assert (x[:, len(METHODS):len(METHODS) + 2] <= 1.).all()
    assert 0 < work[0] <= 1024 and 1 <= work[1] <= 27 and work[2] == work[1] * 6 * PREDICTIONS
    return x[:, len(METHODS):len(METHODS) + 2]


def check_mass(weights):
    w = np.asarray(weights)
    assert w.shape == (WIDTH,) and np.isfinite(w).all() and (w >= MIN_WEIGHT - 1e-13).all()
    assert abs(w.sum() - 1.) < 2e-12
    return w


def dev_history(cfg, draw, raw, replay):
    seed = raw["seed"]
    world, truth, faults = binding(draw, seed)
    _, outcomes = tally(raw["rows"], world, truth, faults)
    assert outcomes == raw["milestones"] and len(faults) == raw["error_count"]
    assert len(raw["mid"]) == len(raw["terminal"]) == 64
    assert [q["clock"] for q in raw["anchors"]] == [e * PERIOD + c for e in ROOTS for c in SCHEDULE]
    measured = {str(t): np.zeros((len(METHODS), 3), dtype=int) for t in SCHEDULE}
    public_loss = {str(t): np.zeros((len(METHODS), 2)) for t in SCHEDULE}
    geometry = {str(t): [] for t in SCHEDULE}
    for q in raw["anchors"]:
        t = q["clock"]
        era, step = divmod(t, PERIOD)
        tick = str(step)
        assert len(q["origin"]) == 64 and len(q["branches"]) == len(q["heads"]) == len(METHODS)
        public_loss[tick] += check_node(q["node"], q["work"])
        query = witness(draw, seed, era, world["tasks"][era * PERIOD])
        actual = raw["rows"]
        assert q["branches"][0]["rows"] == actual[t:(era + 1) * PERIOD]
        true = coordinates(np.asarray(truth["weights"][era]))
        angles = []
        for i, (head, candidate) in enumerate(zip(q["heads"], q["branches"], strict=True)):
            points = np.asarray(head[0])
            w = check_mass(head[1])
            assert points.shape == (WIDTH, len(true)) and np.isfinite(points).all()
            angles.append(direction(points, w, true))
            measured[tick][i] += compare_leaf(candidate, actual, t, world, truth, faults, query, SCHEDULE)
        geometry[tick].append(angles)
    if replay:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            develop(root, cfg, draw, seed)
            assert load_gzip(root / f"branch-{seed}.json.gz") == raw
    print("Audited matched write interventions", seed, flush=True)
    return {"seed": seed, "cohort": "development", "error_count": len(faults), "geometry": geometry,
            "totals": {t: x.tolist() for t, x in measured.items()},
            "error": {t: x.round(8).tolist() for t, x in public_loss.items()}}


def held_history(root, cfg, draw, meta, replay):
    seed = meta["seed"]
    path = root / f"run-{seed}.json.gz"
    assert sha(path) == meta["file"]
    data = load_gzip(path)
    assert set(data) == set(ARMS)
    world, truth, faults = binding(draw, seed)
    arms = {}
    for arm, life in data.items():
        if replay:
            assert evaluate(cfg, draw, seed, arm) == life
        rows = life["rows"]
        counts, checkpoints = tally(rows, world, truth, faults)
        assert checkpoints == life["milestones"]
        item = {"tally": counts, "milestone": checkpoints,
                "late": sum(r[1] == r[2] and t % PERIOD >= CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD
                            for t, r in enumerate(rows))}
        if arm not in CONTROLS:
            item |= audit_archive(COMBINED, life, draw, seed, world, truth, replay)
            opened = {e["clock"]: e["early_open"] for e in life["events"] if "early_open" in e}
            writes = {e["clock"]: e for e in life["events"] if "early_write" in e}
            predicts = {e["clock"]: e["prior_live"] for e in life["events"] if "prior_live" in e}
            phases = [] if arm == COMBINED else [e * PERIOD for e in STAGES]
            times = [t + offset for t in phases for offset in SCHEDULE]
            assert list(opened) == phases and set(writes) == set(times)
            assert list(predicts) == [t + c for t in phases for c in range(CLOCK[0])]
            _, post = live_counts(rows, world)
            for t, law in predicts.items():
                lawful_view(law, post[t])
            for t, entry in writes.items():
                lawful_view(entry["early_write"], post[t])
            final = life["terminal"]
            prior = unpack_history(final["covariance"]["history"])
            work = sum(verify_open(h, prior, seed, t // PERIOD) for t, h in opened.items())
            private = final["early"]["working_peak"] + item["bytes"]
            assert private <= CAP
            decisions = life["decisions"]
            assert [d["clock"] for d in decisions] == (times if arm in PROJECTORS else [])
            options = np.zeros((len(SCHEDULE), len(METHODS)), dtype=int)
            cost = np.zeros(3, dtype=np.int64)
            public = np.zeros((len(SCHEDULE), len(METHODS), 2))
            for decision in decisions:
                t = decision["clock"]
                slot = SCHEDULE.index(t % PERIOD)
                actual = decision["mode"]
                truth_policy = METHODS[pick(decision["node"], cfg["fit"][str(t % PERIOD)]["predictor"])] if arm == PRIMARY else arm
                assert actual == truth_policy
                check_mass(writes[t]["initial_mass"])
                public[slot] += check_node(decision["node"], decision["work"])
                cost += decision["work"]
                options[slot, METHODS.index(actual)] += 1
            item |= {"projection_work": cost.tolist(), "projection_actions": options.tolist(), "opening_scores": work,
                     "private_peak": private, "projection_error": public.round(8).tolist()}
        arms[arm] = item
    print("Audited frozen projection histories", seed, flush=True)
    return {"seed": seed, "cohort": "held-projection", "error_count": len(faults), "arms": arms}


def summarize_dev(rows, bootstrap):
    indices = samples_by_history(rows, bootstrap)
    output = {}
    for tick in SCHEDULE:
        c = str(tick)
        matrix = np.asarray([x["totals"][c] for x in rows])
        diff = matrix[:, :, 0] - matrix[:, [0], 0]
        n = len(rows) * len(ROOTS) * (PERIOD - tick)
        geometry = np.asarray([g for r in rows for g in r["geometry"][c]])
        output[c] = {"totals": matrix.sum(axis=0).tolist(), "outcome": [
            ci(100. * d[indices].sum(axis=1) / n, 100. * d.sum() / n) for d in diff.T],
                     "same_state_TV": (np.asarray([r["error"][c] for r in rows]).sum(axis=0) / (len(rows) * len(ROOTS))).round(8).tolist(),
                     "median_direction": np.median(geometry[:, :, 0], axis=0).round(6).tolist(),
                     "within_15": (geometry[:, :, 0] <= 15.).sum(axis=0).tolist()}
    return output


def audit(development, held, out, causal, lib, jobs):
    cfg, development_draw = inputs(development, "development", lib)
    now, draw = inputs(held, "held", lib)
    assert set(development_draw["seeds"]).isdisjoint(draw["seeds"])
    for k in ("files", "parent", "library", "source_fit_sha256"):
        assert cfg[k] == now[k]
    assert now["development"] == sha(development / "input.json") and now["branches"] == sha(development / "capture.json")
    if lib is not None:
        validate_kernel(lib)
    raw = records(development, development_draw, "branch")
    assert fit_development(raw) == now["fit"]
    ledger = read(held / "capture.json")["history"]
    assert [v["seed"] for v in ledger] == draw["seeds"]
    n, m = len(raw), len(ledger)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        dev = list(pool.map(dev_history, [cfg] * n, [development_draw] * n, raw, [lib is not None] * n))
        rows = list(pool.map(held_history, [held] * m, [now] * m, [draw] * m, ledger, [lib is not None] * m))
    report(held, now, rows, out, arms=ARMS, primary=PRIMARY, reference=QUANTILE)
    families = defaultdict(lambda: np.zeros(3, dtype=int))
    totals = {}
    for row in rows:
        a, b = (row["arms"][k] for k in (QUANTILE, PRIMARY))
        for scope, before, after in zip(a["keys"][:-1], a["probes"][:-1], b["probes"][:-1], strict=True):
            families[scope.split(":")[0]] += (before, after, AUDIT_SIZE)
    for method in PROJECTORS:
        samples = [r["arms"][method] for r in rows]
        counts = np.asarray([x["projection_actions"] for x in samples]).sum(axis=0)
        error = np.asarray([x["projection_error"] for x in samples]).sum(axis=0)
        totals[method] = {"picks": counts.tolist(), "mean_TV": (error / counts.sum(axis=1)[:, None, None]).round(8).tolist(),
                          "work": np.asarray([x["projection_work"] for x in samples]).sum(axis=0).tolist(),
                          "opening_scores": sum(x["opening_scores"] for x in samples),
                          "private_peak": max(x["private_peak"] for x in samples)}
    durable(causal, {"input": sha(held / "input.json"), "order": list(METHODS), "development": summarize_dev(dev, now["bootstrap"]),
                     "held": totals, "families": {k: v.tolist() for k, v in families.items()}})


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
