"""Audit legal proposal generation, fresh closed loops, and matched time effects."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.audit_autonomy_prequential_candidate_coverage import direction
from scripts.autonomy_composed_finite_prior import coordinates
from scripts.autonomy_composed_joint_prior import unpack_history
from scripts.autonomy_composed_rank import CAP, CLOCK, DELAY, PERIOD
from scripts.autonomy_composed_refresh_schedule import WIDTH
from scripts.autonomy_conditioned_protocol_projection import METHODS, QUANTILE
from scripts.autonomy_consolidation_timing import AUDIT_SIZE
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_opening_parameter_control import pick
from scripts.autonomy_protocol_candidate_transport import CHANNELS, GRID, MAJOR, STARTS, fit_development, loss
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_hidden_rank_bank import binding
from scripts.run_autonomy_protocol_candidate_transport import (
    ADAPTIVE, ADAPTIVE_ARMS, ARMS, BRANCH_MODES, CONTROLS, EARLY, EXPANDED, FITTED, NUMERIC, PRIMARY, ROOTS,
    SCHEDULE, SHARED, STAGES, STATIC, STATIC_ARMS, develop, evaluate, inputs, records,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_conditioned_protocol_projection import check_mass, check_node
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_early_factor_learning import lawful_view, live_counts, verify_open
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_rank_factor_posterior import validate_kernel
from scripts.verify_autonomy_receipt_path_learning import compare_leaf
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


def verify_work(values, active):
    attempted, passed, distinct, shift = values
    assert attempted == (3 * STARTS if active else 0)
    assert 0 <= distinct <= passed <= attempted
    assert np.isfinite(shift) and shift >= 0.


def check_laws(book, rows, world):
    expected = []
    for t, row in enumerate(rows):
        era, step = divmod(t, PERIOD)
        if era not in STAGES:
            continue
        if t >= DELAY and world["tasks"][t - DELAY]["date"] == era:
            expected.append((t, "receipt", int(row[3])))
        if step in CLOCK:
            expected.append((t, "certificate", row[5]))
    assert [(x["clock"], x["kind"], x["observed"]) for x in book] == expected
    for event in book:
        t, kind = event["clock"], event["kind"]
        assert event["stage"] == sum(c < t % PERIOD for c in CLOCK)
        p = np.asarray(event["law"])
        assert p.shape == (3, 6 if kind == "certificate" else 2) and (p >= 0.).all() and (p <= 1.).all()
        np.testing.assert_allclose(p.sum(axis=1), 1., atol=8e-11, rtol=0.)
        assert len(event["work"]) == 2
        for x in event["work"]:
            verify_work(x, True)
        if kind == "certificate":
            assert event["action"] == rows[t][4]


def dev_history(cfg, draw, row, replay):
    seed = row["seed"]
    world, truth, faults = binding(draw, seed)
    _, enrolled = tally(row["rows"], world, truth, faults)
    assert enrolled == row["milestones"] and len(faults) == row["error_count"] and len(row["middle"]) == 64
    check_laws(row["laws"], row["rows"], world)
    assert [x["clock"] for x in row["anchors"]] == [e * PERIOD + c for e in ROOTS for c in CLOCK]
    results = {str(c): np.zeros((len(BRANCH_MODES), 3), dtype=int) for c in CLOCK}
    angles = {str(c): [] for c in CLOCK}
    work = {str(c): np.zeros((len(BRANCH_MODES), 4)) for c in CLOCK}
    for a in row["anchors"]:
        t = a["clock"]
        era, offset = divmod(t, PERIOD)
        tick = str(offset)
        branches = a["branches"]
        assert len(branches) == len(BRANCH_MODES)
        assert len({x["head"]["origin"] for x in branches}) == 1 and len(branches[0]["head"]["origin"]) == 64
        assert branches[0]["result"]["rows"] == row["rows"][t:(era + 1) * PERIOD]
        known = coordinates(np.asarray(truth["weights"][era]))
        target = witness(draw, seed, era, world["tasks"][era * PERIOD])
        pairs = []
        for i, element in enumerate(branches):
            head = element["head"]
            p, mass = np.asarray(head["points"]), check_mass(head["mass"])
            assert p.shape == (WIDTH, len(known)) and np.isfinite(p).all()
            pairs.append(direction(p, mass, known))
            results[tick][i] += compare_leaf(element["result"], row["rows"], t, world, truth, faults, target, tuple(SCHEDULE))
            verify_work(element["work"], i != 0)
            work[tick][i] += element["work"]
        angles[tick].append(pairs)
    if replay:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            develop(root, cfg, draw, seed)
            assert load_gzip(root / f"branch-{seed}.json.gz") == row
    print("Independently audited legal expansion and matched writes", seed, flush=True)
    return {"seed": seed, "cohort": "development", "error_count": len(faults), "angles": angles,
            "traces": {c: v.tolist() for c, v in results.items()}, "work": {c: v.round(8).tolist() for c, v in work.items()}}


def held_history(root, cfg, draw, item, replay):
    path = root / f"run-{item['seed']}.json.gz"
    assert sha(path) == item["file"]
    seed = item["seed"]
    world, truth, faults = binding(draw, seed)
    result = load_gzip(path)
    assert set(result) == set(ARMS)
    arms = {}
    for mode, trace in result.items():
        if replay:
            assert evaluate(cfg, draw, seed, mode) == trace
        rows = trace["rows"]
        summary, targets = tally(rows, world, truth, faults)
        assert targets == trace["milestones"]
        group = {"tally": summary, "milestone": targets,
                 "late": sum(r[1] == r[2] and t % PERIOD >= CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD
                             for t, r in enumerate(rows))}
        if mode not in CONTROLS:
            group |= audit_archive(COMBINED, trace, draw, seed, world, truth, replay)
            open_events = {e["clock"]: e["early_open"] for e in trace["events"] if "early_open" in e}
            writes = {e["clock"]: e for e in trace["events"] if "early_write" in e}
            predictions = {e["clock"]: e["prior_live"] for e in trace["events"] if "prior_live" in e}
            eras = [] if mode == COMBINED else [e * PERIOD for e in STAGES]
            observed = [t + offset for t in eras for offset in SCHEDULE]
            assert list(open_events) == eras and set(writes) == set(observed)
            assert list(predictions) == [t + c for t in eras for c in range(CLOCK[0])]
            _, valid = live_counts(rows, world)
            for t, law in predictions.items():
                lawful_view(law, valid[t])
            for t, entry in writes.items():
                lawful_view(entry["early_write"], valid[t])
            final = trace["terminal"]
            prior = unpack_history(final["covariance"]["history"])
            work = sum(verify_open(v, prior, seed, t // PERIOD) for t, v in open_events.items())
            peak = final["early"]["working_peak"] + group["bytes"]
            assert peak <= CAP
            choices = trace["decisions"]
            assert [x["clock"] for x in choices] == (observed if mode not in (EARLY, COMBINED) else [])
            counts = np.zeros((len(SCHEDULE), len(METHODS)), dtype=int)
            for x in choices:
                t = x["clock"]
                stage_index = t % PERIOD
                check_node(x["node"], x["work"])
                if mode in ADAPTIVE_ARMS:
                    want = METHODS[pick(x["node"], cfg["projection_fit"][str(stage_index)]["predictor"])]
                else:
                    want = SCHEDULE[stage_index] if mode in STATIC_ARMS else QUANTILE
                assert x["mode"] == want
                check_mass(writes[t]["initial_mass"])
                counts[list(SCHEDULE).index(stage_index), METHODS.index(want)] += 1
            proposals = trace["transport"]
            assert [x["clock"] for x in proposals] == (observed if mode in EXPANDED else [])
            for x in proposals:
                assert x["source"] == ("numeric" if mode == NUMERIC else "shared")
                verify_work(x["work"], True)
                stage_index = sum(c <= x["clock"] % PERIOD for c in CLOCK)
                ratio = cfg["fit"]["profile"][stage_index] if mode in (PRIMARY, FITTED) else MAJOR
                assert x["ratio"] == (ratio if x["work"][2] else 0.)
            group |= {"projection_choices": counts.tolist(), "opening_scores": work, "private_peak": peak,
                      "transport_work": np.asarray([x["work"] for x in proposals]).sum(axis=0).round(8).tolist()
                      if proposals else [0, 0, 0, 0.],
                      "nonzero_expansion": sum(x["ratio"] > 0. for x in proposals)}
        arms[mode] = group
    for k in ARMS:
        if k not in CONTROLS:
            if k == STATIC:
                check_laws(result[k]["laws"], result[k]["rows"], world)
            else:
                assert not result[k]["laws"]
    tape = result[STATIC]["laws"]
    predictive = {}
    for name, source, weights in (("unaltered", 2, [0.] * 3), ("numeric", 1, [MAJOR] * 3),
                                   ("fixed_shared", 2, [MAJOR] * 3), ("fitted_shared", 2, cfg["fit"]["profile"])):
        book = {}
        for channel in CHANNELS:
            for stage_index in range(3):
                eligible = [x for x in tape if x["kind"] == channel and x["stage"] == stage_index]
                if eligible:
                    book[f"{channel}-{stage_index}"] = [len(eligible), round(loss(eligible, source, weights[stage_index]), 9)]
        predictive[name] = book
    print("Audited independent time, support, and adaptive comparisons", seed, flush=True)
    return {"seed": seed, "cohort": "held-transport", "error_count": len(faults), "arms": arms, "prediction": predictive}


def summarize_development(rows, seed):
    idx = samples_by_history(rows, seed)
    output = {}
    for c in CLOCK:
        key = str(c)
        a = np.asarray([r["traces"][key] for r in rows])
        diff = a[:, :, 0] - a[:, [0], 0]
        size = len(rows) * len(ROOTS) * (PERIOD - c)
        angle = np.asarray([g for h in rows for g in h["angles"][key]])
        output[key] = {"total": a.sum(axis=0).tolist(), "first": [
            ci(100. * x[idx].sum(axis=1) / size, 100. * x.sum() / size) for x in diff.T],
                       "within_15": (angle[:, :, 0] <= 15.).sum(axis=0).tolist(),
                       "nearest": np.median(angle[:, :, 0], axis=0).round(6).tolist(),
                       "work": np.asarray([r["work"][key] for r in rows]).sum(axis=0).round(8).tolist()}
    return output


def summarize(rows, seed):
    draw = samples_by_history(rows, seed)
    number = len(rows) * 500
    contrasts = {}
    for a, b in ((ADAPTIVE, STATIC), (PRIMARY, FITTED), (SHARED, STATIC), (SHARED, NUMERIC), (FITTED, STATIC), (STATIC, QUANTILE)):
        diff = np.asarray([r["arms"][a]["tally"]["first"] - r["arms"][b]["tally"]["first"] for r in rows])
        contrasts[a + " / " + b] = ci(100. * diff[draw].sum(axis=1) / number, 100. * diff.sum() / number)
    choices, costs, recall = {}, {}, defaultdict(lambda: np.zeros(3, dtype=int))
    for mode in ARMS:
        if mode not in CONTROLS:
            sub = [r["arms"][mode] for r in rows]
            choices[mode] = np.asarray([x["projection_choices"] for x in sub]).sum(axis=0).tolist()
            costs[mode] = {"transport": np.asarray([x["transport_work"] for x in sub]).sum(axis=0).round(8).tolist(),
                           "nonzero": sum(x["nonzero_expansion"] for x in sub), "peak": max(x["private_peak"] for x in sub)}
    for r in rows:
        a, b = (r["arms"][x] for x in (STATIC, PRIMARY))
        for key, old, new in zip(a["keys"][:-1], a["probes"][:-1], b["probes"][:-1], strict=True):
            recall[key.split(":")[0]] += (old, new, AUDIT_SIZE)
    laws = {}
    base = "unaltered"
    for mode in rows[0]["prediction"]:
        laws[mode] = {}
        for key in rows[0]["prediction"][mode]:
            x = np.asarray([r["prediction"][mode][key] for r in rows])
            b = np.asarray([r["prediction"][base][key] for r in rows])
            assert np.array_equal(x[:, 0], b[:, 0])
            mass = x[:, 0]
            diff = mass * (x[:, 1] - b[:, 1])
            laws[mode][key] = ci(diff[draw].sum(axis=1) / mass[draw].sum(axis=1), diff.sum() / mass.sum())
    return {"paired": contrasts, "laws": laws, "picks": choices, "cost": costs,
            "families": {k: x.tolist() for k, x in recall.items()}}


def audit(development, held, out, causal, lib, jobs):
    cfg, training = inputs(development, "development", lib)
    frozen, draw = inputs(held, "held", lib)
    assert set(training["seeds"]).isdisjoint(draw["seeds"])
    for prop in ("files", "source_fit_sha256", "projection_fit_sha256", "parent", "library"):
        assert frozen[prop] == cfg[prop]
    assert frozen["development"] == sha(development / "input.json") and frozen["branches"] == sha(development / "capture.json")
    if lib is not None:
        validate_kernel(lib)
    samples = records(development, training, "branch")
    assert frozen["fit"] == fit_development(samples)
    history = read(held / "capture.json")["history"]
    assert [x["seed"] for x in history] == draw["seeds"]
    n, m = len(samples), len(history)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        dev = list(pool.map(dev_history, [cfg] * n, [training] * n, samples, [lib is not None] * n))
        rows = list(pool.map(held_history, [held] * m, [frozen] * m, [draw] * m, history, [lib is not None] * m))
    report(held, frozen, rows, out, arms=ARMS, primary=PRIMARY, reference=STATIC)
    durable(causal, {"input": sha(held / "input.json"), "profile": frozen["fit"]["profile"],
                     "development": summarize_development(dev, frozen["bootstrap"]),
                     "held": summarize(rows, frozen["bootstrap"])})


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
