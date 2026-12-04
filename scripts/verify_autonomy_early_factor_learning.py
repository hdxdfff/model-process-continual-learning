"""Recompute factor openings, decision branches, and independent closed runs."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.autonomy_composed_joint_prior import pack_history, unpack_history
from scripts.autonomy_composed_rank import CAP, CLOCK, DELAY, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import FIXED, WIDTH
from scripts.autonomy_consolidation_timing import AUDIT_SIZE
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_factor_learning import POSTERIOR_POINTS, choose, fit_thresholds
from scripts.autonomy_rank_factor_posterior import COEFFICIENTS, KEPT, LADDERS, OPEN_STEPS, STATE, TEMPERATURES, seed_for
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import CONTROLS
from scripts.run_autonomy_early_factor_learning import (
    ARMS, CHOICE, DIRECT, EARLY, FEE_CAP, PRIMARY, ROOTS, STAGES, develop, development_rows, evaluate, inputs,
)
from scripts.run_autonomy_hidden_rank_bank import STEPS, binding
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_rank_factor_posterior import validate_kernel
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def lawful_view(data, expected):
    points, legal, ess, weight, evidence, samples, weak = data
    assert 0 <= legal <= points <= POSTERIOR_POINTS and 0 <= ess <= legal + 2e-8
    assert 0 <= weight <= .65 and np.isfinite(evidence)
    assert samples == expected and 0 <= weak <= expected
    assert (weight == 0.) == (legal == 0)


def live_counts(rows, world):
    incoming, pre, post = 0, {}, {}
    for clock, row in enumerate(rows):
        era, step = divmod(clock, PERIOD)
        if step == 0:
            incoming = 0
        if clock >= DELAY and world["tasks"][clock - DELAY]["date"] == era:
            q = example(world["tasks"][clock - DELAY])
            selected = (q[4] == rows[clock - DELAY][1]) == row[3]
            incoming += int(selected.any() and not selected.all())
        pre[clock] = incoming
        if step in CLOCK:
            incoming += 1
        post[clock] = incoming
    return pre, post


def dev_history(cfg, draw, archive, replay):
    seed = archive["seed"]
    world, truth, errors = binding(draw, seed)
    factual = archive["rows"]
    _, reached = tally(factual, world, truth, errors)
    assert reached == archive["milestones"] and archive["fault_count"] == len(errors)
    assert len(archive["mid"]) == len(archive["archive"]) == 64
    pre, _ = live_counts(factual, world)
    anchors = archive["anchors"]
    assert [a["clock"] for a in anchors] == [e * PERIOD + c for e in ROOTS for c in CLOCK]
    summary = {str(c): np.zeros((3, 3), dtype=int) for c in CLOCK}
    for mark in anchors:
        t, base = mark["clock"], mark["original"]
        era, offset = divmod(t, PERIOD)
        left, end = era * PERIOD, (era + 1) * PERIOD
        lawful_view(mark["law"], pre[t])
        assert base == factual[t][4] and np.asarray(mark["scores"]).shape == (4,)
        assert np.isfinite(mark["scores"]).all()
        evaluated = []
        cards = witness(draw, seed, era, world["tasks"][left])
        for option, candidate in enumerate(mark["branches"]):
            branch = candidate["rows"]
            assert [r[0] for r in branch] == list(range(t, end)) and branch[0][4] == option
            rows = factual[:t] + branch
            reached, total = None, 0
            for clock in range(left, end):
                row = rows[clock]
                past = rows[clock - DELAY]
                assert row[2] == independent_answer(world["tasks"][clock], truth)
                assert row[3] is ((past[1] == past[2]) ^ (past[0] in errors))
                if clock % PERIOD in CLOCK:
                    assert row[4] in range(4) and row[5] == independent_answer(world["offer"][str(clock)][row[4]], truth)
                else:
                    assert row[4] is None and row[5] is None
                total += int(row[3] is not None) + int(row[4] is not None)
                if reached is None and row[6] >= TARGET:
                    reached = [clock, total]
            assert total == FEE_CAP and reached == candidate["target"]
            if option == base:
                assert branch == factual[t:end] and reached == archive["milestones"][era]
            fee = FEE_CAP if reached is None else reached[1]
            correct = sum(r[1] == r[2] for r in branch)
            points, mass = np.asarray(candidate["points"]), np.asarray(candidate["mass"])
            assert points.shape == (WIDTH, 7) and mass.shape == (WIDTH,)
            recall = assess(cards, points, mass, truth)
            assert (correct, fee, recall) == (candidate["first"], candidate["fee"], candidate["recall"])
            evaluated.append((correct, fee, recall))
        assert len(evaluated) == 4
        direct = choose(base, mark["scores"], 0.)
        oracle = max(evaluated, key=lambda x: (x[0], -x[1], x[2]))
        summary[str(offset)] += np.asarray([evaluated[base], evaluated[direct], oracle])
    if replay:
        with TemporaryDirectory() as d:
            box = Path(d)
            develop(box, cfg, draw, seed)
            assert load_gzip(box / f"branch-{seed}.json.gz") == archive
    return {k: v.tolist() for k, v in summary.items()}


def verify_open(meta, histories, seed, era):
    assert meta["clock"] == era * PERIOD and meta["history"] == stamp(pack_history({e: histories[e] for e in range(era)}))
    assert meta["seed"] == seed_for(seed, era, 1) and len(meta["prior_hash"]) == 64
    assert 0 < meta["distinct"] <= POSTERIOR_POINTS and meta["prior_particles"] == POSTERIOR_POINTS
    work = meta["work"]
    assert work["grouped"] is True
    counts = np.asarray(work["counter"])
    lengths = [len(histories[e][1]) for e in range(era)]
    n = sum(lengths)
    limit = LADDERS * (21 * OPEN_STEPS * n // (COEFFICIENTS + era) + n)
    assert counts.shape == (TEMPERATURES, 8) and (counts >= 0).all()
    assert (counts[:, 5] <= limit).all() and (counts[:, 5] > limit - LADDERS * min(lengths)).all()
    assert counts[:, 2].sum() == (TEMPERATURES - 1) * LADDERS * KEPT
    assert (counts[:, 6] > 0).all()
    return int(counts[:, 5].sum())


def test_history(root, cfg, draw, meta, replay):
    seed = meta["seed"]
    p = root / f"run-{seed}.json.gz"
    assert sha(p) == meta["file"]
    results = load_gzip(p)
    assert set(results) == set(ARMS)
    world, truth, errors = binding(draw, seed)
    output = {}
    target = [t for t, card in enumerate(world["tasks"]) if t // PERIOD in STAGES and card["date"] == t // PERIOD]
    zero = [t for t in target if t % PERIOD < CLOCK[0]]
    one = [t for t in target if CLOCK[0] <= t % PERIOD < CLOCK[1]]
    two = [t for t in target if t % PERIOD >= CLOCK[1]]
    for arm, record in results.items():
        if replay:
            assert record == evaluate(cfg, draw, seed, arm)
        rows = record["rows"]
        counts, milestones = tally(rows, world, truth, errors)
        pre, post = live_counts(rows, world)
        assert milestones == record["milestones"]
        late = sum(row[1] == row[2] and t % PERIOD >= CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD
                   for t, row in enumerate(rows))
        by_window = [[sum(rows[t][1] == rows[t][2] for t in group), len(group)] for group in (zero, one, two)]
        item = {"tally": counts, "milestone": milestones, "late": late, "windows": by_window}
        if arm not in CONTROLS:
            item |= audit_archive(COMBINED, record, draw, seed, world, truth, replay)
            end = record["terminal"]
            prior = unpack_history(end["covariance"]["history"])
            state = end["early"]
            opens = {e["clock"]: e["early_open"] for e in record["events"] if "early_open" in e}
            writes = {e["clock"]: e for e in record["events"] if "early_write" in e}
            predicts = {e["clock"]: e["prior_live"] for e in record["events"] if "prior_live" in e}
            buy = record["decisions"]
            if arm == COMBINED:
                assert not opens and not writes and not predicts and not buy and state["working_peak"] == 0
            else:
                assert set(opens) == {era * PERIOD for era in STAGES}
                assert np.asarray(state["lane"]["chains"]).shape == (LADDERS * TEMPERATURES, STATE)
                assert state["working_peak"] + item["bytes"] <= CAP
                source = sum(verify_open(o, prior, seed, t // PERIOD) for t, o in opens.items())
                scopes = [e * PERIOD + c for e in STAGES for c in CLOCK]
                assert [r["clock"] for r in buy] == (scopes if arm in (CHOICE, DIRECT, PRIMARY) else [])
                for d in buy:
                    t = d["clock"]
                    lawful_view(d["law"], pre[t])
                    threshold = 0. if arm == DIRECT else cfg["fit"][str(t % PERIOD)]["threshold"]
                    assert d["choice"] == rows[t][4] == choose(d["original"], d["scores"], threshold)
                learned = arm in (EARLY, DIRECT, PRIMARY)
                assert list(predicts) == (zero if learned else [])
                assert set(writes) == ({e * PERIOD + c for e in STAGES for c in (*CLOCK, *FIXED)} if learned else set())
                for t, law in predicts.items():
                    lawful_view(law, post[t])
                    assert rows[t][7] == "inference"
                for t, mark in writes.items():
                    lawful_view(mark["early_write"], post[t])
                item |= {"selected": [sum(r["choice"] != r["original"] and r["clock"] % PERIOD == c for r in buy) for c in CLOCK],
                         "changed_writes": sum(e["changed_write"] for e in writes.values()), "opening_scores": source,
                         "private_peak": state["working_peak"] + item["bytes"]}
        output[arm] = item
    print("Verified before-proof and closed physical-style routes", seed, flush=True)
    return {"seed": seed, "cohort": "held-early-factor", "error_count": len(errors), "arms": output}


def audit(development, held, out, causal, lib, jobs):
    cfg, old = inputs(development, "development", lib)
    method, new = inputs(held, "held", lib)
    assert cfg["files"] == method["files"] and cfg["parent"] == method["parent"]
    assert method["development"] == sha(development / "input.json") and method["branches"] == sha(development / "capture.json")
    if lib is not None:
        validate_kernel(lib)
    raw = development_rows(development, old)
    assert method["fit"] == fit_thresholds(raw, PERIOD)
    count = len(raw)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        branches = list(pool.map(dev_history, [cfg] * count, [old] * count, raw, [lib is not None] * count))
        ledger = read(held / "capture.json")["history"]
        assert [x["seed"] for x in ledger] == new["seeds"]
        n = len(ledger)
        verified = list(pool.map(test_history, [held] * n, [method] * n, [new] * n, ledger, [lib is not None] * n))
    report(held, method, verified, out, arms=ARMS, primary=PRIMARY, reference=COMBINED)
    index = samples_by_history(verified, method["bootstrap"])
    contrasts = {}
    for arm in ARMS:
        x = np.asarray([v["arms"][arm]["windows"] for v in verified])
        ref = np.asarray([v["arms"][COMBINED]["windows"] for v in verified])
        assert np.array_equal(x[:, :, 1], ref[:, :, 1])
        diff = x[:, :, 0] - ref[:, :, 0]
        n = x[:, :, 1].sum(axis=0)
        denominator = x[:, :, 1][index].sum(axis=1)
        contrasts[arm] = {"total": x.sum(axis=0).tolist(), "versus_original": [
            ci(100. * diff[:, j][index].sum(axis=1) / denominator[:, j], 100. * diff[:, j].sum() / n[j])
            for j in range(3)]}
        if arm not in (*CONTROLS, COMBINED):
            items = [v["arms"][arm] for v in verified]
            contrasts[arm] |= {"purchases_changed": np.asarray([d["selected"] for d in items]).sum(axis=0).tolist(),
                               "writes_changed": sum(d["changed_writes"] for d in items),
                               "scores": sum(d["opening_scores"] for d in items),
                               "private_peak": max(d["private_peak"] for d in items)}
    families = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for v in verified:
        a, b = (v["arms"][key] for key in (COMBINED, PRIMARY))
        for scope, initial, learned in zip(a["keys"][:-1], a["probes"][:-1], b["probes"][:-1], strict=True):
            families[scope.split(":")[0]] += (initial, learned, AUDIT_SIZE)
    durable(causal, {"draw": sha(held / "input.json"), "fit": method["fit"],
                     "dev": {str(o): np.asarray([d[str(o)] for d in branches]).sum(axis=0).tolist() for o in CLOCK},
                     "held": contrasts, "families": {k: v.tolist() for k, v in families.items()}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("held", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--causal", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    a = parser.parse_args()
    audit(a.development, a.held, a.out, a.causal, a.library, a.jobs)
