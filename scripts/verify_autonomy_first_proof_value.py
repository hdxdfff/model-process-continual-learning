"""Recompute first-proof interventions, budget matches, parameter votes and retention."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_first_proof_value import decide, fit, mix, scores
from scripts.autonomy_receipt_support_pressure import grade as grade_pressure
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_condition_before_projection import WRITE
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_early_factor_learning import STAGES
from scripts.run_autonomy_first_proof_value import (
    CAP, CONTROLS, MODES, PRIMARY, REF, TAPES, artifacts, binding, closed, period_arm, physical_part, read_inputs,
    scope, simulate, training,
)
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_condition_before_projection import check_head, valid_proof, valid_write
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS, tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_support import collect, confirm_device
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def design(q, rows, world):
    fact = q["design"]
    t = q["clock"]
    era = t // PERIOD
    assert len(q["origin"]) == 64
    target = scope(world["tasks"][t]).rsplit(":", 1)[0]
    revisiting = any(scope(world["tasks"][s * PERIOD]).rsplit(":", 1)[0] == target for s in range(era))
    expected = 1 if era in STAGES else 2 if revisiting else 0
    assert fact["group"] == expected and 0. < fact["noise"] < .5
    pending = []
    for clock in range(t - CLOCK[0], t):
        item = example(world["tasks"][clock])
        digest = stamp([item[3].tolist(), item[4].tolist(), item[-1].tolist()])
        pending.append([clock, rows[clock][1], digest])
    assert fact["pending"] == pending and all(p[0] + DELAY > t for p in pending)
    p = np.asarray(fact["law"])
    x = np.asarray(fact["features"])
    assert p.shape == (4, 4, 6) and x.shape == (4, 6, 25)
    assert np.isfinite(p).all() and np.isfinite(x).all()
    np.testing.assert_allclose(p.sum(axis=-1), 1., atol=4e-11, rtol=0.)
    for a, item in enumerate(world["offer"][str(t)]):
        legal = np.isin(np.arange(6), example(item)[4])
        assert (p[a, :, legal] > 0.).all() and (p[a, :, ~legal] == 0.).all()
        assert (x[a, :, 14] == legal).all()
    return fact


def matched(raw, draw, seed, world, truth, faults):
    m = np.zeros((2, 4, 4), dtype=int)
    rows = raw["rows"]
    scheduled = [i * PERIOD + CLOCK[0] for i in range(EPOCHS)]
    assert [q["clock"] for q in raw["anchors"]] == scheduled
    for anchor, called in zip(raw["anchors"], raw["acquisitions"], strict=True):
        t = anchor["clock"]
        era = t // PERIOD
        start, end = era * PERIOD, (era + 1) * PERIOD
        assert all(anchor[k] == called[k] for k in ("clock", "origin", "base", "design"))
        assert anchor["branches"][anchor["base"]]["rows"] == rows[t:end]
        probe = witness(draw, seed, era, world["tasks"][start])
        assert len(anchor["branches"]) == 4
        for i, leaf in enumerate(anchor["branches"]):
            path = rows[:t] + leaf["rows"]
            assert len(path) == end
            assert leaf["option"] == i and path[t][4:6] == [i, leaf["label"]]
            target, seen, hits = None, 0, 0
            for clock in range(start, end):
                row = path[clock]
                seen += int(row[3] is not None) + int(row[4] is not None)
                if target is None and row[6] >= TARGET:
                    target = [clock, seen]
                if clock < t:
                    continue
                assert row[0] == clock and row[2] == independent_answer(world["tasks"][clock], truth)
                source = clock - DELAY
                bit = None if source < 0 else (path[source][1] == path[source][2]) ^ (source in faults)
                assert row[3] is bit
                if clock % PERIOD in CLOCK:
                    assert row[5] == independent_answer(world["offer"][str(clock)][row[4]], truth)
                else:
                    assert row[4] is row[5] is None
                hits += int(row[1] == row[2])
            assert target == leaf["target"]
            keep = assess(probe, *check_head(leaf["shelf"]), truth)
            assert [hits, CAP if target is None else target[1], keep] == leaf["value"]
            m[int(era in SHIFTS), i] += [*leaf["value"], 1]
    return m.tolist()


def acquisitions(raw, world, truth, cfg, seed, arm):
    rows = raw["rows"]
    acts = raw["acquisitions"]
    fit_data = cfg.get("proof_fit")
    assert [e["clock"] for e in acts] == [k * PERIOD + CLOCK[0] for k in range(EPOCHS)]
    assert raw["terminal"]["first_proof_arm"] == arm and raw["terminal"]["open_arm"] == WRITE
    standard = {q["clock"]: q for q in raw["proofs"]}
    writes = {q["clock"]: q for q in raw["events"] if "write" in q}
    first_writes = {q["clock"]: q for q in raw["first_writes"]}
    n = np.zeros(3, dtype=int)
    ranked = np.zeros((4, 2), dtype=float)
    for action in acts:
        fact = design(action, rows, world)
        t, base = action["clock"], action["base"]
        pick, expected = decide(MODES[arm], fact, base, seed, t, fit_data)
        assert action["action"] == pick and rows[t][4:6] == [pick, action["label"]]
        np.testing.assert_allclose(action["estimate"], expected, atol=2e-7, rtol=0.)
        n += [int(base != pick), int(t // PERIOD in SHIFTS and base != pick), 0]
        if t in standard:
            old, fresh = standard[t], first_writes[t]
            valid_proof(old)
            assert old["chosen"] == pick and old["seen"] == action["label"] and old["base"] == base
            assert stamp(fresh["head"][0]) == writes[t]["prediction_sha"]
            valid_write(fresh)
            n[2] += int(fresh["used"])
        truth_menu = np.asarray([[independent_answer(q, truth) for q in world["offer"][str(t)]]])
        laws = np.asarray(fact["law"])[None]
        p0, p1, p2 = laws[:, :, 0], laws[:, :, 1], laws[:, :, 2]
        grid = np.asarray(fit_data["conditional"]["mix"]) if fit_data else np.array([[.36, .36, .24, .04]] * 3)
        p = mix(laws, np.array([fact["group"]]), grid)
        ranked += np.asarray([scores(q, truth_menu) for q in (p0, p1, p2, p)])
    assert len(standard) == len(first_writes) == len(STAGES)
    return n.tolist(), ranked.round(8).tolist()


def charge(cfg, raw):
    end = raw["terminal"]
    base = end["early"]["working_peak"] + end["covariance"]["calibration_peak"]
    fit_data = cfg.get("proof_fit")
    model_bytes = sum(np.asarray(v[k]).nbytes for v in fit_data.values() for k in ("mix", "coefficient")) if fit_data else 0
    assert base + model_bytes <= 128 * 1024
    return base, model_bytes


def physical(root, cfg, draw, seed, arm, world, catalog, replay):
    def get(tag):
        path = root / f"{seed}-{arm}-{tag}.json.gz"
        assert sha(path) == catalog[path.name]
        return load_gzip(path)

    before, after, cold = map(get, (0, 1, "readback"))
    state = after["state"]
    raw = {k: before[k] + after[k] for k in TAPES}
    raw |= {"mid": stamp(before["state"]), "terminal": state, "anchors": [], "milestones": state["milestones"],
            "closed": [state["released"][str(i)] for i in range(EPOCHS)]}
    for i, item in enumerate((before, after)):
        check_tensor_checkpoint(root, item)
        if replay:
            tape = Trace(item)
            assert physical_part(cfg, draw, seed, arm, i, tape, before if i else None) == item
            tape.complete()
    recorded = collect(raw, world, cfg, seed, period_arm(arm))
    costs = [confirm_device(item, prior, raw["rows"], world, recorded[0])
             for item, prior in ((before, None), (after, before))]
    votes, bill, peak = check_readback(cold, after, draw, seed, arm, world)
    full = np.asarray([bill, *(p[0] for p in costs)]).sum(axis=0)
    assert full[2] == 80 and full[7] == len(raw["receipts"])
    return raw, recorded, {"cold": votes, "bill": full.tolist(), "peak": max(peak, *(p[1] for p in costs))}, after


def grade(raw, record, world, truth, faults, cfg, draw, seed, arm):
    stat, marks = tally(raw["rows"], world, truth, faults)
    assert marks == raw["milestones"]
    late = sum(q[1] == q[2] and w["date"] == q[0] // PERIOD and q[0] % PERIOD >= CLOCK[1]
               for q, w in zip(raw["rows"], world["tasks"], strict=True))
    cell = {"tally": stat, "milestone": marks, "late": late}
    if arm not in CONTROLS:
        bank, count, _, _, returns = record
        assert (stat["parameters_routes"], len(raw["actions"])) == (count, EPOCHS * 2)
        saved = assess_bank(raw, bank, draw, seed, world, truth)
        assert saved["weight_updates"] == int(returns.sum())
        changes, ranked = acquisitions(raw, world, truth, cfg, seed, arm)
        cell |= saved | {"changes": changes, "forecast": ranked, "private": list(charge(cfg, raw))}
    return cell


def history(root, cfg, draw, seed, raw, method, catalog, replay):
    world, truth, faults = binding(draw, seed)
    stage = method["stage"]
    args = (world, truth, faults, cfg, draw, seed)
    if stage == "development":
        if replay:
            assert raw == simulate(cfg, draw, seed, REF, True)
        b = collect(raw, world, cfg, seed, period_arm(REF))
        result = {"development": matched(raw, draw, seed, world, truth, faults),
                  "anchor_reference": grade(raw, b, *args, REF)}
    else:
        data = {}
        for arm, run in raw.items():
            if replay:
                assert run == (closed(cfg, draw, seed, arm) if arm in CONTROLS else simulate(cfg, draw, seed, arm))
            state = None if arm in CONTROLS else collect(run, world, cfg, seed, period_arm(arm))
            data[arm] = grade(run, state, *args, arm)
        result = {"arms": data}
        if catalog:
            for arm in method["physical_arms"]:
                tape, saved, costs, final = physical(root, cfg, draw, seed, arm, world, catalog, replay)
                data[arm] = grade(tape, saved, *args, arm) | {"physical": costs}
                if arm == PRIMARY:
                    path = root / f"{seed}-pressure.json.gz"
                    assert sha(path) == catalog[path.name]
                    result["pressure"] = grade_pressure(draw, seed, load_gzip(path), final)
        assert set(data) == set(method["arms"])
    print("Verified legal certificates, first answers and parameters", stage, seed, flush=True)
    return {"cohort": stage, "seed": seed, "error_count": len(faults)} | result


def diagnostics(rows, method):
    sample = samples_by_history(rows, method["bootstrap"])

    def diff(a, denominator):
        return ci(a[sample].sum(axis=1) * (100. / denominator), a.sum() * (100. / denominator))

    groups = {}
    for arm in method["arms"]:
        if arm not in CONTROLS:
            cells = [q["arms"][arm] for q in rows]
            groups[arm] = {"changes": np.asarray([p["changes"] for p in cells]).sum(axis=0).tolist(),
                           "forecast": np.asarray([p["forecast"] for p in cells]).sum(axis=0).round(8).tolist(),
                           "private": np.asarray([p["private"] for p in cells]).max(axis=0).tolist()}
            if method["stage"] == "cuda":
                actual = [v["physical"] for v in cells]
                groups[arm]["physical"] = {"cold": sum(q["cold"] for q in actual),
                                          "bill": np.asarray([q["bill"] for q in actual]).sum(axis=0).tolist(),
                                          "peak": max(q["peak"] for q in actual)}
    families = defaultdict(lambda: [0, 0, 0])
    for h in rows:
        ref, primary = h["arms"][REF], h["arms"][PRIMARY]
        for key, a, b in zip(ref["keys"][:-1], ref["probes"][:-1], primary["probes"][:-1], strict=True):
            f = families[key.rsplit(":", 1)[0]]
            f[0] += a
            f[1] += b
            f[2] += AUDIT_SIZE
    output = {"groups": groups, "families": dict(families)}
    if method["stage"] == "cuda":
        pressure = [q["pressure"] for q in rows]
        delta = {k: np.asarray([q["branches"][k]["after"] - q["branches"][k]["before"] for q in pressure])
                 for k in ("fifo", "predicted")}
        n = EPOCHS * AUDIT_SIZE * len(pressure)
        output["pressure"] = {k: diff(v, n) for k, v in delta.items()}
        output["pressure"]["difference"] = diff(delta["predicted"] - delta["fifo"], n)
    return output


def audit(args):
    root = args.root
    method, draw, cfg = read_inputs(root, args.parent, args.prior, args.library)
    stage = method["stage"]
    evidence = read(root / "capture.json")
    catalog, workers = evidence["physical"], evidence["workers"]
    if stage == "cuda":
        needed = {f"{s}-{a}-{part}.json.gz" for s in draw["seeds"] for a in method["physical_arms"]
                  for part in (0, 1, "readback")}
        assert set(catalog) == needed | {f"{s}-pressure.json.gz" for s in draw["seeds"]}
        assert len(workers) == len({entry["pid"] for entry in workers}) == 3
        assert all(q["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3} for q in workers)
    else:
        assert not (catalog or workers)
    if stage != "development":
        md, d, _ = read_inputs(args.development, args.parent, args.prior, args.library)
        assert md["stage"] == "development" and set(d["seeds"]).isdisjoint(draw["seeds"])
        assert method["development"] == sha(args.development / "input.json")
        assert method["training"] == sha(args.development / "capture.json")
        assert fit(training(args.development, d), SHIFTS) == cfg["proof_fit"]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        all_runs = [pool.submit(history, root, cfg, draw, s, raw, method, catalog, args.library is not None)
                    for s, raw in artifacts(root, draw, stage)]
        rows = [r.result() for r in all_runs]
    tag = sha(root / "input.json")
    if stage == "development":
        totals = np.asarray([r["development"] for r in rows]).sum(axis=0).tolist()
        durable(args.out, {"input": tag, "histories": rows, "totals": totals, "fit": fit(training(root, draw), SHIFTS)})
    else:
        report(root, method, rows, args.out, arms=method["arms"], primary=PRIMARY, reference=REF)
        durable(args.mechanism, {"input": tag} | diagnostics(rows, method))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for field in ("parent", "prior", "library", "development", "out", "mechanism"):
        p.add_argument("--" + field, type=Path)
    p.add_argument("--jobs", type=int, default=6)
    audit(p.parse_args())
