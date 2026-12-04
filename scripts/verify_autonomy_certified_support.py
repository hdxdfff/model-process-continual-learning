"""Independently audit support membership, projection choices and legal outcomes."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_certified_support import (
    CHOICES, MAX_MOVES, PRIMARY, WIDTH, boards, choose_policy, features, relocate, representation, reweight,
)
from scripts.autonomy_composed_feasible import exact_rows
from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.run_autonomy_certified_support import (
    CAP, CONTROLS, GEOMETRY, MID, OLDER, REFERENCE, STEPS, TAPES, arguments, binding, fit_saved, inputs,
    physical_part, program_trace, records, scope, simulate,
)
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_late_numeric_long import check_physical
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_candidate_geometry import measure as previous_score, physical as previous_physical
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_disagreement_calibration import verify_fit
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import checked_map, checks, grade_bank
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def position(world, rows, clock):
    era, offset = divmod(clock, PERIOD)
    start = era * PERIOD
    cert = []
    for p in CLOCK:
        if p > offset:
            continue
        picked, code = rows[start + p][4:6]
        legal = example(world["offer"][str(start + p)][picked])
        cert.append(exact_rows(legal, legal[4] == code))
    normals = np.concatenate([a for a, _ in cert])
    limit = np.concatenate([b for _, b in cert])
    queue = [(example(world["tasks"][t]), rows[t][1]) for t in range(max(start, clock - DELAY + 1), clock)
             if world["tasks"][t]["date"] == era]
    return normals, limit, queue


def verify_choice(record, raw, world, event, arm, model, seed):
    t = record["clock"]
    norm, limit, waiting = position(world, raw["rows"], t)
    card = example(world["tasks"][t])
    assert t % PERIOD in SCHEDULE and card[0] == t // PERIOD
    bank, report = record["options"], record["work"]
    assert len(bank) == len(CHOICES) and all(x is not None for x in bank[:4])
    if t % PERIOD in CLOCK:
        assert bank[4] is None
    elif bank[4] is not None:
        assert (np.asarray(bank[4][0]) @ norm.T > limit).all()
    for x in bank:
        if x is None:
            continue
        xyz, mass = map(np.asarray, x)
        assert xyz.shape == (WIDTH, 7) and mass.shape == (WIDTH,) and np.isfinite(xyz).all()
        assert (mass > 0.).all() and abs(float(mass.sum()) - 1.) < 2e-12
    pool = np.asarray(record["pool"]).reshape(-1, 7)
    centers, weights = map(np.asarray, bank[0])
    active, pieces, skipped, split = report["lines"]
    assert 0 < active + skipped <= WIDTH and 0 <= split <= active <= pieces
    assert len(pool) == len(report["slots"]) == len(record["mass"]) == report["accepted"] <= 2 * active
    assert (pool @ norm.T > limit).all()
    assert record["workspace"] >= 0 and 0 < report["packet_bytes"] <= 32768
    if len(pool):
        np.testing.assert_allclose(np.sum(record["mass"]), 1., atol=2e-12, rtol=0.)
        actual = card[4][choices(pool, card[3], card[-1])] != report["leading"]
        slots = np.asarray(report["slots"])
        assert (slots[:, 1] == actual).all() and (0 <= slots[:, 0]).all() and max(slots[:, 0]) < active + skipped
        assert len({tuple(x) for x in report["slots"]}) == len(slots)
    else:
        actual = np.zeros(0, dtype=bool)
    assert report["side_counts"] == [int((~actual).sum()), int(actual.sum())]

    assert bank[0][0] == bank[1][0] and bank[0][1] == bank[2][1] and bank[2][0] == bank[3][0]
    error = record["error"]
    assert 0. < error < .5 and len(waiting) <= 3
    target, hold = map(np.asarray, record["estimands"])
    training, checking = boards(card, True), boards(card, False)
    fixed = representation(centers, training, waiting, error)
    if len(pool):
        proposed = representation(pool, training, waiting, error)
        selected, design, moves = relocate(centers, fixed, weights, target, pool, proposed)
        assert len(moves) <= MAX_MOVES and moves == record["moves"] and selected.tolist() == bank[2][0]
    else:
        assert not record["moves"] and bank[2][0] == bank[0][0]
        design = fixed
    for base, actual_mass in ((fixed, bank[1][1]), (design, bank[3][1])):
        np.testing.assert_allclose(reweight(base, target, weights), actual_mass, atol=1.1e-10, rtol=0.)
    for i, x in enumerate(bank):
        if x is None:
            assert record["metrics"][i] is None
            continue
        p, w = map(np.asarray, x)
        forecast = w @ representation(p, training, waiting, error)
        held = w @ representation(p, checking, waiting, error)
        fit = [float(np.square(forecast - target).sum()), float(np.square(held - hold).sum()),
               float(np.abs(w - weights).sum()), float(w @ w), int(np.any(p != centers, axis=1).sum())]
        np.testing.assert_allclose(record["metrics"][i], fit, atol=5.1e-10, rtol=0.)
    expected = features(record["target"], record["metrics"])
    assert expected == record["features"]
    mode, score = choose_policy(arm, record, seed, model)
    assert record["chosen"] == mode
    np.testing.assert_allclose(record["estimate"], score, atol=1.1e-9, rtol=0.)
    request = bank[mode]
    assert record["request"] == request and event["support_sha"] == stamp(request[0])
    assert event["support"] == record["predicted"] and event["prediction_sha"] == stamp(record["predicted"])
    assert event["start_mass"] == request[1]


def measure(raw, cfg, world, truth, faults, draw, seed, arm, bank=None):
    if arm in (*CONTROLS, *GEOMETRY, *OLDER):
        return previous_score(raw, cfg, world, truth, faults, draw, seed, arm, bank)
    sums, marks = tally(raw["rows"], world, truth, faults)
    assert marks == raw["milestones"]
    assert sum(row[3] is not None for row in raw["rows"]) == STEPS - DELAY
    if bank is None:
        bank = {}
        grade_bank(raw, world, PARENT, bank, (0, STEPS))
    checks(raw, raw["rows"], world, (0, STEPS), PARENT, seed)
    final = assess_bank(raw, bank, draw, seed, world, truth)
    events = checked_map(q for q in raw["events"] if "write" in q)
    entries = checked_map(raw["coordinate_writes"])
    assert set(entries) == set(events) == {t for t in range(STEPS) if t % PERIOD in SCHEDULE}
    results = np.zeros((len(SCHEDULE), len(CHOICES), 3), dtype=int)
    log = []
    for t, record in entries.items():
        offset = t % PERIOD
        model = cfg.get("support_fit", {}).get(str(offset))
        verify_choice(record, raw, world, events[t], arm, model, seed)
        option = record["chosen"]
        head, mass = record["options"][option]
        old, former = record["options"][0]
        results[list(SCHEDULE).index(offset), option] += [1, int(head != old), int(mass != former)]
        log.append(record["work"]["lines"])
    assert final["writes"] == len(entries) == EPOCHS * len(SCHEDULE)
    return final | {"tally": sums, "milestone": marks,
                    "late": sum(r[1] == r[2] for r in raw["rows"] if r[0] % PERIOD >= CLOCK[1]),
                    "choices": results.tolist(), "lines": np.asarray(log).sum(axis=0).tolist(),
                    "new_slots": sum(len(q["moves"]) for q in entries.values()),
                    "memory": max(q["workspace"] for q in entries.values())}


def matched(raw, world, truth, faults, seed, draw):
    rows = raw["rows"]
    entries = checked_map(raw["coordinate_writes"])
    result = np.zeros((len(SCHEDULE), len(CHOICES), 4), dtype=int)
    assert [p["record"]["clock"] for p in raw["anchors"]] == list(entries)
    for anchor in raw["anchors"]:
        rec = anchor["record"]
        t = rec["clock"]
        era, offset = divmod(t, PERIOD)
        start, stop = era * PERIOD, (era + 1) * PERIOD
        assert entries[t] == rec and rec["chosen"] == 0
        possible = {str(i) for i, x in enumerate(rec["options"]) if x is not None}
        assert set(anchor["branches"]) == possible
        before = anchor["branches"]["0"]
        assert before["rows"] == rows[t:stop] and before["mark"] == raw["milestones"][era]
        y = witness(draw, seed, era, world["tasks"][start])
        for mode, trial in anchor["branches"].items():
            replay = trial["rows"]
            assert [q[0] for q in replay] == list(range(t, stop))
            assert replay[0][3:6] == rows[t][3:6]
            timing, spent = None, 0
            for row in rows[start:t] + replay:
                now = row[0]
                actual = independent_answer(world["tasks"][now], truth)
                assert row[2] == actual
                source = now - DELAY
                arrived = None
                if source >= 0:
                    earlier = rows[source] if source < t else replay[source - t]
                    arrived = (earlier[1] == earlier[2]) ^ (source in faults)
                assert row[3] is arrived
                spent += int(arrived is not None)
                if now % PERIOD in CLOCK:
                    assert 0 <= row[4] < 4
                    assert row[5] == independent_answer(world["offer"][str(now)][row[4]], truth)
                    spent += 1
                else:
                    assert row[4] is row[5] is None
                if timing is None and row[6] >= TARGET:
                    timing = [now, spent]
            assert spent == CAP - (DELAY if not era else 0) and timing == trial["mark"]
            cols, masses = map(np.asarray, trial["head"])
            assert cols.shape == (WIDTH, 7) and masses.shape == (WIDTH,) and min(masses) > 0.
            assert assess(world["panel"][era], cols, masses, truth) == replay[-1][6]
            observed = [sum(p[1] == p[2] for p in replay), CAP if timing is None else timing[1],
                        assess(y, cols, masses, truth)]
            assert trial["value"] == observed
            result[list(SCHEDULE).index(offset), int(mode)] += [1, *observed]
    return result.tolist()


def physical(root, cfg, draw, seed, arm, world, catalog, replay):
    if arm in (*GEOMETRY, *OLDER):
        return previous_physical(root, cfg, draw, seed, arm, world, catalog, replay)
    prefix = f"{seed}-{arm}"

    def open_run(which):
        path = root / f"{prefix}-{which}.json.gz"
        assert sha(path) == catalog[path.name]
        return load_gzip(path)

    front, tail, cold = map(open_run, (0, 1, "readback"))
    end = tail["state"]
    merged = {k: front[k] + tail[k] for k in TAPES}
    merged |= {"mid": stamp(front["state"]), "terminal": end, "milestones": end["milestones"],
               "closed": [end["released"][str(e)] for e in range(EPOCHS)]}
    bank, bills, calls = {}, [], 0
    for part, run in enumerate((front, tail)):
        check_tensor_checkpoint(root, run)
        if replay:
            native = Trace(run)
            a = physical_part(cfg, draw, seed, arm, part, native, front if part else None)
            assert canonical(a) == canonical(run)
            native.complete()
        tape = Trace(run)
        if part:
            assert tape.use("restore", name=f"{prefix}-{MID}") == front["state"]["slots"]
            assert tape.use("audit") == front["audit"]
        else:
            assert tape.use("reset") is True
        data = {k: run[k] for k in ("events", "opinions", "receipts", "first_writes", "rpcs")} | {"rows": merged["rows"]}
        _, used = grade_bank(data, world, PARENT, bank, (part * MID, (part + 1) * MID), tape)
        calls += used
        audit = tape.use("audit")
        assert audit == run["audit"]
        state = run["state"]
        check_physical({"slots": state["slots"], "published_hashes": state["published_hashes"],
                        "mass_hashes": {k: stamp(v) for k, v in state["published_mass"].items()}}, audit)
        assert tape.use("save", name=f"{prefix}-{(part + 1) * MID}") == run["weights"]
        tape.complete()
        bills.append((tape.bill, tape.peak))
    count, bill, peak = check_readback(cold, tail, draw, seed, arm, world)
    bills.append((bill, peak))
    complete = np.asarray([b[0] for b in bills]).sum(axis=0)
    assert complete[2] == EPOCHS * len(SCHEDULE) and complete[7] == len(merged["receipts"])
    assert complete[6] == calls + count
    return merged, bank, tail, {"bill": complete.tolist(), "cold": count, "peak": max(v[1] for v in bills)}


def history(root, cfg, draw, seed, method, raw, catalog, replay):
    world, truth, faults = binding(draw, seed)
    stage = method["stage"]
    tags = {"seed": seed, "cohort": stage, "error_count": len(faults)}

    def score(data, arm, bank=None):
        return measure(data, cfg, world, truth, faults, draw, seed, arm, bank)

    if stage == "development":
        if replay:
            assert canonical(raw) == canonical(simulate(cfg, draw, seed, REFERENCE, True))
        tags |= {"arms": {REFERENCE: score(raw, REFERENCE)}, "matched": matched(raw, world, truth, faults, seed, draw)}
    else:
        cells = {}
        for arm, tape in raw.items():
            if replay:
                assert canonical(tape) == canonical(program_trace(cfg, draw, seed, arm))
            cells[arm] = score(tape, arm)
        for arm in method["physical_arms"]:
            trace, bank, last, cost = physical(root, cfg, draw, seed, arm, world, catalog, replay)
            cells[arm] = score(trace, arm, bank) | {"physical": cost}
            if arm == PRIMARY:
                path = root / f"{seed}-pressure.json.gz"
                assert sha(path) == catalog[path.name]
                tags["pressure"] = pressure_grade(draw, seed, load_gzip(path), last)
        assert set(cells) == set(method["arms"])
        tags["arms"] = cells
    print("Verified certified support", stage, seed, flush=True)
    return tags


def mechanism(rows, method, audit, tag):
    strongest = audit["arms"][audit["best"]]
    policy = audit["arms"][PRIMARY]
    cost = policy["strongest_fees"]
    effect = audit["first_joint"]
    ready = (effect["effect_pp"] >= 1. and effect["interval_95_pp"][0] > 0. and cost["common"] > 0
             and cost["feedback"][0] <= cost["feedback"][1] and policy["censored_fees"] <= strongest["censored_fees"]
             and policy["old_effect"]["effect_pp"] >= -3. and policy["erasure"]["effect_pp"] > 0.)
    measures, families = {}, defaultdict(lambda: [0, 0, 0])
    for arm in method["arms"]:
        if arm in (*CONTROLS, *OLDER, *GEOMETRY):
            continue
        runs = [h["arms"][arm] for h in rows]
        status = {name: np.asarray([x[name] for x in runs]).sum(axis=0).tolist()
                  for name in ("choices", "lines", "new_slots")}
        status["memory"] = max(x["memory"] for x in runs)
        if arm in method["physical_arms"]:
            hw = [x["physical"] for x in runs]
            status["hardware"] = {"bill": np.asarray([z["bill"] for z in hw]).sum(axis=0).tolist(),
                                  "cold": sum(z["cold"] for z in hw), "peak": max(z["peak"] for z in hw)}
        measures[arm] = status
    for h in rows:
        original, variant = (h["arms"][k] for k in (REFERENCE, PRIMARY))
        for n, a, b in zip(original["keys"][:-1], original["probes"][:-1], variant["probes"][:-1], strict=True):
            g = families[n.rsplit(":", 1)[0]]
            g[0] += a
            g[1] += b
            g[2] += AUDIT_SIZE
    result = {"input": tag, "cuda_entry": bool(ready), "counts": measures, "families": dict(families)}
    if method["stage"] == "cuda":
        result["pressure"] = {mode: [r["pressure"]["branches"][mode] for r in rows] for mode in ("fifo", "predicted")}
    return result


def audit(args):
    root = args.root
    method, draw, cfg = inputs(root, args)
    stage = method["stage"]
    summary = read(root / "capture.json")
    catalog, workers = summary["physical"], summary["workers"]
    if stage == "cuda":
        gate = read(args.held / "mechanism.json")
        assert gate["cuda_entry"] and method["entry"] == [gate["input"], sha(args.held / "mechanism.json")]
        assert gate["input"] == sha(args.held / "input.json")
        expected = {f"{s}-{a}-{part}.json.gz" for s in draw["seeds"] for a in method["physical_arms"]
                    for part in (0, 1, "readback")} | {f"{s}-pressure.json.gz" for s in draw["seeds"]}
        assert set(catalog) == expected and len(workers) == len({x["pid"] for x in workers}) == 3
        assert all(x["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3} for x in workers)
    else:
        assert not (catalog or workers)
    data = root if stage == "development" else args.development
    sealed, sample, _ = inputs(data, args)
    assert sealed["stage"] == "development"
    fitted = fit_saved(data, sample)
    if (data / "fit.json").exists():
        fixed = read(data / "fit.json")
        verify_fit(fitted, fixed, args.recorded_only)
        fitted = fixed
    if stage != "development":
        assert set(sample["seeds"]).isdisjoint(draw["seeds"]) and fitted == cfg["support_fit"]
        assert method["development"] == sha(data / "input.json") and method["training"] == sha(data / "capture.json")
    tag = sha(root / "input.json")
    with ProcessPoolExecutor(max_workers=args.jobs) as team:
        jobs = [team.submit(history, root, cfg, draw, s, method, raw, catalog, not args.recorded_only)
                for s, raw in records(root, draw, stage)]
        rows = [t.result() for t in jobs]
    if stage == "development":
        durable(args.out, {"input": tag, "fit": fitted, "histories": rows,
                           "totals": np.asarray([q["matched"] for q in rows]).sum(axis=0).tolist()})
        if args.seal_fit:
            path = root / "fit.json"
            durable(path, fitted)
            durable(root / "fit-verified.json", {"input": tag, "capture": sha(root / "capture.json"), "fit": sha(path)})
    else:
        report(root, method, rows, args.out, arms=method["arms"], primary=PRIMARY, reference=REFERENCE)
        durable(args.mechanism, mechanism(rows, method, read(args.out), tag))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mechanism", type=Path)
    p.add_argument("--recorded-only", action="store_true")
    p.add_argument("--seal-fit", action="store_true")
    audit(p.parse_args())
