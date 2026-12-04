"""Recompute legal feedback, parameter readout and the matched intervention scores."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import (
    CLOCK, DELAY, DIM, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp,
)
from scripts.autonomy_conditional_margin_projection import METHODS, WIDTH, WRITES, preferred
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_conditional_margin_projection import (
    ANCHOR_PERIODS, CAP, MID, PRIMARY, REFERENCE, STEPS, TAPES, TREATMENTS,
    arguments, binding, fit_saved, inputs, physical_part, scope, simulate, trace,
)
from scripts.run_autonomy_early_evidence_transfer import LATE
from scripts.run_autonomy_late_numeric_long import check_physical
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_early_evidence_transfer import measure as previous_grade, physical as previous_device
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_second_proof_readout import checked_map, grade_bank
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def released(label, verdict, receipt, source, faults):
    if source < 0:
        return receipt is None
    return receipt is ((label == verdict) ^ (source in faults))


def check_design(record, rows, world):
    clock = record["clock"]
    era, offset = divmod(clock, PERIOD)
    waiting = [s for s in range(max(0, clock - DELAY + 1), clock) if world["tasks"][s]["date"] == era]
    assert record["sources"] == waiting
    assert 0 < record["rate"] < .5
    assert record["paths"] == (2 ** (len(waiting) + 1) - 1)
    assert len(record["metrics"]) == 3 + int(record["retention"])
    assert not record["retention"] or offset == WRITES[1]
    assert all(len(x) == 4 and all(0 <= y <= 1.000000001 for y in x) for x in record["metrics"])
    assert len(record["work"]) == 1 + int(record["retention"])
    assert all(w[0] == WIDTH and w[1] == record["paths"] * (6 * 24 + 1) and w[2] >= 0 for w in record["work"])
    assert len(record["features"]) == len(record["metrics"])
    power, now = record["choice"], rows[clock]
    assert 0 <= power < len(record["metrics"]) and now[0] == clock
    assert len(record["mass"]) == WIDTH and min(record["mass"]) > 0.
    assert abs(sum(record["mass"]) - 1) < 1.e-9 and stamp(record["mass"]) == record["selected"][1]
    if not power:
        assert record["selected"] == record["raw"]
    if power in (1, 2):
        assert record["selected"][0] == record["raw"][0]
    return power


def check_main(raw, world, seed, arm, cfg, hardware):
    events = {e["clock"]: e for e in raw["events"] if "write" in e}
    writes = checked_map(raw["margin_writes"])
    assert set(writes) == {p * PERIOD + t for p in range(EPOCHS) for t in WRITES}
    tally = np.zeros((len(WRITES), len(METHODS)), dtype=int)
    totals = np.zeros((len(WRITES), 4), dtype=int)
    for clock, record in writes.items():
        selected = check_design(record, raw["rows"], world)
        tick = WRITES.index(clock % PERIOD)
        assert selected == preferred(arm, record, seed, cfg.get("margin_fit"))
        e = events[clock]
        assert e["support_sha"] == record["selected"][0]
        assert e["start_mass"] == record["mass"]
        if not hardware:
            assert stamp(e["support"]) == record["selected"][0]
        tally[tick, selected] += 1
        totals[tick] += [record["teacher"], record["paths"], sum(v[1] for v in record["work"]),
                         sum(v[2] for v in record["work"])]
    return {"choices": tally.tolist(), "host_work": totals.tolist()}


def branch_stamp(raw, world, truth, faults, draw, seed):
    stock = raw["rows"]
    wanted = [e * PERIOD + t for e in ANCHOR_PERIODS for t in WRITES]
    assert [q["design"]["clock"] for q in raw["pairs"]] == wanted
    base_writes = checked_map(raw["margin_writes"])
    aggregate = np.zeros((len(WRITES), len(METHODS), 9), dtype=int)
    for node in raw["pairs"]:
        record = node["design"]
        clock = record["clock"]
        tick = WRITES.index(clock % PERIOD)
        era = clock // PERIOD
        begin, end = era * PERIOD, (era + 2) * PERIOD
        probe = witness(draw, seed, era, world["tasks"][begin])
        assert node["paths"][0]["rows"] == stock[clock:end]
        assert record == {k: base_writes[clock][k] for k in record}
        key = scope(world["tasks"][begin])
        assert node["paths"][0]["head"] == [raw["terminal"]["simulated_output"][key],
                                            raw["terminal"]["published_mass"][key]]
        assert len(node["paths"]) == len(record["metrics"])
        for action, branch in enumerate(node["paths"]):
            rows = stock[:clock] + branch["rows"]
            assert len(rows) == end and branch["choice"]["choice"] == action
            assert record == {k: branch["choice"][k] for k in record}
            assert check_design(branch["choice"], rows, world) == action
            assert rows[clock][3:6] == stock[clock][3:6]
            marks = [None, None]
            total = 0
            for t in range(begin, end):
                row = rows[t]
                assert row[0] == t
                if t % PERIOD == 0:
                    total = 0
                origin = t - DELAY
                past = rows[max(0, origin)]
                assert row[2] == independent_answer(world["tasks"][t], truth)
                assert released(past[1], past[2], row[3], origin, faults)
                if t % PERIOD in CLOCK:
                    assert row[5] == independent_answer(world["offer"][str(t)][row[4]], truth)
                else:
                    assert row[4] is row[5] is None
                total += int(row[3] is not None) + int(row[4] is not None)
                case = t // PERIOD - era
                if marks[case] is None and row[6] >= TARGET:
                    marks[case] = [t, total]
                if t % PERIOD == PERIOD - 1:
                    assert total == CAP
            assert marks == branch["mark"]
            support, mass = map(np.asarray, branch["head"])
            assert support.shape == (WIDTH, DIM) and mass.shape == (WIDTH,) and min(mass) > 0
            current = assess(world["panel"][era], support, mass, truth)
            assert current == rows[(era + 1) * PERIOD - 1][6]
            assert branch["score"] == [
                sum(row[1] == row[2] for row in rows[clock:]), sum(m[1] if m is not None else CAP for m in marks),
                assess(probe, support, mass, truth),
            ]
            shifts = [sum(rows[t][1] == rows[t][2] for t in range(max(clock, lo), hi)) for lo, hi in
                      ((begin, begin + 6), (begin + 6, begin + 8), (begin + 8, begin + PERIOD),
                       (begin + PERIOD, end))]
            # The same-head receipt update before the next write is counted separately.
            changed_order = [e["clock"] for e in branch["writes"]]
            assert changed_order == [t for t in range(clock, end) if t % PERIOD in SCHEDULE]
            assert branch["writes"][0]["support_sha"] == branch["choice"]["selected"][0]
            found = int(marks[0] is not None and marks[0][0] <= begin + 6)
            aggregate[tick, action] += [1, *branch["score"], *shifts, found]
    return aggregate.tolist()


def check_device(root, cfg, draw, seed, arm, world, listing, replay):
    if arm not in TREATMENTS:
        return previous_device(root, cfg, draw, seed, arm, world, listing, replay)
    name = f"{seed}-{arm}"

    def saved(phase):
        p = root / f"{name}-{phase}.json.gz"
        assert sha(p) == listing[p.name]
        return load_gzip(p)

    first, second, cold = map(saved, (0, 1, "readback"))
    terminal = second["state"]
    raw = {key: first[key] + second[key] for key in TAPES} | {
        "mid": stamp(first["state"]), "terminal": terminal, "milestones": terminal["milestones"],
        "closed": [terminal["released"][str(i)] for i in range(EPOCHS)],
    }
    bank, bills, calls = {}, [], 0
    for phase, part in enumerate((first, second)):
        check_tensor_checkpoint(root, part)
        if replay:
            runner = Trace(part)
            expected = physical_part(cfg, draw, seed, arm, phase, runner, first if phase else None)
            assert canonical(expected) == canonical(part)
            runner.complete()
        final = Trace(part)
        if phase:
            assert final.use("restore", name=f"{name}-{MID}") == first["state"]["slots"]
            assert final.use("audit") == first["audit"]
        else:
            assert final.use("reset") is True
        block = {k: part[k] for k in ("events", "opinions", "receipts", "first_writes", "rpcs")} | {"rows": raw["rows"]}
        _, uses = grade_bank(block, world, PARENT, bank, (phase * MID, (phase + 1) * MID), final)
        calls += uses
        outcome = final.use("audit")
        state = part["state"]
        assert outcome == part["audit"]
        check_physical({"slots": state["slots"], "published_hashes": state["published_hashes"],
                        "mass_hashes": {k: stamp(x) for k, x in state["published_mass"].items()}}, outcome)
        assert final.use("save", name=f"{name}-{(phase + 1) * MID}") == part["weights"]
        final.complete()
        bills.append((final.bill, final.peak))
    count, paid, peak = check_readback(cold, second, draw, seed, arm, world)
    bills.append((paid, peak))
    work = np.asarray([r[0] for r in bills]).sum(axis=0)
    assert work[2] == EPOCHS * len(SCHEDULE) and work[7] == len(raw["receipts"]) and work[6] == calls + count
    return raw, bank, second, {"bill": work.tolist(), "cold": count, "peak": max(r[1] for r in bills)}


def grade(root, cfg, draw, seed, method, raw, listing, replay):
    stage = method["stage"]
    world, truth, faults = binding(draw, seed)
    result = {"seed": seed, "cohort": stage, "error_count": len(faults)}
    if stage == "development":
        if replay:
            assert canonical(raw) == canonical(simulate(cfg, draw, seed, REFERENCE, True))
        a = previous_grade(raw, cfg, world, truth, faults, draw, seed, LATE)
        a["projection"] = check_main(raw, world, seed, REFERENCE, cfg, False)
        result |= {"arms": {REFERENCE: a}, "matched": branch_stamp(raw, world, truth, faults, draw, seed)}
    else:
        data = {}
        observed = {arm: (v, None, {}) for arm, v in raw.items()}
        for arm in method["physical_arms"]:
            v, bank, terminal, costs = check_device(root, cfg, draw, seed, arm, world, listing, replay)
            observed[arm] = v, bank, {"physical": costs}
            if arm == PRIMARY:
                p = root / f"{seed}-pressure.json.gz"
                assert sha(p) == listing[p.name]
                result["pressure"] = pressure_grade(draw, seed, load_gzip(p), terminal["state"])
        for arm, (v, bank, extra) in observed.items():
            if replay and bank is None:
                assert canonical(v) == canonical(trace(cfg, draw, seed, arm))
            a = previous_grade(v, cfg, world, truth, faults, draw, seed, LATE if arm in TREATMENTS else arm, bank)
            if arm in TREATMENTS:
                a["projection"] = check_main(v, world, seed, arm, cfg, bank is not None)
            data[arm] = a | extra
        assert set(data) == set(method["arms"])
        result["arms"] = data
    print("Verified conditional vote", stage, seed, flush=True)
    return result


def grade_file(root, cfg, draw, entry, method, listing, replay):
    seed = entry["seed"]
    prefix = "branch" if method["stage"] == "development" else "run"
    path = root / f"{prefix}-{seed}.json.gz"
    assert sha(path) == entry["file"]
    return grade(root, cfg, draw, seed, method, load_gzip(path), listing, replay)


def summarize(rows, method, score, tag):
    a = score["arms"][PRIMARY]
    b = score["arms"][score["best"]]
    interval = score["first_joint"]
    match = a["strongest_fees"]
    entry = bool(interval["effect_pp"] >= 1. and interval["interval_95_pp"][0] > 0 and match["common"]
                 and match["feedback"][0] <= match["feedback"][1] and a["censored_fees"] <= b["censored_fees"]
                 and a["erasure"]["effect_pp"] > 0 and a["old_effect"]["effect_pp"] >= -3.)
    families = defaultdict(lambda: [0, 0, 0])
    projections = {}
    for row in rows:
        left, right = (row["arms"][x] for x in (REFERENCE, PRIMARY))
        for key, i, j in zip(left["keys"][:-1], left["probes"][:-1], right["probes"][:-1], strict=True):
            group = families[key.rsplit(":", 1)[0]]
            group[0] += i
            group[1] += j
            group[2] += AUDIT_SIZE
    for arm in method["arms"]:
        if arm in TREATMENTS:
            data = [r["arms"][arm]["projection"] for r in rows]
            projections[arm] = {k: np.asarray([d[k] for d in data]).sum(axis=0).tolist() for k in data[0]}
    result = {"input": tag, "cuda_entry": entry, "families": dict(families), "projections": projections}
    if method["stage"] == "cuda":
        result["pressure"] = [r["pressure"] for r in rows]
    return result


def audit(args):
    method, draw, cfg = inputs(args.root, args)
    captured = read(args.root / "capture.json")
    tag = sha(args.root / "input.json")
    assert captured["input"] == tag
    device_data = captured["device"]
    entries = captured["history"]
    n = len(entries)
    assert [entry["seed"] for entry in entries] == draw["seeds"]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(grade_file, [args.root] * n, [cfg] * n, [draw] * n, entries, [method] * n,
                             [device_data] * n, [not args.recorded_only] * n))
    if method["stage"] == "development":
        fit = fit_saved(args.root, draw)
        assert fit == read(args.root / "fit.json")
        main = np.asarray([r["matched"] for r in rows]).sum(axis=0).tolist()
        durable(args.out, {"input": tag, "groups": main, "fit": fit, "histories": rows})
        if args.seal_fit:
            durable(args.root / "fit-verified.json", {"input": tag, "capture": sha(args.root / "capture.json"),
                                                       "fit": sha(args.root / "fit.json")})
    else:
        report(args.root, method, rows, args.out, tuple(method["arms"]), PRIMARY, REFERENCE)
        assert args.mechanism is not None
        durable(args.mechanism, summarize(rows, method, read(args.out), tag))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mechanism", type=Path)
    p.add_argument("--recorded-only", action="store_true")
    p.add_argument("--seal-fit", action="store_true")
    audit(p.parse_args())
