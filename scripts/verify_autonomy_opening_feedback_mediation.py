"""Replay the receipt ledger and independently grade matched opening interventions."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_opening_feedback_policy import OPTIONS, SIZE, decision, design
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_late_numeric_long import check_physical
from scripts.run_autonomy_opening_feedback_mediation import (
    CAP, CONTROLS, GREEDY, MID, PRIMARY, REF, STEPS, TAPES, arguments, binding, closed,
    fit_saved, inputs, physical_part, records, scope, simulate,
)
from scripts.run_autonomy_opening_reissue_prior import PARENT, select
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS, tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import checks, grade_bank
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


PHASES = ((0, CLOCK[0]), (CLOCK[0], DELAY), (DELAY, CLOCK[1]), (CLOCK[1], PERIOD))


def first_decision(data, world, rows, t, arm, seed, recipe, recurring):
    clock = t + CLOCK[0]
    assert data["clock"] == clock and data["recurring"] is recurring and 0. < data["rate"] < .5
    items = [example(world["tasks"][q]) for q in range(t, clock)]
    assert data["submitted"] == [rows[q][1] for q in range(t, clock)]
    waiting = list(zip(items, data["submitted"], strict=True))
    menu = [example(q) for q in world["offer"][str(clock)]]
    task = example(world["tasks"][clock])
    task = task if task[0] == t // PERIOD else None
    for head in data["heads"]:
        points, mass = map(np.asarray, head)
        assert points.shape == (len(mass), 7) and 0 < len(mass) <= SIZE
        assert np.isfinite(points).all() and (mass > 0.).all() and abs(float(mass.sum()) - 1.) < 2e-10
    forecast = design(data["heads"], menu, task, waiting, data["rate"], data["base"], t // PERIOD, recurring)
    for k in forecast:
        np.testing.assert_allclose(forecast[k], data["plan"][k], atol=1.1e-10, rtol=0.)
    action, estimate = decision(arm, data["base"], data["plan"], seed, clock, recipe.get("certificate_fit"))
    assert action == data["action"] and estimate == data["estimate"]
    assert rows[clock][4:6] == [action // 2, data["label"]]
    return int(action // 2 != data["base"]), int(action % 2)


def score_branch(leaf, raw, world, truth, faults, seed, draw, t):
    era, rows = t // PERIOD, leaf["rows"]
    assert len(rows) == PERIOD and rows[CLOCK[0]][4] == leaf["action"] // 2
    head, mass = map(np.asarray, leaf["head"])
    assert head.shape == (24, 7) and mass.shape == (24,) and np.all(mass > 0.)
    assert np.isfinite(head).all() and abs(float(mass.sum()) - 1.) < 2e-12
    mark, total = None, 0
    for offset, r in enumerate(rows):
        clock = t + offset
        assert r[0] == clock and r[2] == independent_answer(world["tasks"][clock], truth)
        source = clock - DELAY
        event = None
        if source >= 0:
            earlier = raw["rows"][source] if source < t else rows[source - t]
            event = (earlier[1] == earlier[2]) ^ (source in faults)
        assert r[3] is event
        total += int(event is not None)
        if offset in CLOCK:
            assert 0 <= r[4] < 4
            assert r[5] == independent_answer(world["offer"][str(clock)][r[4]], truth)
            total += 1
        else:
            assert r[4] is r[5] is None
        assert 0 <= r[6] <= 24
        if r[6] >= TARGET and mark is None:
            mark = [clock, total]
    assert total == CAP - (DELAY if t == 0 else 0) and mark == leaf["mark"]
    assert assess(world["panel"][era], head, mass, truth) == rows[-1][6]
    probe = witness(draw, seed, era, world["tasks"][t])
    counts = [sum(r[1] == r[2] for r in rows[a:b]) for a, b in PHASES]
    expected = [sum(counts), CAP if mark is None else mark[1], assess(probe, head, mass, truth), counts[0]]
    assert expected == leaf["value"]
    return np.array(counts)


def matched(raw, world, truth, faults, seed, draw):
    assert len(raw["anchors"]) == EPOCHS
    value, change, event_count = [], [], []
    for era, item in enumerate(raw["anchors"]):
        t, record, options = era * PERIOD, item["record"], item["choices"]
        assert t == item["clock"] and record == raw["certificate_decisions"][era]
        assert len(options) == OPTIONS
        assert [branch["action"] for branch in options] == list(range(OPTIONS))
        ref, pinned = item["reference"], item["pinned"]
        natural, shared = options[record["action"]], options[ref["action"]]
        assert natural["rows"] == raw["rows"][t:t + PERIOD]
        assert natural["action"] == 2 * record["base"] and ref["action"] % 2 == 0
        assert pinned["action"] == ref["action"] and pinned["write"] == ref["write"]
        assert [r[1] for r in ref["rows"][CLOCK[0]:DELAY]] == [r[1] for r in pinned["rows"][CLOCK[0]:DELAY]]
        assert all(b["rows"][:CLOCK[0]] == natural["rows"][:CLOCK[0]] for b in (*options, pinned))
        assert shared["rows"][CLOCK[0]][4:6] == pinned["rows"][CLOCK[0]][4:6] == ref["rows"][CLOCK[0]][4:6]
        assert [tuple(r[3:4]) for r in natural["rows"][DELAY:DELAY + CLOCK[0]]] == [
            tuple(r[3:4]) for r in pinned["rows"][DELAY:DELAY + CLOCK[0]]
        ]
        phases = [score_branch(q, raw, world, truth, faults, seed, draw, t) for q in (*options, ref, pinned)]
        original, tied = phases[-2:]
        baseline, same_ticket = phases[record["action"]], phases[ref["action"]]
        split = [baseline - original, baseline - same_ticket, same_ticket - tied, tied - original]
        assert np.array_equal(split[0], sum(split[1:])) and split[-1][1] == 0
        openings = tuple(r[1] for r in natural["rows"][:CLOCK[0]])
        parent_openings = tuple(r[1] for r in ref["rows"][:CLOCK[0]])
        arrivals = tuple(r[3] for r in natural["rows"][DELAY:DELAY + CLOCK[0]])
        parent_arrivals = tuple(r[3] for r in ref["rows"][DELAY:DELAY + CLOCK[0]])
        change.append(np.asarray(split).tolist())
        value.append({"reference": ref["value"], "pinned": pinned["value"], "actions": [q["value"] for q in options],
                      "base": record["action"], "shared": ref["action"]})
        event_count.append([int(openings != parent_openings), int(arrivals != parent_arrivals),
                            int(natural["action"] != ref["action"]), int(shared["write"] != ref["write"]),
                            int(options[record["action"] + 1]["write"] != natural["write"])])
    return {"phases": change, "values": value, "differences": np.asarray(event_count).sum(axis=0).tolist()}


def physical(root, cfg, draw, seed, arm, world, catalog, replay):
    prefix = f"{seed}-{arm}"

    def artifact(tag):
        file = f"{prefix}-{tag}.json.gz"
        path = root / file
        assert sha(path) == catalog[file]
        return load_gzip(path)

    front, late, cold = map(artifact, (0, 1, "readback"))
    end = late["state"]
    raw = {k: front[k] + late[k] for k in TAPES}
    raw |= {"mid": stamp(front["state"]), "terminal": end, "milestones": end["milestones"],
            "closed": [end["released"][str(e)] for e in range(EPOCHS)]}
    bank, bills, calls = {}, [], 0
    for index, part in enumerate((front, late)):
        check_tensor_checkpoint(root, part)
        if replay:
            tape = Trace(part)
            assert canonical(physical_part(cfg, draw, seed, arm, index, tape, front if index else None)) == canonical(part)
            tape.complete()
        tape = Trace(part)
        if index:
            assert tape.use("restore", name=f"{prefix}-{MID}") == front["state"]["slots"]
            assert tape.use("audit") == front["audit"]
        else:
            assert tape.use("reset") is True
        fields = {k: part[k] for k in ("events", "opinions", "receipts", "first_writes", "rpcs")} | {"rows": raw["rows"]}
        _, n = grade_bank(fields, world, PARENT, bank, (index * MID, (index + 1) * MID), tape)
        calls += n
        actual = tape.use("audit")
        assert actual == part["audit"]
        state = part["state"]
        check_physical({"slots": state["slots"], "published_hashes": state["published_hashes"],
                        "mass_hashes": {k: stamp(v) for k, v in state["published_mass"].items()}}, actual)
        assert tape.use("save", name=f"{prefix}-{(index + 1) * MID}") == part["weights"]
        tape.complete()
        bills.append((tape.bill, tape.peak))
    count, bill, peak = check_readback(cold, late, draw, seed, arm, world)
    bills.append((bill, peak))
    sums = np.asarray([v[0] for v in bills]).sum(axis=0)
    assert sums[2] == EPOCHS * len(SCHEDULE) and sums[7] == len(raw["receipts"]) and sums[6] == calls + count
    return raw, bank, late, {"bill": sums.tolist(), "cold": count, "peak": max(v[1] for v in bills)}


def measure(raw, cfg, world, truth, faults, seed, draw, arm, bank=None):
    totals, milestones = tally(raw["rows"], world, truth, faults)
    assert milestones == raw["milestones"] and sum(r[3] is not None for r in raw["rows"]) == STEPS - DELAY
    phases = [sum(r[1] == r[2] for r in raw["rows"] if a <= r[0] % PERIOD < b) for a, b in PHASES]
    stats = {"tally": totals, "milestone": milestones, "late": phases[-1], "phases": phases}
    if arm in CONTROLS:
        return stats
    if bank is None:
        bank = {}
        grade_bank(raw, world, PARENT, bank, (0, STEPS))
    checks(raw, raw["rows"], world, (0, STEPS), PARENT, seed)
    stats |= assess_bank(raw, bank, draw, seed, world, truth)
    assert stats["writes"] == EPOCHS * len(SCHEDULE)
    assert len(raw["certificate_decisions"]) == EPOCHS and len(raw["opening_votes"]) == 2 * EPOCHS
    changes = np.zeros(3, int)
    families = set()
    policy = raw["terminal"]["opening_arm"]
    for era, (rec, plan) in enumerate(zip(raw["certificate_decisions"], raw["opening_plans"], strict=True)):
        t = era * PERIOD
        family = scope(world["tasks"][t]).rsplit(":", 1)[0]
        assert plan["clock"] == t and (plan["source"][0] is not None) == (family in families)
        option, values = select(policy, plan["features"], plan["source"], t, seed, cfg.get("opening_fit"))
        assert option == plan["plan"] and values == plan["scores"]
        for vote, r in zip(raw["opening_votes"][2 * era:2 * era + 2], raw["rows"][t:t + 2], strict=True):
            assert vote["chosen"] == r[1] and vote["clock"] == r[0]
            changes[2] += int(vote["chosen"] != vote["base"])
        changes[:2] += first_decision(rec, world, raw["rows"], t, arm, seed, cfg, family in families)
        families.add(family)
    stats["interventions"] = changes.tolist()
    stats["private_bytes"] = raw["terminal"]["opening_private"] + 8 * (
        len(cfg.get("opening_fit", {}).get("coefficient", [])) + len(cfg.get("certificate_fit", {}).get("coefficient", []))
    )
    assert stats["private_bytes"] <= 128 * 1024
    return stats


def history(root, cfg, draw, seed, raw, method, catalog, replay):
    world, truth, faults = binding(draw, seed)
    stage = method["stage"]

    def score(data, arm, bank=None):
        return measure(data, cfg, world, truth, faults, seed, draw, arm, bank)

    entry = {"seed": seed, "cohort": stage, "error_count": len(faults)}
    if stage == "development":
        if replay:
            assert canonical(raw) == canonical(simulate(cfg, draw, seed, GREEDY, True))
        entry |= {"reference": score(raw, GREEDY), "matched": matched(raw, world, truth, faults, seed, draw)}
    else:
        cells = {}
        for arm, trace in raw.items():
            if replay:
                expected = closed(cfg, draw, seed, arm) if arm in CONTROLS else simulate(cfg, draw, seed, arm)
                assert canonical(trace) == canonical(expected)
            cells[arm] = score(trace, arm)
        for arm in method["physical_arms"]:
            trace, bank, final, costs = physical(root, cfg, draw, seed, arm, world, catalog, replay)
            cells[arm] = score(trace, arm, bank) | {"physical": costs}
            if arm == PRIMARY:
                name = f"{seed}-pressure.json.gz"
                assert sha(root / name) == catalog[name]
                entry["pressure"] = pressure_grade(draw, seed, load_gzip(root / name), final)
        assert set(cells) == set(method["arms"])
        entry["arms"] = cells
    print("Verified opening mediation", stage, seed, flush=True)
    return entry


def development_summary(rows, method, fitted, tag):
    samples = samples_by_history(rows, method["bootstrap"])
    phases = np.asarray([r["matched"]["phases"] for r in rows]).sum(axis=1)
    via, qs = phases.sum(axis=0), phases[samples].sum(axis=1)
    count = np.array([b - a for a, b in PHASES]) * len(rows) * EPOCHS
    out = {}
    paths = ("total", "first_certificate", "first_write", "own_receipts")
    for i, path in enumerate(paths):
        out[path] = {"correct": via[i].tolist(),
                     "by_window": [ci(100. * qs[:, i, j] / n, 100. * via[i, j] / n) for j, n in enumerate(count)],
                     "post_return": ci(100. * qs[:, i, 2:].sum(axis=1) / count[2:].sum(),
                                       100. * via[i, 2:].sum() / count[2:].sum())}
    return {"input": tag, "windows": [list(x) for x in PHASES], "paths": out, "denominators": count.tolist(),
            "different": np.asarray([r["matched"]["differences"] for r in rows]).sum(axis=0).tolist(),
            "fit": fitted, "histories": rows}


def mechanism(rows, method, result, tag):
    overall, best = result["arms"][PRIMARY], result["arms"][result["best"]]
    first, common = result["first_joint"], overall["strongest_fees"]
    gate = (first["effect_pp"] >= 1. and first["interval_95_pp"][0] > 0. and common["common"] > 0
            and common["feedback"][0] <= common["feedback"][1] and overall["censored_fees"] <= best["censored_fees"]
            and overall["old_effect"]["effect_pp"] >= -3. and overall["erasure"]["effect_pp"] > 0.)
    families = defaultdict(lambda: [0, 0, 0])
    groups = {}
    for arm in method["arms"]:
        items = [h["arms"][arm] for h in rows]
        a = {"phases": np.asarray([v["phases"] for v in items]).sum(axis=0).tolist(),
             "ordinary": len(rows) * (STEPS - DELAY)}
        if arm not in CONTROLS:
            a |= {"private_bytes": max(v["private_bytes"] for v in items),
                  "interventions": np.asarray([v["interventions"] for v in items]).sum(axis=0).tolist()}
        if arm in method["physical_arms"]:
            cells = [v["physical"] for v in items]
            a["physical"] = {"bill": np.asarray([v["bill"] for v in cells]).sum(axis=0).tolist(),
                             "cold": sum(v["cold"] for v in cells), "peak": max(v["peak"] for v in cells)}
        groups[arm] = a
    for row in rows:
        base, lead = row["arms"][GREEDY], row["arms"][PRIMARY]
        for key, left, right in zip(base["keys"][:-1], base["probes"][:-1], lead["probes"][:-1], strict=True):
            values = families[key.rsplit(":", 1)[0]]
            values[0] += left
            values[1] += right
            values[2] += AUDIT_SIZE
    return {"input": tag, "cuda_entry": bool(gate), "groups": groups, "families_vs_greedy": dict(families)}


def audit(args):
    method, draw, cfg = inputs(args.root, args)
    stage = method["stage"]
    manifest = read(args.root / "capture.json")
    catalog, workers = manifest["physical"], manifest["workers"]
    if stage == "cuda":
        expected = {f"{s}-{a}-{t}.json.gz" for s in draw["seeds"] for a in method["physical_arms"]
                    for t in (0, 1, "readback")} | {f"{s}-pressure.json.gz" for s in draw["seeds"]}
        assert set(catalog) == expected and len(workers) == len({x["pid"] for x in workers}) == 3
        assert all(x["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3} for x in workers)
    else:
        assert not (workers or catalog)
    source = args.root if stage == "development" else args.development
    development, training, _ = inputs(source, args)
    assert development["stage"] == "development"
    fitted = fit_saved(source, training)
    if stage != "development":
        assert set(training["seeds"]).isdisjoint(draw["seeds"])
        assert method["development"] == sha(source / "input.json") and method["training"] == sha(source / "capture.json")
        assert cfg["certificate_fit"] == fitted
    tag = sha(args.root / "input.json")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(history, args.root, cfg, draw, seed, raw, method, catalog, not args.recorded_only)
                for seed, raw in records(args.root, draw, stage)]
        rows = [job.result() for job in jobs]
    if stage == "development":
        durable(args.out, development_summary(rows, method, fitted, tag))
    else:
        report(args.root, method, rows, args.out, arms=method["arms"], primary=PRIMARY, reference=GREEDY)
        durable(args.mechanism, mechanism(rows, method, read(args.out), tag))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mechanism", type=Path)
    parser.add_argument("--recorded-only", action="store_true")
    audit(parser.parse_args())
