"""Independently grade opening interventions, legal releases and physical banks."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_opening_reissue_prior import OPTIONS, PHYSICAL_WRITES, SAMPLE, forecast, proposals, response_choice
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_late_numeric_long import check_physical
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.run_autonomy_opening_reissue_prior import (
    CAP, CONTROLS, MID, PARENT, PRIMARY, REF, STEPS, TAPES, binding, closed,
    fit_saved, inputs, physical_part, records, scope, select, simulate,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS, tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import checked_map, checks, grade_bank
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def legal_law(law, codes):
    a = np.asarray(law)
    assert a.shape == (6,) and np.isfinite(a).all() and (a >= 0).all()
    assert (a[~np.isin(np.arange(6), codes)] == 0).all()
    assert abs(float(a.sum()) - 1.) < 7e-12


def check_actions(rows, world, t, mode, votes, writes, source):
    assert [q["clock"] for q in votes] == [t, t + 1]
    for entry in votes:
        now = entry["clock"]
        codes = example(world["tasks"][now])[4]
        assert entry["base"] in codes and entry["chosen"] == rows[now][1]
        legal_law(entry["law"], codes)
        assert entry["greedy"] == int(np.asarray(entry["law"]).round(11).argmax())
        if mode == 4:
            legal_law(entry["planned_law"], codes)
            levels = np.asarray(entry["utility"])
            assert levels.shape == (6, 2) and np.isfinite(levels).all()
            assert (levels >= 0.).all() and (levels <= 1. + 2e-12).all()
            expected = response_choice(entry["planned_law"], levels, codes)
        else:
            assert entry["utility"] == entry["planned_law"] == []
            expected = entry["greedy"] if mode else entry["base"]
        assert entry["chosen"] == expected
    assert len(writes) == len(set(w["clock"] for w in writes))
    for rec in writes:
        k = rec["clock"] - t
        assert mode >= 2 and k in PHYSICAL_WRITES and rec["source"] == source
        n, ess, ratio, weight = rec["law"]
        assert 0 < n <= SAMPLE and 0 < ess <= n + 2e-8 and np.isfinite(ratio) and 0 < weight <= .65
        scratch, windows, columns = rec["work"]
        assert 0 < scratch <= 2 * SAMPLE and windows > 0 and columns > 0
        mature = sum(world["tasks"][clock - DELAY]["date"] == t // PERIOD
                     for clock in range(t + DELAY, t + k + 1))
        assert 1 <= rec["samples"] <= 1 + mature


def opening_trace(raw, world, arm, seed, recipe):
    opening = raw["opening_plans"]
    assert [x["clock"] for x in opening] == list(range(0, STEPS, PERIOD))
    assert len(raw["opening_votes"]) == 2 * EPOCHS
    arrays = raw["terminal"]
    old = {}
    moves = np.zeros((2, len(OPTIONS)), dtype=np.int64)
    early, writes, direct, diagnostics = np.zeros(2, int), np.zeros(2, int), np.zeros(2, int), np.zeros(2, int)
    for era, x in enumerate(opening):
        t = era * PERIOD
        card = world["tasks"][t]
        key = scope(card)
        family = key.rsplit(":", 1)[0]
        earlier = old.setdefault(family, [])
        prev = earlier[-1] if earlier else None
        data = None
        if prev is not None:
            data = (np.asarray(arrays["simulated_output"][prev]), np.asarray(arrays["published_mass"][prev]))
        expected = [prev, len(earlier), None if data is None else stamp([v.tolist() for v in data])]
        assert x["source"] == expected
        here, _ = proposals(data)
        assert x["prior"] == stamp([v[0].round(10).tolist() for v in here])
        a = example(card)
        laws = x["laws"]
        assert len(laws) == 3
        for law in laws:
            legal_law(law, a[4])
        for q, law in zip(here, laws[1:], strict=True):
            np.testing.assert_allclose(law, forecast(*q, a), atol=2e-12, rtol=0.)
        assert x["base"] == int(np.asarray(laws[0]).round(11).argmax())
        score, values = select(arm, x["features"], expected, t, seed, recipe)
        assert x["plan"] == score and x["scores"] == values
        votes = raw["opening_votes"][2 * era:2 * era + 2]
        part = [w for w in raw["opening_writes"] if t <= w["clock"] < t + PERIOD]
        check_actions(raw["rows"], world, t, score, votes, part, expected)
        assert x["meter"] <= 3 * SAMPLE * (7 * 8) + 2 * SAMPLE * 8
        group = int(bool(earlier))
        moves[group, score] += 1
        early[group] += sum(raw["rows"][v["clock"]][1] == raw["rows"][v["clock"]][2] for v in votes)
        direct[group] += sum(v["chosen"] != v["base"] for v in votes)
        diagnostics[group] += sum(v["chosen"] != v["greedy"] for v in votes) if score == 4 else 0
        writes[group] += len(part)
        earlier.append(key)
    assert writes.sum() == len(raw["opening_writes"])
    return {"strategies": moves.tolist(), "early_hits": early.tolist(), "extra_projection": writes.tolist(),
            "changed_opening": direct.tolist(), "planned_response": diagnostics.tolist()}


def branches(raw, world, truth, faults, draw, seed):
    assert len(raw["anchors"]) == EPOCHS
    counts = np.zeros((len(OPTIONS), 4), dtype=np.int64)
    slices = []
    for era, a in enumerate(raw["anchors"]):
        t, plan = era * PERIOD, a["plan"]
        assert plan["clock"] == t and plan == {k: v for k, v in raw["opening_plans"][era].items() if k != "plan"}
        assert len(a["branches"]) == len(OPTIONS)
        assert a["branches"][0]["rows"] == raw["rows"][t:t + PERIOD]
        card = world["tasks"][t]
        probes = witness(draw, seed, era, card)
        result = []
        for j, leaf in enumerate(a["branches"]):
            assert leaf["mode"] == j and [r[0] for r in leaf["rows"]] == list(range(t, t + PERIOD))
            route = raw["rows"][:t] + leaf["rows"]
            check_actions(route, world, t, j, leaf["votes"], leaf["writes"], plan["source"])
            spent, mark = 0, None
            for row in leaf["rows"]:
                clock = row[0]
                assert row[2] == independent_answer(world["tasks"][clock], truth)
                source = clock - DELAY
                signal = None if source < 0 else (route[source][1] == route[source][2]) ^ (source in faults)
                assert row[3] is signal
                spent += int(signal is not None)
                if clock % PERIOD in CLOCK:
                    assert row[4] in range(4)
                    assert row[5] == independent_answer(world["offer"][str(clock)][row[4]], truth)
                    spent += 1
                else:
                    assert row[4] is row[5] is None
                if mark is None and row[6] >= TARGET:
                    mark = [clock, spent]
            assert leaf["mark"] == mark
            head, weight = map(np.asarray, leaf["head"])
            assert head.shape == (24, 7) and weight.shape == (24,) and weight.min() > 0.
            assert abs(float(weight.sum()) - 1.) < 2e-12
            value = [sum(r[1] == r[2] for r in leaf["rows"]), CAP if mark is None else mark[1],
                     assess(probes, head, weight, truth), sum(r[1] == r[2] for r in leaf["rows"][:2])]
            assert value == leaf["value"]
            counts[j] += value
            result.append(value)
        slices.append({"era": era, "reissue": plan["source"][0] is not None, "values": result})
    return counts.tolist(), slices


def physical(root, cfg, draw, seed, arm, world, catalog, replay):
    prefix = f"{seed}-{arm}"

    def checked(tag):
        name = f"{prefix}-{tag}.json.gz"
        path = root / name
        assert sha(path) == catalog[name]
        return load_gzip(path)

    front, late, cold = map(checked, (0, 1, "readback"))
    end = late["state"]
    raw = {name: front[name] + late[name] for name in TAPES}
    raw |= {"mid": stamp(front["state"]), "terminal": end, "anchors": [],
            "milestones": end["milestones"], "closed": [end["released"][str(e)] for e in range(EPOCHS)]}
    bank, bills, calls = {}, [], 0
    for index, part in enumerate((front, late)):
        check_tensor_checkpoint(root, part)
        if replay:
            tape = Trace(part)
            run = physical_part(cfg, draw, seed, arm, index, tape, front if index else None)
            assert canonical(run) == canonical(part)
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
    return raw, bank, late, {"cold": count, "bill": sums.tolist(), "peak": max(v[1] for v in bills)}


def measure(cfg, raw, draw, seed, world, truth, faults, arm, bank=None):
    stat, marks = tally(raw["rows"], world, truth, faults)
    assert marks == raw["milestones"]
    late = sum(r[1] == r[2] and card["date"] == r[0] // PERIOD and r[0] % PERIOD >= CLOCK[1]
               for r, card in zip(raw["rows"], world["tasks"], strict=True))
    result = {"tally": stat, "milestone": marks, "late": late,
              "before_first": sum(r[1] == r[2] for r in raw["rows"] if r[0] % PERIOD < CLOCK[0]),
              "before_target": [sum(marks[e] is not None and marks[e][0] % PERIOD < t for e in SHIFTS) for t in CLOCK]}
    if arm in CONTROLS:
        return result
    if bank is None:
        bank = {}
        grade_bank(raw, world, PARENT, bank, (0, STEPS))
    checks(raw, raw["rows"], world, (0, STEPS), PARENT, seed)
    result |= assess_bank(raw, bank, draw, seed, world, truth)
    result |= opening_trace(raw, world, arm, seed, cfg.get("opening_fit"))
    result["private_bytes"] = raw["terminal"]["opening_private"] + 8 * len(cfg.get("opening_fit", {}).get("coefficient", []))
    assert result["private_bytes"] <= 128 * 1024
    return result


def history(root, cfg, draw, seed, raw, method, catalog, replay):
    world, truth, faults = binding(draw, seed)
    stage = method["stage"]

    def grade(data, arm, bank=None):
        return measure(cfg, data, draw, seed, world, truth, faults, arm, bank)

    report = {"seed": seed, "error_count": len(faults), "cohort": stage}
    if stage == "development":
        if replay:
            assert canonical(raw) == canonical(simulate(cfg, draw, seed, REF, True))
        report["matched"], report["slices"] = branches(raw, world, truth, faults, draw, seed)
        report["reference"] = grade(raw, REF)
    else:
        cells = {}
        for arm, trace in raw.items():
            if replay:
                expected = closed(cfg, draw, seed, arm) if arm in CONTROLS else simulate(cfg, draw, seed, arm)
                assert canonical(trace) == canonical(expected)
            cells[arm] = grade(trace, arm)
        for arm in method["physical_arms"]:
            trace, bank, final, cost = physical(root, cfg, draw, seed, arm, world, catalog, replay)
            cells[arm] = grade(trace, arm, bank) | {"physical": cost}
            if arm == PRIMARY:
                name = f"{seed}-pressure.json.gz"
                assert sha(root / name) == catalog[name]
                report["pressure"] = pressure_grade(draw, seed, load_gzip(root / name), final)
        assert set(cells) == set(method["arms"])
        report["arms"] = cells
    print("Verified opening history", stage, seed, flush=True)
    return report


def summarize(path, rows, method, summary, tag):
    samples = samples_by_history(rows, method["bootstrap"])
    main, best = (summary["arms"][k] for k in (PRIMARY, summary["best"]))
    first, common = summary["first_joint"], main["strongest_fees"]
    allowed = bool(first["effect_pp"] >= 1. and first["interval_95_pp"][0] > 0. and common["common"] and
                   common["feedback"][0] <= common["feedback"][1] and main["censored_fees"] <= best["censored_fees"] and
                   main["old_effect"]["effect_pp"] >= -3. and main["erasure"]["effect_pp"] > 0.)
    stats = {}
    denominator = 2 * EPOCHS * len(rows)
    base = np.asarray([r["arms"][REF]["before_first"] for r in rows])
    for arm in method["arms"]:
        cells = [r["arms"][arm] for r in rows]
        early = np.asarray([v["before_first"] for v in cells])
        delta = early - base
        group = {"before_first": [int(early.sum()), denominator],
                 "opening_effect": ci(delta[samples].sum(axis=1)*100. / denominator, delta.sum()*100. / denominator),
                 "before_target": np.asarray([v["before_target"] for v in cells]).sum(axis=0).tolist()}
        if arm not in CONTROLS:
            group |= {k: np.asarray([v[k] for v in cells]).sum(axis=0).tolist()
                      for k in ("strategies", "early_hits", "extra_projection", "changed_opening", "planned_response")}
            group["private_bytes"] = max(v["private_bytes"] for v in cells)
            if method["stage"] == "cuda":
                p = [v["physical"] for v in cells]
                group["physical"] = {"bill": np.asarray([z["bill"] for z in p]).sum(axis=0).tolist(),
                                     "cold": sum(z["cold"] for z in p), "peak": max(z["peak"] for z in p)}
        stats[arm] = group
    families = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        ref, proposed = (row["arms"][arm] for arm in (REF, PRIMARY))
        for key, l, r in zip(ref["keys"][:-1], ref["probes"][:-1], proposed["probes"][:-1], strict=True):
            group = families[key.rsplit(":", 1)[0]]
            group[0] += l
            group[1] += r
            group[2] += AUDIT_SIZE
    out = {"input": tag, "groups": stats, "cuda_entry": allowed, "families": dict(families)}
    if method["stage"] == "cuda":
        n = len(rows) * EPOCHS * AUDIT_SIZE
        signals = {key: np.asarray([r["pressure"]["branches"][key]["after"]-r["pressure"]["branches"][key]["before"]
                                    for r in rows]) for key in ("fifo", "predicted")}
        out["pressure"] = {k: ci(v[samples].sum(axis=1)*100. / n, v.sum()*100. / n) for k, v in signals.items()}
    durable(path, out)


def audit(args):
    method, draw, cfg = inputs(args.root, args.parent, args.prior, args.previous, args.library)
    stage = method["stage"]
    capture = read(args.root / "capture.json")
    catalog, workers = capture["physical"], capture["workers"]
    if stage == "cuda":
        needed = {f"{seed}-{arm}-{tag}.json.gz" for seed in draw["seeds"] for arm in method["physical_arms"]
                  for tag in (0, 1, "readback")} | {f"{seed}-pressure.json.gz" for seed in draw["seeds"]}
        assert set(catalog) == needed and len({x["pid"] for x in workers}) == len(workers) == 3
        assert all(x["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3} for x in workers)
    else:
        assert not (catalog or workers)
    tag = sha(args.root / "input.json")
    if stage != "development":
        first, cohort, _ = inputs(args.development, args.parent, args.prior, args.previous, args.library)
        assert first["stage"] == "development" and set(cohort["seeds"]).isdisjoint(draw["seeds"])
        assert method["development"] == sha(args.development / "input.json") and method["training"] == sha(args.development / "capture.json")
        assert cfg["opening_fit"] == fit_saved(args.development, cohort)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(history, args.root, cfg, draw, seed, raw, method, catalog, args.library is not None)
                for seed, raw in records(args.root, draw, stage)]
        rows = [job.result() for job in jobs]
    if stage == "development":
        totals = np.asarray([row["matched"] for row in rows]).sum(axis=0).tolist()
        durable(args.out, {"input": tag, "histories": rows, "totals": totals, "fit": fit_saved(args.root, draw)})
    else:
        report(args.root, method, rows, args.out, arms=method["arms"], primary=PRIMARY, reference=REF)
        summarize(args.mechanism, rows, method, read(args.out), tag)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for name in ("parent", "prior", "previous", "library", "development", "out", "mechanism"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--jobs", type=int, default=8)
    audit(p.parse_args())
