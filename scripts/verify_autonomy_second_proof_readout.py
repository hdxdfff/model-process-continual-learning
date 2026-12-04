"""Audit releases, mixed predictions, independent grades and physical banks."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.autonomy_receipt_temperature import POWERS, effective_error, statistics
from scripts.autonomy_second_proof_readout import MODES, advance, answer, decoder_weights, fit, observed, probabilities
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_hidden_rank_bank import ZERO
from scripts.run_autonomy_late_numeric_long import check_physical as check_device_state, fields
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.run_autonomy_second_proof_readout import (
    CAP, CONTROLS, FULL, MID, PRIMARY, REF, STEPS, TAPES, binding, closed, inputs,
    mode_for, physical_part, records, scope, simulate, training,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS, tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_temperature import assess_bank, recompute
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def checked_map(records):
    records = list(records)
    output = {row["clock"]: row for row in records}
    assert len(output) == len(records)
    return output


def checks(raw, rows, world, bounds, arm=None, seed=None, fitted=None, origin=None, forced=None):
    """Separately recompute every forecast settlement and submitted choice from the ledgers."""
    plans, opinions, updates = (checked_map(raw[k]) for k in ("plans", "opinions", "settled"))
    start, end = bounds
    prefix = {} if origin is None else {q["clock"]: q for q in origin["outstanding"]}
    odds = 0. if origin is None else origin["odds"]
    decoder = 0
    evidence = prefix | opinions
    done = [0, 0, 0]
    correct = np.zeros((4, 4), dtype=np.int64)
    for t in range(start, end):
        era, offset = divmod(t, PERIOD)
        if offset == 0:
            odds, decoder = 0., 0
        prior = evidence.get(t - DELAY)
        if prior is not None and prior["clock"] // PERIOD == era:
            x = updates[t]
            row, submitted = rows[t], rows[t - DELAY][1]
            assert type(row[3]) is bool
            law = observed(prior["laws"], submitted, prior["error"], row[3])
            later = advance(odds, law)
            assert x == {"clock": t, "source": t - DELAY, "bit": row[3], "submitted": submitted,
                         "likelihood": law.round(12).tolist(), "prior": odds, "later": later}
            odds = later
            done[0] += 1
        else:
            assert t not in updates
        if offset == CLOCK[1]:
            p = plans[t]
            design = p["design"]
            assert p["prior"] == design["odds"] == odds
            option, decoder, score = mode_for(arm, design, p["base"], t, seed, fitted)
            if forced is not None:
                option, decoder = forced
            assert (p["selected"], p["decoder"], p["estimate"]) == (option, decoder, score)
            assert rows[t][4:6] == [option, p["label"]]
            card = example(world["offer"][str(t)][option])
            legal = np.isin(np.arange(6), card[4])
            law = np.asarray(design["law"][option])
            assert (law[:, ~legal] == 0.).all() and legal[p["label"]]
            np.testing.assert_allclose(law.sum(axis=-1), 1., atol=7e-12, rtol=0.)
            odds = advance(odds, observed(law, p["label"], design["error"]))
            assert odds == p["later"]
            done[1] += 1
        else:
            assert t not in plans
        row = rows[t]
        if offset >= CLOCK[0] and world["tasks"][t]["date"] == era:
            o = opinions[t]
            assert o["scope"] == scope(world["tasks"][t]) and o["readout"] == decoder and o["odds"] == odds
            assert o["live_weight"] == round(float(decoder_weights(odds)[decoder]), 12)
            law = np.asarray(o["laws"])
            allowed = np.isin(np.arange(6), example(world["tasks"][t])[4])
            assert (law[:, ~allowed] == 0.).all() and (law >= 0).all()
            np.testing.assert_allclose(law.sum(axis=-1), 1., atol=7e-12, rtol=0.)
            candidates = [answer(law, mode, odds) for mode in range(len(MODES))]
            assert candidates == o["candidates"] and o["bank"] == candidates[0] and row[-1] == candidates[1]
            assert o["submitted"] == candidates[decoder] == row[1]
            assert row[7] == ("parameters", "numeric-active", "mixed-active", "mixed-active")[decoder]
            if offset >= CLOCK[1]:
                correct[decoder] += np.array([1, row[1] == row[2], o["bank"] == row[2], row[-1] == row[2]])
            done[2] += 1
        else:
            assert t not in opinions and row[7] not in ("numeric-active", "mixed-active")
    assert done == [len(x) for x in (updates, plans, opinions)]
    return correct.tolist()


def matched(raw, world, truth, faults, draw, seed):
    rows = raw["rows"]
    assert len(raw["anchors"]) == EPOCHS
    totals = np.zeros((4, 4, 3), dtype=np.int64)
    for era, a in enumerate(raw["anchors"]):
        plan = a["plan"]
        t = era * PERIOD + CLOCK[1]
        end = (era + 1) * PERIOD
        assert t == plan["clock"] and a["early_mark"] == (raw["milestones"][era] if raw["milestones"][era] and
                                                          raw["milestones"][era][0] < t else None)
        assert a["outstanding"] == [q for q in raw["opinions"] if t - DELAY <= q["clock"] < t]
        key = scope(world["tasks"][era * PERIOD])
        probes = witness(draw, seed, era, world["tasks"][era * PERIOD])
        assert len(a["branches"]) == 16 and a["branches"][plan["base"] * 4]["rows"] == rows[t:end]
        for i, leaf in enumerate(a["branches"]):
            option, decoder = divmod(i, 4)
            assert leaf["option"] == option and leaf["decoder"] == decoder and len(leaf["rows"]) == end - t
            assert all(leaf["plan"][k] == plan[k] for k in ("state", "clock", "design", "base"))
            path = rows[:t] + leaf["rows"]
            checks({"plans": [leaf["plan"]], **{k: leaf[k] for k in ("opinions", "settled")}},
                   path, world, (t, end), REF, seed, origin=a, forced=(option, decoder))
            levels = [r for r in path[era * PERIOD:end] if r[6] >= TARGET]
            first = levels[0][0] if levels else None
            cost = 0
            for row in path[era * PERIOD:end]:
                clock = row[0]
                bit = None if clock < DELAY else (path[clock - DELAY][1] == path[clock - DELAY][2]) ^ (clock - DELAY in faults)
                assert row[3] is bit
                cost += int(bit is not None) + int(row[4] is not None)
                if first == clock:
                    assert leaf["mark"] == [first, cost]
                if clock >= t:
                    assert row[2] == independent_answer(world["tasks"][clock], truth)
                if clock == t:
                    assert row[4:6] == [option, independent_answer(world["offer"][str(t)][option], truth)]
            assert (leaf["mark"] is None) == (first is None)
            p, mass = map(np.asarray, leaf["head"])
            assert p.shape == (24, 7) and mass.shape == (24,) and min(mass) > 0
            value = [sum(r[1] == r[2] for r in leaf["rows"]), CAP if first is None else leaf["mark"][1],
                     assess(probes, p, mass, truth)]
            assert value == leaf["value"]
            totals[option, decoder] += value
    return totals.tolist()


def grade_bank(raw, world, arm, bank, bounds, tape=None):
    start, end = bounds
    rows = raw["rows"]
    writes = checked_map(q for q in raw["events"] if "write" in q)
    commits = checked_map(q for q in raw["events"] if "published_sha" in q)
    opens = checked_map(q for q in raw["events"] if "prior_choice" in q)
    opinions, receipts = checked_map(raw["opinions"]), checked_map(raw["receipts"])
    first_writes = checked_map(raw["first_writes"])
    assert set(writes) == {t for t in range(start, end) if t % PERIOD in SCHEDULE}
    assert set(commits) == {t for t in range(start, end) if t % PERIOD == PERIOD - 1}
    fits = iter(q for q, _ in raw["rpcs"] if q["op"] == "fit") if tape is not None else None
    action_count = [0, 0]
    physical_calls = 0
    live = None
    for t in range(start, end):
        era, offset = divmod(t, PERIOD)
        card = world["tasks"][t]
        if offset == 0:
            active, live = scope(card), None
            assert t in opens
            if tape is not None:
                assert tape.use("start", scope=active) == ZERO
        took = offset >= DELAY and world["tasks"][t - DELAY]["date"] == era
        assert took == (t in receipts)
        if took:
            rec = receipts[t]
            bit, submitted = rows[t][3], rows[t - DELAY][1]
            item = example(world["tasks"][t - DELAY])
            points, mass = live
            mask = item[4][(item[3] @ points.T - item[-1][:, None]).argmax(axis=0)] == submitted
            source = first_writes.get(era * PERIOD + CLOCK[0], {}).get("used", False)
            signal = statistics(mass, mask, rec["numeric"], bit, rec["error"], offset, source)
            np.testing.assert_allclose(rec["signal"], signal, atol=1.1e-10, rtol=0.)
            declared = int(arm != FULL and offset not in SCHEDULE)
            assert rec["action"] == declared and rec["bit"] is bit and rec["answer"] == submitted
            power = POWERS[declared]
            weight = recompute(mass, mask, bit, rec["error"], power)
            if tape is not None:
                reading = tape.use("observe", scope=active, **fields(item), answer=submitted, bit=bit,
                                   error=effective_error(rec["error"], power), power=1., enable=True)
                np.testing.assert_allclose(reading["mass"], weight, atol=2e-12, rtol=0.)
                weight = np.asarray(reading["mass"])
            live = points, weight
            action_count[declared] += 1
        if t in writes:
            recorded = writes[t]
            points, mass = recorded["support"], recorded["start_mass"]
            assert stamp(points) == recorded["prediction_sha"]
            if "initial_mass" in recorded:
                assert mass == recorded["initial_mass"]
            if fits is not None:
                request = next(fits)
                obtained = tape.use("fit", support=request["support"], initial_mass=mass)
                assert stamp(request["support"]) == recorded["support_sha"]
                assert obtained["support"] == points and obtained["max_error"] <= 2e-5
            live = np.asarray(points), np.asarray(mass)
            assert live[0].shape == (24, 7) and live[1].shape == (24,) and min(mass) > 0
        if offset in CLOCK:
            offered = world["offer"][str(t)][rows[t][4]]
            assert writes[t]["card"] == stamp(offered) and writes[t]["verdict"] == rows[t][5]
        key = scope(card) if card["date"] >= 0 else None
        state = bank.get(key, live if key == active else None)
        if state is not None:
            item = example(card)
            law = probabilities(*state, item)
            vote = int(law.round(11).argmax())
            if t in opinions:
                opinion = opinions[t]
                np.testing.assert_allclose(law, opinion["laws"][0], atol=9e-12, rtol=0.)
                assert vote == opinion["bank"] and key == active
            else:
                assert rows[t][7] == "parameters" and vote == rows[t][1]
            physical_calls += 1
            if tape is not None:
                assert tape.use("vote", scope=key, **fields(item)) == vote
        else:
            assert t not in opinions and rows[t][7] in ("dsl", "numeric", "inference")
        if offset == PERIOD - 1:
            cell = commits[t]
            assert cell["scope"] == active and cell["slot"] == era and cell["evicted"] is None
            points, mass = live
            assert stamp(points.tolist()) == cell["published_sha"] and active not in bank
            if tape is not None:
                accepted = tape.use("commit", slot=era)
                assert accepted["support"] == points.tolist() and accepted["slots"][era] == active
                np.testing.assert_allclose(accepted["mass"], mass, atol=2e-12, rtol=0.)
                mass = np.asarray(accepted["mass"])
            bank[active] = points, mass
    if fits is not None:
        assert next(fits, None) is None
    return action_count, physical_calls


def physical(root, cfg, draw, seed, arm, world, catalog, replay):
    prefix = f"{seed}-{arm}"

    def checked(tag):
        name = f"{prefix}-{tag}.json.gz"
        path = root / name
        assert sha(path) == catalog[name]
        return load_gzip(path)

    front, late, cold = map(checked, (0, 1, "readback"))
    end = late["state"]
    raw = {key: front[key] + late[key] for key in TAPES}
    raw |= {"mid": stamp(front["state"]), "terminal": end, "anchors": [],
            "milestones": end["milestones"], "closed": [end["released"][str(e)] for e in range(EPOCHS)]}
    bank, bills, calls = {}, [], 0
    for index, part in enumerate((front, late)):
        check_tensor_checkpoint(root, part)
        if replay:
            trial = Trace(part)
            assert physical_part(cfg, draw, seed, arm, index, trial, front if index else None) == part
            trial.complete()
        tape = Trace(part)
        if index:
            assert tape.use("restore", name=f"{prefix}-{MID}") == front["state"]["slots"]
            assert tape.use("audit") == front["audit"]
        else:
            assert tape.use("reset") is True
        fields_for_half = {k: part[k] for k in ("events", "opinions", "receipts", "first_writes", "rpcs")} | {"rows": raw["rows"]}
        _, n = grade_bank(fields_for_half, world, arm, bank, (index * MID, (index + 1) * MID), tape)
        calls += n
        audit = tape.use("audit")
        assert audit == part["audit"]
        state = part["state"]
        check_device_state({"slots": state["slots"], "published_hashes": state["published_hashes"],
                            "mass_hashes": {k: stamp(v) for k, v in state["published_mass"].items()}}, audit)
        assert tape.use("save", name=f"{prefix}-{(index + 1) * MID}") == part["weights"]
        tape.complete()
        bills.append((tape.bill, tape.peak))
    count, bill, peak = check_readback(cold, late, draw, seed, arm, world)
    bills.append((bill, peak))
    sums = np.asarray([p[0] for p in bills]).sum(axis=0)
    assert sums[2] == EPOCHS * len(SCHEDULE) and sums[7] == len(raw["receipts"]) and sums[6] == calls + count
    return raw, bank, late, {"cold": count, "bill": sums.tolist(), "peak": max(x[1] for x in bills)}


def measure(cfg, raw, draw, seed, world, truth, faults, arm, bank=None):
    stat, marks = tally(raw["rows"], world, truth, faults)
    assert marks == raw["milestones"]
    late = sum(q[1] == q[2] and w["date"] == q[0] // PERIOD and q[0] % PERIOD >= CLOCK[1]
               for q, w in zip(raw["rows"], world["tasks"], strict=True))
    result = {"tally": stat, "milestone": marks, "late": late}
    if arm in CONTROLS:
        return result
    if bank is None:
        bank = {}
        grade_bank(raw, world, arm, bank, (0, STEPS))
    seen = checks(raw, raw["rows"], world, (0, STEPS), arm, seed, cfg.get("readout_fit"))
    result |= assess_bank(raw, bank, draw, seed, world, truth)
    peak = raw["terminal"]["early"]["working_peak"] + raw["terminal"]["covariance"]["calibration_peak"]
    fitted_bytes = len(cfg.get("readout_fit", {}).get("coefficient", [])) * 8
    incremental = DELAY * (16 * 8) + 2 * 8 + fitted_bytes
    assert peak + incremental <= 128 * 1024
    result |= {"strategy": [sum(p["selected"] != p["base"] for p in raw["plans"]),
                            sum(p["decoder"] != 0 for p in raw["plans"]),
                            sum(p["selected"] != p["base"] and p["decoder"] != 0 for p in raw["plans"])],
               "answers": seen, "private_bytes": peak + incremental,
               "belief_updates": [len(raw["settled"]), len(raw["plans"])]}
    return result


def history(root, cfg, draw, seed, raw, method, catalog, replay):
    world, truth, faults = binding(draw, seed)
    def grade(data, arm, bank=None):
        return measure(cfg, data, draw, seed, world, truth, faults, arm, bank)

    stage = method["stage"]
    result = {}
    if stage == "development":
        if replay:
            assert raw == simulate(cfg, draw, seed, REF, True)
        result["matched"] = matched(raw, world, truth, faults, draw, seed)
        result["reference"] = grade(raw, REF)
    else:
        arm_results = {}
        for arm, trace in raw.items():
            if replay:
                assert trace == (closed(cfg, draw, seed, arm) if arm in CONTROLS else simulate(cfg, draw, seed, arm))
            arm_results[arm] = grade(trace, arm)
        for arm in method["physical_arms"]:
            trace, bank, final, costs = physical(root, cfg, draw, seed, arm, world, catalog, replay)
            arm_results[arm] = grade(trace, arm, bank) | {"physical": costs}
            if arm == PRIMARY:
                name = f"{seed}-pressure.json.gz"
                p = root / name
                assert sha(p) == catalog[name]
                result["pressure"] = pressure_grade(draw, seed, load_gzip(p), final)
        assert set(arm_results) == set(method["arms"])
        result["arms"] = arm_results
    print("Recomputed proof/readout history", stage, seed, flush=True)
    return {"seed": seed, "error_count": len(faults), "cohort": stage} | result


def mechanism(path, rows, method, summary, tag):
    by_history = samples_by_history(rows, method["bootstrap"])
    primary, strongest = (summary["arms"][k] for k in (PRIMARY, summary["best"]))
    common = primary["strongest_fees"]
    first = summary["first_joint"]
    entry = bool(first["effect_pp"] >= 1. and first["interval_95_pp"][0] > 0. and common["common"] and
                 common["feedback"][0] <= common["feedback"][1] and
                 primary["censored_fees"] <= strongest["censored_fees"] and
                 primary["old_effect"]["effect_pp"] >= -3. and primary["erasure"]["effect_pp"] > 0.)
    groups = {}
    for arm in method["arms"]:
        cells = [r["arms"][arm] for r in rows]
        if arm in CONTROLS:
            continue
        group = {k: np.asarray([p[k] for p in cells]).sum(axis=0).tolist()
                 for k in ("answers", "strategy", "belief_updates")}
        group["bytes"] = max(p["private_bytes"] for p in cells)
        if method["stage"] == "cuda":
            bills = [p["physical"] for p in cells]
            group["physical"] = {"bill": np.asarray([p["bill"] for p in bills]).sum(axis=0).tolist(),
                                 "cold": sum(p["cold"] for p in bills), "peak": max(p["peak"] for p in bills)}
        groups[arm] = group
    families = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        ref, candidate = (row["arms"][arm] for arm in (REF, PRIMARY))
        for k, a, b in zip(ref["keys"][:-1], ref["probes"][:-1], candidate["probes"][:-1], strict=True):
            cell = families[k.rsplit(":", 1)[0]]
            cell[0] += a
            cell[1] += b
            cell[2] += AUDIT_SIZE
    out = {"input": tag, "groups": groups, "cuda_entry": entry, "families": dict(families)}
    if method["stage"] == "cuda":
        n = len(rows) * EPOCHS * AUDIT_SIZE
        effects = {mode: np.asarray([r["pressure"]["branches"][mode]["after"] - r["pressure"]["branches"][mode]["before"]
                                    for r in rows]) for mode in ("fifo", "predicted")}
        out["pressure"] = {k: ci(v[by_history].sum(axis=1) * 100. / n, v.sum() * 100. / n)
                           for k, v in effects.items()}
    durable(path, out)


def audit(p):
    method, draw, cfg = inputs(p.root, p.parent, p.prior, p.library)
    stage = method["stage"]
    capture = read(p.root / "capture.json")
    catalog, workers = capture["physical"], capture["workers"]
    if stage == "cuda":
        wanted = {f"{seed}-{arm}-{tag}.json.gz" for seed in draw["seeds"] for arm in method["physical_arms"]
                  for tag in (0, 1, "readback")} | {f"{seed}-pressure.json.gz" for seed in draw["seeds"]}
        assert set(catalog) == wanted and len({x["pid"] for x in workers}) == len(workers) == 3
        assert all(x["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3} for x in workers)
    else:
        assert not (catalog or workers)
    tag = sha(p.root / "input.json")
    if stage != "development":
        old, seeds, _ = inputs(p.development, p.parent, p.prior, p.library)
        assert old["stage"] == "development" and set(seeds["seeds"]).isdisjoint(draw["seeds"])
        assert method["training"] == sha(p.development / "capture.json") and method["development"] == sha(p.development / "input.json")
        assert cfg["readout_fit"] == fit(training(p.development, seeds))
    with ProcessPoolExecutor(max_workers=p.jobs) as pool:
        captured = [pool.submit(history, p.root, cfg, draw, seed, raw, method, catalog, p.library is not None)
                    for seed, raw in records(p.root, draw, stage)]
        rows = [r.result() for r in captured]
    if stage == "development":
        value = fit(training(p.root, draw))
        totals = np.asarray([r["matched"] for r in rows]).sum(axis=0).tolist()
        durable(p.out, {"input": tag, "histories": rows, "fit": value, "totals": totals})
    else:
        report(p.root, method, rows, p.out, arms=method["arms"], primary=PRIMARY, reference=REF)
        mechanism(p.mechanism, rows, method, read(p.out), tag)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for option in ("parent", "prior", "library", "development", "out", "mechanism"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    audit(parser.parse_args())
