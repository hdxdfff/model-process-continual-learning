"""Independently score readable states, delayed feedback, forecasts and tensor paths."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_disagreement_calibration import PRIMARY, action_map, context, deadline, decide, forecasts
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.autonomy_second_proof_readout import MODES, advance, answer, decoder_weights, observed
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_disagreement_calibration import (
    CAP, CONTROLS, MID, REF, ROUTES, STEPS, TAPES, arguments, binding, closed,
    fit_saved, inputs, physical_part, records, scope, simulate, training_data,
)
from scripts.run_autonomy_late_numeric_long import check_physical
from scripts.run_autonomy_opening_reissue_prior import PARENT, select
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import checked_map, grade_bank
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


LOSSES = ("raw", "raw_swap", "raw_shared", "own", "swap", "shared", "public", "constant")
REGIONS = ("first_certificate", "second_certificate")
VISIBILITY = ("all", "disagreement")


def scoring_opinion(opinion, record, label, confidence):
    assigned = np.asarray(opinion["candidates"][:2])
    response = (assigned == label).astype(int)
    prediction = forecasts(opinion, record["features"], confidence)
    raw = np.asarray(prediction["raw"][:2])
    own = np.asarray(prediction["own"][:2])
    models = (raw, raw[::-1], prediction["pooled_raw"], own, own[::-1], prediction["shared"],
              prediction["public"], prediction["constant"])
    loss = np.array([np.square(p - response).mean() for p in models])
    return response, own, loss, bool(assigned[0] != assigned[1])


def check_readouts(raw, world, cfg, arm, seed, assay):
    entries = checked_map(raw["readout_decisions"])
    opinions, settlements, menus = (checked_map(raw[k]) for k in ("opinions", "settled", "plans"))
    opening = checked_map(raw["opening_plans"])
    open_votes = checked_map(raw["opening_votes"])
    families = set()
    rows = raw["rows"]
    totals = np.zeros((2, 2, 3 + len(LOSSES)))
    bins = np.zeros((2, 2, 10, 3))
    used = np.zeros((2, 4), dtype=int)
    dissent = np.zeros(2, dtype=int)
    expected_clock, event_count = set(), 0
    for t, row in enumerate(rows):
        era, offset = divmod(t, PERIOD)
        card = world["tasks"][t]
        if not offset:
            odds, base, samples = 0., 0, 0
            family = scope(card).rsplit(":", 1)[0]
            recurring = family in families
            families.add(family)
            event = opening[t]
            assert (event["source"][0] is not None) == recurring
            mode, scores = select(raw["terminal"]["opening_arm"], event["features"], event["source"],
                                  t, seed, cfg.get("opening_fit"))
            assert mode == event["plan"] and scores == event["scores"]
        if offset < CLOCK[0]:
            assert open_votes[t]["chosen"] == row[1]
        if row[3] is not None and world["tasks"][t - DELAY]["date"] == era:
            item = example(world["tasks"][t - DELAY])
            match = item[4] == rows[t - DELAY][1]
            samples += int(match.any() and not match.all())
        before = opinions.get(t - DELAY)
        if before is not None and (t - DELAY) // PERIOD == era:
            law = observed(before["laws"], rows[t - DELAY][1], before["error"], row[3])
            later = advance(odds, law)
            assert settlements[t] == {
                "clock": t, "source": t - DELAY, "bit": row[3], "submitted": rows[t - DELAY][1],
                "likelihood": law.round(12).tolist(), "prior": odds, "later": later,
            }
            odds = later
            event_count += 1
        else:
            assert t not in settlements
        if offset in CLOCK:
            samples += 1
        if offset == CLOCK[1]:
            plan = menus[t]
            assert plan["selected"] == plan["base"] == row[4] and plan["label"] == row[5]
            assert plan["prior"] == plan["design"]["odds"] == odds and plan["decoder"] == 2
            base = plan["decoder"]
            law = plan["design"]["law"][plan["selected"]]
            odds = advance(odds, observed(law, row[5], plan["design"]["error"]))
            assert plan["later"] == odds
        else:
            assert t not in menus
        if offset < CLOCK[0] or card["date"] != era:
            assert t not in opinions and t not in entries
            continue
        opinion = opinions[t]
        assert opinion["scope"] == scope(card) and opinion["odds"] == odds
        item = example(card)
        allowed = np.isin(np.arange(6), item[4])
        law = np.asarray(opinion["laws"])
        assert (law[:, ~allowed] == 0.).all() and (law >= 0.).all()
        np.testing.assert_allclose(law.sum(axis=-1), 1., atol=7e-12, rtol=0.)
        candidate = [answer(law, k, odds) for k in range(len(MODES))]
        assert candidate == opinion["candidates"] and candidate[0] == opinion["bank"] and candidate[1] == row[-1]
        mode = base
        if deadline(t):
            expected_clock.add(t)
            rec = entries[t]
            data = context(item, opinion, recurring, samples).tolist()
            assert rec["base"] == base
            np.testing.assert_allclose(rec["features"], data, atol=1.1e-10, rtol=0.)
            forecast = forecasts(opinion, rec["features"], cfg.get("confidence_fit"))
            assert forecast.keys() == rec["forecast"].keys()
            for name in forecast:
                np.testing.assert_allclose(forecast[name], rec["forecast"][name], atol=1.1e-10, rtol=0.)
            mode, score = decide(arm, opinion, rec["features"], base, rec["forecast"], cfg.get("selection_fit"), seed)
            assert mode == rec["used"]
            np.testing.assert_allclose(score, rec["scores"], atol=1.1e-9, rtol=0.)
            phase = int(offset >= CLOCK[1])
            used[phase, mode] += int(mode != base)
            dissent[phase] += int(len(set(candidate)) > 1)
            if assay is not None:
                correct, own, loss, different = scoring_opinion(opinion, rec, row[2], assay)
                quantiles = np.minimum(9, (own * 10).astype(int))
                stat = np.r_[1., correct, loss]
                for region in range(1 + int(different)):
                    totals[phase, region] += stat
                    for k, j in enumerate(quantiles):
                        bins[phase, region, j] += (1., own[k], correct[k])
        else:
            assert t not in entries
        assert opinion["submitted"] == row[1] == candidate[mode] and opinion["readout"] == mode
        assert row[7] == ROUTES[mode] and opinion["live_weight"] == round(float(decoder_weights(odds)[mode]), 12)
    assert expected_clock == set(entries) and event_count == len(settlements)
    assert len(menus) == EPOCHS and len(opening) == EPOCHS and len(open_votes) == EPOCHS * CLOCK[0]
    return {"interventions": used.tolist(), "disagreement": dissent.tolist(), "forecast_counts": totals.round(9).tolist(),
            "calibration_bins": bins.round(9).tolist()}


def verify_branch(raw, world, truth, faults, seed, draw):
    before = raw["rows"]
    references = checked_map(raw["readout_decisions"])
    labels = checked_map(raw["opinions"])
    expected = {str(t) for t in references if len(set(labels[t]["candidates"])) > 1}
    assert set(raw["branches"]) == expected
    sums = np.zeros((2, 5), dtype=int)
    counts = np.zeros(2, dtype=int)
    shifts = np.zeros(2, dtype=int)
    for key, choices in raw["branches"].items():
        t = int(key)
        era = t // PERIOD
        start, end = era * PERIOD, (era + 1) * PERIOD
        base = references[t]["base"]
        o = labels[t]
        expected = set(action_map(o["candidates"], base)) - {base}
        assert set(map(int, choices)) == expected
        board = witness(draw, seed, era, world["tasks"][start])
        phase = int(t % PERIOD >= CLOCK[1])
        counts[phase] += len(choices)
        shifts[phase] += (end - t) * len(choices)
        for mode, branch in choices.items():
            assert branch["mode"] == int(mode)
            rows = branch["rows"]
            assert len(rows) == end - t and rows[0][1] == o["candidates"][branch["mode"]]
            assert rows[0][4:7] == before[t][4:7] and rows[0][3] is before[t][3]
            staged = before[start:t] + rows
            attained, cost = None, 0
            for r in staged:
                clock = r[0]
                origin = clock - DELAY
                r_before = (before[origin] if origin < t else rows[origin - t]) if origin >= 0 else None
                event = None if r_before is None else ((r_before[1] == r_before[2]) ^ (origin in faults))
                assert r[3] is event and r[2] == independent_answer(world["tasks"][clock], truth)
                if clock % PERIOD in CLOCK:
                    assert 0 <= r[4] < 4 and r[5] == independent_answer(world["offer"][str(clock)][r[4]], truth)
                else:
                    assert r[4] is r[5] is None
                cost += int(event is not None) + int(r[4] is not None)
                if attained is None and r[6] >= TARGET:
                    attained = [clock, cost]
            assert [r[0] for r in staged] == list(range(start, end)) and attained == branch["mark"]
            assert cost == CAP - (DELAY if start == 0 else 0)
            assert rows[DELAY][3] is ((rows[0][1] == rows[0][2]) ^ (t in faults))
            points, mass = map(np.asarray, branch["head"])
            assert points.shape == (24, 7) and mass.shape == (24,) and min(mass) > 0.
            assert assess(world["panel"][era], points, mass, truth) == rows[-1][6]
            value = np.array([sum(x[1] == x[2] for x in rows), CAP if attained is None else attained[1],
                              assess(board, points, mass, truth), int(rows[0][1] == rows[0][2]),
                              sum(x[1] == x[2] for x in rows[DELAY:])])
            assert value.tolist() == branch["value"]
            sums[phase] += value
    return {"branches": counts.tolist(), "suffix_answers": shifts.tolist(), "outcome_sums": sums.tolist()}


def physical(root, cfg, draw, seed, arm, world, catalog, replay):
    prefix = f"{seed}-{arm}"

    def get(tag):
        name = f"{prefix}-{tag}.json.gz"
        file = root / name
        assert sha(file) == catalog[name]
        return load_gzip(file)

    front, late, cold = map(get, (0, 1, "readback"))
    end = late["state"]
    raw = {k: front[k] + late[k] for k in TAPES}
    raw |= {"mid": stamp(front["state"]), "terminal": end, "milestones": end["milestones"],
            "closed": [end["released"][str(e)] for e in range(EPOCHS)]}
    bank, bills, calls = {}, [], 0
    for index, part in enumerate((front, late)):
        check_tensor_checkpoint(root, part)
        if replay:
            replay_tape = Trace(part)
            assert canonical(physical_part(cfg, draw, seed, arm, index, replay_tape, front if index else None)) == canonical(part)
            replay_tape.complete()
        tape = Trace(part)
        if index:
            assert tape.use("restore", name=f"{prefix}-{MID}") == front["state"]["slots"]
            assert tape.use("audit") == front["audit"]
        else:
            assert tape.use("reset") is True
        cell = {k: part[k] for k in ("events", "opinions", "receipts", "first_writes", "rpcs")} | {"rows": raw["rows"]}
        _, n = grade_bank(cell, world, PARENT, bank, (index * MID, (index + 1) * MID), tape)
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
    sums = np.asarray([b[0] for b in bills]).sum(axis=0)
    assert sums[2] == EPOCHS * len(SCHEDULE) and sums[7] == len(raw["receipts"]) and sums[6] == calls + count
    return raw, bank, late, {"bill": sums.tolist(), "cold": count, "peak": max(v[1] for v in bills)}


def score(raw, cfg, world, truth, faults, seed, draw, arm, bank=None, calibration=None):
    stat, arrived = tally(raw["rows"], world, truth, faults)
    assert arrived == raw["milestones"] and sum(r[3] is not None for r in raw["rows"]) == STEPS - DELAY
    last = sum(r[1] == r[2] and r[0] % PERIOD >= CLOCK[1] for r in raw["rows"])
    result = {"tally": stat, "milestone": arrived, "late": last}
    if arm in CONTROLS:
        return result
    if bank is None:
        bank = {}
        grade_bank(raw, world, PARENT, bank, (0, STEPS))
    result |= assess_bank(raw, bank, draw, seed, world, truth)
    result |= check_readouts(raw, world, cfg, arm, seed, calibration)
    result["private_bytes"] = raw["terminal"]["opening_private"] + 8 * (
        len(cfg.get("opening_fit", {}).get("coefficient", []))
        + sum(len(k) for k in (cfg.get("confidence_fit", {}).get(name, []) for name in ("own", "shared", "public")))
        + len(cfg.get("selection_fit", {}).get("coefficients", []))
    )
    assert result["private_bytes"] <= 128 * 1024 and result["writes"] == EPOCHS * len(SCHEDULE)
    return result


def history(root, cfg, draw, seed, raw, method, catalog, replay, calibration):
    world, truth, faults = binding(draw, seed)
    stage = method["stage"]
    row = {"seed": seed, "error_count": len(faults), "cohort": stage}

    def grade(data, arm, bank=None):
        return score(data, cfg, world, truth, faults, seed, draw, arm, bank, calibration)

    if stage == "development":
        if replay:
            assert canonical(raw) == canonical(simulate(cfg, draw, seed, REF, True))
        row["arms"] = {REF: grade(raw, REF)}
        row["matched"] = verify_branch(raw, world, truth, faults, seed, draw)
    else:
        cells = {}
        for arm, stream in raw.items():
            if replay:
                expected = closed(cfg, draw, seed, arm) if arm in CONTROLS else simulate(cfg, draw, seed, arm)
                assert canonical(stream) == canonical(expected)
            cells[arm] = grade(stream, arm)
        for arm in method["physical_arms"]:
            trace, bank, end, bill = physical(root, cfg, draw, seed, arm, world, catalog, replay)
            cells[arm] = grade(trace, arm, bank) | {"physical": bill}
            if arm == PRIMARY:
                name = f"{seed}-pressure.json.gz"
                assert sha(root / name) == catalog[name]
                row["pressure"] = pressure_grade(draw, seed, load_gzip(root / name), end)
        assert set(cells) == set(method["arms"])
        row["arms"] = cells
    print("Verified readout confidence history", stage, seed, flush=True)
    return row


def forecast_report(rows, indices, arm):
    values = np.asarray([h["arms"][arm]["forecast_counts"] for h in rows])
    boots = values[indices].sum(axis=1)
    full = values.sum(axis=0)
    bins = np.asarray([h["arms"][arm]["calibration_bins"] for h in rows]).sum(axis=0)
    result = {}
    for p, phase in enumerate(REGIONS):
        cell = {}
        for j, subset in enumerate(VISIBILITY):
            n = full[p, j, 0]
            denom = boots[:, p, j, 0]
            calc = full[p, j, 3:] / n
            cell[subset] = {
                "n": int(n), "correct": full[p, j, 1:3].astype(int).tolist(),
                "brier": dict(zip(LOSSES, calc.round(8).tolist(), strict=True)),
                "bins": bins[p, j].round(7).tolist(),
            }
            estimates = cell[subset]
            for left, right in (("raw_swap", "raw"), ("raw_shared", "raw"), ("swap", "own"), ("shared", "own"),
                                ("public", "own"), ("constant", "own")):
                i, k = (LOSSES.index(m) for m in (left, right))
                delta = boots[:, p, j, 3 + i] - boots[:, p, j, 3 + k]
                estimates[f"{left}_minus_{right}"] = ci(100 * delta / denom, 100 * (calc[i] - calc[k]))
        result[phase] = cell
    return result


def mechanisms(rows, method, summary, tag):
    samples = samples_by_history(rows, method["bootstrap"])
    ref = forecast_report(rows, samples, REF)
    discordant = ref["second_certificate"]["disagreement"]
    assay = all(discordant[key]["interval_95_pp"][0] > 0.
                for key in ("raw_swap_minus_raw", "raw_shared_minus_raw"))
    first, pair = summary["first_joint"], summary["arms"][PRIMARY]
    fees, winner = pair["strongest_fees"], summary["arms"][summary["best"]]
    joint = (first["effect_pp"] >= 1. and first["interval_95_pp"][0] > 0. and fees["common"] > 0
             and fees["feedback"][0] <= fees["feedback"][1] and pair["censored_fees"] <= winner["censored_fees"]
             and pair["old_effect"]["effect_pp"] >= -3. and pair["erasure"]["effect_pp"] > 0.)
    families = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        base, lead = (row["arms"][arm] for arm in (REF, PRIMARY))
        for key, l, r in zip(base["keys"][:-1], base["probes"][:-1], lead["probes"][:-1], strict=True):
            line = families[key.rsplit(":", 1)[0]]
            line[0] += l
            line[1] += r
            line[2] += AUDIT_SIZE
    groups = {}
    for arm in method["arms"]:
        if arm in CONTROLS:
            continue
        cells = [h["arms"][arm] for h in rows]
        groups[arm] = {
            "interventions": np.asarray([v["interventions"] for v in cells]).sum(axis=0).tolist(),
            "dissent": np.asarray([v["disagreement"] for v in cells]).sum(axis=0).tolist(),
            "private_bytes": max(v["private_bytes"] for v in cells),
        }
        if arm in method["physical_arms"]:
            hw = [v["physical"] for v in cells]
            groups[arm]["hardware"] = {"bill": np.asarray([x["bill"] for x in hw]).sum(axis=0).tolist(),
                                       "cold": sum(x["cold"] for x in hw), "peak": max(x["peak"] for x in hw)}
    result = {"input": tag, "joint_entry": bool(joint), "confidence_entry": bool(assay),
              "reference": ref, "primary": forecast_report(rows, samples, PRIMARY), "groups": groups,
              "families": dict(families)}
    if method["stage"] == "cuda":
        result["pressure"] = {key: [r["pressure"]["branches"][key] for r in rows]
                              for key in ("fifo", "predicted")}
    return result


def verify_fit(actual, expected, portable):
    if not portable:
        assert actual == expected
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k in expected:
            verify_fit(actual[k], expected[k], True)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            verify_fit(a, b, True)
    elif type(expected) is float:
        assert abs(actual - expected) <= 1.1e-9, (actual, expected)
    else:
        assert actual == expected


def audit(args):
    method, draw, cfg = inputs(args.root, args)
    stage = method["stage"]
    manifest = read(args.root / "capture.json")
    workers, catalog = manifest["workers"], manifest["physical"]
    if stage == "cuda":
        prior, _, _ = inputs(args.held, args)
        gate = read(args.held / "mechanism.json")
        assert prior["stage"] == "program" and gate["input"] == sha(args.held / "input.json")
        assert method["entry"] == [gate["input"], sha(args.held / "mechanism.json")]
        assert method["kind"] == ("joint" if gate["joint_entry"] else "confidence") and (
            gate["joint_entry"] or gate["confidence_entry"])
        expected = {f"{s}-{a}-{t}.json.gz" for s in draw["seeds"] for a in method["physical_arms"]
                    for t in (0, 1, "readback")} | {f"{s}-pressure.json.gz" for s in draw["seeds"]}
        assert set(catalog) == expected and len(workers) == len({x["pid"] for x in workers}) == 3
        assert all(x["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3} for x in workers)
    else:
        assert not (workers or catalog)
    source = args.root if stage == "development" else args.development
    old, training, _ = inputs(source, args)
    assert old["stage"] == "development"
    fit = fit_saved(source, training)
    if args.recorded_only and (source / "fit.json").is_file():
        sealed = read(source / "fit.json")
        verify_fit(fit, sealed, True)
        fit = sealed
    if stage != "development":
        assert set(training["seeds"]).isdisjoint(draw["seeds"])
        assert method["development"] == sha(source / "input.json") and method["training"] == sha(source / "capture.json")
        verify_fit(fit, read(args.root / "fit.json"), args.recorded_only)
        fit = read(args.root / "fit.json")
    tag = sha(args.root / "input.json")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = [pool.submit(history, args.root, cfg, draw, seed, data, method, catalog, not args.recorded_only,
                               fit["outer_calibration"][i // 3 % 4] if stage == "development" else fit["calibration"])
                   for i, (seed, data) in enumerate(records(args.root, draw, stage))]
        rows = [p.result() for p in pending]
    if stage == "development":
        bases = [r["matched"] for r in rows]
        values = {k: np.asarray([v[k] for v in bases]).sum(axis=0).tolist()
                  for k in ("branches", "suffix_answers", "outcome_sums")}
        durable(args.out, {"input": tag, "fit": fit, "matched": values,
                           "reference": forecast_report(rows, samples_by_history(rows, method["bootstrap"]), REF),
                           "histories": rows})
        if args.seal_fit:
            path = args.root / "fit.json"
            assert not path.exists()
            durable(path, fit)
            durable(args.root / "fit-verified.json", {"input": tag, "capture": sha(args.root / "capture.json"),
                                                     "fit": sha(path)})
    else:
        report(args.root, method, rows, args.out, arms=method["arms"], primary=PRIMARY, reference=REF)
        durable(args.mechanism, mechanisms(rows, method, read(args.out), tag))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mechanism", type=Path)
    parser.add_argument("--recorded-only", action="store_true")
    parser.add_argument("--seal-fit", action="store_true")
    audit(parser.parse_args())
