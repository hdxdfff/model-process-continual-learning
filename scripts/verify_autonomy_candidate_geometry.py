"""Score the conditional geometry paths against their independent receipt ledger."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_candidate_line_integral import (
    FLAGS, LAST, PRIMARY, PROBES, SIZE, WRITE, choose, design, fit_mass, proof_features,
)
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.autonomy_second_proof_readout import advance, answer, observed
from scripts.run_autonomy_candidate_geometry import (
    CAP, CONTROLS, MID, PREVIOUS, REFERENCE, STEPS, TAPES, arguments, binding, closed, fit_saved, inputs,
    old_simulate, physical_part, records, scope, simulate,
)
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_late_numeric_long import check_physical
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_disagreement_calibration import physical as old_physical, score as old_score, verify_fit
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import checked_map, grade_bank
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def operation(record):
    kept, intervals, skipped = record["work"]
    assert 0 <= kept <= SIZE and 0 <= skipped <= SIZE and 0 < kept + skipped <= SIZE and intervals >= kept
    assert 0 <= record["packet_bytes"] <= 32768


def check_proof(p, world, row):
    operation(p)
    t = p["clock"]
    era, off = divmod(t, PERIOD)
    assert off in CLOCK and 0 <= p["original"] < 4 and 0 < p["error"] < .5
    if p["work"][0]:
        law, joint = np.asarray(p["law"]), np.asarray(p["joint"])
        assert law.shape == (1 + PROBES, 6) and joint.shape == (4, 1 + PROBES, 6, 6)
        assert np.isfinite(joint).all() and np.isfinite(law).all() and min(joint.ravel()) >= 0.
        np.testing.assert_allclose(law.sum(axis=1), 1., atol=4e-12, rtol=0.)
        np.testing.assert_allclose(joint.sum(axis=2), np.broadcast_to(law, (4, *law.shape)), atol=8e-12, rtol=0.)
        scores, idx, vector = proof_features(law, joint, p["original"], era, p["recurring"], p["weak"], p["error"])
        assert scores == p["scores"] and idx == p["proposal"] and design(vector) == p["features"]
    else:
        assert p["law"] == p["joint"] == p["scores"] == [] and p["proposal"] == p["original"]
        assert p["features"] == design([0.] * 14)
    wanted = p["proposal"] if FLAGS[p["regime"]] & 1 else p["original"]
    assert p["selected"] == wanted and row[4:6] == [wanted, p["label"]]
    assert p["label"] in example(world["offer"][str(t)][wanted])[4]


def check_vote(rec, opinion, row, codes):
    operation(rec)
    data = np.asarray(rec["law"])
    assert data.shape == (6,) and np.isfinite(data).all() and min(data) >= 0.
    assert (data[~np.isin(np.arange(6), codes)] == 0.).all() and abs(float(data.sum()) - 1.) < 5e-12
    proposal = int((.25 * np.asarray(opinion["laws"][0]) + .75 * data).round(11).argmax())
    assert rec["base"] == answer(np.asarray(opinion["laws"]), opinion["readout"], opinion["odds"])
    assert proposal == rec["proposal"]
    proposed = bool(rec["work"][0] and FLAGS[rec["mode"]] & 2)
    assert rec["chosen"] == (proposal if proposed else rec["base"]) == row[1] == opinion["submitted"]
    if rec["chosen"] != rec["base"]:
        assert row[7] == "integrated-active"
    else:
        assert row[7] == ("parameters" if opinion["readout"] == 0 else "mixed-active")


def check_write(rec, event, regime):
    operation(rec)
    assert stamp(rec["support"]) == event["support_sha"] and rec["clock"] == event["clock"]
    if rec["work"][0]:
        former = np.asarray(rec["former"])
        value, performance, better = fit_mass(np.asarray(rec["support"]), former, np.asarray(rec["target"]))
        np.testing.assert_allclose(rec["candidate"], value, atol=1.1e-10, rtol=0.)
        np.testing.assert_allclose(rec["error"], performance, atol=1.1e-10, rtol=0.)
    else:
        assert rec["target"] == rec["error"] == [] and rec["candidate"] == rec["former"]
        better = False
    assert rec["used"] == bool(better and FLAGS[regime] & 4)
    assert rec["mass"] == event["start_mass"] == event.get("initial_mass", event["start_mass"])
    assert rec["mass"] == rec["candidate" if rec["used"] else "former"]


def decisions(raw, world, fit, arm, seed):
    rows = raw["rows"]
    proofs, votes, writes = (checked_map(raw[name]) for name in ("line_plans", "line_votes", "line_writes"))
    events = checked_map(q for q in raw["events"] if "write" in q)
    choices, opinions, settled = (checked_map(raw[name]) for name in ("plans", "opinions", "settled"))
    families = set()
    hits = np.zeros((2, 8), dtype=int)
    losses = np.zeros((2, 4))
    options = np.zeros((2, len(FLAGS)), dtype=int)
    altered = [0, 0, 0]
    all_work = []
    for t, row in enumerate(rows):
        era, off = divmod(t, PERIOD)
        card = world["tasks"][t]
        if not off:
            key = scope(card).rsplit(":", 1)[0]
            recurring = key in families
            families.add(key)
            odds = 0.
        late = int(off >= CLOCK[1])
        earlier = opinions.get(t - DELAY)
        if earlier is not None and (t - DELAY) // PERIOD == era:
            actual = observed(earlier["laws"], earlier["submitted"], earlier["error"], row[3])
            later = advance(odds, actual)
            assert settled[t] == {"clock": t, "source": t - DELAY, "bit": row[3], "submitted": rows[t - DELAY][1],
                                  "likelihood": actual.round(12).tolist(), "prior": odds, "later": later}
            odds = later
        else:
            assert t not in settled
        if off in CLOCK:
            p = proofs[t]
            assert p["recurring"] == recurring
            if off == CLOCK[0]:
                regime, score = choose(arm, p["features"], seed, t, fit)
                assert p["policy_scores"] == score
            else:
                detail = choices[t]
                assert detail["selected"] == p["selected"] and detail["decoder"] == 2 and detail["prior"] == odds
                odds = advance(odds, observed(detail["design"]["law"][p["selected"]], row[5], detail["design"]["error"]))
                assert odds == detail["later"] and p["policy_scores"] == []
            assert p["regime"] == regime
            check_proof(p, world, row)
            options[late, regime] += 1
            altered[0] += int(p["selected"] != p["original"])
            all_work.append(p)
        if off == WRITE:
            check_write(writes[t], events[t], regime)
            altered[2] += int(writes[t]["used"])
            all_work.append(writes[t])
        if off < CLOCK[0] or card["date"] != era:
            assert t not in opinions and t not in votes
            continue
        view = opinions[t]
        assert view["odds"] == odds and view["readout"] == 2 * late and view["submitted"] == row[1]
        if off > LAST:
            assert t not in votes and row[1] == view["candidates"][2]
            continue
        vote = votes[t]
        assert vote["mode"] == regime
        check_vote(vote, view, row, example(card)[4])
        altered[1] += int(vote["chosen"] != vote["base"])
        all_work.append(vote)
        truth = row[2]
        tied = view["candidates"][0] == view["candidates"][1]
        arr = np.asarray(view["laws"])
        integrated = np.asarray(vote["law"])
        hits[late] += [1, vote["base"] == truth, vote["proposal"] == truth,
                       vote["base"] != truth and vote["proposal"] == truth,
                       vote["base"] == truth and vote["proposal"] != truth,
                       tied, tied and vote["base"] != truth, tied and vote["base"] != truth and vote["proposal"] == truth]
        target = np.eye(6)[truth]
        scores = (arr[1], integrated)
        losses[late] += [*(float(np.sum((p - target)**2)) for p in scores),
                         *(-float(np.log(max(p[truth], 1e-6))) for p in scores)]
    assert len(proofs) == 2 * EPOCHS and len(choices) == EPOCHS and len(writes) == EPOCHS
    assert len(votes) == sum(row[0] % PERIOD in range(CLOCK[0], LAST + 1) and
                             world["tasks"][row[0]]["date"] == row[0] // PERIOD for row in rows)
    count = sum(len(k) for k in (proofs, votes, writes))
    assert count == len(all_work)
    return {"changed": altered, "usage": options.tolist(), "forecast": hits.tolist(),
            "loss": losses.round(9).tolist(), "integrations": count,
            "work": np.asarray([o["work"] for o in all_work]).sum(axis=0).tolist(),
            "packet": max(o["packet_bytes"] for o in all_work)}


def branch_audit(raw, world, truth, faults, draw, seed):
    totals = np.zeros((len(FLAGS), 4), dtype=int)
    assert len(raw["anchors"]) == EPOCHS
    for era, item in enumerate(raw["anchors"]):
        clock = era * PERIOD
        probes = witness(draw, seed, era, world["tasks"][clock])
        assert item["plan"]["clock"] == clock + CLOCK[0] and len(item["branches"]) == len(FLAGS)
        assert item["branches"][0]["rows"] == raw["rows"][clock:clock + PERIOD]
        for mode, cell in enumerate(item["branches"]):
            rows = cell["rows"]
            assert cell["mode"] == mode and [r[0] for r in rows] == list(range(clock, clock + PERIOD))
            assert cell["writes"][0]["used"] in (False, bool(FLAGS[mode] & 4)) and len(cell["writes"]) == 1
            assert rows[:CLOCK[0]] == item["branches"][0]["rows"][:CLOCK[0]]
            assert all(cell["proofs"][0][key] == v for key, v in item["plan"].items())
            mark, cost = None, 0
            for row in rows:
                t = row[0]
                assert row[2] == independent_answer(world["tasks"][t], truth)
                source = t - DELAY
                signal = None
                if source >= 0:
                    before = raw["rows"][source] if source < clock else rows[source - clock]
                    signal = (before[1] == before[2]) ^ (source in faults)
                assert signal is row[3]
                cost += int(signal is not None)
                if t % PERIOD in CLOCK:
                    assert row[4] in range(4) and row[5] == independent_answer(world["offer"][str(t)][row[4]], truth)
                    cost += 1
                else:
                    assert row[4] is row[5] is None
                if mark is None and row[6] >= TARGET:
                    mark = [t, cost]
            assert mark == cell["mark"] and cost == CAP - (DELAY if not era else 0)
            for p in cell["proofs"]:
                assert p["regime"] == mode
                check_proof(p, world, rows[p["clock"] - clock])
            head, mass = map(np.asarray, cell["head"])
            assert head.shape == (24, 7) and mass.shape == (24,) and min(mass) > 0.
            assert assess(world["panel"][era], head, mass, truth) == rows[-1][6]
            value = [sum(r[1] == r[2] for r in rows), CAP if mark is None else mark[1],
                     assess(probes, head, mass, truth), sum(r[1] == r[2] for r in rows[CLOCK[1]:])]
            assert cell["value"] == value
            totals[mode] += value
    return totals.tolist()


def physical(root, cfg, draw, seed, arm, world, catalog, replay):
    if arm in PREVIOUS:
        return old_physical(root, cfg, draw, seed, arm, world, catalog, replay)
    prefix = f"{seed}-{arm}"

    def checked(tag):
        name = f"{prefix}-{tag}.json.gz"
        file = root / name
        assert sha(file) == catalog[name]
        return load_gzip(file)

    front, tail, cold = map(checked, (0, 1, "readback"))
    end = tail["state"]
    raw = {k: front[k] + tail[k] for k in TAPES}
    raw |= {"mid": stamp(front["state"]), "terminal": end, "milestones": end["milestones"],
            "closed": [end["released"][str(e)] for e in range(EPOCHS)]}
    bank, bills, calls = {}, [], 0
    for i, part in enumerate((front, tail)):
        check_tensor_checkpoint(root, part)
        if replay:
            native = Trace(part)
            assert canonical(physical_part(cfg, draw, seed, arm, i, native, front if i else None)) == canonical(part)
            native.complete()
        tape = Trace(part)
        if i:
            assert tape.use("restore", name=f"{prefix}-{MID}") == front["state"]["slots"]
            assert tape.use("audit") == front["audit"]
        else:
            assert tape.use("reset") is True
        chunk = {k: part[k] for k in ("events", "opinions", "receipts", "first_writes", "rpcs")} | {"rows": raw["rows"]}
        _, reads = grade_bank(chunk, world, PARENT, bank, (i * MID, (i + 1) * MID), tape)
        calls += reads
        audit = tape.use("audit")
        assert audit == part["audit"]
        state = part["state"]
        check_physical({"slots": state["slots"], "published_hashes": state["published_hashes"],
                        "mass_hashes": {k: stamp(v) for k, v in state["published_mass"].items()}}, audit)
        assert tape.use("save", name=f"{prefix}-{(i + 1) * MID}") == part["weights"]
        tape.complete()
        bills.append((tape.bill, tape.peak))
    count, bill, peak = check_readback(cold, tail, draw, seed, arm, world)
    bills.append((bill, peak))
    totals = np.asarray([b[0] for b in bills]).sum(axis=0)
    assert totals[2] == EPOCHS * len(SCHEDULE) and totals[7] == len(raw["receipts"]) and totals[6] == calls + count
    return raw, bank, tail, {"bill": totals.tolist(), "cold": count, "peak": max(v[1] for v in bills)}


def measure(raw, cfg, world, truth, faults, draw, seed, arm, bank=None):
    if arm in (*CONTROLS, *PREVIOUS):
        return old_score(raw, cfg, world, truth, faults, seed, draw, arm, bank, cfg.get("confidence_fit"))
    stat, marks = tally(raw["rows"], world, truth, faults)
    assert marks == raw["milestones"] and sum(r[3] is not None for r in raw["rows"]) == STEPS - DELAY
    if bank is None:
        bank = {}
        grade_bank(raw, world, PARENT, bank, (0, STEPS))
    output = assess_bank(raw, bank, draw, seed, world, truth)
    assert output["writes"] == EPOCHS * len(SCHEDULE)
    output |= decisions(raw, world, cfg.get("geometry_fit"), arm, seed)
    return output | {"tally": stat, "milestone": marks, "private_bytes": raw["terminal"]["opening_private"],
                     "late": sum(r[1] == r[2] for r in raw["rows"] if r[0] % PERIOD >= CLOCK[1])}


def history(root, cfg, draw, seed, method, catalog, raw, replay):
    world, truth, faults = binding(draw, seed)
    stage = method["stage"]
    header = {"seed": seed, "cohort": stage, "error_count": len(faults)}

    def score(data, arm, bank=None):
        return measure(data, cfg, world, truth, faults, draw, seed, arm, bank)

    if stage == "development":
        if replay:
            expected = simulate(cfg, draw, seed, REFERENCE, True)
            assert canonical(raw) == canonical(expected)
        header |= {"arms": {REFERENCE: score(raw, REFERENCE)},
                   "matched": branch_audit(raw, world, truth, faults, draw, seed)}
    else:
        cells = {}
        for arm, trace in raw.items():
            if replay:
                if arm in CONTROLS:
                    expected = closed(cfg, draw, seed, arm)
                elif arm in PREVIOUS:
                    expected = old_simulate(cfg, draw, seed, arm)
                else:
                    expected = simulate(cfg, draw, seed, arm)
                assert canonical(trace) == canonical(expected)
            cells[arm] = score(trace, arm)
        for arm in method["physical_arms"]:
            trace, bank, last, costs = physical(root, cfg, draw, seed, arm, world, catalog, replay)
            cells[arm] = score(trace, arm, bank) | {"physical": costs}
            if arm == PRIMARY:
                name = f"{seed}-pressure.json.gz"
                assert sha(root / name) == catalog[name]
                header["pressure"] = pressure_grade(draw, seed, load_gzip(root / name), last)
        assert set(cells) == set(method["arms"])
        header["arms"] = cells
    print("Verified candidate geometry", stage, seed, flush=True)
    return header


def forecast_summary(rows, method, arm):
    pairs = samples_by_history(rows, method["bootstrap"])
    counts = np.asarray([q["arms"][arm]["forecast"] for q in rows])
    values = np.asarray([q["arms"][arm]["loss"] for q in rows])
    denom = counts[:, :, 0]
    totals = counts.sum(axis=0)

    def ci_column(advantage):
        sampled = advantage[pairs].sum(axis=1) / denom[pairs].sum(axis=1)
        mean = advantage.sum(axis=0) / denom.sum(axis=0)
        return [ci(sampled[:, p], mean[p]) for p in range(2)]

    return {"counts": totals.tolist(), "loss": (values.sum(axis=0) / denom.sum(axis=0)[:, None]).round(9).tolist(),
            "numeric_minus_line_brier": ci_column(values[:, :, 0] - values[:, :, 1]),
            "numeric_minus_line_logloss": ci_column(values[:, :, 2] - values[:, :, 3]),
            "first_proposal": ci_column(100. * (counts[:, :, 2] - counts[:, :, 1]))}


def mechanism(rows, method, summary, tag):
    lead, strong = summary["arms"][PRIMARY], summary["arms"][summary["best"]]
    cost, score = lead["strongest_fees"], summary["first_joint"]
    gate = (score["effect_pp"] >= 1. and score["interval_95_pp"][0] > 0. and cost["common"]
            and cost["feedback"][0] <= cost["feedback"][1] and lead["censored_fees"] <= strong["censored_fees"]
            and lead["old_effect"]["effect_pp"] >= -3. and lead["erasure"]["effect_pp"] > 0.)
    stats, families = {}, defaultdict(lambda: [0, 0, 0])
    for arm in method["arms"]:
        if arm in (*CONTROLS, *PREVIOUS):
            continue
        cells = [row["arms"][arm] for row in rows]
        stats[arm] = {k: np.asarray([x[k] for x in cells]).sum(axis=0).tolist()
                      for k in ("changed", "usage", "work", "integrations")}
        stats[arm]["packet"] = max(p["packet"] for p in cells)
        if arm in method["physical_arms"]:
            costs = [p["physical"] for p in cells]
            stats[arm]["hardware"] = {"bill": np.asarray([p["bill"] for p in costs]).sum(axis=0).tolist(),
                                      "cold": sum(p["cold"] for p in costs), "peak": max(p["peak"] for p in costs)}
    for row in rows:
        base, lead = (row["arms"][key] for key in (REFERENCE, PRIMARY))
        for key, a, b in zip(base["keys"][:-1], base["probes"][:-1], lead["probes"][:-1], strict=True):
            line = families[key.rsplit(":", 1)[0]]
            line[0] += a
            line[1] += b
            line[2] += AUDIT_SIZE
    result = {"input": tag, "cuda_entry": bool(gate), "groups": stats, "families": dict(families),
              "reference_forecast": forecast_summary(rows, method, REFERENCE)}
    if method["stage"] == "cuda":
        result["pressure"] = {k: [row["pressure"]["branches"][k] for row in rows] for k in ("fifo", "predicted")}
    return result


def audit(args):
    root = args.root
    method, draw, cfg = inputs(root, args)
    stage = method["stage"]
    manifest = read(root / "capture.json")
    catalog, workers = manifest["physical"], manifest["workers"]
    if stage == "cuda":
        gate = read(args.held / "mechanism.json")
        assert gate["cuda_entry"] and gate["input"] == sha(args.held / "input.json")
        assert method["entry"] == [gate["input"], sha(args.held / "mechanism.json")]
        expected = {f"{s}-{a}-{tag}.json.gz" for s in draw["seeds"] for a in method["physical_arms"]
                    for tag in (0, 1, "readback")} | {f"{s}-pressure.json.gz" for s in draw["seeds"]}
        assert set(catalog) == expected and len(workers) == len({q["pid"] for q in workers}) == 3
        assert all(q["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3} for q in workers)
    else:
        assert not (catalog or workers)
    dev = root if stage == "development" else args.development
    before, train, _ = inputs(dev, args)
    fit = fit_saved(dev, train)
    assert before["stage"] == "development"
    if (dev / "fit.json").is_file():
        expected = read(dev / "fit.json")
        verify_fit(fit, expected, args.recorded_only)
        fit = expected
    if stage != "development":
        assert set(train["seeds"]).isdisjoint(draw["seeds"]) and fit == cfg["geometry_fit"]
        assert method["development"] == sha(dev / "input.json") and method["training"] == sha(dev / "capture.json")
    tag = sha(root / "input.json")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        work = [pool.submit(history, root, cfg, draw, s, method, catalog, raw, not args.recorded_only)
                for s, raw in records(root, draw, stage)]
        rows = [f.result() for f in work]
    if stage == "development":
        durable(args.out, {"input": tag, "fit": fit, "histories": rows,
                           "totals": np.asarray([q["matched"] for q in rows]).sum(axis=0).tolist(),
                           "forecast": forecast_summary(rows, method, REFERENCE)})
        if args.seal_fit:
            path = root / "fit.json"
            durable(path, fit)
            durable(root / "fit-verified.json", {"input": tag, "capture": sha(root / "capture.json"), "fit": sha(path)})
    else:
        report(root, method, rows, args.out, arms=method["arms"], primary=PRIMARY, reference=REFERENCE)
        durable(args.mechanism, mechanism(rows, method, read(args.out), tag))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mechanism", type=Path)
    parser.add_argument("--recorded-only", action="store_true")
    parser.add_argument("--seal-fit", action="store_true")
    audit(parser.parse_args())
