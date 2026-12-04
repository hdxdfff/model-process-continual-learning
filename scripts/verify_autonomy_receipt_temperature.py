"""Audit matched receipt effects, whole streams, CUDA votes, and step-250 restoration."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_composed_receipt_model import LEVELS
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS, WIDTH
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_temperature import POWERS, decide, effective_error, fit_policy, statistics
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, ZERO, binding
from scripts.run_autonomy_late_numeric_long import check_physical, fields
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.run_autonomy_receipt_temperature import (
    COMPRESSED, CONDITIONED, CONTROLS, MODES, OFFSETS, OPENING_REFERENCE, PRIMARY, REFERENCE, ROOTS,
    TRACE_FIELDS, WRITE, inputs, physical_part, records, simulate, training,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_condition_before_projection import validate_rows
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def verify_anchor(raw, draw, seed, world, truth, faults):
    rows = raw["rows"]
    expected = [t for t in range(STEPS) if t // PERIOD in ROOTS and t % PERIOD in OFFSETS
                and world["tasks"][t - DELAY]["date"] == t // PERIOD]
    assert [r["clock"] for r in raw["anchors"]] == expected
    signals = {r["clock"]: r for r in raw["receipts"]}
    counts = np.zeros((len(POWERS), 3), dtype=int)
    opportunities = np.zeros((len(POWERS), 3), dtype=int)
    windows = np.zeros((2, len(POWERS) + 1), dtype=int)
    for item in raw["anchors"]:
        t = item["clock"]
        era = t // PERIOD
        start, end = era * PERIOD, (era + 1) * PERIOD
        assert len(item["state"]) == 2 and all(len(h) == 64 for h in item["state"])
        assert item["receipt"] == signals[t]
        assert len(item["branches"]) == len(POWERS) and item["branches"][0]["rows"] == rows[t:end]
        board = witness(draw, seed, era, world["tasks"][start])
        for action, leaf in enumerate(item["branches"]):
            r = leaf["receipt"]
            assert r == item["receipt"] | {"action": action}
            path = rows[:t] + leaf["rows"]
            assert len(path) == end
            cost, first, target = 0, 0, None
            for i in range(start, end):
                row = path[i]
                assert row[0] == i
                cost += int(row[3] is not None) + int(row[4] is not None)
                if target is None and row[6] >= TARGET:
                    target = [i, cost]
                if i < t:
                    continue
                assert row[2] == independent_answer(world["tasks"][i], truth)
                assert row[3] == ((path[i - DELAY][1] == path[i - DELAY][2]) ^ (i - DELAY in faults))
                if i % PERIOD in CLOCK:
                    assert row[5] == independent_answer(world["offer"][str(i)][row[4]], truth)
                else:
                    assert row[4] is row[5] is None
                first += int(row[1] == row[2])
            assert target == leaf["milestone"]
            head = list(map(np.asarray, leaf["head"]))
            assert head[0].shape == (WIDTH, 7) and min(head[1]) > 0. and abs(head[1].sum() - 1.) < 2e-12
            retained = assess(board, *head, truth)
            value = [first, PERIOD + len(CLOCK) if target is None else target[1], retained]
            assert value == leaf["value"]
            counts[action] += value
            group = int(t % PERIOD >= 6)
            windows[group, action] += first
        baseline = np.asarray(item["branches"][0]["value"])
        for k, leaf in enumerate(item["branches"]):
            opportunities[k] += np.asarray(leaf["value"]) - baseline
        windows[int(t % PERIOD >= 6), -1] += end - t
    return {"states": len(expected), "total": counts.tolist(), "paired_totals": opportunities.tolist(),
            "scorable": windows.tolist()}


def recompute(weights, allowed, bit, error, power):
    if not power:
        return weights
    scale = [(1. - error if bool(a) == bit else error) ** power for a in allowed]
    fresh = [w * likelihood for w, likelihood in zip(weights, scale, strict=True)]
    return np.asarray(fresh) / fsum(fresh)


def walk(record, bounds, rows, world, cfg, seed, arm, bank, previous=None, part=None):
    """Verify legality and mass at each step with explicit traced boundaries."""
    start, end = bounds
    writes = {e["clock"]: e for e in record["events"] if "write" in e}
    commits = {e["clock"]: e for e in record["events"] if "published_sha" in e}
    openings = {e["clock"]: e["used"] for e in record["first_writes"]}
    opens = {e["clock"]: e for e in record["events"] if "prior_choice" in e}
    receipts = {e["clock"]: e for e in record["receipts"]}
    assert len(receipts) == len(record["receipts"])
    assert set(writes) == {t for t in range(start, end) if t % PERIOD in SCHEDULE}
    assert set(commits) == {t for t in range(start, end) if t % PERIOD == PERIOD - 1}
    assert set(opens) == {t for t in range(start, end, PERIOD)}
    log = None
    if part is not None:
        log = Trace(part)
        if previous is None:
            assert log.use("reset") is True
        else:
            assert log.use("restore", name=f"{seed}-{arm}-{MID}") == previous["state"]["slots"]
            assert log.use("audit") == previous["audit"]
    requests = iter(q for q, _ in part["rpcs"] if q["op"] == "fit") if part is not None else iter(())
    invoked = set()
    actions = np.zeros((2, len(POWERS)), dtype=int)
    votes, received = 0, 0
    for t in range(start, end):
        era, offset = divmod(t, PERIOD)
        doc = world["tasks"][t]
        if offset == 0:
            active = scope(doc)
            error = float(np.asarray(opens[t]["likelihood"]) @ LEVELS)
            assert 0. < error < .5
            live = None
            if log is not None:
                assert log.use("start", scope=active) == ZERO
        if offset >= DELAY and world["tasks"][t - DELAY]["date"] == era:
            event = receipts[t]
            invoked.add(t)
            source = world["tasks"][t - DELAY]
            item = example(source)
            answer, bit = rows[t - DELAY][1], rows[t][3]
            assert event["answer"] == answer and event["bit"] is bit
            assert abs(event["error"] - error) < 5e-16 and 0. <= event["numeric"] <= 1. + 2e-12
            points, mass = live
            fits = item[4][(item[3] @ points.T - item[-1][:, None]).argmax(axis=0)] == answer
            shape = statistics(mass, fits, event["numeric"], bit, error, offset, openings.get(era * PERIOD + CLOCK[0], False))
            np.testing.assert_allclose(shape, event["signal"], atol=1.1e-10, rtol=0.)
            chosen, values = (0, [0.] * len(POWERS)) if offset in SCHEDULE else decide(
                MODES[arm], event["signal"], cfg.get("receipt_fit", {"enabled": False}), seed, t)
            assert event["action"] == chosen
            np.testing.assert_allclose(event["values"], values, atol=2.1e-9, rtol=0.)
            weight = recompute(mass, fits, bit, error, POWERS[chosen])
            if log is not None:
                x = log.use("observe", scope=active, **fields(item), answer=answer, bit=bit,
                            error=effective_error(error, POWERS[chosen]), power=1., enable=chosen != 2)
                np.testing.assert_allclose(x["mass"], weight, atol=2e-12, rtol=0.)
                weight = np.asarray(x["mass"])
            live = points, weight
            actions[int(offset >= 6), chosen] += 1
            received += 1
        if t in writes:
            write = writes[t]
            points, initial = write["support"], write["start_mass"]
            assert stamp(points) == write["prediction_sha"]
            if "initial_mass" in write:
                assert write["initial_mass"] == initial
            if log is not None:
                request = next(requests)
                fit = log.use("fit", support=request["support"], initial_mass=initial)
                assert stamp(request["support"]) == write["support_sha"]
                assert points == fit["support"] and fit["max_error"] <= 2e-5
            live = np.asarray(points), np.asarray(initial)
            assert live[0].shape == (WIDTH, 7) and live[1].shape == (WIDTH,)
            assert np.isfinite(live[0]).all() and min(initial) > 0. and abs(fsum(initial) - 1.) <= 2e-12
        if offset in CLOCK:
            card = world["offer"][str(t)][rows[t][4]]
            assert writes[t]["card"] == stamp(card) and writes[t]["verdict"] == rows[t][5]
        key = scope(doc) if doc["date"] >= 0 else None
        state = bank.get(key, live if key == active else None)
        assert (state is not None) == (rows[t][7] == "parameters")
        if state is not None:
            item = example(doc)
            predicted = int(score_set(*state, item[3], item[-1], item[4]))
            assert predicted == rows[t][1], (seed, arm, t, predicted, rows[t][1])
            if log is not None:
                assert log.use("vote", scope=key, **fields(item)) == predicted
            votes += 1
        if offset == PERIOD - 1:
            assert commits[t]["scope"] == active and commits[t]["slot"] == era and commits[t]["evicted"] is None
            assert commits[t]["published_sha"] == stamp(live[0].tolist())
            if log is not None:
                saved = log.use("commit", slot=era)
                assert saved["evicted"] is None and saved["slots"][era] == active
                assert saved["support"] == live[0].tolist()
                np.testing.assert_allclose(saved["mass"], live[1], atol=2e-12, rtol=0.)
            bank[active] = live
    assert invoked == set(receipts) and next(requests, None) is None
    if log is None:
        return votes, received, actions, [], 0
    saved = log.use("audit")
    assert saved == part["audit"]
    check_physical({"slots": part["state"]["slots"], "published_hashes": part["state"]["published_hashes"],
                    "mass_hashes": {k: stamp(v) for k, v in part["state"]["published_mass"].items()}}, saved)
    for key, (v, w) in bank.items():
        assert v.tolist() == saved["readouts"][key]
        np.testing.assert_allclose(w, saved["mass"][key], atol=2e-12, rtol=0.)
    assert log.use("save", name=f"{seed}-{arm}-{end}") == part["weights"]
    log.complete()
    return votes, received, actions, log.bill, log.peak


def slices(root, cfg, draw, seed, arm, catalog, world, replay):
    base = f"{seed}-{arm}"
    parts = [root / f"{base}-{k}.json.gz" for k in (0, 1, "readback")]
    assert all(sha(path) == catalog[path.name] for path in parts)
    front, last, cold = map(load_gzip, parts)
    raw = {k: front[k] + last[k] for k in TRACE_FIELDS}
    state = last["state"]
    raw |= {"mid": stamp(front["state"]), "terminal": state, "milestones": state["milestones"],
            "closed": [state["released"][str(e)] for e in range(EPOCHS)], "anchors": []}
    bank = {}
    cuts = []
    for i, part in enumerate((front, last)):
        prior = front if i else None
        check_tensor_checkpoint(root, part)
        if replay:
            tape = Trace(part)
            assert physical_part(cfg, draw, seed, arm, i, tape, prior) == part
            tape.complete()
        cuts.append(walk(part, (i * MID, (i + 1) * MID), raw["rows"], world, cfg, seed, arm, bank, prior, part))
    n, bill, peak = check_readback(cold, last, draw, seed, arm, world)
    measured = {"votes": sum(c[0] for c in cuts), "observations": sum(c[1] for c in cuts), "cold": n,
                "bill": np.asarray([bill, *(c[3] for c in cuts)]).sum(axis=0).tolist(),
                "peak": max(peak, *(c[4] for c in cuts))}
    return raw, bank, cuts[0][2] + cuts[1][2], measured


def assess_bank(raw, bank, draw, seed, world, truth):
    end = raw["terminal"]
    assert len(raw["mid"]) == 64 and not end["readout"]
    assert set(bank) == set(end["simulated_output"]) == set(end["published_mass"]) == set(end["slots"])
    probes, erased, keys = [], [], []
    for era in range(EPOCHS):
        key = scope(world["tasks"][era * PERIOD])
        keys.append(key)
        points, mass = bank[key]
        assert points.tolist() == end["simulated_output"][key]
        assert stamp(points.tolist()) == end["published_hashes"][key]
        np.testing.assert_allclose(mass, end["published_mass"][key], atol=2e-12, rtol=0.)
        value = assess(world["panel"][era], points, mass, truth)
        assert value == end["released"][str(era)] == raw["closed"][era] == raw["rows"][(era + 1) * PERIOD - 1][6]
        check = witness(draw, seed, era, world["tasks"][era * PERIOD])
        probes.append(assess(check, points, mass, truth))
        erased.append(assess(check, np.asarray(ZERO), mass, truth))
    assert keys == end["slots"]
    return {"probes": probes, "erased": erased, "keys": keys, "used": sum(q["used"] for q in raw["first_writes"]),
            "writes": sum("write" in q for q in raw["events"]), "fallbacks": 0,
            "weight_updates": end["weight_updates"], "work": [len(raw["receipts"])]}


def one(root, cfg, draw, seed, raw, stage, catalog, replay):
    world, truth, faults = binding(draw, seed)
    result, matched = {}, None
    early_tasks = sum(clock % PERIOD < CLOCK[1] and task["date"] == clock // PERIOD
                      for clock, task in enumerate(world["tasks"]))
    if stage == "development":
        assert not catalog
        matched = verify_anchor(raw, draw, seed, world, truth, faults)
        raw = {CONDITIONED: raw}
    for arm in (tuple(raw) if not catalog else (*raw, *(a for a in MODES if f"{seed}-{a}-0.json.gz" in catalog))):
        cost, bank = None, {}
        if arm in raw:
            trace = raw[arm]
            if replay:
                expected = (closed(cfg, draw, seed, arm) if arm in CONTROLS else
                            simulate(cfg, draw, seed, arm, stage == "development"))
                assert trace == expected
            if arm not in CONTROLS:
                n, _, actions, _, _ = walk(trace, (0, STEPS), trace["rows"], world, cfg, seed, arm, bank)
        else:
            trace, bank, actions, cost = slices(root, cfg, draw, seed, arm, catalog, world, replay)
            n = cost["votes"]
        rows = trace["rows"]
        stats, milestones = tally(rows, world, truth, faults)
        assert milestones == trace["milestones"]
        early = sum(r[1] == r[2] for r in rows if r[0] % PERIOD < CLOCK[1] and world["tasks"][r[0]]["date"] == r[0] // PERIOD)
        late = sum(r[1] == r[2] for r in rows if r[0] % PERIOD >= CLOCK[1] and world["tasks"][r[0]]["date"] == r[0] // PERIOD)
        result[arm] = {"tally": stats, "milestone": milestones, "early": early, "late": late}
        if arm not in CONTROLS:
            assert trace["actions"] == [[r[0], r[4], r[4], None] for r in rows if r[4] is not None]
            opening = trace["terminal"]["open_arm"]
            assert opening == (OPENING_REFERENCE if arm in (REFERENCE, COMPRESSED) else WRITE)
            assert trace["terminal"]["receipt_arm"] == arm and stats["parameters_routes"] == n
            checks = validate_rows(draw, seed, trace, world, truth, faults, cfg, opening)
            state = assess_bank(trace, bank, draw, seed, world, truth)
            assert state["weight_updates"] == int(actions[:, :2].sum())
            result[arm] |= state | {"counts": actions.tolist(), "peak": checks["peak"]}
            if cost is not None:
                assert cost["observations"] == int(actions.sum()) and cost["bill"][8] == state["weight_updates"]
                result[arm]["physical"] = cost
    print("Regraded causal receipts and parameter actions", stage, seed, flush=True)
    return {"seed": seed, "error_count": len(faults), "cohort": stage, "arms": result,
            "matched": matched, "early_tasks": early_tasks}


def mechanism(rows, method):
    index = samples_by_history(rows, method["bootstrap"])
    groups = {}
    primary = np.asarray([r["arms"][PRIMARY]["tally"]["first"] for r in rows])
    current = np.asarray([r["arms"][PRIMARY]["early"] for r in rows])
    early_size = sum(row["early_tasks"] for row in rows)
    families = defaultdict(lambda: [0, 0, 0])
    for arm in method["arms"]:
        arc = [r["arms"][arm] for r in rows]
        first = np.asarray([r["tally"]["first"] for r in arc])
        early = np.asarray([r["early"] for r in arc])

        def effect(diff, denom):
            return ci(100. * diff[index].sum(axis=1) / denom, 100. * diff.sum() / denom)

        groups[arm] = {"primary_difference": effect(primary - first, STEPS * len(rows)),
                       "primary_early_difference": effect(current - early, early_size),
                       "early": int(early.sum())}
        if arm not in CONTROLS:
            cell = groups[arm]
            cell["counts"] = np.asarray([q["counts"] for q in arc]).sum(axis=0).tolist()
            cell["peak"] = max(q["peak"] for q in arc)
            if "physical" in arc[0]:
                value = [q["physical"] for q in arc]
                cell["physical"] = {k: sum(q[k] for q in value) for k in ("votes", "observations", "cold")}
                cell["physical"]["peak"] = max(q["peak"] for q in value)
                cell["physical"]["bill"] = np.asarray([q["bill"] for q in value]).sum(axis=0).tolist()
    for r in rows:
        before, after = r["arms"][REFERENCE], r["arms"][PRIMARY]
        for key, a, b in zip(before["keys"][:-1], before["probes"][:-1], after["probes"][:-1], strict=True):
            stack = families[key.split(":")[0]]
            stack[0] += a
            stack[1] += b
            stack[2] += AUDIT_SIZE
    return {"arms": groups, "families": families, "early_tasks": early_size}


def audit(args):
    root = args.root
    method, draw, cfg = inputs(root, args.parent, args.physical, args.library)
    stage = method["stage"]
    captured = read(root / "capture.json")
    catalog = captured["physical"]
    if stage == "cuda":
        assert set(catalog) == {f"{s}-{a}-{p}.json.gz" for s in draw["seeds"] for a in method["arms"]
                                if a not in CONTROLS for p in (0, 1, "readback")}
        w = captured["workers"]
        assert len(w) == len({q["pid"] for q in w}) == 3
        assert all(q["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3} for q in w)
    else:
        assert not catalog and not captured["workers"]
    if stage != "development":
        dev, data, _ = inputs(args.development, args.parent, args.physical, args.library)
        assert dev["stage"] == "development" and set(data["seeds"]).isdisjoint(draw["seeds"])
        assert method["development"] == sha(args.development / "input.json")
        assert method["training"] == sha(args.development / "capture.json")
        fitted = fit_policy(training(args.development, data))
        assert fitted == cfg["receipt_fit"]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        work = [pool.submit(one, root, cfg, draw, seed, raw, stage, catalog, args.library is not None)
                for _, seed, raw in records(root, draw, stage)]
        checked = [x.result() for x in work]
    observed = sha(root / "input.json")
    if stage == "development":
        sums = np.asarray([h["matched"]["scorable"] for h in checked]).sum(axis=0)
        durable(args.out, {"input": observed, "histories": checked, "fit": fit_policy(training(root, draw)),
                           "states": sum(h["matched"]["states"] for h in checked), "scorable": sums.tolist()})
    else:
        assert all(set(h["arms"]) == set(method["arms"]) for h in checked)
        report(root, method, checked, args.out, arms=method["arms"], primary=PRIMARY, reference=REFERENCE)
        durable(args.mechanism, {"input": observed, "fit": cfg["receipt_fit"]} | mechanism(checked, method))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for option in ("parent", "physical", "out", "mechanism", "library", "development"):
        p.add_argument("--" + option, type=Path)
    p.add_argument("--jobs", type=int, default=8)
    audit(p.parse_args())
