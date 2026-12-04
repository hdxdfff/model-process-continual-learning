"""Regrade cycle-level actions, real CUDA weights and one extra capacity event."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_policy import ACTIONS, HALF, choices, choose, encode, fit_policy
from scripts.autonomy_receipt_support_pressure import grade as grade_pressure
from scripts.autonomy_receipt_temperature import POWERS, effective_error
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, ZERO
from scripts.run_autonomy_late_numeric_long import check_physical, fields
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.run_autonomy_receipt_support import (
    CAP, CONDITIONED, CONTROLS, DECISION, FIELDS, FULL_ARM, HALF_ARM, LATE, MODES, PRIMARY, RECEIPT_HALF, STAGES,
    binding, closed, inputs, physical_part, records, scope, simulate, training,
)
from scripts.run_autonomy_receipt_temperature import WRITE
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_condition_before_projection import check_head, validate_rows
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_temperature import assess_bank, recompute, walk
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def supports(log, action, era):
    times = [era * PERIOD + t for t in LATE] if era in STAGES else []
    assert [q["clock"] for q in log] == times
    for i, q in enumerate(log):
        nodes, feasible, ratio, mass = q["work"]
        assert int(nodes) == nodes and nodes >= feasible >= 0 and np.isfinite(ratio) and 0. <= mass <= 1.
        assert 0. <= q["share"] <= 1. and len(q["origin"]) == 64
        assert q["available"] == (q["share"] > 0 and feasible > 0)
        assert q["selected"] == bool(action & (2 << i))
        assert q["used"] == (q["available"] and q["selected"])


def grade_dev(raw, draw, seed, world, truth, faults):
    sums = np.zeros((2, ACTIONS, 4), dtype=int)
    rows = raw["rows"]
    t0 = [era * PERIOD + DECISION for era in range(EPOCHS)]
    assert [q["clock"] for q in raw["anchors"]] == t0
    for item, plan in zip(raw["anchors"], raw["regimes"], strict=True):
        t = item["clock"]
        era = t // PERIOD
        lo, hi = era * PERIOD, (era + 1) * PERIOD
        legal = choices(era in STAGES)
        assert set(item["paths"]) == {str(k) for k in legal}
        assert item["paths"][str(HALF)]["rows"] == rows[t:hi]
        assert (item["features"], item["signal"]) == (plan["features"], plan["signal"])
        assert len(item["state"]) == 2 and all(len(q) == 64 for q in item["state"])
        panel = witness(draw, seed, era, world["tasks"][lo])
        for a in legal:
            leaf = item["paths"][str(a)]
            sequence = rows[:t] + leaf["rows"]
            assert len(sequence) == hi
            target, fee, count = None, 0, 0
            for c in range(lo, hi):
                q = sequence[c]
                fee += int(q[3] is not None) + int(q[4] is not None)
                if target is None and q[6] >= TARGET:
                    target = [c, fee]
                if c < t:
                    continue
                at = sequence[c - DELAY]
                assert q[0] == c and q[2] == independent_answer(world["tasks"][c], truth)
                assert q[3] == ((at[1] == at[2]) ^ (c - DELAY in faults))
                if c % PERIOD in CLOCK:
                    assert q[5] == independent_answer(world["offer"][str(c)][q[4]], truth)
                else:
                    assert q[4] is q[5] is None
                count += int(q[1] == q[2])
            assert target == leaf["target"]
            good = assess(panel, *check_head(leaf["head"]), truth)
            assert [count, CAP if target is None else target[1], good] == leaf["value"]
            supports(leaf["late"], a, era)
            assert leaf["actions"] == [0 if c % PERIOD in SCHEDULE else a % 2 for c in range(t, hi)
                                       if world["tasks"][c - DELAY]["date"] == era]
            sums[int(era in STAGES), a] += [*leaf["value"], 1]
    return sums.tolist()


def collect(raw, world, cfg, seed, arm):
    rows, bank = raw["rows"], {}
    codes = {e["clock"]: e for e in raw["receipts"]}
    votes = 0
    taken = np.zeros(ACTIONS, dtype=int)
    adopted = np.zeros(len(LATE), dtype=int)
    cost = np.zeros(3, dtype=int)
    for era, q in enumerate(raw["regimes"]):
        start = era * PERIOD
        t = start + DECISION
        eligible = era in STAGES
        assert q["clock"] == t and q["eligible"] is eligible and codes[t]["signal"] == q["signal"]
        x = encode(q["signal"], eligible, era / (EPOCHS - 1)).round(10)
        np.testing.assert_allclose(x, q["features"], atol=0, rtol=0)
        action, values = choose(MODES[arm], x, eligible, seed, t, cfg.get("period_fit", {"enabled": False}))
        assert q["action"] == action
        np.testing.assert_allclose(q["values"], values, atol=2e-9, rtol=0)
        yes = [w for w in raw["late"] if w["clock"] // PERIOD == era]
        supports(yes, action, era)
        if yes:
            adopted += [int(w["used"]) for w in yes]
        chunk = {k: [e for e in raw[k] if e["clock"] // PERIOD == era]
                 for k in ("events", "receipts", "first_writes")}
        n, _, bill, _, _ = walk(chunk, (start, start + PERIOD), rows, world, cfg, seed,
                                RECEIPT_HALF if action % 2 else CONDITIONED, bank)
        votes += n
        taken[action] += 1
        cost += bill.sum(axis=0)
    assert len(raw["regimes"]) == EPOCHS and len(raw["late"]) == len(STAGES) * len(LATE)
    assert raw["terminal"]["regime"] == raw["regimes"][-1]["action"]
    return bank, votes, taken, adopted, cost


def confirm_device(part, previous, rows, world, bank):
    tape = Trace(part)
    seed, arm, index = part["seed"], part["arm"], part["part"]
    if previous is None:
        assert tape.use("reset") is True
    else:
        assert tape.use("restore", name=f"{seed}-{arm}-{MID}") == previous["state"]["slots"]
        assert tape.use("audit") == previous["audit"]
    writes = {q["clock"]: q for q in part["events"] if "write" in q}
    starts = {q["clock"]: q for q in part["events"] if "prior_choice" in q}
    receipts = {q["clock"]: q for q in part["receipts"]}
    fits = iter(req for req, _ in part["rpcs"] if req["op"] == "fit")
    active = None
    for t in range(index * MID, (index + 1) * MID):
        era, offset = divmod(t, PERIOD)
        card = world["tasks"][t]
        if t in starts:
            active = scope(card)
            assert tape.use("start", scope=active) == ZERO
        if t in receipts:
            r = receipts[t]
            item = example(world["tasks"][t - DELAY])
            mask = item[4][(item[3] @ points.T - item[-1][:, None]).argmax(axis=0)] == r["answer"]
            power = POWERS[r["action"]]
            want = recompute(mass, mask, r["bit"], r["error"], power)
            changed = tape.use("observe", scope=active, **fields(item), answer=r["answer"], bit=r["bit"],
                               error=effective_error(r["error"], power), power=1., enable=True)
            np.testing.assert_allclose(changed["mass"], want, atol=2e-12, rtol=0.)
            mass = np.asarray(changed["mass"])
        if t in writes:
            record, req = writes[t], next(fits)
            r = tape.use("fit", support=req["support"], initial_mass=record["start_mass"])
            assert stamp(req["support"]) == record["support_sha"] and r["support"] == record["support"]
            assert r["max_error"] <= 2e-5
            points, mass = np.asarray(r["support"]), np.asarray(record["start_mass"])
        if rows[t][7] == "parameters":
            assert tape.use("vote", scope=scope(card), **fields(example(card))) == rows[t][1]
        if offset == PERIOD - 1:
            release = tape.use("commit", slot=era)
            assert release["slots"][era] == active and release["evicted"] is None
            assert release["support"] == points.tolist()
            np.testing.assert_allclose(release["mass"], mass, atol=2e-12, rtol=0.)
            reference = bank[active]
            assert reference[0].tolist() == release["support"]
            np.testing.assert_allclose(reference[1], mass, atol=2e-12, rtol=0.)
    assert next(fits, None) is None
    code = tape.use("audit")
    state = part["state"]
    assert code == part["audit"]
    check_physical({"slots": state["slots"], "published_hashes": state["published_hashes"],
                    "mass_hashes": {k: stamp(v) for k, v in state["published_mass"].items()}}, code)
    assert tape.use("save", name=f"{seed}-{arm}-{(index + 1) * MID}") == part["weights"]
    tape.complete()
    return tape.bill, tape.peak


def physical(root, cfg, draw, seed, arm, world, catalog, replay):
    def get(tag):
        file = root / f"{seed}-{arm}-{tag}.json.gz"
        assert catalog[file.name] == sha(file)
        return load_gzip(file)

    front, last, cold = map(get, (0, 1, "readback"))
    state = last["state"]
    raw = {key: front[key] + last[key] for key in FIELDS}
    raw |= {"mid": stamp(front["state"]), "terminal": state, "anchors": [], "milestones": state["milestones"],
            "closed": [state["released"][str(e)] for e in range(EPOCHS)]}
    for i, part in enumerate((front, last)):
        check_tensor_checkpoint(root, part)
        if replay:
            store = Trace(part)
            assert physical_part(cfg, draw, seed, arm, i, store, front if i else None) == part
            store.complete()
    checked = collect(raw, world, cfg, seed, arm)
    budgets = [confirm_device(r, before, raw["rows"], world, checked[0]) for r, before in ((front, None), (last, front))]
    n, bill, peak = check_readback(cold, last, draw, seed, arm, world)
    assert budgets[-1][0][7] + budgets[0][0][7] == int(checked[4].sum())
    measured = {"cold": n, "bill": np.asarray([bill, *(q[0] for q in budgets)]).sum(axis=0).tolist(),
                "peak": max(peak, *(q[1] for q in budgets))}
    return raw, checked, measured, last


def measure(draw, seed, world, truth, faults, cfg, raw, checked):
    bank, n, actions, adopted, cost = checked
    checks = validate_rows(draw, seed, raw, world, truth, faults, cfg, WRITE)
    assert checks["tally"]["parameters_routes"] == n
    saved = assess_bank(raw, bank, draw, seed, world, truth)
    assert saved["weight_updates"] == int(cost.sum()) == len(raw["receipts"])
    return {"tally": checks["tally"], "milestone": checks["milestone"], "late": checks["late"],
            "regimes": actions.tolist(), "adopted": adopted.tolist(), "receipt_modes": cost.tolist(),
            "peak": checks["peak"]} | saved


def history(root, cfg, draw, seed, raw, method, catalog, replay):
    world, truth, faults = binding(draw, seed)
    stage = method["stage"]
    if stage == "development":
        if replay:
            assert simulate(cfg, draw, seed, HALF_ARM, True) == raw
        grade = grade_dev(raw, draw, seed, world, truth, faults)
        state = collect(raw, world, cfg, seed, HALF_ARM)
        measure(draw, seed, world, truth, faults, cfg, raw, state)
        result = {"development": grade}
    else:
        result = {"arms": {}}
        arms = result["arms"]
        for arm, run in raw.items():
            if replay:
                assert run == (closed(cfg, draw, seed, arm) if arm in CONTROLS else simulate(cfg, draw, seed, arm))
            if arm in CONTROLS:
                stat, marks = tally(run["rows"], world, truth, faults)
                assert marks == run["milestones"]
                late = sum(r[1] == r[2] and world["tasks"][t]["date"] == t // PERIOD and t % PERIOD >= CLOCK[1]
                           for t, r in enumerate(run["rows"]))
                arms[arm] = {"tally": stat, "milestone": marks, "late": late}
            else:
                score = collect(run, world, cfg, seed, arm)
                arms[arm] = measure(draw, seed, world, truth, faults, cfg, run, score)
        if catalog:
            for arm in method["physical_arms"]:
                tape, score, cost, final = physical(root, cfg, draw, seed, arm, world, catalog, replay)
                arms[arm] = measure(draw, seed, world, truth, faults, cfg, tape, score) | {"physical": cost}
                main = PRIMARY if PRIMARY in method["physical_arms"] else HALF_ARM
                if arm == main:
                    path = root / f"{seed}-pressure.json.gz"
                    assert sha(path) == catalog[path.name]
                    result["pressure"] = grade_pressure(draw, seed, load_gzip(path), final)
            if PRIMARY not in arms:
                assert not cfg["period_fit"]["enabled"]
                arms[PRIMARY] = {k: v for k, v in arms[HALF_ARM].items() if k != "physical"} | {"alias": HALF_ARM}
        assert set(arms) == set(method["arms"])
    print("Regraded period decision and state", stage, seed, flush=True)
    return {"seed": seed, "error_count": len(faults), "cohort": stage} | result


def diagnostics(rows, method, fit):
    indexes = samples_by_history(rows, method["bootstrap"])
    totals = {arm: np.asarray([r["arms"][arm]["tally"]["first"] for r in rows]) for arm in method["arms"]}

    def contrast(v, denominator):
        return ci(v[indexes].sum(axis=1) * (100. / denominator), v.sum() * (100. / denominator))

    base, half = totals[FULL_ARM], totals[HALF_ARM]
    both, half_both = totals["full-both"], totals["half-both"]
    factorial = {"half": half - base, "late": both - base, "late_under_half": half_both - half,
                 "interaction": half_both - half - both + base}
    families = defaultdict(lambda: [0, 0, 0])
    ledger = {}
    for arm in MODES:
        if arm not in totals:
            continue
        q = [r["arms"][arm] for r in rows]
        ledger[arm] = {k: np.asarray([h[k] for h in q]).sum(axis=0).tolist()
                       for k in ("regimes", "adopted", "receipt_modes")}
        ledger[arm]["peak"] = max(h["peak"] for h in q)
        if "physical" in q[0]:
            v = [h["physical"] for h in q]
            ledger[arm]["physical"] = {"cold": sum(x["cold"] for x in v), "peak": max(x["peak"] for x in v),
                                      "bill": np.asarray([x["bill"] for x in v]).sum(axis=0).tolist()}
    for r in rows:
        ref, new = r["arms"][FULL_ARM], r["arms"][PRIMARY]
        for scope_key, a, b in zip(ref["keys"][:-1], ref["probes"][:-1], new["probes"][:-1], strict=True):
            bag = families[scope_key.rsplit(":", 1)[0]]
            bag[0] += a
            bag[1] += b
            bag[2] += AUDIT_SIZE
    meta = {"fit": fit, "factorial": {k: contrast(v, STEPS * len(rows)) for k, v in factorial.items()},
            "ledger": ledger, "families": dict(families)}
    if method["stage"] == "cuda":
        pressure = [r["pressure"] for r in rows]
        changes = {k: np.asarray([q["branches"][k]["after"] - q["branches"][k]["before"] for q in pressure])
                   for k in ("fifo", "predicted")}
        denom = len(rows) * EPOCHS * AUDIT_SIZE
        meta["pressure"] = {k: contrast(v, denom) for k, v in changes.items()}
        meta["pressure"]["comparison"] = contrast(changes["predicted"] - changes["fifo"], denom)
        meta["pressure"]["changed"] = sum(q["branches"]["fifo"]["lost"] != q["branches"]["predicted"]["lost"] for q in pressure)
    return meta


def audit(args):
    root = args.root
    method, draw, cfg = inputs(root, args.parent, args.prior, args.library)
    stage = method["stage"]
    captured = read(root / "capture.json")
    catalog = captured["physical"]
    if stage == "cuda":
        keys = {f"{s}-{a}-{p}.json.gz" for s in draw["seeds"] for a in method["physical_arms"] for p in (0, 1, "readback")}
        assert set(catalog) == keys | {f"{s}-pressure.json.gz" for s in draw["seeds"]}
        workers = captured["workers"]
        assert len(workers) == len({q["pid"] for q in workers}) == 3
        assert all(q["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3} for q in workers)
    else:
        assert not catalog and not captured["workers"]
    if stage != "development":
        dev, original, _ = inputs(args.development, args.parent, args.prior, args.library)
        assert dev["stage"] == "development" and set(draw["seeds"]).isdisjoint(original["seeds"])
        assert method["development"] == sha(args.development / "input.json")
        assert method["training"] == sha(args.development / "capture.json")
        assert fit_policy(training(args.development, original)) == cfg["period_fit"]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        work = [pool.submit(history, root, cfg, draw, s, raw, method, catalog, args.library is not None)
                for s, raw in records(root, draw, stage)]
        results = [f.result() for f in work]
    tag = sha(root / "input.json")
    if stage == "development":
        totals = np.asarray([q["development"] for q in results]).sum(axis=0).tolist()
        durable(args.out, {"input": tag, "history": results, "totals": totals, "fit": fit_policy(training(root, draw))})
    else:
        report(root, method, results, args.out, arms=method["arms"], primary=PRIMARY, reference=FULL_ARM)
        durable(args.mechanism, {"input": tag} | diagnostics(results, method, cfg["period_fit"]))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for name in ("parent", "prior", "library", "development", "out", "mechanism"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--jobs", type=int, default=6)
    audit(p.parse_args())
