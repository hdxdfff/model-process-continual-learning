"""Independently verify matched choices, physical replies and long-run results."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_composed_receipt_model import LEVELS, WEIGHT
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_protocol_candidate_transport import MAJOR, STARTS
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_covariance_calibration import CONTROLS
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, ZERO, binding
from scripts.run_autonomy_late_numeric_long import (
    ARMS, CHOICE, CONSENSUS, LATE, LEARNING, PRIMARY, REFERENCE, ROOTS, SCHEDULE, WRITE,
    fields, inputs, physical_part, trace,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import posterior_for


def choices(arm, rows, logged, writes, proposals):
    opening = {e["clock"] for e in writes if "early_open" in e}
    eligible = sorted(t + c for t in opening for c in CLOCK)
    assert [q["clock"] for q in logged] == eligible
    assert [q["clock"] for q in proposals] == ([t + CLOCK[1] for t in sorted(opening)] if arm in LATE else [])
    for x in proposals:
        attempted, feasible, kept, error = x["work"]
        assert x["source"] == "numeric" and x["ratio"] == (MAJOR if kept else 0.)
        assert attempted == 3 * STARTS and 0 <= kept <= feasible <= attempted and error >= 0.
    totals = np.zeros((len(CLOCK), 3), dtype=int)
    for x in logged:
        t, base, picked, current = (x[k] for k in ("clock", "base", "preferred", "chosen"))
        table = np.asarray(x["scores"])
        assert 0 <= base < 4 and table.shape == (2, 4) and np.isfinite(table).all()
        gain = np.min(table - table[:, base, None], axis=0)
        assert picked == (int(gain.argmax()) if gain.max() > 0. else base)
        assert rows[t][4] == current == (picked if arm in CONSENSUS else base)
        totals[CLOCK.index(t % PERIOD)] += (1, int(picked != base), int(current != base))
    return totals.tolist()


def check_branches(rows, cases, world, truth, faults):
    assert [q["clock"] for q in cases] == [e * PERIOD + CLOCK[1] for e in ROOTS]
    effects = np.zeros((len(LEARNING), 3), dtype=int)
    for case in cases:
        t = case["clock"]
        era = t // PERIOD
        begin, end = era * PERIOD, (era + 1) * PERIOD
        assert len(case["origin"]) == 64 and set(case["branches"]) == set(LEARNING)
        assert case["branches"][REFERENCE]["rows"] == rows[t:end]
        options = []
        for i, arm in enumerate(LEARNING):
            leaf = case["branches"][arm]
            segment = leaf["rows"]
            assert [v[0] for v in segment] == list(range(t, end))
            assert len(leaf["choices"]) == 1 and leaf["choices"][0]["clock"] == t
            assert len(leaf["transport"]) == int(arm in LATE)
            selected = leaf["choices"][0]
            options.append({k: selected[k] for k in ("base", "preferred", "scores")})
            assert segment[0][4] == (selected["preferred"] if arm in CONSENSUS else selected["base"])
            seen, crossing, correct = rows[:t] + segment, None, 0
            charge = 0
            for j in range(begin, end):
                row = seen[j]
                if j >= t:
                    source = j - DELAY
                    assert row[3] == ((seen[source][1] == seen[source][2]) ^ (source in faults))
                    assert row[2] == independent_answer(world["tasks"][j], truth)
                    if j == t:
                        assert row[5] == independent_answer(world["offer"][str(j)][row[4]], truth)
                    else:
                        assert row[4] is row[5] is None
                    correct += int(row[1] == row[2])
                charge += int(row[3] is not None) + int(row[4] is not None)
                if crossing is None and row[6] >= TARGET:
                    crossing = [j, charge]
            assert crossing == leaf["milestone"]
            effects[i] += (correct, crossing[1] if crossing else PERIOD + len(CLOCK), int(crossing is not None))
        assert all(w == options[0] for w in options)
    return effects.tolist()


def verify_rpc(record, previous, rows, world, prior, root):
    log = Trace(record)
    part = record["part"]
    seed, arm = record["seed"], record["arm"]
    start = part * MID
    if previous is None:
        assert log.use("reset") is True
        bank = {}
    else:
        assert log.use("restore", name=f"{seed}-{arm}-{MID}") == previous["state"]["slots"]
        assert log.use("audit") == previous["audit"]
        bank = {k: (np.asarray(v), np.asarray(previous["audit"]["mass"][k])) for k, v in previous["audit"]["readouts"].items()}
    writes = {q["clock"]: q for q in record["events"] if "write" in q}
    source = iter(q for q, _ in record["rpcs"] if q["op"] == "fit")
    assert set(writes) == {t for t in range(start, start + MID) if t % PERIOD in SCHEDULE}
    reads, observations = 0, 0
    for t in range(start, start + MID):
        phase, offset = divmod(t, PERIOD)
        if offset == 0:
            active = scope(world["tasks"][t])
            assert log.use("start", scope=active) == ZERO
            live = None
        if offset > CLOCK[0] and world["tasks"][t - DELAY]["date"] == phase:
            card = world["tasks"][t - DELAY]
            bit, answer, error = rows[t][3], rows[t - DELAY][1], float(prior[phase] @ LEVELS)
            got = log.use("observe", scope=active, **fields(example(card)), answer=answer, bit=bit,
                          error=error, power=1., enable=True)
            mass = posterior_for(card, live[0], answer, bit, live[1], error, 1.)[0]
            np.testing.assert_allclose(got["mass"], mass, atol=2e-12, rtol=0.)
            live = live[0], np.asarray(got["mass"])
            observations += 1
        if t in writes:
            request = next(source)
            table, mass = request["support"], request["initial_mass"]
            assert stamp(table) == writes[t]["support_sha"] and mass == writes[t]["initial_mass"]
            fit = log.use("fit", support=table, initial_mass=mass)
            assert stamp(fit["support"]) == writes[t]["prediction_sha"] and fit["max_error"] <= 2e-5
            np.testing.assert_allclose(fit["support"], table, atol=2e-5, rtol=0.)
            assert abs(sum(mass) - 1.) <= 2e-12 and min(mass) > 0
            live = np.asarray(fit["support"]), np.asarray(mass)
        card = world["tasks"][t]
        key = scope(card) if card["date"] >= 0 else None
        memory = bank.get(key, live if key == active else None)
        if memory is not None:
            item = example(card)
            vote = log.use("vote", scope=key, **fields(item))
            assert vote == int(score_set(*memory, item[3], item[-1], item[4])) == rows[t][1]
            assert rows[t][7] == "parameters"
            reads += 1
        else:
            assert rows[t][7] != "parameters"
        if offset == PERIOD - 1:
            seal = log.use("commit", slot=phase)
            assert seal["evicted"] is None and seal["slots"][phase] == active
            assert seal["support"] == live[0].tolist()
            np.testing.assert_allclose(seal["mass"], live[1], atol=2e-12, rtol=0.)
            bank[active] = live
    assert next(source, None) is None
    audit = log.use("audit")
    assert audit == record["audit"] and set(bank) == set(audit["mass"])
    for key, (points, mass) in bank.items():
        assert audit["readouts"][key] == points.tolist() and audit["erased"][key] == ZERO
        np.testing.assert_allclose(audit["mass"][key], mass, atol=2e-12, rtol=0.)
    assert log.use("save", name=f"{seed}-{arm}-{(part + 1) * MID}") == record["weights"]
    log.complete()
    check_tensor_checkpoint(root, record)
    return reads, observations, log.bill, log.peak


def check_readback(data, last, draw, seed, arm, world):
    audit = Trace(data)
    assert audit.use("restore", name=f"{seed}-{arm}-{STEPS}") == last["state"]["slots"]
    state = audit.use("audit")
    assert state == data["state"] == last["audit"]
    votes = []
    for era in range(EPOCHS):
        card = world["tasks"][era * PERIOD]
        key = scope(card)
        for question in witness(draw, seed, era, card)[:2]:
            item = example(question)
            vote = audit.use("vote", scope=key, **fields(item))
            assert vote == int(score_set(np.asarray(state["readouts"][key]), np.asarray(state["mass"][key]),
                                         item[3], item[-1], item[4]))
            votes.append(vote)
    assert votes == data["votes"]
    audit.complete()
    return len(votes), audit.bill, audit.peak


def hardware(root, cfg, draw, seed, arm, catalog, world, replay):
    name = f"{seed}-{arm}"
    paths = [root / f"{name}-{k}.json.gz" for k in (0, 1, "readback")]
    assert all(sha(p) == catalog[p.name] for p in paths)
    front, last, cold = map(load_gzip, paths)
    if replay:
        for i, record in enumerate((front, last)):
            worker = Trace(record)
            assert physical_part(cfg, draw, seed, arm, i, worker, front if i else None) == record
            worker.complete()
    joined = {k: front[k] + last[k] for k in ("rows", "events", "actions", "choices", "decisions", "transport")}
    state = last["state"]
    joined |= {"mid": stamp(front["state"]), "terminal": state,
               "closed": [state["released"][str(e)] for e in range(EPOCHS)],
               "milestones": state["milestones"], "branches": []}
    rates = np.asarray([WEIGHT.tolist(), *state["agent"]["receipt_model"]["trace"]])
    costs = [verify_rpc(record, prior, joined["rows"], world, rates, root) for record, prior in ((front, None), (last, front))]
    read_count, bill, peak = check_readback(cold, last, draw, seed, arm, world)
    return joined, {"votes": sum(x[0] for x in costs), "observations": sum(x[1] for x in costs),
                    "checkpoint_votes": read_count, "peak": max(peak, *(x[-1] for x in costs)),
                    "work": np.asarray([bill, *(c[2] for c in costs)]).sum(axis=0).tolist()}


def one(root, cfg, draw, item, catalog, replay):
    seed = item["seed"]
    world, truth, faults = binding(draw, seed)
    p = root / f"program-{seed}.json.gz"
    assert sha(p) == item["file"]
    records = load_gzip(p)
    assert set(records) == set(CONTROLS if catalog else ARMS)
    costs = {}
    if catalog:
        for arm in LEARNING:
            records[arm], costs[arm] = hardware(root, cfg, draw, seed, arm, catalog, world, replay)
    groups, causality = {}, None
    for arm, text in records.items():
        if replay and (not catalog or arm in CONTROLS):
            expected = (closed(cfg, draw, seed, arm) if arm in CONTROLS else
                        trace(cfg, draw, seed, arm, branches=arm == REFERENCE))
            assert text == expected
        rows = text["rows"]
        statistics, necessary = tally(rows, world, truth, faults)
        assert necessary == text["milestones"]
        result = {"tally": statistics, "milestone": necessary, "late": sum(
            row[1] == row[2] and card["date"] == row[0] // PERIOD and row[0] % PERIOD >= CLOCK[1]
            for row, card in zip(rows, world["tasks"], strict=True))}
        if arm in LEARNING:
            result |= audit_archive(COMBINED, text, draw, seed, world, truth, replay)
            result["choices"] = choices(arm, rows, text["choices"], text["events"], text["transport"])
            result["transport"] = len(text["transport"])
            if catalog:
                result["physical"] = costs[arm]
                assert costs[arm]["votes"] == statistics["parameters_routes"]
                assert costs[arm]["observations"] == result["weight_updates"]
            elif arm == REFERENCE:
                causality = check_branches(rows, text["branches"], world, truth, faults)
        groups[arm] = result
    print("Regraded full paired histories", "cuda" if catalog else "program", seed, flush=True)
    return {"seed": seed, "error_count": len(faults), "cohort": "cuda" if catalog else "program", "arms": groups,
            "causality": causality}


def summary(rows, method):
    resampled = samples_by_history(rows, method["bootstrap"])
    denominator = len(rows) * STEPS

    def effect(a, b):
        return ci(100. * (a - b)[resampled].sum(axis=1) / denominator, 100. * (a - b).sum() / denominator)

    hits = {arm: np.asarray([row["arms"][arm]["tally"]["first"] for row in rows]) for arm in ARMS}
    direct = {a + " / " + b: effect(hits[a], hits[b]) for a, b in
              ((WRITE, REFERENCE), (CHOICE, REFERENCE), (PRIMARY, WRITE), (PRIMARY, CHOICE), (PRIMARY, REFERENCE))}
    work = {a: np.asarray([r["arms"][a]["choices"] for r in rows]).sum(axis=0).tolist() for a in LEARNING}
    families = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        first, last = (r["arms"][a] for a in (REFERENCE, PRIMARY))
        for key, a, b in zip(first["keys"][:-1], first["probes"][:-1], last["probes"][:-1], strict=True):
            group = families[key.split(":")[0]]
            group[0] += a
            group[1] += b
            group[2] += AUDIT_SIZE
    branch = physical = None
    if method["cohort"] == "program":
        array = np.asarray([r["causality"] for r in rows])
        n = len(rows) * len(ROOTS) * (PERIOD - CLOCK[1])
        branch = {"total": array.sum(axis=0).tolist(), "changes": {}}
        for i in range(1, len(LEARNING)):
            diff = array[:, i, 0] - array[:, 0, 0]
            branch["changes"][LEARNING[i]] = ci(100. * diff[resampled].sum(axis=1) / n, 100. * diff.sum() / n)
    else:
        physical = {}
        for a in LEARNING:
            c = [r["arms"][a]["physical"] for r in rows]
            physical[a] = {k: sum(x[k] for x in c) for k in ("votes", "observations", "checkpoint_votes")} | {
                "peak": max(x["peak"] for x in c), "work": np.asarray([x["work"] for x in c]).sum(axis=0).tolist()}
    return {"paired": direct, "decisions": work, "families": families, "branches": branch, "physical": physical}


def verify(args):
    method, draw, cfg = inputs(args.root, args.parent, args.physical, args.library)
    body = read(args.root / "capture.json")
    assert body["input"] == sha(args.root / "input.json")
    assert [x["seed"] for x in body["program"]] == draw["seeds"]
    catalog = body["physical"]
    if method["cohort"] == "cuda":
        assert set(catalog) == {f"{s}-{a}-{p}.json.gz" for s in draw["seeds"] for a in LEARNING for p in (0, 1, "readback")}
        assert len(body["workers"]) == 3 and len({w["pid"] for w in body["workers"]}) == 3
        assert all(w["identity"] == {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3}
                   for w in body["workers"])
    else:
        assert not catalog and not body["workers"]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(one, args.root, cfg, draw, item, catalog, args.library is not None) for item in body["program"]]
        rows = [f.result() for f in tasks]
    report(args.root, method, rows, args.out, arms=ARMS, primary=PRIMARY, reference=REFERENCE)
    durable(args.mechanism, {"input": body["input"]} | summary(rows, method))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for option in ("parent", "physical", "out", "mechanism", "library"):
        p.add_argument("--" + option, type=Path)
    p.add_argument("--jobs", type=int, default=6)
    verify(p.parse_args())
