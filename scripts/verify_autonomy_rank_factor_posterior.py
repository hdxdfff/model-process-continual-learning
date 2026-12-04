"""Independently reconstruct receipt tapes and compare inferrable factor structure."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_joint_prior import pack_history, summary_source
from scripts.autonomy_composed_posterior import prior_observations
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, example, stamp
from scripts.autonomy_consolidation_timing import AUDIT_SIZE
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_rank_factor_posterior import (
    CALENDAR, COEFFICIENTS, JOINT_STEPS, LADDERS, MODES, OPEN_STEPS, REFITS, SOFT_FLOOR,
    STATE, TEMPERATURES, fit, library, pointer, seed_for, tape, use,
)
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_covariance_calibration import CONTROLS
from scripts.run_autonomy_hidden_rank_bank import STEPS, binding
from scripts.run_autonomy_physical_reserved_write import ARMS as PHYSICAL_MODES, inputs as physical_inputs
from scripts.run_autonomy_rank_factor_posterior import ORIGINAL, evaluate, inputs, physical_history
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


def simple_energy(data, state):
    scopes, starts, fields, ids, masks, exact, weak = data
    left = np.asarray(state[:15], dtype=np.int64).reshape(5, 3)
    right = np.asarray(state[15:30], dtype=np.int64).reshape(5, 3)
    latent = np.asarray(state[30:COEFFICIENTS], dtype=np.int64).reshape(3, 7)
    result = 0.
    for e, (i, j) in enumerate(scopes):
        weight = (left[i] * right[j]) @ latent
        perturbation = int(state[COEFFICIENTS + e])
        if perturbation:
            k, direction = divmod(perturbation - 1, 2)
            weight[k] += 6 * (2 * direction - 1)
        if not weight.any():
            weight[0] = 1
        missed = 0
        for index in range(starts[e], starts[e + 1]):
            row = max(range(6), key=lambda c: (int(fields[index, c] @ weight), -int(ids[index, c])))
            fired = int(masks[index]) & (1 << row)
            if exact[index]:
                result += np.log(1. - SOFT_FLOOR + SOFT_FLOOR / 6.) if fired else np.log(SOFT_FLOOR / 6.)
            else:
                missed += not fired
        result += weak[e, missed]
    return result


def validate_kernel(path):
    use(path.resolve())
    fields, ids, codes = prior_observations(19, "known-factor-likelihood-check-v1")
    model = {}
    for e in range(3):
        selected = [(j, (e, e, e, x, c, t)) for j, (x, t, c) in enumerate(zip(fields, ids, codes, strict=True))
                    if j % 3 == e]
        model[e] = summary_source([chr(65 + e), chr(75 + e)],
                                  [(q, np.arange(6) == j % 6 if j < 5 else q[4] <= j % 4, j < 5)
                                   for j, q in selected])
    data = tape(model)
    end, draws, work, opening = fit(data, 7895, 2304)
    rng = np.random.default_rng(6186)
    initial = rng.choice((-2, -1, 1, 2), size=(32, STATE)).astype(np.int8)
    initial[:, COEFFICIENTS:] = rng.integers(0, 15, size=(32, STATE - COEFFICIENTS))
    shifted, after, work2, warm = fit(data, 7895, 1728, initial)
    rows = np.concatenate((end, draws, initial, shifted, after))
    reference = [simple_energy(data, state) for state in rows]
    actual = [library(path.resolve()).rank_factor_score(len(data[0]), *(pointer(x) for x in data), pointer(state))
              for state in rows]
    np.testing.assert_allclose(reference, actual, atol=1e-10, rtol=0.)
    assert abs(simple_energy(data, initial[0]) - warm) < 1e-10
    assert np.isfinite(opening) and work[0][3] and work2[0][3]
    print("Native likelihood verified on", len(rows), "known coefficient states", flush=True)


def counters(event, rounds, era, active):
    recorded = event["work"]
    if isinstance(recorded, dict):
        # Paired budget protocols validate both complete ledgers in their audit hook.
        return np.asarray(recorded["counter"], dtype=np.int64)[:, :5].sum(axis=0)
    counter = np.asarray(recorded)
    assert counter.shape == (TEMPERATURES, 5) and (counter >= 0).all()
    assert (counter[:, 1] <= counter[:, 0]).all() and (counter[:, 3] <= counter[:, 2]).all()
    assert (counter[:, 0] <= LADDERS * rounds).all()
    assert counter[:, 2].sum() == (TEMPERATURES - 1) * LADDERS * rounds // 16
    assert (counter[:, 4] >= LADDERS * (era + active)).all()
    return counter.sum(axis=0).astype(np.int64)


def tape_trace(rows, world, seed, openings, refits, modes=MODES, audit_refit=None):
    # Call the optional paired-budget audit on openings as well as writes.
    trace = np.zeros(5, dtype=np.int64)
    posterior = []
    history = {}
    known = {}
    for t, row in enumerate(rows[:CALENDAR * PERIOD]):
        era, offset = divmod(t, PERIOD)
        if offset == 0:
            scope = world["tasks"][t]["selectors"]
            live = []
            if era >= 5:
                selected = openings[t]
                assert selected["history"] == stamp(pack_history(history))
                assert len(selected["prior_hash"]) == 64 and selected["seed"] == seed_for(seed, era, 1)
                matrix = np.asarray(selected["shape"])
                assert matrix.shape == (7, 7) and np.isfinite(matrix).all()
                # The two sides can round to adjacent values at a half unit.
                np.testing.assert_allclose(matrix, matrix.T, atol=1.1e-8, rtol=0.)
                assert np.linalg.eigvalsh(matrix).min() > -1e-6
                trace += counters(selected, OPEN_STEPS, era, 0)
                known[era] = bool(selected["disconnected"])
                if audit_refit is not None and "scalar" in selected:
                    audit_refit(t, scope, history, live, selected)
        if t >= DELAY and world["tasks"][t - DELAY]["date"] == era:
            old = example(world["tasks"][t - DELAY])
            mask = (old[4] == rows[t - DELAY][1]) == row[3]
            if mask.any() and not mask.all():
                live.append((old, mask, False))
        if offset in CLOCK:
            proof = example(world["offer"][str(t)][row[4]])
            live.append((proof, proof[4] == row[5], True))
        if era >= 5 and offset in REFITS:
            evaluation = refits[t]
            assert evaluation["samples"] == stamp(pack_history({era: summary_source(scope, live)}))
            assert len(evaluation["state"]) == 64 and evaluation["seed"] == seed_for(seed, t, 2)
            assert set(evaluation["support"]) == set(modes)
            if audit_refit is not None:
                audit_refit(t, scope, history, live, evaluation)
            for support, unique, ess, mass in evaluation["support"].values():
                assert 0 <= unique <= support and 0 <= ess <= unique + 1e-6 and 0 <= mass <= .65
                assert (support == 0) == (mass == 0)
            posterior.append([t, evaluation["support"]])
            trace += counters(evaluation, JOINT_STEPS, era, 1)
        if offset == PERIOD - 1:
            history[era] = summary_source(scope, live)
    assert set(openings) == {e * PERIOD for e in range(5, CALENDAR)}
    assert set(refits) == {e * PERIOD + re for e in range(5, CALENDAR) for re in REFITS}
    return trace.tolist(), posterior, known


def score_physical(root, physical, cfg, shadow, replay, study=ORIGINAL, audit_refit=None):
    previous, draw = physical_inputs(physical)
    assert shadow["input"] == sha(root / "input.json") and cfg["physical"] == sha(physical / "input.json")
    histories = shadow["histories"]
    assert [x["seed"] for x in histories] == draw["seeds"]
    meta = read(physical / "capture.json")["records"]
    all_work = np.zeros(5, dtype=np.int64)
    families = {}
    names = study.shadow
    for h in histories:
        seed = h["seed"]
        world, truth, faults = binding(draw, seed)
        assert h["error_count"] == len(faults) and set(h["arms"]) == set(PHYSICAL_MODES)
        if replay:
            reproduced = physical_history(physical, previous, draw, meta, seed, study)
            assert {k: v for k, v in reproduced.items() if k != "seconds"} == {
                k: v for k, v in h.items() if k != "seconds"}
        for arm, data in h["arms"].items():
            rows = []
            for half in (0, 1):
                p = physical / f"run-{seed}-{arm}-{half}.json.gz"
                assert sha(p) == meta[p.name]
                rows.extend(load_gzip(p)["rows"])
            tally(rows, world, truth, faults)
            assert stamp(rows) == data["actual"] and data["bytes"] == study.lanes * LADDERS * TEMPERATURES * STATE
            opens = {e["opening"]["clock"]: e["opening"] for e in data["traces"] if "opening" in e}
            fits = {e["refit"]["clock"]: e["refit"] for e in data["traces"] if "refit" in e}
            work, _, disconnected = tape_trace(rows, world, seed, opens, fits, study.modes, audit_refit)
            all_work += work
            expected = [t for t in range(5 * PERIOD, CALENDAR * PERIOD)
                        if world["tasks"][t]["date"] == t // PERIOD and t % PERIOD >= CLOCK[1]]
            assert [t for t, _, _ in data["rows"]] == expected
            for t, gold, forecast in data["rows"]:
                assert len(forecast) == len(names) and all(a in range(6) for a in forecast)
                assert forecast[:2] == [rows[t][1], rows[t][-1]] and gold == rows[t][2]
                if study.lanes > 1:
                    for i in range(study.lanes):
                        assert forecast[2 + i * 4] == forecast[4 + i * 4]
            families[seed, arm] = disconnected
    bootstrap = samples_by_history(histories, cfg["bootstrap"])
    results = {}
    windows = ("all", "after-second", "after-late", "disconnected")
    for arm in PHYSICAL_MODES:
        group = {}
        for name in windows:
            counts, hits = [], []
            for h in histories:
                rows = [(y, a) for t, y, a in h["arms"][arm]["rows"]
                        if name == "all" or name == "after-second" and t % PERIOD < REFITS[1]
                        or name == "after-late" and t % PERIOD >= REFITS[1]
                        or name == "disconnected" and families[h["seed"], arm][t // PERIOD]]
                counts.append(len(rows))
                hits.append([sum(y == a[k] for y, a in rows) for k in range(len(names))])
            hits = np.asarray(hits)
            total = sum(counts)
            count_draw = np.asarray(counts)[bootstrap].sum(axis=1)
            out = {}
            for i, route in enumerate(names):
                ref = 0
                delta = hits[:, i] - hits[:, ref]
                term = {"first": [int(hits[:, i].sum()), total]}
                # Disconnected cases can be absent from a sampled collection of histories.
                if total:
                    term["physical_effect"] = ci(100. * delta[bootstrap].sum(axis=1)[count_draw > 0] /
                                                 count_draw[count_draw > 0], 100. * delta.sum() / total)
                if (route.startswith("joint-factor") or route.split("/")[0] in study.modes[len(MODES):]) and total and "moment-matched/24" in names:
                    reference = names.index("moment-matched/" + route.rsplit("/", 1)[-1])
                    diff = hits[:, i] - hits[:, reference]
                    term["same_moment"] = ci(100. * diff[bootstrap].sum(axis=1)[count_draw > 0] /
                                             count_draw[count_draw > 0], 100. * diff.sum() / total)
                if route.split("/")[0] in study.modes[len(MODES):] and total and "joint-factor/24" in names:
                    reference = names.index("joint-factor/" + route.rsplit("/", 1)[-1])
                    diff = hits[:, i] - hits[:, reference]
                    term["sampled_joint"] = ci(100. * diff[bootstrap].sum(axis=1)[count_draw > 0] /
                                                count_draw[count_draw > 0], 100. * diff.sum() / total)
                out[route] = term
            group[name] = out
        results[arm] = group
    return {"input": shadow["input"], "cases": len(histories), "physical_firsts_checked": 2 * len(histories) * STEPS,
            "results": results, "work": all_work.tolist()}


def check_program(root, cfg, draw, capture, replay, study=ORIGINAL, audit_refit=None):
    seed = capture["seed"]
    file = root / f"run-{seed}.json.gz"
    assert sha(file) == capture["file"]
    original = load_gzip(file)
    assert set(original) == set(study.arms)
    world, truth, faults = binding(draw, seed)
    evidence = {}
    for arm in study.arms:
        value = original[arm]
        if replay:
            assert evaluate(cfg, draw, seed, arm, study) == value
        rows = value["rows"]
        totals, milestones = tally(rows, world, truth, faults)
        assert milestones == value["milestones"]
        late = sum(r[1] == r[2] and card["date"] == r[0] // PERIOD and r[0] % PERIOD >= CLOCK[1]
                   for r, card in zip(rows, world["tasks"], strict=True))
        cell = {"tally": totals, "milestone": milestones, "late": late}
        if arm not in CONTROLS:
            cell |= audit_archive(COMBINED, value, draw, seed, world, truth, replay)
            state = value["terminal"]["factor_posterior"]
            if arm in study.modes:
                assert state["bytes"] == study.lanes * LADDERS * TEMPERATURES * STATE
                assert np.asarray(state["chains"]).shape == (study.lanes * LADDERS * TEMPERATURES, STATE)
                opens = {e["factor_open"]["clock"]: e["factor_open"] for e in value["events"] if "factor_open" in e}
                writes = {e["clock"]: e for e in value["events"] if "ordinal_factor" in e}
                work, support, _ = tape_trace(rows, world, seed, opens,
                                                {t: e["ordinal_factor"] for t, e in writes.items()},
                                                study.modes, audit_refit)
                cell.update({"factor_work": work, "supports": support, "bytes_factor": state["bytes"],
                             "switched": sum(e["changed_write"] for e in writes.values())})
            else:
                assert state == {"chains": None, "bytes": 0}
        evidence[arm] = cell
    print("Verified held first answers, lawful state, and old parameters", seed, flush=True)
    return {"seed": seed, "cohort": "held-rank-factor", "error_count": len(faults), "arms": evidence}


def assess(root, physical, output, fixed, diagnostic, lib, jobs, study=ORIGINAL,
           audit_refit=None, additional_kernel=None):
    cfg, draw = inputs(root, physical, lib, study)
    replay = lib is not None
    if replay:
        validate_kernel(lib)
    if additional_kernel is not None:
        additional_kernel()
    durable(fixed, score_physical(root, physical, cfg, read(root / "shadow.json"), replay, study, audit_refit))
    capture = read(root / "capture.json")["history"]
    assert [m["seed"] for m in capture] == draw["seeds"]
    n = len(capture)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        observed = list(pool.map(check_program, [root] * n, [cfg] * n, [draw] * n, capture, [replay] * n,
                                 [study] * n, [audit_refit] * n))
    report(root, cfg, observed, output, arms=study.arms, primary=study.primary, reference=COMBINED)
    families = defaultdict(lambda: np.zeros(3, dtype=np.int32))
    for entry in observed:
        a, b = (entry["arms"][mode] for mode in (COMBINED, study.primary))
        for key, p, q in zip(a["keys"][:-1], a["probes"][:-1], b["probes"][:-1], strict=True):
            families[key.split(":")[0]] += (p, q, AUDIT_SIZE)
    work = {}
    for mode in study.modes:
        group = [h["arms"][mode] for h in observed]
        support = [stage[mode] for r in group for _, stage in r["supports"]]
        work[mode] = {"refits": len(support), "write_changes": sum(r["switched"] for r in group),
                      "sampler": np.sum([r["factor_work"] for r in group], axis=0).tolist(),
                      "zero_support": sum(s[0] == 0 for s in support),
                      "mean_distinct": round(float(np.mean([s[1] for s in support])), 8),
                      "mean_blend": round(float(np.mean([s[3] for s in support])), 8),
                      "private_bytes": max(r["bytes_factor"] + r["bytes"] for r in group)}
        if len(study.modes) > len(MODES) or study.lanes > 1:
            work[mode]["mean_effective"] = round(float(np.mean([s[2] for s in support])), 8)
    durable(diagnostic, {"input": sha(root / "input.json"), "rows": n * STEPS * len(study.arms), "work": work,
                         "old_families": {k: v.tolist() for k, v in families.items()}})


def main(study=ORIGINAL, audit_refit=None, additional_kernel=None):
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("physical", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fixed", type=Path, required=True)
    p.add_argument("--diagnostic", type=Path, required=True)
    p.add_argument("--library", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    assess(a.root, a.physical, a.out, a.fixed, a.diagnostic, a.library, a.jobs,
           study, audit_refit, additional_kernel)


if __name__ == "__main__":
    main()
