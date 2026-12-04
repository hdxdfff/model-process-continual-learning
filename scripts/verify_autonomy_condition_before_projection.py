"""Regrade lawful first-proof forks, new histories, and held-out forecast losses."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CAP, CLOCK, DELAY, PERIOD, TARGET, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import WIDTH
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_condition_before_projection import (
    ARMS, CHOOSE, CONTROLS, FIXED, FIXED_THRESHOLD, LEARNING, OPENING, PRIMARY, REFERENCE, ROOTS, WRITE,
    fit, inputs, pick, records, trace, utility,
)
from scripts.run_autonomy_hidden_rank_bank import STEPS, binding
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_covariance_calibration import audit_archive
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_rank_factor_posterior import validate_kernel
from scripts.verify_autonomy_verified_value_replay import ci, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def check_work(work, compact=False):
    n, kept, present, validity, active = work
    assert 0 <= kept <= n and n > 0 and 0. <= validity <= 1.
    assert 0 <= present <= kept and type(active) is bool and active == bool(present)
    if compact:
        assert present <= 384


def check_head(head):
    points, mass = map(np.asarray, head)
    assert points.shape == (WIDTH, 7) and np.isfinite(points).all()
    assert mass.shape == (WIDTH,) and (mass > 0).all()
    assert abs(mass.sum() - 1.) <= 2e-12
    return points, mass


def valid_proof(q):
    assert q["base"] in range(4) and q["chosen"] in range(4) and q["seen"] in range(6)
    values = np.asarray(q["values"])
    probs = np.asarray(q["laws"])
    assert values.shape == (2, 4) and np.isfinite(values).all() and (values >= 0.).all() and (values <= 1.).all()
    assert probs.shape == (2, 4, 6) and np.isfinite(probs).all() and (probs >= 0.).all()
    np.testing.assert_allclose(probs.sum(axis=-1), 1., atol=8e-11, rtol=0.)
    check_work(q["work"])
    return probs


def valid_write(q):
    assert type(q["eligible"]) is bool and type(q["used"]) is bool
    assert q["used"] == (q["eligible"] and q["work"][-1])
    assert 0. <= q["baseline_ess"] <= 384. + 1e-5 and 0. < q["rate"] < .5
    check_work(q["work"], True)
    return check_head(q["head"])


def validate_rows(draw, seed, raw, world, truth, faults, cfg, arm):
    rows = raw["rows"]
    tally_data, milestones = tally(rows, world, truth, faults)
    assert milestones == raw["milestones"] and raw["terminal"]["open_arm"] == arm
    starts = [q for q in raw["events"] if "early_open" in q]
    assert all(0 < q["early_open"]["mean_count"] and
               q["early_open"]["interim_bytes"] == 16 * q["early_open"]["mean_count"] for q in starts)
    counters = [raw["terminal"]["early"]["working_peak"], raw["terminal"]["covariance"]["calibration_peak"]]
    assert sum(counters) <= CAP
    assert [q["clock"] for q in raw["opens"]] == [q["clock"] + offset for q in starts for offset in range(CLOCK[0])]
    expected = [q["clock"] + CLOCK[0] for q in starts]
    assert [q["clock"] for q in raw["proofs"]] == [q["clock"] for q in raw["first_writes"]] == expected
    selector = cfg.get("opening_fit", {})
    opening = arm in (OPENING, FIXED) or arm == PRIMARY and selector["opening"]
    threshold = FIXED_THRESHOLD if arm in (CHOOSE, FIXED) else selector["threshold"] if arm == PRIMARY else None
    counts = np.zeros(6, dtype=int)
    loss = np.zeros((2, 2))
    use = []
    for q in raw["opens"]:
        t = q["clock"]
        p = np.asarray(q["laws"])
        assert p.shape == (2, 6) and (p >= 0.).all()
        np.testing.assert_allclose(p.sum(axis=1), 1., atol=8e-11, rtol=0.)
        check_work(q["work"])
        assert q["answers"] == p.argmax(axis=1).tolist()
        assert q["used"] is opening and rows[t][1] == q["answers"][opening]
        counts[:3] += (int(rows[t][1] == rows[t][2]), int(q["answers"][0] == rows[t][2]), int(q["answers"][1] == rows[t][2]))
        loss[0] -= np.log(p[:, rows[t][2]].clip(1e-6))
    writes = {e["clock"]: e for e in raw["events"] if "write" in e}
    for proof, write in zip(raw["proofs"], raw["first_writes"], strict=True):
        t = proof["clock"]
        p = valid_proof(proof)
        assert proof["threshold"] == threshold and proof["chosen"] == pick(proof, threshold)
        assert proof["chosen"] == rows[t][4] and proof["seen"] == rows[t][5]
        loss[1] -= np.log(p[:, proof["chosen"], proof["seen"]].clip(1e-6))
        valid_write(write)
        assert stamp(write["head"][0]) == writes[t]["prediction_sha"]
        assert write["head"][1] == writes[t]["initial_mass"]
        allowed = arm in (WRITE, FIXED) or arm == PRIMARY and write["baseline_ess"] < selector["ess"]
        assert write["eligible"] is allowed
        counts[3:] += (int(proof["chosen"] != proof["base"]), int(write["used"]), int(not write["work"][-1]))
        use.append(write["work"][:4])
    early = sum(row[1] == row[2] for t, row in enumerate(rows)
                if CLOCK[0] <= t % PERIOD < CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD)
    return {"tally": tally_data, "milestone": milestones, "opening": counts.tolist(), "loss": loss.round(10).tolist(),
            "event_count": [len(raw["opens"]), len(raw["proofs"])], "peak": sum(counters), "between": early,
            "support": np.asarray(use).sum(axis=0).round(9).tolist(),
            "late": sum(row[1] == row[2] for t, row in enumerate(rows)
                        if t % PERIOD >= CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD)}


def compare_forks(draw, seed, raw, world, truth, faults):
    assert [a["clock"] for a in raw["anchors"]] == [e * PERIOD + CLOCK[0] for e in ROOTS]
    gains = []
    for a in raw["anchors"]:
        t, b, e = a["clock"], a["clock"] // PERIOD * PERIOD, (a["clock"] // PERIOD + 1) * PERIOD
        prefix = raw["rows"][:t]
        assert a["cases"][a["base"]][0]["rows"] == raw["rows"][t:e] and len(a["state"]) == 64
        target = witness(draw, seed, t // PERIOD, world["tasks"][b])
        reference = a["cases"][a["base"]][0]
        both = a["cases"][pick(a, FIXED_THRESHOLD)]
        entries = [reference, a["cases"][a["base"]][1], both[0], both[1]]
        matrix = []
        for k, pair in enumerate(a["cases"]):
            for flag, leaf in enumerate(pair):
                q, w = leaf["proof"], leaf["write"]
                valid_proof(q)
                valid_write(w)
                assert q["base"] == a["base"] and q["values"] == a["values"]
                assert q["clock"] == w["clock"] == t and q["chosen"] == k and w["eligible"] == bool(flag)
                segment = leaf["rows"]
                assert len(segment) == e - t and segment[0][4] == k and segment[0][5] == q["seen"]
                seen = prefix + segment
                for j in range(t, e):
                    r = seen[j]
                    source = j - DELAY
                    bit = None if source < 0 else (seen[source][1] == seen[source][2]) ^ (source in faults)
                    assert r[0] == j and r[3] is bit and r[2] == independent_answer(world["tasks"][j], truth)
                    if j % PERIOD in CLOCK:
                        assert r[5] == independent_answer(world["offer"][str(j)][r[4]], truth)
                    else:
                        assert r[4] is r[5] is None
                pending = None
                charge = 0
                for i in range(b, e):
                    r = seen[i]
                    charge += int(r[3] is not None) + int(r[4] is not None)
                    if pending is None and r[6] >= TARGET:
                        pending = [i, charge]
                assert pending == leaf["milestone"]
                points, mass = check_head(leaf["final_head"])
                assert leaf["retained"] == assess(target, points, mass, truth)
            np.testing.assert_equal(pair[0]["proof"], pair[1]["proof"])
        for leaf in entries:
            early = sum(row[1] == row[2] for row in leaf["rows"] if row[0] < b + CLOCK[1])
            matrix.append([early, *utility(leaf)])
        gains.append(matrix)
    return np.asarray(gains).sum(axis=0).tolist()


def dev_one(cfg, draw, seed, raw, replay):
    if replay:
        assert trace(cfg, draw, seed, REFERENCE, True) == raw
    world, truth, faults = binding(draw, seed)
    check = validate_rows(draw, seed, raw, world, truth, faults, cfg, REFERENCE)
    curves = compare_forks(draw, seed, raw, world, truth, faults)
    print("Independently checked matched first-certificate interventions", seed, flush=True)
    return {"seed": seed, "cohort": "opening-development", "error_count": len(faults),
            "audit": check, "branches": curves}


def held_one(cfg, draw, seed, records, replay):
    assert set(records) == set(ARMS)
    world, truth, faults = binding(draw, seed)
    result = {}
    for arm, raw in records.items():
        if replay:
            expected = closed(cfg, draw, seed, arm) if arm in CONTROLS else trace(cfg, draw, seed, arm)
            assert expected == raw
        if arm in LEARNING:
            assert not raw["anchors"]
            result[arm] = validate_rows(draw, seed, raw, world, truth, faults, cfg, arm)
            result[arm] |= audit_archive(COMBINED, raw, draw, seed, world, truth, replay)
        else:
            stat, milestones = tally(raw["rows"], world, truth, faults)
            assert milestones == raw["milestones"]
            result[arm] = {"tally": stat, "milestone": milestones,
                           "late": sum(row[1] == row[2] for t, row in enumerate(raw["rows"])
                                       if t % PERIOD >= CLOCK[1] and world["tasks"][t]["date"] == t // PERIOD)}
    print("Independently checked opening controls over 500 tasks", seed, flush=True)
    return {"seed": seed, "cohort": "opening-held", "error_count": len(faults), "arms": result}


def report_mechanism(development, held, method, rules):
    seed = method["bootstrap"]
    sampled = samples_by_history(development, seed)
    data = np.asarray([row["branches"] for row in development])
    n = len(development) * len(ROOTS)
    causal = {}
    for i, name in enumerate((REFERENCE, WRITE, CHOOSE, FIXED)):
        diff = data[:, i, :2] - data[:, 0, :2]
        size = np.asarray([n * (CLOCK[1] - CLOCK[0]), n * (PERIOD - CLOCK[0])])
        effect = (100. * diff[sampled].sum(axis=1) / size).T
        causal[name] = {"total": data[:, i].sum(axis=0).tolist(),
                        "effect": [ci(v, w) for v, w in zip(effect, 100. * diff.sum(axis=0) / size, strict=True)]}
    sampled = samples_by_history(held, seed)
    rates, program = {}, {}
    families = defaultdict(lambda: [0, 0, 0])
    for arm in LEARNING:
        sub = [r["arms"][arm] for r in held]
        row = np.asarray([r["loss"] for r in sub])
        counts = np.asarray([r["event_count"] for r in sub])
        delta = (row[:, :, 1] - row[:, :, 0])
        sampled_delta = delta[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
        rates[arm] = [ci(d, e) for d, e in zip(sampled_delta.T, delta.sum(axis=0) / counts.sum(axis=0), strict=True)]
        v = np.asarray([r["tally"]["first"] - s["arms"][REFERENCE]["tally"]["first"] for r, s in zip(sub, held, strict=True)])
        program[arm] = {"first": ci(100. * v[sampled].sum(axis=1) / (STEPS * len(held)),
                                    100. * v.sum() / (STEPS * len(held))),
                        "opening": np.asarray([r["opening"] for r in sub]).sum(axis=0).tolist(),
                        "between": sum(r["between"] for r in sub),
                        "events": counts.sum(axis=0).tolist(),
                        "support": np.asarray([r["support"] for r in sub]).sum(axis=0).round(8).tolist(),
                        "peak": max(r["peak"] for r in sub)}
    for r in held:
        previous, current = (r["arms"][arm] for arm in (REFERENCE, PRIMARY))
        for key, a, b in zip(previous["keys"][:-1], previous["probes"][:-1], current["probes"][:-1], strict=True):
            total = families[key.split(":")[0]]
            total[0] += a
            total[1] += b
            total[2] += AUDIT_SIZE
    return {"fit": rules, "development": causal, "held": program, "log_loss_differences": rates, "families": families}


def audit(args):
    dev, a, cfg = inputs(args.development, args.parent, args.library)
    held, b, data = inputs(args.held, args.parent, args.library)
    assert dev["stage"] == "development" and held["stage"] == "held" and dev["files"] == held["files"]
    assert held["development"] == sha(args.development / "input.json") and held["observations"] == sha(
        args.development / "capture.json")
    assert set(a["seeds"]).isdisjoint(b["seeds"])
    if args.library is not None:
        validate_kernel(args.library)
    raw, independent = records(args.development, a, "development"), records(args.held, b, "held")
    learned = data["opening_fit"]
    assert learned == fit(raw)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        d = list(pool.map(dev_one, [cfg] * len(raw), [a] * len(raw), a["seeds"], raw,
                          [args.library is not None] * len(raw)))
        h = list(pool.map(held_one, [data] * len(independent), [b] * len(independent), b["seeds"], independent,
                          [args.library is not None] * len(independent)))
    report(args.held, held, h, args.out, arms=ARMS, primary=PRIMARY, reference=REFERENCE)
    durable(args.mechanism, {"input": sha(args.held / "input.json")} | report_mechanism(d, h, held, learned))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for option in ("development", "held", "parent", "out", "mechanism", "library"):
        p.add_argument("--" + option, type=Path)
    p.add_argument("--jobs", type=int, default=8)
    audit(p.parse_args())
