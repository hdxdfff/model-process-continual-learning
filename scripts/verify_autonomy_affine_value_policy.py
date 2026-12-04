"""Recompute closed-loop value decisions, budget protection and paired audit deltas."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, HELD, OLD, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_belief_cache import KEYS, check as check_comparators
from scripts.verify_autonomy_affine_contiguous_belief import reuse
from scripts.verify_autonomy_affine_panel_policy import future, panel, projection, reconstruct_launch
from scripts.verify_autonomy_affine_recombined_factors import FEATURES
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay, next_action, packages

INPUTS = (*KEYS, "cache", "teacher")
PRIMARY = "value-launch:16"
MATCHED = ("bridge-launch:16", "bridge-screened:16", "cache-screened:16", "learned-launch:16",
           "screened-panel:16", "panel-plan:16", "fixed-ordinary:16", "random:16")
FULL = ("fixed:20", "guard-risk:20")
DEVELOPMENT = {"value:2.5", "value:4.0", "value:5.5", "value:7.0"}


def local_features(step, epoch, probability, forms, ports, memory, age, cert):
    gain = packages(probability, tuple(j for j in range(3) if j not in cert), forms)
    normalized = probability.astype(np.float32) @ FEATURES[forms]
    accuracy = float(normalized.reshape(30, 5).max(axis=1).mean())
    panel_chance = projection(probability, forms)[1]
    remaining_tasks = 23 - step - sum(step + 2 <= t for t in OLD)
    # 25 tasks, first proof at step and completion on the following task.
    assert remaining_tasks == sum(t not in OLD for t in range(step + 2, 25))
    marg = np.stack([np.bincount(STATES[:, j], weights=probability, minlength=20) for j in range(3)])
    certainty = marg.max(axis=1)
    values = {}
    for j, direct in gain.items():
        k = ports[j]
        other = np.delete(certainty, j)
        consistent = marg[j, ATOMS.index(memory[k])] if k in memory else .05
        data = np.array([1., int(step > 0), int(epoch >= 10), len(cert) / 2.,
                         direct * remaining_tasks, future(probability, forms, j) - panel_chance,
                         accuracy, panel_chance, certainty[j], other.min(), other.max(),
                         int(k in memory), age[k] / (epoch + 1), consistent])
        values[j] = data
    return values


def receipt_values(step, epoch, probability, forms, ports, memory, age, cert, coefficients):
    rows = local_features(step, epoch, probability, forms, ports, memory, age, cert)
    values = {}
    for j, data in rows.items():
        first, qualified = data @ coefficients
        values[j] = float(np.round(first + 3 * qualified, 9))
    return values


def select(step, epoch, probability, used, cap, mode, fee, weight, forms, ports, memory,
           written, age, cert, coefficients):
    if used == cap or epoch <= 2:
        return next_action(step, epoch, probability, used, cap, mode, fee, weight, forms,
                           ports, memory, written, age, cert)
    if step == 14:
        return None, "preserve"
    values = receipt_values(step, epoch, probability, forms, ports, memory, age, cert, coefficients)
    candidate = max(values, key=values.__getitem__)
    needed = cap - used
    after = (19 - epoch) * 2 + (step == 0)
    if needed > after:
        return candidate, "settle-global"
    if values[candidate] >= max(0., fee + 2 - 5 * needed / (1 + after)):
        return candidate, "learned-value"
    return None, "preserve"


def verify_learner(teacher, adjacent):
    settings = teacher["opening_reuse"]
    option = "bridge:" + ":".join(map(str, settings))
    assert teacher["seeds"] == adjacent["seeds"] and teacher["opening_reuse"] == adjacent["chosen"]
    assert teacher["local_reward_qualification_weight"] == 3.
    assert len(teacher["features"]) == 14
    rows = [r for run in teacher["samples"] for r in run]
    assert len(rows) == len(teacher["seeds"]) * 17 * 5
    assert all(option in run for run in adjacent["runs"])
    data = np.vstack([r["features"] for r in rows])
    answers = np.vstack([r["differences"] for r in rows])
    factor = float(teacher["regularization"])
    assert factor in (1., 10., 40.)
    observed = []
    for f in teacher["folds"]:
        reward = sum(u["regression"][0] + 3 * u["regression"][1] for u in f["trials"])
        observed.append((reward, -f["penalty"]))
    assert max(observed)[1] == -factor
    reg = np.diag([0.] + [factor**.5] * 13)
    trained, *_ = np.linalg.lstsq(np.vstack((data, reg)), np.vstack((answers, np.zeros((14, 2)))), rcond=None)
    assert np.allclose(trained, teacher["coefficients"], rtol=1e-9, atol=1e-9)


def replay(args):
    seed, trace, inputs, fixed, launch = args
    forms = DEV if fixed is None else HELD
    frames = fixture_forms(seed, forms)
    controls = {k: v for k, v in trace.items() if k in (*MATCHED, *FULL)}
    recorded = check_comparators((seed, controls, inputs, inputs["cache"]["chosen"], launch)) if controls else {}
    teacher = inputs["teacher"]
    selector = partial(select, coefficients=np.asarray(teacher["coefficients"]))
    bridge = partial(reuse, values=teacher["opening_reuse"])
    for k, row in trace.items():
        if k in controls:
            continue
        fee = float(k.split(":")[1]) if fixed is None else fixed
        audited = assay(seed, frames, forms, "joint-value", fee, 0., 16, row, gate=inputs["prior"]["chosen"]["gate"],
                        projection=panel, selector=selector, bridge=bridge)
        assert all(audited["total"][m] == v for m, v in row["scores"].items())
        assert audited["total"]["bridge_reuses"] == row["bridge_reuses"] and row["recent_reuses"] == 0
        recorded[k] = audited
    return recorded


def program(a):
    x, y = (read(a.folder / name) for name in ("fit.json", "results.json"))
    inputs = {k: read(getattr(a, k)) for k in INPUTS}
    hashes = {k + "_sha": digest(getattr(a, k)) for k in INPUTS}
    assert all(x[k] == y[k] == h for k, h in hashes.items())
    assert inputs["teacher"]["inputs_sha"] == inputs["cache"]["adjacent_sha"] == hashes["adjacent_sha"]
    verify_learner(inputs["teacher"], inputs["adjacent"])
    launch = reconstruct_launch(inputs["launch"])
    assert launch == x["table"] == y["table"] == inputs["adjacent"]["table"]
    assert x["fit_sha"] is None and y["fit_sha"] == digest(a.folder / "fit.json")
    seen = {n for d in inputs.values() for n in d["seeds"]}
    totals, histories = {}, {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name, data, number, setting, labels in (
            ("fit", x, 12, None, DEVELOPMENT),
            ("test", y, 24, x["chosen"], {PRIMARY, *MATCHED, *FULL}),
        ):
            s = a.folder / (name + "-seeds.txt")
            keys = list(map(int, s.read_text().split()))
            assert keys == data["seeds"] and digest(s) == data["seed_sha"]
            assert len(set(keys)) == len(keys) == number and not seen.intersection(keys)
            seen.update(keys)
            assert all(set(trace) == labels for trace in data["runs"])
            rep = [(s, r, inputs, setting, launch) for s, r in zip(keys, data["runs"], strict=True)]
            overall, details = {key: Counter() for key in labels}, []
            for index, verified in enumerate(pool.map(replay, rep)):
                for tag, trial in verified.items():
                    overall[tag].update(trial["total"])
                    overall[tag]["qualifying_histories"] += trial["total"]["qualified"] >= 18
                details.append(verified)
                print(name, index, flush=True)
            assert all(overall[tag][k] == v for tag, sums in data["totals"].items() for k, v in sums.items())
            totals[name], histories[name] = overall, details
    def rank(k):
        t = totals["fit"][k]
        return t["qualified"] >= 216, t["first"], t["qualified"], -float(k.split(":")[1])
    assert -max(map(rank, DEVELOPMENT))[-1] == x["chosen"] == y["chosen"]
    s, r = totals["test"], histories["test"]
    return {"frozen_price": x["chosen"], "totals": s,
            "strongest": max(MATCHED, key=lambda tag: s[tag]["first"]),
            "first_matched": paired(r, PRIMARY, MATCHED, "first", .2),
            "first_same_opening_type": paired(r, PRIMARY, ("bridge-launch:16",), "first", .2),
            "first_full": paired(r, PRIMARY, FULL, "first", .2),
            "worst_old_loss": {tag: max(max(run[tag]["losses"].values()) for run in r) for tag in s},
            "history": [{tag: entry[tag]["total"] for tag in s} for entry in r],
            "raw_sha": digest(a.folder / "results.json")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    for key in INPUTS:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    save_json(args.out, program(args))


if __name__ == "__main__":
    main()
