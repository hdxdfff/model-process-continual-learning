"""Verify the frozen pacing decision, promotion fit and independent sample outcomes."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import DEV, HELD
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_contiguous_belief import reuse
from scripts.verify_autonomy_affine_panel_policy import panel, reconstruct_launch
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_affine_value_policy import (
    INPUTS, FULL, MATCHED, receipt_values, replay, select, verify_learner,
)
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay

PRIMARY = "paced-value:16"
COMPARABLE = ("value-launch:16", *MATCHED)


def paced(step, epoch, p, used, cap, mode, fee, weight, forms, ports, memory, written, age,
          certified, coefficients, pacing):
    recorded = (step, epoch, p, used, cap, mode, fee, weight, forms, ports, memory, written, age, certified)
    if step == 14 or epoch < 3 or used == cap:
        return select(*recorded, coefficients)
    width, lead = pacing
    middle = min(cap, 3 + round((epoch - 2) * (cap - 3) / 17) + lead)
    legal_future = 2 * (19 - epoch) + int(step == 0)
    if used < max(middle - width, cap - legal_future):
        rank = receipt_values(step, epoch, p, forms, ports, memory, age, certified, coefficients)
        return max(rank, key=rank.__getitem__), "pace-floor"
    if used >= middle + width:
        return None, "pace-ceiling"
    return select(*recorded, coefficients)


def check_one(args):
    seed, source, inputs, frozen, settings, table, developing = args
    labels = set(source)
    controls = {k: source[k] for k in labels if k in (*COMPARABLE, *FULL)}
    reports = replay((seed, controls, inputs, frozen, table)) if controls else {}
    forms = DEV if developing else HELD
    frames = fixture_forms(seed, forms)
    plane = inputs["teacher"]
    matrix = np.asarray(plane["coefficients"])
    influence = partial(reuse, values=plane["opening_reuse"])
    gate = inputs["prior"]["chosen"]["gate"]
    for tag in labels - controls.keys():
        trial = source[tag]
        selector = partial(select, coefficients=matrix)
        if tag != "value":
            k = settings if not developing else tuple(map(int, tag.split(":")[1:]))
            selector = partial(paced, coefficients=matrix, pacing=k)
        ref = assay(seed, frames, forms, "joint-value", frozen, 0., 16, trial, gate=gate, projection=panel,
                    selector=selector, bridge=influence)
        first = ref["phases"][:10]
        if developing:
            assert all(sum(i.get(m, 0) for i in first) == v for m, v in trial["first_half"].items())
        else:
            assert ref["total"]["bridge_reuses"] == trial["bridge_reuses"] and trial["recent_reuses"] == 0
        assert all(ref["total"][m] == v for m, v in trial["scores"].items())
        reports[tag] = ref
    return reports


def program(a):
    all_keys = (*INPUTS, "value", "pace")
    inputs = {k: read(getattr(a, k)) for k in all_keys}
    choice, hold = read(a.frozen), read(a.result)
    verify_learner(inputs["teacher"], inputs["adjacent"])
    table = reconstruct_launch(inputs["launch"])
    assert table == inputs["adjacent"]["table"]
    hashes = {k + "_sha": digest(getattr(a, k)) for k in all_keys}
    assert all(choice[h] == v for h, v in hashes.items())
    assert all(inputs["value"][k + "_sha"] == hashes[k + "_sha"] for k in INPUTS)
    dev = inputs["pace"]
    assert dev["sources"]["seeds"] == digest(a.dev_seeds)
    assert dev["sources"]["teacher"] == choice["teacher_sha"]
    assert dev["sources"]["price"] == choice["value_sha"] and dev["sources"]["ordinary"] == choice["prior_sha"]
    assert hold["choice"] == choice and hold["freeze_sha"] == digest(a.frozen)
    assert hold["seed_sha"] == digest(a.seeds)
    assert choice["price"] == inputs["value"]["chosen"]
    seeds = [int(s) for s in a.seeds.read_text().split()]
    development = [int(s) for s in a.dev_seeds.read_text().split()]
    assert dev["seeds"] == development and hold["seeds"] == seeds
    used = {s for k, data in inputs.items() if k != "pace" for s in data["seeds"]}
    assert len(seeds) == len(set(seeds)) == 24 and len(dev["seeds"]) == len(set(dev["seeds"])) == 12
    assert used.isdisjoint(dev["seeds"]) and used.union(dev["seeds"]).isdisjoint(seeds)
    results = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name, is_dev, data, keys, opts in (
            ("dev", True, dev, dev["seeds"], {"value", "pace:0:0", "pace:0:1",
                                            "pace:1:0", "pace:1:1", "pace:1:2", "pace:2:1"}),
            ("holdout", False, hold, seeds, {PRIMARY, *COMPARABLE, *FULL}),
        ):
            assert all(set(raw) == opts for raw in data["runs"])
            scored, trails = {k: Counter() for k in opts}, []
            reqs = [(s, raw, inputs, choice["price"], choice["pacing"], table, is_dev)
                    for s, raw in zip(keys, data["runs"], strict=True)]
            for index, found in enumerate(pool.map(check_one, reqs)):
                for tag, q in found.items():
                    scored[tag].update(q["total"])
                    scored[tag]["qualifying_histories"] += q["total"]["qualified"] >= 18
                trails.append(found)
                print(name, index, flush=True)
            assert all(scored[k][m] == v for k, r in data["totals"].items() for m, v in r.items())
            results[name] = scored, trails
    dev_score, _ = results["dev"]
    rank = lambda item: (item[1]["qualified"] >= 216, item[1]["first"], item[1]["qualified"], item[0])
    winner = max(((k, v) for k, v in dev_score.items() if k.startswith("pace:")), key=rank)[0]
    assert choice["pacing"] == list(map(int, winner.split(":")[1:]))
    scores, rows = results["holdout"]
    return {"pacing": choice["pacing"], "totals": scores,
            "best_same": max(COMPARABLE, key=lambda k: scores[k]["first"]),
            "paired_matched": paired(rows, PRIMARY, COMPARABLE, "first", .2),
            "paired_pacing": paired(rows, PRIMARY, ("value-launch:16",), "first", .2),
            "paired_qualify_pacing": paired(rows, PRIMARY, ("value-launch:16",), "qualified", 5.),
            "paired_full": paired(rows, PRIMARY, FULL, "first", .2),
            "old_worst": {k: max(max(r[k]["losses"].values()) for r in rows) for k in scores},
            "history": [{tag: row[tag]["total"] for tag in scores} for row in rows],
            "raw_sha": digest(a.result)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*INPUTS, "value", "pace", "dev-seeds", "seeds", "frozen", "result", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    save_json(args.output, program(args))


if __name__ == "__main__":
    main()
