"""Reconstruct lawful adjacent-phase inference from each trace and its frozen basis."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import DEV, HELD, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_panel_policy import decide, panel, policy, reconstruct_launch
from scripts.verify_autonomy_affine_retained_prior import SOURCES, check_run, paired
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay

PRIMARY = "bridge-launch:16"
MATCHED = ("bridge-screened:16", "learned-launch:16", "screened-panel:16", "calibrated-screened:16",
           "panel-plan:16", "fixed-ordinary:16", "random:16")
FULL = ("fixed:20", "guard-risk:20")


def reuse(last_ports, last_state, ports, state, retained, epoch, values):
    blend, minimum = values
    if not blend or epoch == 10:
        return state, 0
    eligible = set(ports).intersection(last_ports).difference(retained)
    factors = []
    count = 0
    for number, port in enumerate(ports):
        if port not in eligible:
            continue
        previous = last_ports.index(port)
        lump = np.array([last_state[STATES[:, previous] == a].sum() for a in range(20)])
        if lump.max() >= minimum:
            mixture = np.full(20, (1 - blend) / 20) + blend * lump
            factors.append(mixture[STATES[:, number]])
            count += 1
    if not factors:
        return state, 0
    weight = state * np.prod(factors, axis=0)
    return weight / weight.sum(), count


def replay(args):
    seed, raw, inputs, values, lookup = args
    forms = DEV if values is None else HELD
    frames = fixture_forms(seed, forms)
    baseline = {tag: row for tag, row in raw.items() if tag in (*MATCHED[1:], *FULL)}
    audited = check_run(seed, baseline, inputs, inputs["calibration"]["chosen"], lookup, frames=frames) if baseline else {}
    settings = inputs["prior"]["chosen"]
    for tag, row in raw.items():
        if tag in baseline:
            assert row["bridge_reuses"] == 0
            continue
        bridge = tuple(map(float, tag.split(":")[1:])) if values is None else values
        if tag == "bridge-screened:16":
            mode, quota, fee, weight, gate, output = policy("screened-panel:16", False, settings, {}, {})
            action = decide
        else:
            mode, quota, gate, output = "rescue", 16, settings["gate"], panel
            fee, weight = inputs["launch"]["chosen"]
            action = partial(decide, launch=lookup)
        audited[tag] = assay(seed, frames, forms, mode, fee, weight, quota, row, gate=gate,
                             projection=output, selector=action, bridge=partial(reuse, values=bridge))
        total = audited[tag]["total"]
        assert total["bridge_reuses"] == row["bridge_reuses"]
        assert audited[tag]["phases"][10]["bridge_reuses"] == 0
        assert all(total[k] == v for k, v in row["scores"].items())
    return audited


def program(args):
    fit, test = [read(args.folder / name) for name in ("fit.json", "results.json")]
    keys = (*SOURCES, "calibration")
    inputs = {key: read(getattr(args, key)) for key in keys}
    hashes = {key + "_sha": digest(getattr(args, key)) for key in keys}
    assert all(fit[k] == test[k] == v for k, v in hashes.items())
    assert all(inputs["calibration"][k + "_sha"] == hashes[k + "_sha"] for k in SOURCES)
    assert fit["fit_sha"] is None and test["fit_sha"] == digest(args.folder / "fit.json")
    learned = reconstruct_launch(inputs["launch"])
    assert learned == fit["table"] == test["table"]
    used = {s for data in inputs.values() for s in data["seeds"]}
    totals, histories = {}, {}
    choices = set(product((.35, .70, .95), (.40, .75))) | {(0., .40)}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, data, expected, values, arms in (
            ("fit", fit, 12, None, {"bridge:" + ":".join(map(str, opt)) for opt in choices}),
            ("test", test, 24, fit["chosen"], {PRIMARY, *MATCHED, *FULL}),
        ):
            name = args.folder / f"{group}-seeds.txt"
            seeds = list(map(int, name.read_text().split()))
            assert data["seeds"] == seeds and data["seed_sha"] == digest(name)
            assert len(set(seeds)) == len(seeds) == expected and not used.intersection(seeds)
            used.update(seeds)
            assert all(set(raw) == arms for raw in data["runs"])
            req = [(s, r, inputs, values, learned) for s, r in zip(seeds, data["runs"], strict=True)]
            scores = {tag: Counter() for tag in arms}
            audit = []
            for index, row in enumerate(pool.map(replay, req)):
                for tag, outcome in row.items():
                    scores[tag].update(outcome["total"])
                    scores[tag]["qualifying_histories"] += outcome["total"]["qualified"] >= 18
                audit.append(row)
                print(group, index, flush=True)
            assert all(scores[tag][k] == v for tag, see in data["totals"].items() for k, v in see.items())
            totals[group], histories[group] = scores, audit
    def rank(label):
        opt = tuple(map(float, label.split(":")[1:]))
        score = totals["fit"][label]
        return score["qualified"] >= 216, score["first"], score["qualified"], -opt[0], opt
    assert list(max(map(rank, totals["fit"]))[-1]) == fit["chosen"] == test["chosen"]
    rows, final = histories["test"], totals["test"]
    return {"chosen": fit["chosen"], "totals": final,
            "strongest": max(MATCHED, key=lambda k: final[k]["first"]),
            "paired_first_matched": paired(rows, PRIMARY, MATCHED, "first", .2),
            "paired_first_full": paired(rows, PRIMARY, FULL, "first", .2),
            "paired_bridge_launch": paired(rows, PRIMARY, ("learned-launch:16",), "first", .2),
            "paired_bridge_screened": paired(rows, "bridge-screened:16", ("screened-panel:16",), "first", .2),
            "paired_qualification": paired(rows, PRIMARY, ("learned-launch:16",), "qualified", 5.),
            "old_worst": {label: max(max(r[label]["losses"].values()) for r in rows) for label in final},
            "history": [{label: r[label]["total"] for label in final} for r in rows],
            "raw_sha": digest(args.folder / "results.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    for key in (*SOURCES, "calibration"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    save_json(args.output, program(args))


if __name__ == "__main__":
    main()
