"""Independently score each calibrated decision, parameter readout, and paired history."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, HELD, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_panel_policy import decide, panel, policy, reconstruct_launch
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay

SOURCES = ("prior", "control", "panel", "launch")
CANDIDATE = "calibrated-launch:16"
MATCHED = ("learned-launch:16", "calibrated-screened:16", "screened-panel:16",
           "panel-plan:16", "fixed-ordinary:16", "random:16")
FULL = ("guard-risk:20", "fixed:20")


def calibrated(ports, memory, written, epoch, settings):
    base, growth, overlap = settings
    role_mass = []
    for part in ports:
        clashes = {v for k, v in memory.items() if k != part and k // 4 == part // 4}
        residual = [overlap if atom in clashes else 1. for atom in ATOMS]
        total = sum(residual)
        hazard = min(.40, base + growth * max(0, epoch - 1 - written[part])) if part in memory else 1.
        weights = [hazard * w / total + (1 - hazard) * (atom == memory.get(part))
                   for w, atom in zip(residual, ATOMS, strict=True)]
        role_mass.append(np.take(weights, STATES[:, len(role_mass)]))
    weights = role_mass[0] * role_mass[1] * role_mass[2]
    return weights / weights.sum()


def check_run(seed, submitted, sources, settings, table, physical=False, frames=None):
    forms = DEV if settings is None else HELD
    if frames is None:
        frames = fixture_forms(seed, forms)
    ordinary = sources["prior"]["chosen"]
    rule = sources["control"]["parameters"]
    options = sources["panel"]["chosen"]
    checked = {}
    for label, raw in submitted.items():
        used = settings
        if settings is None:
            used = tuple(map(float, label.split(":")[1:]))
        if label.startswith("prior:") or label in (CANDIDATE, "learned-launch:16"):
            mode, quota, gate, project = "rescue", 16, ordinary["gate"], panel
            fee, carry = sources["launch"]["chosen"]
            selector = partial(decide, launch=table)
        else:
            tag = "screened-panel:16" if label == "calibrated-screened:16" else label
            mode, quota, fee, carry, gate, project = policy(tag, False, ordinary, rule, options)
            selector = decide
        prior = partial(calibrated, settings=used) if label.startswith(("calibrated-", "prior:")) else None
        row = assay(seed, frames, forms, mode, fee, carry, quota, raw, physical, gate, project, selector, prior)
        if not physical:
            assert all(row["total"][k] == v for k, v in raw["scores"].items())
        checked[label] = row
    return checked


def paired(rows, left, rivals, metric, points):
    keys = [left, *rivals]
    matrix = np.array([[row[k]["total"][metric] for k in keys] for row in rows])
    sample = np.random.default_rng(981268).integers(len(rows), size=(30000, len(rows)))
    totals = matrix.sum(axis=0)
    replicates = matrix[sample, :].sum(axis=1)
    intervals = (replicates[:, 0] - replicates[:, 1:].max(axis=1)) * points / len(rows)
    return {"delta_pp": float((totals[0] - max(totals[1:])) * points / len(rows)),
            "ci95_pp": np.quantile(intervals, [.025, .975]).tolist()}


def program(args):
    fit, held = [read(args.folder / name) for name in ("fit.json", "results.json")]
    sources = {k: read(getattr(args, k)) for k in SOURCES}
    hashes = {k + "_sha": digest(getattr(args, k)) for k in SOURCES}
    assert all(fit[k] == held[k] == v for k, v in hashes.items())
    assert all(sources["launch"][k] == hashes[k] for k in ("prior_sha", "control_sha", "panel_sha"))
    assert fit["fit_sha"] is None and held["fit_sha"] == digest(args.folder / "fit.json")
    table = reconstruct_launch(sources["launch"])
    assert table == fit["table"] == held["table"]
    exclude = {s for data in sources.values() for s in data["seeds"]}
    expected = set(product((.025, .10), (0., .015), (.25, 1.))) | {(.25, .015, 1.)}
    fit_labels = {"prior:" + ":".join(map(str, option)) for option in expected}
    totals, histories = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, data, size, params, labels in (
            ("fit", fit, 12, None, fit_labels), ("test", held, 24, fit["chosen"], {CANDIDATE, *MATCHED, *FULL}),
        ):
            filename = args.folder / f"{group}-seeds.txt"
            seeds = list(map(int, filename.read_text().split()))
            assert data["seed_sha"] == digest(filename) and len(set(seeds)) == len(seeds) == size
            assert seeds == data["seeds"] and not exclude.intersection(seeds)
            exclude.update(seeds)
            assert all(set(row) == labels for row in data["runs"])
            req = [(s, run, sources, params, table) for s, run in zip(seeds, data["runs"], strict=True)]
            audits = []
            aggregate = {tag: Counter() for tag in labels}
            for index, verdict in enumerate(pool.map(check_program_run, req)):
                audits.append(verdict)
                for tag, audit in verdict.items():
                    aggregate[tag].update(audit["total"])
                    aggregate[tag]["qualifying_histories"] += audit["total"]["qualified"] >= 18
                print(group, index, flush=True)
            assert all(aggregate[tag][k] == v for tag, scores in data["totals"].items() for k, v in scores.items())
            totals[group], histories[group] = aggregate, audits
    d = totals["fit"]
    def rank(label):
        option = tuple(map(float, label.split(":")[1:]))
        t = d[label]
        return (t["qualified"] >= 216, t["first"], t["qualified"], option == (.10, 0., 1.), option)
    assert list(rank(max(d, key=rank))[-1]) == fit["chosen"] == held["chosen"]
    rows = histories["test"]
    summary = totals["test"]
    return {"method": fit["chosen"], "totals": summary,
            "strongest": max(MATCHED, key=lambda tag: summary[tag]["first"]),
            "paired_first_matched": paired(rows, CANDIDATE, MATCHED, "first", .2),
            "paired_first_full": paired(rows, CANDIDATE, FULL, "first", .2),
            "paired_first_prior_only": paired(rows, CANDIDATE, ("learned-launch:16",), "first", .2),
            "paired_first_policy_only": paired(rows, CANDIDATE, ("calibrated-screened:16",), "first", .2),
            "paired_screened_prior": paired(rows, "calibrated-screened:16", ("screened-panel:16",), "first", .2),
            "paired_qualified_prior_only": paired(rows, CANDIDATE, ("learned-launch:16",), "qualified", 5.),
            "old_worst": {tag: max(max(r[tag]["losses"].values()) for r in rows) for tag in summary},
            "history": [{tag: r[tag]["total"] for tag in summary} for r in rows],
            "raw_sha": digest(args.folder / "results.json")}


def check_program_run(request):
    return check_run(*request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    for key in SOURCES:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    save_json(args.output, program(args))


if __name__ == "__main__":
    main()
