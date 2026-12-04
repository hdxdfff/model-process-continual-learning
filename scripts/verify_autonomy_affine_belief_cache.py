"""Verify a three-entry short cache with independent score and retention reconstruction."""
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
from scripts.verify_autonomy_affine_contiguous_belief import reuse
from scripts.verify_autonomy_affine_panel_policy import decide, panel, policy, reconstruct_launch
from scripts.verify_autonomy_affine_retained_prior import SOURCES, check_run, paired
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay

KEYS = (*SOURCES, "calibration", "adjacent")
PRIMARY = "cache-launch:16"
MATCHED = ("cache-screened:16", "bridge-launch:16", "bridge-screened:16", "learned-launch:16",
           "screened-panel:16", "calibrated-screened:16", "panel-plan:16",
           "fixed-ordinary:16", "random:16")
FULL = ("fixed:20", "guard-risk:20")
SHARED_CACHE = {"bridge-launch:16", "bridge-screened:16", "cache-screened:16", PRIMARY}


class Mirror:
    def __init__(self, blend, confidence, horizon, attenuation):
        self.blend = blend
        self.confidence = confidence
        self.horizon = horizon
        self.attenuation = attenuation
        self.cells = {}
        self.older = 0

    def __call__(self, preceding, posterior, current, opening, known, epoch):
        if epoch == 10:
            self.cells = {}
            return opening, 0
        factors = []
        for role, (previous, part) in enumerate(zip(preceding, current, strict=True)):
            stored = self.cells.get(role)
            if stored is not None:
                old_id, old_age, old_clash = stored
                if old_id in known or epoch > old_age + self.horizon:
                    self.cells.pop(role)
                    stored = None
            if previous not in known:
                mixture = np.asarray([np.sum(posterior[STATES[:, role] == a]) for a in range(20)])
                maximum = float(mixture.max())
                if maximum >= self.confidence:
                    if stored is None or (
                        (old_id != previous or maximum > old_clash.max() + 1e-9)
                        and maximum >= old_clash.max() * self.attenuation ** (epoch - old_age - 1)
                    ):
                        stored = previous, epoch - 1, mixture
                        self.cells[role] = stored
            if stored is not None and stored[0] == part:
                delay = epoch - stored[1] - 1
                weight = self.blend * self.attenuation**delay
                ratios = 1. - weight + 20 * weight * stored[2]
                factors.append(np.take(ratios, STATES[:, role]))
                self.older += delay > 0
        assert len(self.cells) <= 3
        if not factors:
            return opening, 0
        updated = opening * np.prod(factors, axis=0)
        return updated / updated.sum(), len(factors)


def check(req):
    seed, source, inputs, values, table = req
    forms = DEV if values is None else HELD
    frames = fixture_forms(seed, forms)
    plain = {key: val for key, val in source.items() if key in (*MATCHED, *FULL) and key not in SHARED_CACHE}
    audit = check_run(seed, plain, inputs, inputs["calibration"]["chosen"], table, frames=frames) if plain else {}
    prior = inputs["prior"]["chosen"]
    mix = inputs["adjacent"]["chosen"]
    for tag, trial in source.items():
        if tag in plain:
            assert trial["bridge_reuses"] == trial["recent_reuses"] == 0
            continue
        if tag.endswith("screened:16"):
            mode, quota, fee, carry, gate, projection = policy("screened-panel:16", False, prior, {}, {})
            selector = decide
        else:
            mode, quota, gate, projection = "rescue", 16, prior["gate"], panel
            fee, carry = inputs["launch"]["chosen"]
            selector = partial(decide, launch=table)
        paths = partial(reuse, values=mix)
        if not tag.startswith("bridge-"):
            settings = values
            if settings is None:
                _, window, decay = tag.split(":")
                settings = int(window), float(decay)
            paths = tuple(Mirror(*mix, *settings) for _ in range(3))
        report = assay(seed, frames, forms, mode, fee, carry, quota, trial,
                       gate=gate, projection=projection, selector=selector, bridge=paths)
        count = paths[0].older if isinstance(paths, tuple) else 0
        report["total"]["recent_reuses"] = count
        assert report["total"]["bridge_reuses"] == trial["bridge_reuses"]
        assert report["total"]["recent_reuses"] == trial["recent_reuses"]
        assert report["phases"][10]["bridge_reuses"] == 0
        assert all(report["total"][m] == v for m, v in trial["scores"].items())
        audit[tag] = report
    return audit


def program(a):
    fit, held = [read(a.folder / name) for name in ("fit.json", "results.json")]
    inputs = {key: read(getattr(a, key)) for key in KEYS}
    hashes = {key + "_sha": digest(getattr(a, key)) for key in KEYS}
    assert all(fit[key] == held[key] == v for key, v in hashes.items())
    assert all(inputs["adjacent"][key + "_sha"] == hashes[key + "_sha"] for key in (*SOURCES, "calibration"))
    table = reconstruct_launch(inputs["launch"])
    assert table == fit["table"] == held["table"] == inputs["adjacent"]["table"]
    assert fit["fit_sha"] is None and held["fit_sha"] == digest(a.folder / "fit.json")
    development = {f"cache:{w}:{q}" for w, q in product((2, 3, 4), (.55, .80))}
    used = {n for data in inputs.values() for n in data["seeds"]}
    totals, rows = {}, {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for stage, data, size, values, arms in (
            ("fit", fit, 12, None, development | {"bridge-launch:16"}),
            ("test", held, 24, fit["chosen"], {PRIMARY, *MATCHED, *FULL}),
        ):
            seed_file = a.folder / (stage + "-seeds.txt")
            seeds = list(map(int, seed_file.read_text().split()))
            assert seeds == data["seeds"] and data["seed_sha"] == digest(seed_file)
            assert len(set(seeds)) == len(seeds) == size and not used.intersection(seeds)
            used.update(seeds)
            assert all(set(trial) == arms for trial in data["runs"])
            totals[stage], rows[stage] = {k: Counter() for k in arms}, []
            req = [(key, trail, inputs, values, table) for key, trail in zip(seeds, data["runs"], strict=True)]
            for index, outcome in enumerate(pool.map(check, req)):
                rows[stage].append(outcome)
                for tag, row in outcome.items():
                    totals[stage][tag].update(row["total"])
                    totals[stage][tag]["qualifying_histories"] += row["total"]["qualified"] >= 18
                print(stage, index, flush=True)
            assert all(totals[stage][k][m] == v for k, t in data["totals"].items() for m, v in t.items())
    def order(tag):
        _, d, v = tag.split(":")
        t = totals["fit"][tag]
        return t["qualified"] >= 216, t["first"], t["qualified"], -int(d), float(v)
    rank = max(map(order, development))
    assert [-rank[-2], rank[-1]] == fit["chosen"] == held["chosen"]
    current, trials = totals["test"], rows["test"]
    return {"chosen": fit["chosen"], "totals": current, "strongest": max(MATCHED, key=lambda k: current[k]["first"]),
            "matched_first": paired(trials, PRIMARY, MATCHED, "first", .2),
            "full_first": paired(trials, PRIMARY, FULL, "first", .2),
            "cache_first": paired(trials, PRIMARY, ("bridge-launch:16",), "first", .2),
            "cache_qualification": paired(trials, PRIMARY, ("bridge-launch:16",), "qualified", 5.),
            "worst_old_loss": {k: max(max(row[k]["losses"].values()) for row in trials) for k in current},
            "history": [{k: t[k]["total"] for k in current} for t in trials],
            "raw_sha": digest(a.folder / "results.json")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    for key in KEYS:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    save_json(a.out, program(a))


if __name__ == "__main__":
    main()
