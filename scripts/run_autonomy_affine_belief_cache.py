"""Learn how long to preserve the same three transient component distributions."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_contiguous_belief import (
    Contiguous, MATCHED, apply_recurrent_marginals, make_controller,
)
from scripts.run_autonomy_affine_panel_launch import development_table
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD, STATES
from scripts.run_autonomy_affine_retention_value import SOURCES
from scripts.run_autonomy_protected_affine_control import SIZE, fixture_forms, run_history
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

DEPTHS = (2, 3, 4)
DECAY = (.55, .80)
PRIMARY = "cache-launch:16"
CONTROLS = ("cache-screened:16", "bridge-launch:16", *MATCHED, "fixed:20", "guard-risk:20")


class RecentBelief(Contiguous):
    def __init__(self, controller, mix, cutoff, window, decay):
        super().__init__(controller, mix, cutoff)
        self.window = window
        self.decay = decay
        self.records = {}
        self.delayed_reuses = 0

    def begin(self, phase, ports, retained, written):
        ctl = self.controller
        if phase and phase != 10:
            self.update_records(phase, retained)
        else:
            self.records.clear()
        ctl.begin(phase, ports, retained, written)
        for role, part in enumerate(ports):
            record = self.records.get(role)
            if record is None or record[0] != part:
                continue
            _, source, mass = record
            age = phase - source - 1
            apply_recurrent_marginals(ctl, ports, {part: mass}, self.mix * self.decay**age)
            self.reuses += 1
            self.delayed_reuses += age > 0

    def update_records(self, phase, retained):
        ctl = self.controller
        for role, key in enumerate(ctl.active):
            record = self.records.get(role)
            if record is not None and (record[0] in retained or phase - record[1] > self.window):
                del self.records[role]
                record = None
            if key in retained:
                continue
            mass = np.bincount(STATES[:, role], weights=ctl.p, minlength=SIZE)
            confidence = mass.max()
            if confidence < self.cutoff:
                continue
            if record is not None:
                old_key, source, previous = record
                age = phase - source - 1
                if key == old_key and confidence <= previous.max() + 1e-9:
                    continue
                if confidence < previous.max() * self.decay**age:
                    continue
            self.records[role] = (key, phase - 1, mass)


def worker(request):
    seed, inputs, values, table = request
    gate = inputs["adjacent"]["chosen"]
    forms = DEV if values is None else HELD
    if values is None:
        variants = [(f"cache:{window}:{d}", "learned-launch:16", (window, d))
                    for window, d in product(DEPTHS, DECAY)]
        variants.append(("bridge-launch:16", "learned-launch:16", None))
    else:
        variants = [(PRIMARY, "learned-launch:16", values), ("cache-screened:16", "screened-panel:16", values)]
        for tag in CONTROLS[1:]:
            basis = {"bridge-launch:16": "learned-launch:16", "bridge-screened:16": "screened-panel:16"}
            variants.append((tag, basis.get(tag, tag), None))
    data = fixture_forms(seed, forms)
    report = {}
    for tag, policy, recent in variants:
        actor = make_controller(policy, inputs, forms, table)
        if recent is not None:
            actor = RecentBelief(actor, *gate, *recent)
        elif tag.startswith("bridge-"):
            actor = Contiguous(actor, *gate)
        row = run_history(seed, forms, actor.method, actor.fee, actor.carry, actor.quota, data, actor)
        row.update(bridge_reuses=actor.reuses if isinstance(actor, Contiguous) else 0,
                   recent_reuses=actor.delayed_reuses if isinstance(actor, RecentBelief) else 0)
        report[tag] = row
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "test"))
    p.add_argument("seeds", type=Path)
    p.add_argument("output", type=Path)
    keys = (*SOURCES, "adjacent")
    for key in (*keys, "fit"):
        p.add_argument("--" + key, type=Path, required=key in keys)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    sources = {key: read(getattr(a, key)) for key in keys}
    hashes = {key + "_sha": digest(getattr(a, key)) for key in keys}
    assert all(sources["adjacent"][key + "_sha"] == hashes[key + "_sha"] for key in SOURCES)
    fitting = a.stage == "fit"
    fit = None if fitting else read(a.fit)
    if fit is not None:
        assert all(fit[key] == h for key, h in hashes.items())
    params = fit["chosen"] if fit is not None else None
    seeds = list(map(int, a.seeds.read_text().split()))
    seen = {s for d in sources.values() for s in d["seeds"]}
    if fit is not None:
        seen.update(fit["seeds"])
    assert len(set(seeds)) == len(seeds) == (12 if fitting else 24)
    assert not seen.intersection(seeds)
    table = development_table(sources["launch"])
    assert table == sources["adjacent"]["table"]
    library(DEV if fitting else HELD)
    traces, totals = [], {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        req = [(seed, sources, params, table) for seed in seeds]
        for index, row in enumerate(pool.map(worker, req)):
            traces.append(row)
            for tag, trial in row.items():
                score = totals.setdefault(tag, Counter())
                score.update(trial["scores"])
                score.update(bridge_reuses=trial["bridge_reuses"], recent_reuses=trial["recent_reuses"],
                             qualifying_histories=trial["scores"]["qualified"] >= 18)
            print(index, {k: (v["scores"]["first"], v["scores"]["qualified"]) for k, v in row.items()}, flush=True)
    if fitting:
        def rank(tag):
            _name, depth, decay = tag.split(":")
            row = totals[tag]
            return row["qualified"] >= 216, row["first"], row["qualified"], -int(depth), float(decay)
        optimum = max((tag for tag in totals if tag.startswith("cache:")), key=rank)
        _, depth, decay = optimum.split(":")
        params = int(depth), float(decay)
    save_json(a.output, {"chosen": params, "table": table, "runs": traces, "totals": totals,
                        "seeds": seeds, "seed_sha": digest(a.seeds),
                        "fit_sha": None if fitting else digest(a.fit), **hashes})


if __name__ == "__main__":
    main()
