"""Reuse bounded, locally inferred beliefs when a public component immediately recurs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_panel_launch import development_table
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD, STATES
from scripts.run_autonomy_affine_retention_value import make_controller, SOURCES
from scripts.run_autonomy_protected_affine_control import SIZE, fixture_forms, run_history
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

MIX = (.35, .70, .95)
MIN_CONFIDENCE = (.40, .75)
PRIMARY = "bridge-launch:16"
MATCHED = ("bridge-screened:16", "learned-launch:16", "screened-panel:16", "calibrated-screened:16",
           "panel-plan:16", "fixed-ordinary:16", "random:16")


class Contiguous:
    """Limit the bridge to three marginals from the last phase and drop it at cold restart."""

    def __init__(self, controller, mix, cutoff):
        self.controller = controller
        self.mix = mix
        self.cutoff = cutoff
        self.reuses = 0

    def __getattr__(self, key):
        return getattr(self.controller, key)

    @property
    def stored(self):
        return self.controller.stored

    @stored.setter
    def stored(self, values):
        self.controller.stored = values

    @property
    def p(self):
        return self.controller.p

    @p.setter
    def p(self, mass):
        self.controller.p = mass

    def begin(self, phase, ports, retained, written):
        core = self.controller
        carry = recurrent_marginals(core, phase, ports, retained, self.mix, self.cutoff)
        core.begin(phase, ports, retained, written)
        apply_recurrent_marginals(core, ports, carry, self.mix)
        self.reuses += len(carry)


def recurrent_marginals(core, phase, ports, retained, mix, cutoff):
    carry = {}
    if mix and phase and phase != 10:
        for role, part in enumerate(core.active):
            if part in ports and part not in retained:
                mass = np.bincount(STATES[:, role], weights=core.p, minlength=SIZE)
                if mass.max() >= cutoff:
                    carry[part] = mass
    return carry


def apply_recurrent_marginals(core, ports, carry, mix):
    for role, part in enumerate(ports):
        if part in carry:
            ratios = (1 - mix) + mix * SIZE * carry[part]
            core.p *= ratios[STATES[:, role]]
    if carry:
        core.p /= core.p.sum()


def worker(job):
    seed, sources, locked, launch = job
    forms = DEV if locked is None else HELD
    if locked is None:
        variants = [(f"bridge:{mix}:{cutoff}", "learned-launch:16", (mix, cutoff))
                    for mix, cutoff in product(MIX, MIN_CONFIDENCE)]
        variants += [("bridge:0.0:0.4", "learned-launch:16", (0., .40))]
    else:
        variants = [(PRIMARY, "learned-launch:16", locked), ("bridge-screened:16", "screened-panel:16", locked)]
        variants += [(tag, tag, None) for tag in (*MATCHED[1:], "fixed:20", "guard-risk:20")]
    frames = fixture_forms(seed, forms)
    results = {}
    for label, reference, configuration in variants:
        ctl = make_controller(reference, sources, forms, launch)
        if configuration is not None:
            ctl = Contiguous(ctl, *configuration)
        result = run_history(seed, forms, ctl.method, ctl.fee, ctl.carry, ctl.quota, frames, ctl)
        result["bridge_reuses"] = ctl.reuses if configuration is not None else 0
        results[label] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("seeds", type=Path)
    parser.add_argument("output", type=Path)
    for key in (*SOURCES, "fit"):
        parser.add_argument("--" + key, type=Path, required=key in SOURCES)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    sources = {key: read(getattr(args, key)) for key in SOURCES}
    signatures = {key + "_sha": digest(getattr(args, key)) for key in SOURCES}
    for key in SOURCES[:-1]:
        assert sources["calibration"][key + "_sha"] == signatures[key + "_sha"]
    fitting = args.stage == "fit"
    seeds = list(map(int, args.seeds.read_text().split()))
    assert len(set(seeds)) == len(seeds) == (12 if fitting else 24)
    excluded = {s for data in sources.values() for s in data["seeds"]}
    lock = None if fitting else read(args.fit)
    if lock is not None:
        assert all(lock[k] == v for k, v in signatures.items())
        excluded.update(lock["seeds"])
    assert not excluded.intersection(seeds)
    locked = None if fitting else lock["chosen"]
    launch = development_table(sources["launch"])
    library(DEV if fitting else HELD)
    totals, traces = {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(seed, sources, locked, launch) for seed in seeds]
        for index, row in enumerate(pool.map(worker, jobs)):
            traces.append(row)
            for label, raw in row.items():
                summary = totals.setdefault(label, Counter())
                summary.update(raw["scores"])
                summary["bridge_reuses"] += raw["bridge_reuses"]
                summary["qualifying_histories"] += raw["scores"]["qualified"] >= 18
            print(index, {k: (v["scores"]["first"], v["scores"]["qualified"]) for k, v in row.items()}, flush=True)
    if locked is None:
        def rank(tag):
            value = totals[tag]
            pair = tuple(map(float, tag.split(":")[1:]))
            return value["qualified"] >= 216, value["first"], value["qualified"], -pair[0], pair
        locked = list(rank(max(totals, key=rank))[-1])
    save_json(args.output, {"chosen": locked, "seeds": seeds, "seed_sha": digest(args.seeds),
                           "fit_sha": None if fitting else digest(args.fit), "table": launch,
                           "totals": totals, "runs": traces, **signatures})


if __name__ == "__main__":
    main()
