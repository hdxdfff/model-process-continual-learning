"""Test age-dependent retained-parameter priors without increasing the memory budget."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_panel_launch import LearnedLaunch, development_table
from scripts.run_autonomy_affine_panel_policy import PanelOutput, library, specifications
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD, STATES
from scripts.run_autonomy_protected_affine_control import ATOM_INDEX, SIZE, fixture_forms, run_history
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

DEFAULT = (.10, 0., 1.)
OPTIONS = (*product((.025, .10), (0., .015), (.25, 1.)), (.25, .015, 1.))
SOURCES = ("prior", "control", "panel", "launch")
CANDIDATE = "calibrated-launch:16"
BASELINES = ("learned-launch:16", "calibrated-screened:16", "screened-panel:16",
             "panel-plan:16", "fixed-ordinary:16", "random:16")


def prior_mass(active, stored, written, cycle, configuration):
    base, elapsed, collision = configuration
    marginals = np.ones((3, SIZE))
    for role, part in enumerate(active):
        row = marginals[role]
        for rival, atom in stored.items():
            if part != rival and part // 4 == rival // 4:
                row[ATOM_INDEX[atom]] = collision
        if part in stored:
            hazard = min(.40, base + elapsed * max(0, cycle - written[part] - 1))
            row *= hazard / row.sum()
            row[ATOM_INDEX[stored[part]]] += 1 - hazard
        else:
            row /= row.sum()
    joint = np.prod(marginals[np.arange(3)[:, None], STATES.T], axis=0)
    return joint / joint.sum()


class CalibratedLaunch(LearnedLaunch):
    def __init__(self, method, quota, fee, carry, forms, gate, table, configuration):
        super().__init__(method, quota, fee, carry, forms, gate, table)
        self.configuration = configuration

    def begin(self, cycle, active, stored, written):
        super().begin(cycle, active, stored, written)
        self.p = prior_mass(active, stored, written, cycle, self.configuration)


class CalibratedScreened(PanelOutput):
    def __init__(self, method, quota, fee, carry, forms, gate, configuration):
        super().__init__(method, quota, fee, carry, forms, gate)
        self.configuration = configuration

    def begin(self, cycle, active, stored, written):
        super().begin(cycle, active, stored, written)
        self.p = prior_mass(active, stored, written, cycle, self.configuration)


def specifications_for(sources, chosen, table):
    prior = sources["prior"]["chosen"]
    control = sources["control"]["parameters"]
    panel = sources["panel"]["chosen"]
    fee, carry = sources["launch"]["chosen"]
    gate = prior["gate"]
    launch = "rescue", 16, fee, carry, gate
    if chosen is None:
        for option in OPTIONS:
            label = "prior:" + ":".join(map(str, option))
            yield label, CalibratedLaunch, launch, (table, option)
        return
    yield CANDIDATE, CalibratedLaunch, launch, (table, chosen)
    yield "learned-launch:16", LearnedLaunch, launch, (table,)
    for label, ctor, mode, quota, fee, carry, gate in specifications("test", control, prior, panel):
        if label not in (*BASELINES, "guard-risk:20", "fixed:20"):
            continue
        yield label, ctor, (mode, quota, fee, carry, gate), ()
        if label == "screened-panel:16":
            yield "calibrated-screened:16", CalibratedScreened, (mode, quota, fee, carry, gate), (chosen,)


def worker(job):
    seed, sources, chosen, table = job
    forms = DEV if chosen is None else HELD
    frames = fixture_forms(seed, forms)
    results = {}
    for label, ctor, (mode, quota, fee, carry, gate), extra in specifications_for(sources, chosen, table):
        controller = ctor(mode, quota, fee, carry, forms, gate, *extra)
        results[label] = run_history(seed, forms, mode, fee, carry, quota, frames, controller)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "test"))
    parser.add_argument("seeds", type=Path)
    parser.add_argument("output", type=Path)
    for key in (*SOURCES, "fit"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    sources = {key: read(getattr(args, key)) for key in SOURCES}
    signatures = {key + "_sha": digest(getattr(args, key)) for key in SOURCES}
    for key in ("prior_sha", "control_sha", "panel_sha"):
        assert sources["launch"][key] == signatures[key]
    seeds = list(map(int, args.seeds.read_text().split()))
    fitting = args.stage == "fit"
    assert len(set(seeds)) == len(seeds) == (12 if fitting else 24)
    excluded = {s for data in sources.values() for s in data["seeds"]}
    frozen = None if fitting else read(args.fit)
    if frozen:
        assert all(frozen[k] == v for k, v in signatures.items())
        excluded.update(frozen["seeds"])
    assert not excluded.intersection(seeds)
    chosen = None if fitting else frozen["chosen"]
    table = development_table(sources["launch"])
    library(DEV if fitting else HELD)
    sums, traces = {}, []
    jobs = [(s, sources, chosen, table) for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(worker, jobs)):
            traces.append(result)
            for label, trial in result.items():
                counts = sums.setdefault(label, Counter())
                counts.update(trial["scores"])
                counts["qualifying_histories"] += trial["scores"]["qualified"] >= 18
            print(i, {label: (r["scores"]["first"], r["scores"]["qualified"])
                      for label, r in result.items()}, flush=True)
    if fitting:
        def rank(label):
            counts = sums[label]
            option = tuple(map(float, label.split(":")[1:]))
            return counts["qualified"] >= 216, counts["first"], counts["qualified"], option == DEFAULT, option
        chosen = list(map(float, max(sums, key=rank).split(":")[1:]))
    save_json(args.output, {"chosen": chosen, "seeds": seeds, "seed_sha": digest(args.seeds),
                           "table": table, "totals": sums, "runs": traces,
                           "fit_sha": None if fitting else digest(args.fit), **signatures})


if __name__ == "__main__":
    main()
