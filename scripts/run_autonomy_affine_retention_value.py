"""Fit an equal-capacity retention rule to legally observed requests and model reads."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.run_autonomy_affine_panel_launch import LearnedLaunch, development_table
from scripts.run_autonomy_affine_panel_policy import library, specifications
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD
from scripts.run_autonomy_affine_retained_prior import (
    CalibratedScreened, SOURCES as PRIOR_SOURCES,
)
from scripts.run_autonomy_protected_affine_control import (
    LEGACY, ProgramStore, fixture_forms, omission, run_history,
)
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

SOURCES = (*PRIOR_SOURCES, "calibration")
OPTIONS = ((0., 0., .0), (1., 0., .0), (.5, 0., .0), (1., .5, .0),
           (.5, .5, .0), (1., .5, .4), (.5, .5, .4), (0., .5, .4))
PRIMARY = "adaptive-retention:16"
MATCHED = ("learned-launch:16", "screened-panel:16", "calibrated-screened:16", "panel-plan:16",
           "fixed-ordinary:16", "random:16")


def retention(written, active, cycle, exposure, settings):
    frequency, freshness, balance = settings
    if settings == (0., 0., .0):
        return omission(written, active)
    role_sizes = Counter(part // 4 for part in written)

    def rank(part):
        seen = min(1., (exposure[part] + 1.) / (cycle + 4.))
        age = cycle - written[part]
        score = frequency * seen + freshness / (1 + age) - balance * role_sizes[part // 4] / 4
        return part in active, round(score, 12), written[part], part

    return min((key for key in written if key not in LEGACY), key=rank)


def make_controller(label, sources, forms, table):
    ordinary = sources["prior"]["chosen"]
    baseline = sources["control"]["parameters"]
    panels = sources["panel"]["chosen"]
    gate = ordinary["gate"]
    if label.startswith("retain:") or label in (PRIMARY, "learned-launch:16"):
        fee, carry = sources["launch"]["chosen"]
        return LearnedLaunch("rescue", 16, fee, carry, forms, gate, table)
    reference = "screened-panel:16" if label == "calibrated-screened:16" else label
    for tag, ctor, mode, quota, fee, carry, gate in specifications("test", baseline, ordinary, panels):
        if tag == reference:
            if label == "calibrated-screened:16":
                return CalibratedScreened(mode, quota, fee, carry, forms, gate, sources["calibration"]["chosen"])
            return ctor(mode, quota, fee, carry, forms, gate)
    raise ValueError(label)


def worker(request):
    seed, sources, frozen, table = request
    forms = DEV if frozen is None else HELD
    options = {"retain:" + ":".join(map(str, opt)): opt for opt in OPTIONS} if frozen is None else {
        PRIMARY: tuple(frozen), **dict.fromkeys((*MATCHED, "fixed:20", "guard-risk:20"))}
    frames = fixture_forms(seed, forms)
    results = {}
    for label, params in options.items():
        controller = make_controller(label, sources, forms, table)
        if params is None:
            store = ProgramStore()
        else:
            def choose(written, active):
                return retention(written, active, controller.cycle, controller.exposure, params)
            store = ProgramStore(choose)
        results[label] = run_history(
            seed, forms, controller.method, controller.fee, controller.carry, controller.quota,
            frames, controller, store,
        )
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
    fitting = args.stage == "fit"
    sources = {key: read(getattr(args, key)) for key in SOURCES}
    signatures = {key + "_sha": digest(getattr(args, key)) for key in SOURCES}
    assert all(sources["calibration"][key + "_sha"] == signatures[key + "_sha"] for key in PRIOR_SOURCES)
    seeds = list(map(int, args.seeds.read_text().split()))
    assert len(set(seeds)) == len(seeds) == (12 if fitting else 24)
    excluded = {s for data in sources.values() for s in data["seeds"]}
    frozen = None if fitting else read(args.fit)
    if frozen is not None:
        assert all(frozen[k] == v for k, v in signatures.items())
        excluded.update(frozen["seeds"])
    assert not excluded.intersection(seeds)
    chosen = None if fitting else frozen["chosen"]
    table = development_table(sources["launch"])
    library(DEV if fitting else HELD)
    totals, traces = {}, []
    jobs = [(seed, sources, chosen, table) for seed in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(worker, jobs)):
            traces.append(result)
            for label, trial in result.items():
                counts = totals.setdefault(label, Counter())
                counts.update(trial["scores"])
                counts["qualifying_histories"] += trial["scores"]["qualified"] >= 18
            print(index, {k: (v["scores"]["first"], v["scores"]["qualified"])
                          for k, v in result.items()}, flush=True)
    if chosen is None:
        def rank(label):
            score = totals[label]
            params = tuple(map(float, label.split(":")[1:]))
            return score["qualified"] >= 216, score["first"], score["qualified"], params == (0., 0., 0.), params
        chosen = list(rank(max(totals, key=rank))[-1])
    save_json(args.output, {"chosen": chosen, "seeds": seeds, "seed_sha": digest(args.seeds),
                           "table": table, "totals": totals, "runs": traces,
                           "fit_sha": None if fitting else digest(args.fit), **signatures})


if __name__ == "__main__":
    main()
