"""Fit exact first-passage decisions on prior legal forks and freeze fresh real histories."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic
import os

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_feasible import MODES, certified_value
from scripts.autonomy_composed_passage import (
    CANDIDATE, MISS, POLICIES, PREVIOUS, PassageStream, attributes, local_choice,
)
from scripts.autonomy_composed_rank import example, make_world, stamp
from scripts.run_autonomy_composed_calibrated import track
from scripts.run_autonomy_composed_feasible import ARMS as FEASIBLE_ARMS, FILES as FEASIBLE_FILES
from scripts.run_autonomy_composed_feasible import stream as existing
from scripts.run_autonomy_composed_posterior_qwen import BATCH, QWEN2, calls, capture, committed
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


RANGE = (4_258_170_000, 4_258_800_000)
HISTORIES = 6
RATES = (0., .15, .40, 1., 2.)
MARGINS = (0., .25, .6)
PRICE = (.010, .015)
PREVIOUS_AUDIT = "ebba21c7be7fe64333563f576d922eb3a58b0dc27c9388b616c337272fe0961f"
ARMS = (*FEASIBLE_ARMS, *PREVIOUS, *POLICIES)
FILES = (*FEASIBLE_FILES, "scripts/probe_autonomy_composed_feasible_menu.py",
         "scripts/probe_autonomy_composed_feasible_rank_policy.py", "docs/autonomy-composed-passage.md",
         "scripts/autonomy_composed_passage.py", "scripts/run_autonomy_composed_passage.py",
         "scripts/diagnose_autonomy_composed_passage.py")


def stream(seed, name, world, truth, method, raw):
    if name in (*PREVIOUS, *POLICIES):
        return PassageStream(seed, name, world, truth, method, raw)
    return existing(seed, name, world, truth, method, raw)


def fork_period(source, anchor, method, choice, detail=False):
    """Intervene at one menu; later choices follow the same fixed schedule."""
    foil = stream(source.seed, "exact-fixed", source.world, source.hidden, method, source.readouts)
    foil.restore(anchor)
    assert foil.snapshot() == anchor and anchor["ready"]
    start = foil.t
    era = start // PERIOD
    end = (era + 1) * PERIOD
    score = 0
    for t in range(start, end):
        if t != start:
            foil.begin()
        hit, _, _ = foil.move(choice if t == start else None)
        score += hit
    pay = [r for r in foil.records if r[4] is not None]
    assert pay[0][4] == choice and foil.t == end
    attained = foil.milestones[era]
    gain = {"correct": score, "total": end - start, "attained": attained, "paid": sum(r[4] >= 0 for r in pay),
            "remaining_fee": foil.cost - anchor["cost"], "old": foil.released[-1]}
    if detail:
        gain["records"] = foil.records
        gain["pending"] = sorted([t, r] for t, r in foil.replies.items())
    return gain


def study(seed, world, truth, readouts, filter_eras=None, detail=False):
    method = {"price": PRICE, "target_weight": 0.}
    origin = stream(seed, "exact-fixed", world, truth, method, readouts)
    samples = []
    for t in range(STEPS):
        origin.begin()
        era, clock = divmod(t, PERIOD)
        if clock in CLOCK and (filter_eras is None or era in filter_eras[clock]):
            anchor = origin.snapshot()
            menu = [example(x) for x in world["offer"][str(t)]]
            raw = certified_value(origin.actor, menu, t, 0.)
            inputs = attributes(origin.actor, menu, t, raw)
            outcomes = [fork_period(origin, anchor, method, option, detail) for option in range(-1, len(menu))]
            assert all(x["paid"] == outcomes[0]["paid"] + 1 for x in outcomes[1:])
            assert all(x["remaining_fee"] == outcomes[0]["remaining_fee"] + 1 for x in outcomes[1:])
            record = {"clock": t, "features": inputs.tolist(), "value": raw[1].tolist(),
                      "benefits": outcomes, "prefix": stamp(anchor)}
            samples.append(record)
        origin.move()
    return samples


def collect(root, label):
    method, secret = committed(root)
    for seed in method["seeds"]:
        world, truth = make_world(seed, secret, method["errors"][str(seed)])
        raw = calls(root, seed, PART) | calls(root, seed, STEPS)
        cases = study(seed, world, truth, raw)
        assert len(cases) == len(CLOCK) * EPOCHS
        print("All development period forks replayed", label, seed, flush=True)
        yield {"cohort": label, "seed": seed, "cases": cases}


def fit(table):
    """Learn two within-menu effects from completed development experiments."""
    quality, feedback = {}, {}
    for clock in CLOCK:
        rows = [r for s in table for r in s["cases"] if r["clock"] % PERIOD == clock]
        # The primary decision always buys the first certificate. The second
        # fit sees the legal wait alternative and pays the real miss penalty.
        start = int(clock == CLOCK[0])
        features = np.stack([row["features"][start:] for row in rows])
        raw_quality = np.asarray([[b["correct"] for b in row["benefits"][start:]] for row in rows], dtype=float)
        raw_cost = np.asarray([[-b["attained"][1] if b["attained"] else -MISS for b in row["benefits"][start:]]
                               for row in rows], dtype=float)
        center = features - features.mean(axis=1, keepdims=True)
        width = np.maximum(np.sqrt((center ** 2).mean(axis=(0, 1))), 1e-9)
        matrix = (center / width).reshape(-1, center.shape[-1])
        normal = matrix.T @ matrix + np.eye(matrix.shape[1]) * 9.
        targets = np.stack([(y - y.mean(axis=1, keepdims=True)).ravel()
                            for y in (raw_quality, raw_cost)], axis=1)
        own = np.linalg.solve(normal, matrix.T @ targets) / width[:, None]
        quality[str(clock)], feedback[str(clock)] = np.round(own.T, 9).tolist()
    return {"quality": quality, "feedback": feedback}


def choose(table, baseline):
    labels = tuple(dict.fromkeys(row["cohort"] for row in table))
    folds = {q: fit([row for row in table if row["cohort"] != q]) for q in labels}
    assert len(folds) == 2
    profiles = []
    for rate in RATES:
        for margin in MARGINS:
            scores = Counter()
            by_cohort = {l: Counter() for l in labels}
            for s in table:
                label = s["cohort"]
                for row in s["cases"]:
                    clock = row["clock"] % PERIOD
                    index, _ = local_choice(np.asarray(row["features"]), folds[label], clock, CANDIDATE,
                                            rate, margin)
                    win = row["benefits"][index + 1]
                    compare = row["benefits"][(row["clock"] // 2) % 4 + 1]
                    valid, control = win["attained"], compare["attained"]
                    val = {"correct": win["correct"], "attained": int(valid is not None), "paid": win["paid"],
                           "loss": valid[1] if valid else MISS, "skip": int(index < 0),
                           "matched": int(valid is not None and control is not None),
                           "delta_matched": valid[1] - control[1] if valid and control else 0}
                    scores.update(val)
                    by_cohort[label].update(val)
            profiles.append({"rate": rate, "margin": margin, "scores": dict(scores),
                             "folds": {k: dict(v) for k, v in by_cohort.items()}})
    max_first = max(p["scores"]["correct"] for p in profiles)
    # At most two correct answers per training history can be traded for fee
    # efficiency. This selects a development recipe, not the formal gate.
    admissible = [p for p in profiles if p["scores"]["correct"] >= max_first - 2 * len(table)]
    winner = min(admissible, key=lambda p: (p["scores"]["loss"], -p["scores"]["attained"],
                                            -p["scores"]["correct"], p["scores"]["paid"]))
    return {"rate": winner["rate"], "margin": winner["margin"], "selection": winner,
            "all_profiles": profiles, "fit": fit(table), "holdout_coefficients": folds,
            "rank_recipe": baseline["recipe"], "parents": {q: [s["seed"] for s in table if s["cohort"] == q]
                                                           for q in labels}}


def prepare(root, before, previous):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    assert sha(previous / "audit.json") == PREVIOUS_AUDIT
    table = [*collect(before, "before"), *collect(previous, "previous")]
    assert len({s["seed"] for s in table}) == len(table) == 12
    recipe = choose(table, read(previous / "rank-policy.json"))
    root.mkdir()
    store(root / "development.json", table)
    store(root / "fit.json", recipe)
    seeds = SystemRandom().sample(range(*RANGE), HISTORIES)
    assert not set(seeds).intersection(s["seed"] for s in table)
    m = {"source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
         "files": {f: sha(Path(f)) for f in FILES}, "seeds": seeds,
         "protocol": "closed-first-attainment-v1", "tasks": STEPS, "cycles": EPOCHS,
         "arms": list(ARMS), "revision": QWEN2, "max_batch": BATCH,
         "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}, "parents": recipe["parents"],
         "parent_audit": PREVIOUS_AUDIT, "rank_source": sha(previous / "rank-policy.json"),
         "bootstrap": 180944, "price": list(PRICE), "target_weight": 0.,
         **{k: recipe[k] for k in ("rate", "margin", "fit", "rank_recipe")}}
    store(root / "method.json", m)
    store(root / "draw.json", {"nonce": token_hex(20)})
    (root / "draw.json").chmod(0o600)
    store(root / "input.json",
          {f: sha(root / f) for f in ("fit.json", "method.json", "draw.json", "development.json")})
    print("Method locked on development histories", recipe["selection"], flush=True)


def half(root, seed, world, truth, method, until):
    raw = calls(root, seed, PART)
    if until == STEPS:
        raw |= calls(root, seed, STEPS)
        start = read(root / f"{seed}-first.json")["arms"]
    output = {}
    for arm in ARMS:
        engine = stream(seed, arm, world, truth, method, raw)
        if until == STEPS:
            checkpoint = start[arm]["checkpoint"]
            engine.restore(checkpoint)
            assert engine.snapshot() == checkpoint
        start_time = monotonic()
        track(engine, until)
        seconds = round(monotonic() - start_time, 6)
        if until == PART:
            value = {"checkpoint": engine.snapshot(), "records": engine.records,
                     "queries": engine.query_log, "calibration": engine.calibration_log}
            if arm in (*MODES, *PREVIOUS, *POLICIES):
                value["exact_forecasts"] = engine.exact_forecasts
            if arm in POLICIES:
                value["passage"] = engine.first_passage
        else:
            value = engine.finish() | {"restored": stamp(checkpoint)}
        output[arm] = value | {"policy_seconds": seconds}
    return output


def execute(root, until):
    m, secret = committed(root)
    phase = "first" if until == PART else "last"
    for seed in m["seeds"]:
        path = root / f"{seed}-{phase}.json"
        if path.exists():
            continue
        w, h = make_world(seed, secret, m["errors"][str(seed)])
        tmp = path.with_suffix(".next")
        store(tmp, {"pid": os.getpid(), "arms": half(root, seed, w, h, m, until)})
        tmp.replace(path)
        print("Real first-attainment policy complete", seed, until, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "capture", "execute"))
    for tag in ("root", "previous", "before", "source", "model", "launcher"):
        p.add_argument("--" + tag, type=Path)
    p.add_argument("--site", type=Path, action="append", default=[])
    p.add_argument("--stop", type=int, choices=(PART, STEPS))
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a.root, a.before, a.previous)
    elif a.mode == "capture":
        capture(a)
    else:
        execute(a.root, a.stop)
