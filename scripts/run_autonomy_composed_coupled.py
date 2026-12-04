"""Train and evaluate both legal certificate decisions using disjoint history batches."""

from argparse import ArgumentParser
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic
import os

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_coupled import (
    CANDIDATE, MODES, CoupledStream, choose_score, features, learned_score, rule_score, scores_for,
)
from scripts.autonomy_composed_feasible import MODES as EXACT_MODES, certified_value
from scripts.autonomy_composed_passage import MISS, POLICIES, PREVIOUS
from scripts.autonomy_composed_rank import example, make_world, stamp
from scripts.diagnose_autonomy_composed_feasible import scheduled
from scripts.run_autonomy_composed_calibrated import track
from scripts.run_autonomy_composed_passage import ARMS as KNOWN, FILES as HISTORY_FILES, PRICE, fork_period
from scripts.run_autonomy_composed_passage import stream as inherited
from scripts.run_autonomy_composed_posterior_qwen import BATCH, QWEN2, calls, capture, committed
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


RANGE = (4_266_120_000, 4_266_800_000)
N = 6
RATES = (0., .15, .40, .80)
MARGINS = (0., .35, .7)
PREVIOUS_AUDIT = "ba12816d18b9c74639df29bb0c9681a20b4449fbae37a5e77f18d1998b5827a0"
ARMS = (*KNOWN, *MODES)
FILES = (*HISTORY_FILES, "scripts/autonomy_composed_coupled.py", "scripts/run_autonomy_composed_coupled.py",
         "docs/autonomy-composed-coupled.md")
ARCHIVES = ("transfer", "feasible", "passage")


def stream(seed, arm, w, h, method, raw):
    if arm in MODES:
        return CoupledStream(seed, arm, w, h, method, raw)
    return inherited(seed, arm, w, h, method, raw)


def menu(origin):
    t = origin.t
    cards = [example(item) for item in origin.world["offer"][str(t)]]
    forecast = certified_value(origin.actor, cards, t, 0.)
    return features(origin.actor, cards, t, forecast)


def sampled_cases(seed, w, h, method, raw, site_key, detail=False):
    origins = scheduled(seed, site_key)
    engine = stream(seed, "exact-fixed", w, h, method, raw)
    result = []
    for t in range(STEPS):
        engine.begin()
        if t % PERIOD == CLOCK[0] and t // PERIOD in origins:
            first = engine.snapshot()
            inputs = menu(engine)
            options = []
            for option in range(4):
                branch = stream(seed, "exact-fixed", w, h, method, raw)
                branch.restore(first)
                assert branch.snapshot() == first and branch.ready
                start = branch.move(option)[0]
                stop = t - CLOCK[0] + CLOCK[1]
                for _ in range(t + 1, stop):
                    branch.begin()
                    start += branch.move()[0]
                branch.begin()
                assert branch.t == stop
                second = branch.snapshot()
                stage = {"first": option, "correct_before_second": start, "second_prefix": stamp(second),
                         "second": menu(branch).tolist(),
                         "results": [fork_period(branch, second, method, j, detail) for j in range(-1, 4)]}
                assert [r["paid"] for r in stage["results"]] == [0, 1, 1, 1, 1]
                if detail:
                    stage["records_before_second"] = branch.records
                options.append(stage)
            result.append({"clock": t, "prefix": stamp(first), "initial": inputs.tolist(), "rolls": options})
        engine.move()
    assert len(result) == len(origins) == 8
    return result


def collect(root, label):
    method, seal = committed(root)
    for s in method["seeds"]:
        w, h = make_world(s, seal, method["errors"][str(s)])
        raw = calls(root, s, PART) | calls(root, s, STEPS)
        cases = sampled_cases(s, w, h, {"price": PRICE, "target_weight": 0.},
                              raw, "joint-two-step-development")
        print("Completed lawfully sequenced development forks", label, s, flush=True)
        yield {"cohort": label, "seed": s, "cases": cases, "noise": method["errors"][str(s)]}


def targets(branch):
    return [branch["correct"], -branch["attained"][1] if branch["attained"] is not None else -MISS]


def fit_group(x, y):
    features = np.stack(x)
    outcome = np.stack(y)
    centered = features - features.mean(axis=1, keepdims=True)
    width = np.maximum(np.sqrt((centered**2).mean(axis=(0, 1))), 1e-7)
    basis = (centered / width).reshape(-1, features.shape[-1])
    values = (outcome - outcome.mean(axis=1, keepdims=True)).reshape(-1, 2)
    b = np.linalg.solve(basis.T @ basis + 22. * np.eye(basis.shape[-1]), basis.T @ values) / width[:, None]
    quality, feedback = np.round(b.T, 9).tolist()
    return {"quality": quality, "feedback": feedback}


def fit_second(rows):
    x, y = [], []
    for story in rows:
        for case in story["cases"]:
            for initial in case["rolls"]:
                x.append(initial["second"])
                y.append([targets(b) for b in initial["results"]])
    return fit_group(x, y)


def continuation(roll, second, rate, wait, margin):
    design = np.asarray(roll["second"])
    scores = rule_score(design, CLOCK[1], False) if second is None else learned_score(design, second, rate)
    return choose_score(scores, wait and second is not None, margin)


def realized(roll, action):
    arm = roll["results"][action + 1]
    return arm | {"correct": arm["correct"] + roll["correct_before_second"], "paid": 1 + arm["paid"]}


def first_fit(rows, rollin, rate, margin, wait, separate=False):
    steps, labels = [], []
    for story in rows:
        model = None if separate else rollin[story["cohort"]]
        for case in story["cases"]:
            evaluated = []
            for initial in case["rolls"]:
                second = continuation(initial, model, rate, wait, margin)
                evaluated.append(targets(realized(initial, second)))
            steps.append(case["initial"][1:])
            labels.append(evaluated)
    return fit_group(steps, labels)


def apart(rows, labels):
    return [r for r in rows if r["cohort"] not in labels]


def configure(rows, final_second, first_rollins, rate, margin, all_arms):
    cfg = {"rate": rate, "margin": margin, "second": final_second,
           "first_active": first_fit(rows, first_rollins, rate, margin, True)}
    if all_arms:
        cfg["first_paid"] = first_fit(rows, first_rollins, rate, margin, False)
        cfg["first_separate"] = first_fit(rows, {}, rate, margin, False, separate=True)
    return cfg


def evaluate_case(case, policy, recipe):
    fields = np.asarray(case["initial"])
    first_score = scores_for(fields, CLOCK[0], policy, recipe)
    first = choose_score(first_score, False, recipe["margin"])
    current = case["rolls"][first]
    score = scores_for(np.asarray(current["second"]), CLOCK[1], policy, recipe)
    second = choose_score(score, policy == CANDIDATE, recipe["margin"])
    return realized(current, second) | {"choices": [first, second]}


def totals(rows):
    return {"correct": sum(x["correct"] for x in rows), "miss_penalty": sum(-targets(x)[1] for x in rows),
            "attained": sum(x["attained"] is not None for x in rows), "paid": sum(x["paid"] for x in rows)}


def select(table):
    # Withheld cohort Z is absent from both fits. Each first-stage label in
    # another cohort is generated by the second-step policy fit outside that
    # cohort as well as outside Z.
    loo = {g: fit_second(apart(table, [g])) for g in ARCHIVES}
    units = {g: fit_second([r for r in table if r["cohort"] == g]) for g in ARCHIVES}
    recipes = []
    for rate in RATES:
        for margin in MARGINS:
            summary, combined = {}, []
            for g in ARCHIVES:
                left, right = [k for k in ARCHIVES if k != g]
                fitting = apart(table, [g])
                cfg = configure(fitting, loo[g], {left: units[right], right: units[left]}, rate, margin, False)
                held = [evaluate_case(c, CANDIDATE, cfg) for r in table if r["cohort"] == g for c in r["cases"]]
                summary[g] = totals(held)
                combined.extend(held)
            recipes.append({"rate": rate, "margin": margin, "held": summary, "total": totals(combined)})
    accuracy = max(x["total"]["correct"] for x in recipes)
    pool = [x for x in recipes if x["total"]["correct"] >= accuracy - len(table)]
    best = min(pool, key=lambda x: (x["total"]["miss_penalty"], -x["total"]["attained"],
                                    -x["total"]["correct"], x["total"]["paid"]))
    recipe = configure(table, fit_second(table), loo, best["rate"], best["margin"], True)
    reference = totals([evaluate_case(c, "two-menu-rule", recipe) for s in table for c in s["cases"]])
    return {"selected": best, "candidates": recipes, "recipe": recipe, "same_state_rule": reference,
            "development": {tag: [x["seed"] for x in table if x["cohort"] == tag] for tag in ARCHIVES}}


def prepare(root, parents):
    assert len(parents) == 3 and sha(parents[-1] / "main-audit.json") == PREVIOUS_AUDIT
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    previous, _ = committed(parents[-1])
    recordings = [entry for tag, path in zip(ARCHIVES, parents, strict=True) for entry in collect(path, tag)]
    assert len(recordings) == len({x["seed"] for x in recordings}) == 18
    fit = select(recordings)
    root.mkdir()
    store(root / "development.json", recordings)
    store(root / "fit.json", fit)
    seeds = SystemRandom().sample(range(*RANGE), N)
    assert not set(seeds).intersection(r["seed"] for r in recordings)
    new = {k: previous[k] for k in ("price", "target_weight", "rank_recipe", "fit", "rate", "margin")}
    new |= {"source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "protocol": "cross-fitted-two-certificate-policy-v1", "files": {f: sha(Path(f)) for f in FILES},
            "arms": list(ARMS), "seeds": seeds, "revision": QWEN2, "tasks": STEPS, "cycles": EPOCHS,
            "bootstrap": 551810, "max_batch": BATCH, "errors": {str(x): 16 * (i % 3) for i, x in enumerate(seeds)},
            "history": fit["development"], "coupled_recipe": fit["recipe"], "parent_audit": PREVIOUS_AUDIT}
    store(root / "method.json", new)
    store(root / "draw.json", {"nonce": token_hex(20)})
    (root / "draw.json").chmod(0o600)
    store(root / "input.json", {p: sha(root / p) for p in ("method.json", "draw.json", "fit.json", "development.json")})
    print("Frozen legal two-step recipe", fit["selected"], flush=True)


def half(root, s, w, h, method, stop):
    data = calls(root, s, PART)
    if stop == STEPS:
        data |= calls(root, s, STEPS)
        before = read(root / f"{s}-first.json")["arms"]
    whole = {}
    for arm in ARMS:
        actor = stream(s, arm, w, h, method, data)
        if stop == STEPS:
            start = before[arm]["checkpoint"]
            actor.restore(start)
            assert actor.snapshot() == start
        began = monotonic()
        track(actor, stop)
        seconds = round(monotonic() - began, 6)
        if stop == PART:
            row = {"checkpoint": actor.snapshot(), "records": actor.records,
                   "queries": actor.query_log, "calibration": actor.calibration_log}
            if arm in (*EXACT_MODES, *POLICIES, *PREVIOUS, *MODES):
                row["exact_forecasts"] = actor.exact_forecasts
            if arm in POLICIES:
                row["passage"] = actor.first_passage
            if arm in MODES:
                row["coupled"] = actor.coupled
        else:
            row = actor.finish() | {"restored": stamp(start)}
        whole[arm] = row | {"policy_seconds": seconds}
    return whole


def execute(root, stop):
    method, seal = committed(root)
    tag = "first" if stop == PART else "last"
    for s in method["seeds"]:
        output = root / f"{s}-{tag}.json"
        if output.exists():
            continue
        w, h = make_world(s, seal, method["errors"][str(s)])
        partial = output.with_suffix(".next")
        store(partial, {"pid": os.getpid(), "arms": half(root, s, w, h, method, stop)})
        partial.replace(output)
        print("Completed two-step physical history", s, stop, flush=True)


def branches(root):
    method, seal = committed(root)
    results = []
    for s in method["seeds"]:
        w, h = make_world(s, seal, method["errors"][str(s)])
        raw = calls(root, s, PART) | calls(root, s, STEPS)
        cases = sampled_cases(s, w, h, method, raw, "joint-two-step-new-paired", detail=True)
        results.append({"seed": s, "cases": cases})
        print("Completed fixed-checkpoint fresh two-menu treatment", s, flush=True)
    store(root / "paired.json", results)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "capture", "execute", "branches"))
    for item in ("root", "source", "model", "launcher"):
        p.add_argument("--" + item, type=Path)
    p.add_argument("--past", type=Path, action="append", default=[])
    p.add_argument("--site", type=Path, action="append", default=[])
    p.add_argument("--stop", type=int, choices=(PART, STEPS))
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a.root, a.past)
    elif a.mode == "capture":
        capture(a)
    elif a.mode == "execute":
        execute(a.root, a.stop)
    else:
        branches(a.root)
