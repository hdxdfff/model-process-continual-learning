"""Generate paired responses under independent legal task continuations."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from random import Random, SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_acquisition import CLOCK, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_passage import PassageStream
from scripts.autonomy_composed_rank import canonical, make_world, stamp
from scripts.autonomy_hidden_table_live import table
from scripts.run_autonomy_composed_full_frontier import (
    CHOICES, CODE, REFERENCE, copy_at, readings, trace_segment,
)
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


TRAIN_GROUPS = 3
HISTORIES_PER_GROUP = 6
HEADS = 4
TRAIN_HEADS = 3
TAILS = 6
TRAIN_TAILS = 4
DEVELOPMENT_SEEDS = (4_289_000_000, 4_290_000_000)
CLOSED_SEEDS = (4_291_000_000, 4_292_000_000)
FRESH = 18
PROTOCOL = "repeated-legal-futures-certificate-learning-v1"
SOURCES = tuple(dict.fromkeys((
    *CODE,
    "docs/autonomy-composed-multisuffix.md",
    "scripts/run_autonomy_composed_multisuffix.py",
    "scripts/train_autonomy_composed_multisuffix.py",
    "scripts/verify_autonomy_composed_multisuffix.py",
    "scripts/train_autonomy_composed_full_policy.py",
    "scripts/verify_autonomy_composed_full_frontier.py",
    "scripts/verify_autonomy_composed_policy_and_suffix.py",
)))


def load_gzip(path):
    with gzip.open(path, "rt", encoding="ascii") as handle:
        return json.load(handle)


def save_gzip(path, obj):
    with path.open("xb") as target:
        with gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as handle:
            handle.write(canonical(obj))


def validate_commitment(root, sources=True):
    for name, digest in read(root / "input.json").items():
        assert sha(root / name) == digest, name
    plan = read(root / "plan.json")
    assert plan["protocol"] == PROTOCOL
    if sources:
        assert set(plan["files"]) == set(SOURCES)
        for name, digest in plan["files"].items():
            assert sha(Path(name)) == digest, name
    return plan


def source_version():
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES], text=True).strip()
    return check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def draw_history_keys(interval, count):
    return SystemRandom().sample(range(*interval), count)


def sample_span(tasks, seed, era, salt, channel, head, tail, first, stop):
    """Retain scopes, layouts, and DSL and replace only unreleased table rows."""
    rng = Random(f"legal-future-v1:{salt}:{channel}:{seed}:{era}:{head}:{tail}")
    result = tasks.copy()
    for t in range(first, stop):
        card = result[t]
        if card["date"] >= 0:
            result[t] = card | {"table": table(rng, card["table"]["schema"])}
    return result


def replace_tasks(world, tasks):
    return world | {"tasks": tasks}


def second_trials(active, world, all_tasks):
    assert active.ready and active.t % PERIOD == CLOCK[1]
    snapshot = active.snapshot()
    start = active.t
    era = start // PERIOD
    stop = (era + 1) * PERIOD
    suffix = []
    decision = None
    for tail, tasks in enumerate(all_tasks):
        worlds = replace_tasks(world, tasks)
        branches = []
        for choice in CHOICES:
            trial = copy_at(active, snapshot)
            trial.world = worlds
            panels = trace_segment(trial, stop, choice)
            assert len(trial.first_passage) == 1
            observed = trial.first_passage[0]
            if decision is None:
                decision = observed
            assert observed == decision and observed[0] == start
            branches.append({
                "choice": choice,
                "records": trial.records,
                "panels": panels,
                "attainment": trial.milestones[era],
            })
        suffix.append({"tail": tail, "branches": branches})
    return {
        "second_state": stamp(snapshot),
        "second_rule": decision[1],
        "second_features": decision[2],
        "suffix": suffix,
    }


def paired_period(origin, world, head_salt, tail_salt):
    assert origin.ready and origin.t % PERIOD == CLOCK[0]
    saved = origin.snapshot()
    seed = origin.seed
    first = origin.t
    era = first // PERIOD
    second = era * PERIOD + CLOCK[1]
    stop = (era + 1) * PERIOD
    design = []
    decision = None
    for head in range(HEADS):
        prefix = sample_span(world["tasks"], seed, era, head_salt, "prefix", head, -1,
                             first + 1, second + 1)
        future = [
            sample_span(prefix, seed, era, tail_salt, "suffix", head, tail, second + 1, stop)
            for tail in range(TAILS)
        ]
        routes = []
        for choice in CHOICES:
            trial = copy_at(origin, saved)
            trial.world = replace_tasks(world, prefix)
            panels = trace_segment(trial, second, choice)
            assert len(trial.first_passage) == 1
            observed = trial.first_passage[0]
            if decision is None:
                decision = observed
            assert observed == decision and observed[0] == first
            trial.begin()
            routes.append({
                "first_choice": choice,
                "records": trial.records,
                "panels": panels,
                **second_trials(trial, world, future),
            })
        design.append({"head": head, "routes": routes})
    return {
        "clock": first,
        "first_state": stamp(saved),
        "first_rule": decision[1],
        "first_features": decision[2],
        "heads": design,
    }


def simulate(seed, entry, draw, method):
    error = entry["errors"]
    world, truth = make_world(seed, draw["world"], error)
    baseline = PassageStream(seed, REFERENCE, world, truth, method,
                             readings(seed, error, draw["world"], None))
    cases = []
    for t in range(STEPS):
        baseline.begin()
        if t % PERIOD == CLOCK[0]:
            cases.append(paired_period(baseline, world, draw["heads"], draw["tails"]))
        baseline.move()
    assert len(cases) == EPOCHS
    return {
        "seed": seed,
        "cohort": f"training-{entry['group']}",
        "error_count": error,
        "layout": list(range(2, EPOCHS, 2)),
        "rule": baseline.finish(),
        "cases": cases,
    }


def prepare(root, parent):
    commit = source_version()
    prior = read(parent / "plan.json")
    verified = read(parent / "frontier-audit.json")
    assert verified["commitment"] == sha(parent / "input.json")
    for name, digest in read(parent / "input.json").items():
        assert sha(parent / name) == digest
    root.mkdir()
    seeds = draw_history_keys(DEVELOPMENT_SEEDS, TRAIN_GROUPS * HISTORIES_PER_GROUP)
    assert set(seeds).isdisjoint(prior["seeds"])
    plan = {
        "protocol": PROTOCOL,
        "freeze": commit,
        "files": {name: sha(Path(name)) for name in SOURCES},
        "parent": verified["commitment"],
        "method": prior["method"],
        "seeds": seeds,
        "assignment": {
            str(seed): {"group": i // HISTORIES_PER_GROUP, "errors": 16 * (i % 3)}
            for i, seed in enumerate(seeds)
        },
        "head_draws": HEADS,
        "tail_draws": TAILS,
        "fit_heads": list(range(TRAIN_HEADS)),
        "fit_tails": list(range(TRAIN_TAILS)),
        "hold_head": TRAIN_HEADS,
        "hold_tails": list(range(TRAIN_TAILS, TAILS)),
        "bootstrap": 36812035,
    }
    store(root / "plan.json", plan)
    store(root / "draw.json", {tag: token_hex(20) for tag in ("world", "heads", "tails")})
    (root / "draw.json").chmod(0o600)
    store(root / "input.json", {name: sha(root / name) for name in ("plan.json", "draw.json")})
    print("Sealed independent task continuations", sha(root / "input.json"), flush=True)


def run(root, shard, jobs):
    cfg = validate_commitment(root)
    draw = read(root / "draw.json")
    for i, seed in enumerate(cfg["seeds"]):
        if i % jobs != shard:
            continue
        started = monotonic()
        result = simulate(seed, cfg["assignment"][str(seed)], draw, cfg["method"])
        save_gzip(root / f"dev-{seed}.json.gz", result)
        print("Development history", seed, result["rule"]["scores"]["first"], len(result["cases"]),
              round(monotonic() - started, 3), flush=True)


if __name__ == "__main__":
    arg = ArgumentParser()
    arg.add_argument("mode", choices=("prepare", "run"))
    arg.add_argument("root", type=Path)
    arg.add_argument("--parent", type=Path)
    arg.add_argument("--jobs", type=int, default=1)
    arg.add_argument("--shard", type=int, default=0)
    cfg = arg.parse_args()
    if cfg.mode == "prepare":
        if cfg.parent is None:
            arg.error("prepare requires --parent")
        prepare(cfg.root, cfg.parent)
    else:
        if not 0 <= cfg.shard < cfg.jobs:
            arg.error("shard must belong to the job set")
        run(cfg.root, cfg.shard, cfg.jobs)
