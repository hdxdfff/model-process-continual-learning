"""Branch over the writes and certificate choices, and run untouched 500-task worlds."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from json import loads
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, canonical, stamp
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_reserved_consolidation import (
    ALLOCATION_FEATURES, ARMS, EARLY, MENU, OFFER_FEATURES, REFERENCE, Allocation,
)
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL
from scripts.run_autonomy_composed_weight_refresh import NUMERIC, WeightDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "joint-reserved-write-and-second-certificate-v1"
FAMILY = (0, 1, 3, 4, 6, 7, 9, 12, 15, 17)
HORIZON = 3
CAP = PERIOD + len(CLOCK)
CONTROLS = (NUMERIC, *NUMERICAL)
HELD = (*ARMS, *CONTROLS)
DRAWS = {"train": (36, (3_992_000_000, 3_993_000_000), 84419113),
         "held": (24, (3_993_000_000, 3_994_000_000), 88252367)}
SOURCES = (
    "scripts/autonomy_reserved_consolidation.py", "scripts/run_autonomy_reserved_consolidation.py",
    "scripts/fit_autonomy_reserved_consolidation.py", "docs/autonomy-reserved-consolidation.md",
    "scripts/autonomy_consolidation_timing.py", "scripts/run_autonomy_composed_weight_refresh.py",
    "scripts/autonomy_composed_rank.py", "scripts/autonomy_composed_passage.py",
)


class Driver(Allocation, WeightDriver):
    def __init__(self, seed, mode, world, truth, errors, cfg):
        super().__init__(seed, "quantile-fast", world, truth, errors, cfg)
        self.setup_allocation(mode, cfg.get("model"))


def prepare(root, cohort, parent):
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES])
    n, bounds, bootstrap = DRAWS[cohort]
    cfg = {
        "name": NAME, "cohort": cohort, "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {path: sha(Path(path)) for path in SOURCES}, "parent": sha(parent / "input.json"),
        "price": read(parent / "method.json")["price"], "tasks": STEPS, "cycles": EPOCHS, "resume": MID,
        "count": n, "bootstrap": bootstrap, "sampled_periods": list(FAMILY), "horizon": HORIZON,
        "arms": list(HELD) if cohort == "held" else ["random-reserve"],
    }
    root.mkdir()
    files = ["method.json", "draw.json"]
    if cohort == "held":
        profile = read(parent / "fit.json")
        assert profile["input"] == cfg["parent"]
        assert sha(parent / "fit.json") == sha(parent / "replayed-fit.json")
        assert sha(parent / "fit-audit.json") == sha(parent / "replayed-fit-audit.json")
        durable(root / "fit.json", profile)
        files.append("fit.json")
    durable(root / "method.json", cfg)
    seeds = draw_history_keys(bounds, n)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                               "errors": {str(seed): 16 * (i % 3) for i, seed in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {name: sha(root / name) for name in files})
    print("Frozen reservation and purchase experiment", cohort, sha(root / "input.json"), flush=True)


def inputs(root):
    seal = read(root / "input.json")
    cfg, draw = (read(root / f) for f in ("method.json", "draw.json"))
    assert all(sha(root / name) == digest for name, digest in seal.items())
    n, (low, high), bootstrap = DRAWS[cfg["cohort"]]
    assert cfg["name"] == NAME and cfg["sampled_periods"] == list(FAMILY)
    assert (cfg["tasks"], cfg["cycles"], cfg["resume"], cfg["count"], cfg["bootstrap"], cfg["horizon"]) == (
        STEPS, EPOCHS, MID, n, bootstrap, HORIZON)
    assert len(set(draw["seeds"])) == n and all(low <= seed < high for seed in draw["seeds"])
    assert set(draw["errors"]) == set(map(str, draw["seeds"]))
    assert sorted(draw["errors"].values()) == [16 * i for i in range(3) for _ in range(n // 3)]
    assert all(sha(Path(path)) == h for path, h in cfg["files"].items())
    if cfg["cohort"] == "held":
        fit = read(root / "fit.json")
        assert cfg["arms"] == list(HELD) and set(seal) == {"method.json", "draw.json", "fit.json"}
        assert fit["input"] == cfg["parent"]
        assert fit["fields"] == {"allocation": list(ALLOCATION_FEATURES), "offer": list(OFFER_FEATURES)}
        cfg["model"] = fit["model"]
    else:
        assert cfg["arms"] == ["random-reserve"] and set(seal) == {"method.json", "draw.json"}
    return cfg, draw


def resume(driver, fixture, mode, cfg, seed):
    state = loads(canonical(driver.checkpoint()))
    ready = Driver(seed, mode, *fixture, cfg)
    ready.restore(state)
    assert ready.checkpoint() == state
    return ready, stamp(state)


def same_state(model):
    stable = (model.world, model.truth, model.faults, model.recipe, model.grading)
    return deepcopy(model, {id(value): value for value in stable})


def outcome(rows, world, milestones, era):
    current, later, old = 0, 0, 0
    for row in rows:
        correct = int(row[1] == row[2])
        if row[0] // PERIOD == era:
            current += correct
        else:
            later += correct
            old += correct * int(0 <= world["tasks"][row[0]]["date"] < row[0] // PERIOD)
    visible_periods = [e for e in range(era, era + HORIZON) if e in SHIFTS]
    cost = sum(milestones[e][1] if milestones[e] is not None else CAP for e in visible_periods)
    coverage = sum(milestones[e] is not None for e in visible_periods)
    return [current, later, old, cost, coverage]


def paired_node(model, pivot, cfg, fixture, seed):
    world, _, _ = fixture
    era = pivot // PERIOD
    decision = era * PERIOD + CLOCK[1]
    stop = (era + HORIZON) * PERIOD
    prefixes, state = [], None
    for reserve in (False, True):
        prefix = same_state(model)
        prefix.force_reserve = (pivot, reserve)
        at = len(prefix.rows)
        for t in range(pivot, decision):
            prefix.step(t)
        logged = prefix.allocations[-1]
        assert logged[:2] == [pivot, reserve]
        assert state is None or state == logged[2]
        state = logged[2]
        earlier = prefix.rows[at:]
        offers, base, vectors = [], None, None
        for option in range(MENU):
            trial = same_state(prefix)
            trial.force_offer = (decision, option)
            rows = earlier.copy()
            for t in range(decision, stop):
                if t == MID:
                    trial, _ = resume(trial, fixture, "random-reserve", cfg, seed)
                trial.step(t)
                rows.append(trial.rows[-1])
                if t == decision:
                    at, reference, chosen, detail = trial.actions[-1]
                    assert at == t and chosen == option
                    assert base is None or (base, vectors) == (reference, detail["features"])
                    base, vectors = reference, detail["features"]
            targets = trial.milestones[era:era + HORIZON]
            offers.append({"rows": rows, "targets": targets,
                           "outcome": outcome(rows, world, trial.milestones, era)})
        prefixes.append({"reserved": reserve, "reference": base, "offers": vectors, "branches": offers})
    assert all(branch["rows"][0][3] == prefixes[0]["branches"][0]["rows"][0][3]
               for node in prefixes for branch in node["branches"])
    return {"clock": pivot, "state": state, "pre_cost": model.cost, "pre_target": model.milestones[era],
            "by_allocation": prefixes}


def train_history(cfg, draw, seed):
    fixture = binding(draw, seed)
    mode = "random-reserve"
    model = Driver(seed, mode, *fixture, cfg)
    nodes, checkpoint = [], None
    for t in range(STEPS):
        if t == MID:
            model, checkpoint = resume(model, fixture, mode, cfg, seed)
        era, offset = divmod(t, PERIOD)
        if era in FAMILY and offset == EARLY:
            nodes.append(paired_node(model, t, cfg, fixture, seed))
        model.step(t)
    assert len(nodes) == len(FAMILY) and checkpoint
    return {"nodes": nodes, "mid": checkpoint, "terminal": stamp(model.checkpoint())}


def held_history(cfg, draw, seed, mode):
    if mode in CONTROLS:
        return closed(cfg, draw, seed, mode)
    fixture = binding(draw, seed)
    model = Driver(seed, mode, *fixture, cfg)
    for t in range(MID):
        model.step(t)
    prefix = model
    model, middle = resume(prefix, fixture, mode, cfg, seed)
    for t in range(MID, STEPS):
        model.step(t)
    published = [model.panel(era, closed=True) for era in range(EPOCHS)]
    assert published == [model.released[str(era)] for era in range(EPOCHS)]
    return {"rows": prefix.rows + model.rows, "actions": prefix.actions + model.actions,
            "events": prefix.events + model.events, "allocations": prefix.allocations + model.allocations,
            "mid": middle, "terminal": model.checkpoint(), "milestones": model.milestones, "closed": published}


def one(root, cfg, draw, seed):
    start = monotonic()
    value = (train_history(cfg, draw, seed) if cfg["cohort"] == "train"
             else {arm: held_history(cfg, draw, seed, arm) for arm in HELD})
    path = root / f"run-{seed}.json.gz"
    save_gzip(path, value)
    print("Completed world", cfg["cohort"], seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6)}


def capture(root, jobs):
    cfg, draw = inputs(root)
    n = len(draw["seeds"])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(one, [root] * n, [cfg] * n, [draw] * n, draw["seeds"]))
    durable(root / "capture.json", {"history": records, "workers": jobs})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("root", type=Path)
    p.add_argument("--cohort", choices=tuple(DRAWS))
    p.add_argument("--parent", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.root, a.cohort, a.parent)
    else:
        capture(a.root, a.jobs)
