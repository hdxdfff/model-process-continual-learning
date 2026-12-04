"""Fork and learn a consolidation time, then evaluate fresh full-length worlds."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from json import loads
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, canonical, stamp, table
from scripts.autonomy_composed_weighted_projection import compact
from scripts.autonomy_consolidation_timing import (
    AUDIT_SIZE, COVERAGE_WEIGHT, DECIDE, EXPECTED_REVISITS, FEATURES, FEE_WEIGHT,
    FIXED, MODES, PRIMARY, REFERENCE, RIDGE, TIMINGS, Timing, propose,
)
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL, scope
from scripts.run_autonomy_composed_weight_refresh import NUMERIC, WeightDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


STUDY = "same-state-consolidation-timing-v1"
DRAWS = {"train": (36, (3_990_000_000, 3_991_000_000), 61773184),
         "held": (24, (3_991_000_000, 3_992_000_000), 66480607)}
CONTROLS = (NUMERIC, *NUMERICAL)
ARMS = (*MODES, *CONTROLS)
MISS = PERIOD + len(CLOCK)
SOURCES = (
    "scripts/run_autonomy_consolidation_timing.py", "scripts/autonomy_consolidation_timing.py",
    "scripts/run_autonomy_composed_weight_refresh.py", "scripts/autonomy_composed_rank.py",
    "scripts/autonomy_composed_receipt_model.py", "scripts/autonomy_composed_weighted_projection.py",
    "docs/autonomy-consolidation-timing.md",
)


class Driver(Timing, WeightDriver):
    def __init__(self, seed, mode, world, truth, errors, cfg):
        super().__init__(seed, "quantile-fast", world, truth, errors, cfg)
        self.setup_timing(mode, cfg)

    def train(self, clock, evidence, points, **detail):
        if self.timing_mode == "marginal-17":
            points, mass = compact(self.learner, "marginal")
            super().train(clock, evidence, points, initial_mass=mass.tolist(), **detail)
            self.active_mass = mass
        else:
            super().train(clock, evidence, points, **detail)


def prepare(root, cohort, parent, fitted=None):
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES])
    count, bounds, bootstrap = DRAWS[cohort]
    method = {
        "name": STUDY, "cohort": cohort, "source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {p: sha(Path(p)) for p in SOURCES}, "parent": sha(parent / "input.json"),
        "price": read(parent / "method.json")["price"], "count": count,
        "tasks": STEPS, "periods": EPOCHS, "restart": MID, "choices": list(TIMINGS),
        "arms": list(ARMS) if cohort == "held" else list(FIXED), "bootstrap": bootstrap,
    }
    root.mkdir()
    names = ["method.json", "draw.json"]
    if cohort == "held":
        assert sha(parent / "fit.json") == sha(parent / "replayed-fit.json")
        assert sha(parent / "training-audit.json") == sha(parent / "replayed-training-audit.json")
        chosen = read(fitted)
        assert chosen["input"] == method["parent"] and chosen["features"] == list(FEATURES)
        assert sha(fitted) == read(parent / "training-audit.json")["fit"]
        durable(root / "fit.json", chosen)
        names.append("fit.json")
    durable(root / "method.json", method)
    keys = draw_history_keys(bounds, count)
    durable(root / "draw.json", {"seeds": keys, "errors": {str(s): 16 * (i % 3) for i, s in enumerate(keys)},
                                "nonce": token_hex(24)})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {name: sha(root / name) for name in names})
    print("Frozen consolidation timing", cohort, sha(root / "input.json"), flush=True)


def inputs(root):
    seal = read(root / "input.json")
    assert all(sha(root / p) == h for p, h in seal.items())
    cfg, draw = (read(root / p) for p in ("method.json", "draw.json"))
    count, (low, high), bootstrap = DRAWS[cfg["cohort"]]
    assert cfg["name"] == STUDY and cfg["choices"] == list(TIMINGS)
    assert cfg["count"] == count and cfg["bootstrap"] == bootstrap
    assert (cfg["tasks"], cfg["periods"], cfg["restart"]) == (STEPS, EPOCHS, MID)
    assert len(set(draw["seeds"])) == count and all(low <= s < high for s in draw["seeds"])
    assert set(draw["errors"]) == set(map(str, draw["seeds"]))
    assert sorted(draw["errors"].values()) == [16 * i for i in range(3) for _ in range(count // 3)]
    assert all(sha(Path(name)) == h for name, h in cfg["files"].items())
    if cfg["cohort"] == "held":
        fit = read(root / "fit.json")
        assert set(seal) == {"method.json", "draw.json", "fit.json"}
        assert cfg["arms"] == list(ARMS) and fit["input"] == cfg["parent"] and fit["features"] == list(FEATURES)
        cfg["timing_model"] = fit["model"]
    else:
        assert set(seal) == {"method.json", "draw.json"} and cfg["arms"] == list(FIXED)
    return cfg, draw


def witness(draw, seed, era, source):
    # Generated and used in the grader. The live timing policy receives
    # independent labels from ordinary tasks and legal certificates only.
    rng = Random(f"consolidation-timing-sealed-revisit:{draw['nonce']}:{seed}:{era}")
    return [source | {"table": table(rng, j % 2)} for j in range(AUDIT_SIZE)]


def roll_suffix(model, clock, choice, panels):
    era = clock // PERIOD
    model.timing_mode = choice
    start = len(model.rows)
    for t in range(clock, (era + 1) * PERIOD):
        model.step(t)
    rows = model.rows[start:]
    assert [row[0] for row in rows] == list(range(clock, (era + 1) * PERIOD))
    decision = model.timing_log[-1]
    assert decision[:2] == [clock, FIXED[choice]]
    key = scope(panels[0])
    points = np.asarray(model.fake_factors[key])
    mass = np.asarray(model.published_mass[key])
    score = assess(panels, points, mass, model.truth)
    at = model.milestones[era]
    first = sum(row[1] == row[2] for row in rows)
    return [first, score, at[1] if at else MISS, int(at is not None)], rows, decision


def train_history(cfg, draw, seed):
    world, truth, errors = binding(draw, seed)
    model = Driver(seed, REFERENCE, world, truth, errors, cfg)
    branches, checkpoint = [], None
    for clock in range(STEPS):
        if clock == MID:
            checkpoint = loads(canonical(model.checkpoint()))
            model = Driver(seed, REFERENCE, world, truth, errors, cfg)
            model.restore(checkpoint)
            assert checkpoint == model.checkpoint()
        era, offset = divmod(clock, PERIOD)
        if offset >= DECIDE:
            if offset > DECIDE:
                continue
            panels = witness(draw, seed, era, world["tasks"][era * PERIOD])
            # Fork immediately before step 17. Same matured evidence is processed
            # inside step 17 before the feature vector and final write are chosen.
            clones = [deepcopy(model, {id(world): world, id(truth): truth, id(cfg): cfg})
                      for _ in TIMINGS[1:]]
            runs = [roll_suffix(track, clock, choice, panels)
                    for track, choice in zip((model, *clones), FIXED, strict=True)]
            assert all(runs[0][2][2] == r[2][2] for r in runs[1:])
            branches.append({"clock": clock, "pre": runs[0][2][2], "values": [r[0] for r in runs],
                             "suffix": [r[1] for r in runs], "witness": stamp(panels)})
        else:
            model.step(clock)
    assert len(branches) == EPOCHS and checkpoint is not None
    return {"branches": branches, "mid": stamp(checkpoint), "terminal": stamp(model.checkpoint())}


def run_held(cfg, draw, seed, arm):
    if arm in CONTROLS:
        return closed(cfg, draw, seed, arm)
    fixture = binding(draw, seed)
    first = Driver(seed, arm, *fixture, cfg)
    for t in range(MID):
        first.step(t)
    middle = loads(canonical(first.checkpoint()))
    last = Driver(seed, arm, *fixture, cfg)
    last.restore(middle)
    assert last.checkpoint() == middle
    for t in range(MID, STEPS):
        last.step(t)
    published = [last.panel(era, closed=True) for era in range(EPOCHS)]
    assert published == [last.released[str(e)] for e in range(EPOCHS)]
    return {
        "rows": first.rows + last.rows, "milestones": last.milestones, "actions": first.actions + last.actions,
        "events": first.events + last.events, "timing": first.timing_log + last.timing_log,
        "mid": stamp(middle), "terminal": last.checkpoint(), "closed": published,
    }


def record(root, cfg, draw, seed):
    start = monotonic()
    value = (train_history(cfg, draw, seed) if cfg["cohort"] == "train"
             else {arm: run_held(cfg, draw, seed, arm) for arm in ARMS})
    path = root / f"run-{seed}.json.gz"
    save_gzip(path, value)
    print("Consolidation timing history complete", cfg["cohort"], seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6)}


def capture(root, jobs):
    cfg, draw = inputs(root)
    n = cfg["count"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        paths = list(pool.map(record, [root] * n, [cfg] * n, [draw] * n, draw["seeds"]))
    durable(root / "capture.json", {"history": paths, "jobs": jobs})


def contrast(row):
    raw = np.asarray(row["values"], dtype=float)
    new = row["clock"] // PERIOD in SHIFTS
    truth = raw @ np.asarray([1., EXPECTED_REVISITS / AUDIT_SIZE, -FEE_WEIGHT * new, COVERAGE_WEIGHT * new])
    return truth[1:] - truth[0]


def regress(histories):
    feature = np.asarray([node["pre"] for lane in histories for node in lane["branches"]])
    outcomes = np.asarray([contrast(node) for lane in histories for node in lane["branches"]])
    center, scale = feature.mean(axis=0), np.maximum(feature.std(axis=0), .015)
    design = np.column_stack([np.ones(len(feature)), (feature - center) / scale])
    penalty = RIDGE * np.eye(design.shape[1])
    penalty[0, 0] = 0.
    model = np.linalg.solve(design.T @ design + penalty, design.T @ outcomes)
    return {"center": np.round(center, 10).tolist(), "scale": np.round(scale, 10).tolist(),
            "coefficients": np.round(model, 10).tolist()}


def fit(root, out, report):
    cfg, draw = inputs(root)
    assert cfg["cohort"] == "train"
    paths = read(root / "capture.json")["history"]
    assert [p["seed"] for p in paths] == draw["seeds"]
    histories = []
    for path in paths:
        seed = path["seed"]
        f = root / f"run-{seed}.json.gz"
        assert sha(f) == path["file"]
        data = load_gzip(f)
        assert [q["clock"] for q in data["branches"]] == [era * PERIOD + DECIDE for era in range(EPOCHS)]
        histories.append(data | {"seed": seed, "cohort": cfg["cohort"],
                                 "error_count": draw["errors"][str(seed)]})
    groups, results = {}, []
    for faults in sorted({h["error_count"] for h in histories}):
        seq = sorted(h["seed"] for h in histories if h["error_count"] == faults)
        groups.update({seed: i % 6 for i, seed in enumerate(seq)})
    policies = (*FIXED, "random-timing", "rule-timing", PRIMARY, "diagnostic-upper")
    for fold in range(6):
        held = [h for h in histories if groups[h["seed"]] == fold]
        assert len(held) == 6
        model = regress([h for h in histories if groups[h["seed"]] != fold])
        for history in held:
            actions, selected = [], []
            for node in history["branches"]:
                opt = 1 + int(contrast(node).argmax())
                if contrast(node)[opt - 1] <= 0.:
                    opt = 0
                choices = [propose(mode, node["pre"], model, history["seed"], node["clock"])[0]
                           for mode in policies[:-1]] + [TIMINGS[opt]]
                actions.append(choices)
                selected.append([node["values"][TIMINGS.index(q)] for q in choices])
            results.append({"seed": history["seed"], "cohort": cfg["cohort"], "error_count": history["error_count"],
                            "fold": fold, "choices": actions, "scores": np.sum(selected, axis=0).tolist()})
    results.sort(key=lambda h: draw["seeds"].index(h["seed"]))
    full = {"input": sha(root / "input.json"), "features": list(FEATURES), "model": regress(histories)}
    durable(out, full)
    samples = samples_by_history(results, cfg["bootstrap"])
    values = np.asarray([h["scores"] for h in results])
    totals = values.sum(axis=0)
    gap = values - values[:, :1, :]
    effects = {mode: {"scores": totals[k].tolist(),
                      "suffix": ci(gap[:, k, 0][samples].sum(axis=1), gap[:, k, 0].sum()),
                      "revisit": ci(gap[:, k, 1][samples].sum(axis=1), gap[:, k, 1].sum()),
                      "feedback": ci(gap[:, k, 2][samples].sum(axis=1), gap[:, k, 2].sum())}
               for k, mode in enumerate(policies)}
    durable(report, {"fit": sha(out), "policies": list(policies), "effects": effects, "histories": results})
    print(effects, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "capture", "fit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--cohort", choices=tuple(DRAWS))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.cohort, args.parent, args.profile)
    elif args.command == "capture":
        capture(args.root, args.jobs)
    else:
        fit(args.root, args.profile, args.out)
