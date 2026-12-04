"""Freeze a development-selected legal certificate learner before new real histories."""

from argparse import ArgumentParser
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic
import os

from scripts.autonomy_composed_acquisition import PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_feasible import CONTROLS, MODES, CANDIDATE, FeasibleStream
from scripts.autonomy_composed_rank import make_world, stamp
from scripts.autonomy_composed_transfer import TransferStream
from scripts.run_autonomy_composed_calibrated import track
from scripts.run_autonomy_composed_posterior_qwen import BATCH, QWEN2, calls, capture, committed
from scripts.run_autonomy_composed_rank import store
from scripts.run_autonomy_composed_transfer import FILES as PREVIOUS_FILES
from scripts.verify_autonomy_verified_value_replay import read, sha


RANGE = (4_253_200_000, 4_253_999_999)
HISTORIES = 6
PARENT_SHA = "744abfa3b3d6e2a89f5b34bb4eb327a76a59c70e8aa8172a1c3304ebc966a679"
FIXED_PRICE = (.005, .008)
GRID = (
    ((.002, .004), 0.), ((.005, .008), 0.), ((.010, .015), 0.),
    ((.002, .004), .16), ((.005, .008), .16), ((.010, .015), .16),
    ((.005, .008), .40),
)
ARMS = (*CONTROLS, *MODES)
FILES = (*PREVIOUS_FILES, "scripts/autonomy_composed_feasible.py",
         "scripts/run_autonomy_composed_feasible.py", "scripts/diagnose_autonomy_composed_feasible.py",
         "docs/autonomy-composed-feasible.md")


def fit(parent):
    old, seal = committed(parent)
    assert sha(parent / "final-audit.json") == PARENT_SHA
    table = [[0, 0, 0, 0] for _ in GRID]
    rows = {}
    for seed in old["seeds"]:
        world, truth = make_world(seed, seal, old["errors"][str(seed)])
        captured = calls(parent, seed, PART) | calls(parent, seed, STEPS)
        fitted = []
        for price, weight in GRID:
            engine = FeasibleStream(seed, CANDIDATE, world, truth, price, weight, captured)
            track(engine, STEPS)
            report = engine.finish()
            filled = report["attainment"]
            stats = [report["scores"]["first"], sum(x is not None for x in filled),
                     sum(x[1] if x else PERIOD + 2 for x in filled), report["cost"].get("paid", 0)]
            fitted.append(stats)
        rows[str(seed)] = fitted
        table = [[a + b for a, b in zip(total, new, strict=True)]
                 for total, new in zip(table, fitted, strict=True)]
        print("Development histories measured", seed, flush=True)
    top = max(x[0] for x in table)
    tolerance = [i for i, x in enumerate(table) if x[0] >= top - 5]
    chosen = min(tolerance, key=lambda i: (table[i][2], table[i][3], -table[i][0], i))
    price, weight = GRID[chosen]
    return {"seeds": old["seeds"], "source": PARENT_SHA, "grid": [[list(p), v] for p, v in GRID],
            "by_history": rows, "table": table, "choice": chosen, "price": list(price),
            "target_weight": weight}


def prepare(root, parent):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    config = fit(parent)
    root.mkdir()
    store(root / "fit.json", config)
    seeds = SystemRandom().sample(range(*RANGE), HISTORIES)
    assert not set(seeds).intersection(config["seeds"])
    method = {"source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "files": {f: sha(Path(f)) for f in FILES}, "protocol": "exact-certificate-v1",
              "arms": list(ARMS), "seeds": seeds, "development": config["seeds"],
              "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)},
              "revision": QWEN2, "cycles": 20, "tasks": STEPS, "max_batch": BATCH,
              "price": config["price"], "target_weight": config["target_weight"],
              "bootstrap": 7532852}
    store(root / "method.json", method)
    store(root / "draw.json", {"nonce": token_hex(20)})
    (root / "draw.json").chmod(0o600)
    store(root / "input.json", {f: sha(root / f) for f in ("fit.json", "method.json", "draw.json")})
    print("Locked development policy", config["choice"], config["price"], config["target_weight"],
          flush=True)


def stream(seed, arm, world, truth, method, captured):
    if arm in MODES:
        return FeasibleStream(seed, arm, world, truth, method["price"], method["target_weight"], captured)
    return TransferStream(seed, arm, world, truth, FIXED_PRICE, 0., captured)


def half(root, seed, world, truth, method, stop):
    captured = calls(root, seed, PART)
    if stop == STEPS:
        captured |= calls(root, seed, STEPS)
        before = read(root / f"{seed}-first.json")["arms"]
    results = {}
    for arm in ARMS:
        engine = stream(seed, arm, world, truth, method, captured)
        if stop == STEPS:
            state = before[arm]["checkpoint"]
            engine.restore(state)
            assert state == engine.snapshot()
        started = monotonic()
        track(engine, stop)
        elapsed = round(monotonic() - started, 6)
        if stop == PART:
            record = {"checkpoint": engine.snapshot(), "records": engine.records,
                      "queries": engine.query_log, "calibration": engine.calibration_log}
            if arm in MODES:
                record["exact_forecasts"] = engine.exact_forecasts
        else:
            record = engine.finish() | {"restored": stamp(state)}
        results[arm] = record | {"policy_seconds": elapsed}
    return results


def execute(root, stop):
    method, nonce = committed(root)
    label = "first" if stop == PART else "last"
    for seed in method["seeds"]:
        path = root / f"{seed}-{label}.json"
        if path.exists():
            continue
        world, truth = make_world(seed, nonce, method["errors"][str(seed)])
        temp = path.with_suffix(".next")
        store(temp, {"pid": os.getpid(), "arms": half(root, seed, world, truth, method, stop)})
        temp.replace(path)
        print("Frozen certificate history complete", seed, stop, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "capture", "execute"))
    for name in ("root", "parent", "source", "model", "launcher"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--site", type=Path, action="append", default=[])
    p.add_argument("--stop", type=int, choices=(PART, STEPS))
    x = p.parse_args()
    if x.mode == "prepare":
        prepare(x.root, x.parent)
    elif x.mode == "capture":
        capture(x)
    else:
        execute(x.root, x.stop)
