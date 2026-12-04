"""Verify conditional-margin writing on a fixed prior physical fixture."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_conditional_margin_projection import METHODS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import grade as check_pressure
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_conditional_margin_projection import FILES, REFERENCE, arguments, base, binding, hardware
from scripts.run_autonomy_early_evidence_transfer import LATE
from scripts.verify_autonomy_conditional_margin_projection import check_device, check_main, previous_grade
from scripts.verify_autonomy_verified_value_replay import read, sha


SEED = 4039642281
ARMS = (REFERENCE, METHODS[2])


def prepare(args):
    tags, _ = base(args)
    old = read(args.archived_draw)
    assert SEED in old["seeds"]
    selected = {"seeds": [SEED], "nonce": old["nonce"], "errors": {str(SEED): old["errors"][str(SEED)]}}
    args.root.mkdir()
    durable(args.root / "draw.json", selected)
    (args.root / "draw.json").chmod(0o600)
    method = tags | {"seed": SEED, "archived_draw": sha(args.archived_draw), "physical_arms": list(ARMS),
                     "files": {k: sha(Path(k)) for k in FILES}}
    durable(args.root / "method.json", method)
    durable(args.root / "input.json", {f: sha(args.root / f) for f in ("method.json", "draw.json")})


def inputs(args):
    tags, cfg = base(args)
    doc = read(args.root / "input.json")
    assert doc == {f: sha(args.root / f) for f in ("method.json", "draw.json")}
    method, draw = (read(args.root / f) for f in ("method.json", "draw.json"))
    assert all(method[k] == v for k, v in tags.items())
    assert method["seed"] == SEED and method["physical_arms"] == list(ARMS)
    assert draw["seeds"] == [SEED] and method["files"] == {k: sha(Path(k)) for k in FILES}
    return method, draw, cfg


def run(args):
    method, draw, cfg = inputs(args)
    start = monotonic()
    workers, files = hardware(args, cfg, method, draw, ARMS[-1])
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "files": files,
                                        "workers": workers, "seconds": round(monotonic() - start, 6)})


def verify(args):
    method, draw, cfg = inputs(args)
    source = read(args.root / "capture.json")
    assert source["input"] == sha(args.root / "input.json")
    assert len(source["workers"]) == len({r["pid"] for r in source["workers"]}) == 3
    identity = {"base": method["base"], "parameters": TOTAL_SCALARS, "denied": 3}
    assert all(r["identity"] == identity for r in source["workers"])
    world, truth, faults = binding(draw, SEED)
    arms = {}
    for arm in ARMS:
        raw, bank, last, costs = check_device(args.root, cfg, draw, SEED, arm, world, source["files"], not args.recorded_only)
        grade = previous_grade(raw, cfg, world, truth, faults, draw, SEED, LATE, bank)
        arms[arm] = grade | {"projection": check_main(raw, world, SEED, arm, cfg, True), "hardware": costs}
    path = args.root / f"{SEED}-pressure.json.gz"
    assert sha(path) == source["files"][path.name]
    pressure = check_pressure(draw, SEED, load_gzip(path), last["state"])
    durable(args.out, {"input": source["input"], "seed": SEED, "arms": arms, "pressure": pressure})
    print("Verified both physical 500-task arms, cold restoration and version 21.", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture", "verify"))
    arguments(p)
    for name in ("source", "model", "launcher", "archived-draw", "out"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--site", action="append", default=[])
    p.add_argument("--recorded-only", action="store_true")
    args = p.parse_args()
    {"prepare": prepare, "capture": run, "verify": verify}[args.command](args)
