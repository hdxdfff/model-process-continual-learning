"""Compare support and evidence calibration at matched late writes on fresh histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import token_hex
from subprocess import check_output

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, TARGET, independent_answer, stamp
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_full_evidence_preflight import proposal
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_hidden_rank_bank import MID
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_receipt_temperature import CONDITIONED, Driver, STEPS, binding, scope, transport_inputs
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


SEEDS = (4_032_000_000, 4_033_000_000)
COUNT = 12
ROOTS = tuple(range(5, 15))
TIMES = (8, 17)
ARMS = ("compressed", "support", "calibration", "both")
CAP = PERIOD + len(CLOCK)
BOOTSTRAP = 149120714
FILES = ("docs/autonomy-full-evidence-development.md", "scripts/autonomy_full_evidence_preflight.py",
         "scripts/run_autonomy_full_evidence_development.py", "scripts/run_autonomy_receipt_temperature.py")


def reweight(base, source, count, share):
    local, prior, _ = base
    points, mass, law = source
    tail = mass[count:].sum()
    if not tail or not share:
        return None
    assert np.array_equal(local[:count], points[:count])
    weights = np.r_[prior[:count] * ((1. - share) / prior[:count].sum()), mass[count:] * (share / tail)]
    return points, weights / weights.sum(), law


class Study(Driver):
    def __init__(self, seed, world, truth, faults, cfg):
        super().__init__(seed, CONDITIONED, world, truth, faults, cfg)
        self.intervention = None
        self.witness = None

    def train(self, clock, evidence, points, **detail):
        if self.intervention is None or self.intervention[0] != clock:
            return super().train(clock, evidence, points, **detail)
        actor = self.learner
        n = len(actor.points)
        base = self.early.view(actor)
        full, work = proposal(self.early, actor)
        old_share = float(base[1][n:].sum())
        new_share = None if full is None else float(full[1][n:].sum())
        name = self.intervention[1]
        candidate = None
        if new_share is not None:
            if name == "support":
                candidate = reweight(base, full, n, old_share)
            elif name == "calibration":
                candidate = reweight(base, base, n, new_share)
            elif name == "both":
                candidate = reweight(base, full, n, new_share)
        self.witness = {"evidence": stamp(actor.save()), "estimated_mass": [old_share, new_share],
                        "work": work, "used": candidate is not None}
        self.early.conditional = candidate
        try:
            return super().train(clock, evidence, points, **detail)
        finally:
            self.early.conditional = None


def matched(origin, draw, seed, t):
    era = t // PERIOD
    start, end = era * PERIOD, (era + 1) * PERIOD
    check = witness(draw, seed, era, origin.world["tasks"][start])
    result = []
    for name in ARMS:
        branch = fork(origin)
        branch.intervention = t, name
        for clock in range(t, end):
            branch.step(clock)
        key = scope(origin.world["tasks"][start])
        points, weights = branch.fake_factors[key], branch.published_mass[key]
        saved = assess(check, np.asarray(points), np.asarray(weights), origin.truth)
        target = branch.milestones[era]
        value = [sum(r[1] == r[2] for r in branch.rows), CAP if target is None else target[1], saved]
        result.append({"name": name, "cause": branch.witness, "rows": branch.rows, "target": target,
                       "final": [points, weights], "value": value})
    assert len({r["cause"]["evidence"] for r in result}) == 1
    return {"clock": t, "branches": result}


def capture(cfg, draw, seed):
    world, truth, faults = binding(draw, seed)

    def create():
        return Study(seed, world, truth, faults, cfg)

    live = create()
    result = []
    for t in range(STEPS):
        if t == MID:
            before = live.rows
            live, checkpoint = switch_session(live, create)
        if t // PERIOD in ROOTS and t % PERIOD in TIMES:
            result.append(matched(live, draw, seed, t))
        live.step(t)
    rows = before + live.rows
    for group in result:
        t = group["clock"]
        assert group["branches"][0]["rows"] == rows[t:(t // PERIOD + 1) * PERIOD]
    return {"seed": seed, "rows": rows, "groups": result, "checkpoint": checkpoint}


def score(row, draw):
    world, truth, faults = binding(draw, row["seed"])
    sums = np.zeros((len(TIMES), len(ARMS), 4), dtype=int)
    for group in row["groups"]:
        t = group["clock"]
        era, offset = divmod(t, PERIOD)
        start, end = era * PERIOD, (era + 1) * PERIOD
        original = row["rows"][:t]
        panel = witness(draw, row["seed"], era, world["tasks"][start])
        seen = [x["cause"] for x in group["branches"]]
        assert all((s["evidence"], s["work"], s["estimated_mass"]) ==
                   (seen[0]["evidence"], seen[0]["work"], seen[0]["estimated_mass"]) for s in seen)
        for i, item in enumerate(group["branches"]):
            assert item["name"] == ARMS[i]
            timeline = original + item["rows"]
            achieved = None
            fee, count = 0, 0
            for clock in range(start, end):
                q = timeline[clock]
                fee += int(q[3] is not None) + int(q[4] is not None)
                if achieved is None and q[6] >= TARGET:
                    achieved = [clock, fee]
                if clock < t:
                    continue
                assert q[0] == clock and independent_answer(world["tasks"][clock], truth) == q[2]
                p = timeline[clock - DELAY]
                assert q[3] == ((p[1] == p[2]) ^ (clock - DELAY in faults))
                if clock % PERIOD in CLOCK:
                    assert q[4:6] == row["rows"][clock][4:6]
                count += int(q[1] == q[2])
            assert achieved == item["target"]
            witness_count = assess(panel, *map(np.asarray, item["final"]), truth)
            wanted = [count, CAP if achieved is None else achieved[1], witness_count]
            assert wanted == item["value"]
            sums[TIMES.index(offset), i] += [*wanted, int(item["cause"]["used"])]
    return {"seed": row["seed"], "error_count": len(faults), "cohort": "full-evidence", "totals": sums.tolist()}


def perform(cfg, draw, seed, root):
    data = capture(cfg, draw, seed)
    file = root / f"history-{seed}.json.gz"
    save_gzip(file, data)
    result = score(load_gzip(file), draw)
    print("Captured and verified paired late writes", seed, flush=True)
    return result | {"sha256": sha(file)}


def main(args):
    root = args.root
    cfg, _ = transport_inputs(args.parent, "held", args.library)
    assert read(args.parent / "audit.json")["input"] == sha(args.parent / "input.json")
    assert not check_output(["git", "status", "--porcelain", "--", *FILES])
    assert all(Path(f).is_file() for f in FILES)
    method = {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "parent": sha(args.parent / "input.json"), "library": cfg["library"], "count": COUNT,
              "files": {name: sha(Path(name)) for name in FILES}, "range": list(SEEDS),
              "roots": list(ROOTS), "times": list(TIMES), "arms": list(ARMS), "bootstrap": BOOTSTRAP}
    root.mkdir()
    durable(root / "method.json", method)
    keys = draw_history_keys(SEEDS, COUNT)
    draw = {"seeds": keys, "nonce": token_hex(24), "errors": {str(k): (i % 3) * 16 for i, k in enumerate(keys)}}
    durable(root / "draw.json", draw)
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {name: sha(root / name) for name in ("method.json", "draw.json")})
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = [pool.submit(perform, cfg, draw, seed, root) for seed in keys]
        histories = [run.result() for run in runs]
    unit = samples_by_history(histories, BOOTSTRAP)
    totals = np.asarray([r["totals"] for r in histories])
    delta = totals[:, :, 1:, :3] - totals[:, :, :1, :3]
    comp = delta[unit].sum(axis=(1, 2))
    summed = delta.sum(axis=(0, 1))
    n = COUNT * len(ROOTS) * sum(PERIOD - t for t in TIMES)
    effects = [ci(comp[:, k, 0] * (100. / n), summed[k, 0] * (100. / n)) for k in range(len(ARMS) - 1)]
    durable(root / "audit.json", {"input": sha(root / "input.json"), "histories": histories,
                                  "totals": totals.sum(axis=0).tolist(), "delta": summed.tolist(),
                                  "first_effect": effects, "first_units_per_arm": n})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    main(parser.parse_args())
