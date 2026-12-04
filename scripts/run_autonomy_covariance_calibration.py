"""Capture a frozen development comparison of receipt-calibrated covariance."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from json import loads
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_rank import EPOCHS, PERIOD, canonical, stamp
from scripts.autonomy_contract_prior_ablation import fresh_scope
from scripts.autonomy_covariance_calibration import (
    DIRECTIONS_PER_SHAPE, MARGIN, ORIGINAL, PROJECTED, SHAPES, Calibration, install, preferred,
)
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL
from scripts.run_autonomy_composed_weight_refresh import NUMERIC, WeightDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "legal-receipt-prequential-covariance-v1"
CONTROLS = (NUMERIC, *NUMERICAL)
ARMS = (*PROJECTED, *CONTROLS)
COUNT = 24
RANGE = (4_001_000_000, 4_002_000_000)
SOURCES = (
    "docs/autonomy-covariance-calibration.md", "scripts/autonomy_covariance_calibration.py",
    "scripts/run_autonomy_covariance_calibration.py", "scripts/audit_autonomy_covariance_calibration.py",
    "scripts/autonomy_composed_joint_prior.py", "scripts/autonomy_composed_sign_transfer.py",
    "scripts/autonomy_shared_direction_fit.py", "scripts/autonomy_composed_receipt_model.py",
    "scripts/run_autonomy_composed_weight_refresh.py", "scripts/autonomy_composed_rank.py",
)


class Driver(WeightDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg):
        super().__init__(seed, "quantile-fast", world, truth, faults, cfg)
        assert arm in PROJECTED
        self.prior_arm = arm
        self.covariance = Calibration(seed)

    def start(self, era, card):
        super().start(era, card)
        learner = self.learner
        fresh = fresh_scope(learner)
        shapes = self.covariance.open(learner, fresh)
        choice = preferred(self.covariance.trust, self.prior_arm) if fresh else ORIGINAL
        if choice != ORIGINAL:
            install(learner, None if shapes is None else shapes[SHAPES.index(choice)])
        self.events.append({"clock": era * PERIOD, "prior_choice": choice, "fresh": fresh,
                            "trust": self.covariance.trust.tolist(), "likelihood": learner.prior.tolist(),
                            "candidates": None if shapes is None else shapes.tolist(),
                            "used": stamp(learner.chol.tolist())})

    def release(self, clock, panel):
        measured = self.covariance.close(self.learner)
        if measured is not None:
            self.events.append({"clock": clock, "calibration": measured})
        super().release(clock, panel)

    def checkpoint(self):
        return super().checkpoint() | {"prior_arm": self.prior_arm, "covariance": self.covariance.save()}

    def restore(self, state):
        assert state["prior_arm"] == self.prior_arm
        self.covariance.restore(state["covariance"])
        super().restore(state)


def prepare(out, previous, shadow):
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES])
    source = read(previous / "audit.json")
    parent = sha(previous / "input.json")
    assert source["input"] == parent
    out.mkdir()
    cfg = {"name": NAME, "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "files": {p: sha(Path(p)) for p in SOURCES}, "parent": parent, "shadow": sha(shadow),
           "price": read(previous / "method.json")["price"], "phases": EPOCHS, "tasks": STEPS, "resume": MID,
           "arms": list(ARMS), "count": COUNT, "margin": MARGIN, "points": DIRECTIONS_PER_SHAPE,
           "bootstrap": 79694971}
    durable(out / "method.json", cfg)
    seeds = draw_history_keys(RANGE, COUNT)
    durable(out / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (out / "draw.json").chmod(0o600)
    durable(out / "input.json", {f: sha(out / f) for f in ("method.json", "draw.json")})
    print("Sealed prequential covariance development", sha(out / "input.json"), flush=True)


def inputs(root):
    sealed = read(root / "input.json")
    assert set(sealed) == {"method.json", "draw.json"}
    assert all(sha(root / path) == h for path, h in sealed.items())
    cfg, draw = (read(root / p) for p in ("method.json", "draw.json"))
    assert cfg["name"] == NAME and cfg["arms"] == list(ARMS)
    assert (cfg["phases"], cfg["tasks"], cfg["resume"], cfg["count"]) == (EPOCHS, STEPS, MID, COUNT)
    assert (cfg["points"], cfg["margin"]) == (DIRECTIONS_PER_SHAPE, MARGIN)
    assert all(sha(Path(p)) == h for p, h in cfg["files"].items())
    assert len(set(draw["seeds"])) == COUNT and all(RANGE[0] <= s < RANGE[1] for s in draw["seeds"])
    assert set(draw["errors"]) == set(map(str, draw["seeds"]))
    assert sorted(draw["errors"].values()) == [16 * i for i in range(3) for _ in range(COUNT // 3)]
    return cfg, draw


def evaluate(cfg, draw, seed, arm):
    if arm in CONTROLS:
        return closed(cfg, draw, seed, arm)
    world = binding(draw, seed)
    first = Driver(seed, arm, *world, cfg)
    for t in range(MID):
        first.step(t)
    checkpoint = loads(canonical(first.checkpoint()))
    last = Driver(seed, arm, *world, cfg)
    last.restore(checkpoint)
    assert last.checkpoint() == checkpoint
    for t in range(MID, STEPS):
        last.step(t)
    panels = [last.panel(era, closed=True) for era in range(EPOCHS)]
    assert panels == [last.released[str(e)] for e in range(EPOCHS)]
    return {"rows": first.rows + last.rows, "actions": first.actions + last.actions,
            "events": first.events + last.events, "milestones": last.milestones,
            "mid": stamp(checkpoint), "terminal": last.checkpoint(), "closed": panels}


def run_history(root, cfg, draw, seed):
    start = monotonic()
    data = {arm: evaluate(cfg, draw, seed, arm) for arm in ARMS}
    path = root / f"run-{seed}.json.gz"
    save_gzip(path, data)
    print("Completed calibrated covariance world", seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6)}


def capture(root, jobs):
    cfg, draw = inputs(root)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(run_history, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"]))
    durable(root / "capture.json", {"history": records, "workers": jobs})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("root", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--shadow", type=Path)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.root, a.previous, a.shadow)
    else:
        capture(a.root, a.jobs)
