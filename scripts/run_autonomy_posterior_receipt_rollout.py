"""Collect legal lookahead forecasts and compare frozen purchase policies."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import canonical, durable
from scripts.autonomy_opening_parameter_control import pick
from scripts.autonomy_posterior_receipt_rollout import CHECK_TAILS, DRAWS, TAILS, TRAIN_TAILS, direct, node, plan, train
from scripts.autonomy_rank_factor_posterior import use
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import CONTROLS
from scripts.run_autonomy_early_factor_learning import EARLY, ROOTS, STAGES
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_receipt_path_learning import (
    EVSI, PRIMARY as PREVIOUS, Driver as ReceiptDriver, evaluate as previous_evaluate, outcome, records, suffix_world, take,
)
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "observable-posterior-receipt-rollout-v1"
SHADOW = "rollout-shadow"
SHORT = "rollout-short"
DIRECT = "rollout-long"
PRIMARY = "rollout-learned"
PLANNERS = (SHADOW, SHORT, DIRECT, PRIMARY)
ARMS = (COMBINED, EARLY, PREVIOUS, EVSI, *PLANNERS, *CONTROLS)
COUNT = 24
INTERVAL = {"development": (4_015_000_000, 4_016_000_000), "held": (4_016_000_000, 4_017_000_000)}
BOOTSTRAP = 90626871
SOURCES = (
    "docs/autonomy-posterior-receipt-rollout.md", "scripts/autonomy_posterior_receipt_rollout.py",
    "scripts/run_autonomy_posterior_receipt_rollout.py", "scripts/verify_autonomy_posterior_receipt_rollout.py",
    "scripts/run_autonomy_receipt_path_learning.py", "scripts/autonomy_receipt_path_learning.py",
    "scripts/autonomy_opening_parameter_control.py", "scripts/run_autonomy_early_factor_learning.py",
    "scripts/autonomy_early_factor_learning.py", "scripts/autonomy_composed_receipt_model.py",
    "scripts/autonomy_blocked_factor_posterior.cpp", "scripts/autonomy_blocked_factor_posterior.py",
    "scripts/autonomy_rank_factor_posterior.cpp", "scripts/autonomy_rank_factor_posterior.py",
)


class Driver(ReceiptDriver):
    def __init__(self, seed, variant, world, truth, faults, cfg):
        super().__init__(seed, variant if variant in (COMBINED, EVSI) else EARLY, world, truth, faults, cfg)
        self.policy = variant
        self.scout = None

    def buy(self, clock):
        if not self.use_head or (self.policy not in PLANNERS and clock != self.scout):
            return super().buy(clock)
        menu = [example(c) for c in self.world["offer"][str(clock)]]
        current = example(self.world["tasks"][clock])
        frozen = stamp(self.learner.save())
        forecast = node(*plan(self.learner, self.early, menu, current, clock))
        assert stamp(self.learner.save()) == frozen
        if self.policy in (SHORT, DIRECT):
            selected = direct(forecast, short=self.policy == SHORT)
        elif self.policy == PRIMARY:
            selected = pick(forecast, self.recipe["fit"]["profile"][str(clock % PERIOD)])
        else:
            selected = forecast["base"]
        self.decisions.append({"clock": clock, "rollout": forecast, "selected": selected, "learner_sha256": frozen})
        self.fixed_choices[clock] = selected
        try:
            return super().buy(clock)
        finally:
            del self.fixed_choices[clock]


def menu_branches(origin, draw, seed, clock, factual, probe, key):
    era = clock // PERIOD
    end = (era + 1) * PERIOD
    preview = fork(origin)
    preview.scout = clock
    preview.step(clock)
    decision = preview.decisions[0]
    forecast = decision["rollout"]
    assert forecast["base"] == factual[0][4] and preview.rows[0] == factual[0]
    branches_by_tail = []
    for tail in TAILS:
        world, faults = suffix_world(origin.world, origin.faults, draw, seed, clock, tail)
        branches = []
        for option in range(4):
            child = fork(origin)
            child.world, child.faults = world, faults
            child.fixed_choices = {clock: option}
            take(child, clock, end)
            leaf = outcome(child, era, key, probe)
            if tail == 0 and option == forecast["base"]:
                assert leaf["rows"] == factual
            branches.append(leaf)
        branches_by_tail.append(branches)
    return {"clock": clock, "forecast": forecast, "origin": decision["learner_sha256"], "tails": branches_by_tail}


def develop(root, cfg, draw, seed):
    started = monotonic()
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, EARLY, *fixture, cfg)

    active = create()
    menus, prefix = [], []
    for era in range(EPOCHS):
        begin, end = era * PERIOD, (era + 1) * PERIOD
        if begin == MID:
            prefix = active.rows
            active, middle = switch_session(active, create)
        if era not in ROOTS:
            take(active, begin, end)
            continue
        choice_origins = {}
        for t in range(begin, end):
            if t % PERIOD in CLOCK:
                choice_origins[t] = fork(active)
            active.step(t)
        first = active.world["tasks"][begin]
        probe = witness(draw, seed, era, first)
        for t, origin in choice_origins.items():
            period = active.rows[-PERIOD:]
            menus.append(menu_branches(origin, draw, seed, t, period[t - begin:], probe, scope(first)))
    path = root / f"branch-{seed}.json.gz"
    data = {"seed": seed, "rows": prefix + active.rows, "menus": menus, "mid": middle,
            "terminal": stamp(active.checkpoint()), "milestones": active.milestones, "error_count": len(fixture[2])}
    save_gzip(path, data)
    print("Recorded observable forecasts and legal purchase branches", seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - started, 6)}


def evaluate(cfg, draw, seed, arm):
    if arm in CONTROLS:
        return closed(cfg, draw, seed, arm)
    if arm == PREVIOUS:
        return previous_evaluate(cfg | {"fit": cfg["previous_fit"]}, draw, seed, arm)
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, arm, *fixture, cfg)

    first = create()
    take(first, 0, MID)
    last, middle = switch_session(first, create)
    take(last, MID, STEPS)
    saved = [last.panel(e, closed=True) for e in range(EPOCHS)]
    assert saved == [last.released[str(e)] for e in range(EPOCHS)]
    return {"rows": first.rows + last.rows, "events": first.events + last.events, "actions": first.actions + last.actions,
            "decisions": first.decisions + last.decisions, "mid": middle, "closed": saved, "terminal": last.checkpoint(),
            "milestones": last.milestones}


def held_history(root, cfg, draw, seed):
    started = monotonic()
    file = root / f"run-{seed}.json.gz"
    save_gzip(file, {arm: evaluate(cfg, draw, seed, arm) for arm in ARMS})
    print("Recorded closed lives with bounded forecast policies", seed, flush=True)
    return {"seed": seed, "file": sha(file), "seconds": round(monotonic() - started, 6)}


def metadata(stage):
    return {"name": NAME, "stage": stage, "tasks": STEPS, "periods": EPOCHS, "mid": MID, "count": COUNT,
            "interval": list(INTERVAL[stage]), "arms": list(ARMS), "roots": list(ROOTS), "stages": list(STAGES),
            "train_tails": list(TRAIN_TAILS), "check_tails": list(CHECK_TAILS), "draws": DRAWS, "bootstrap": BOOTSTRAP}


def inputs(root, stage, lib):
    sealed = read(root / "input.json")
    expected = {"method.json", "draw.json"}
    if stage == "held":
        expected.add("fit.json")
    assert set(sealed) == expected and all(sha(root / name) == h for name, h in sealed.items())
    cfg, draw = (read(root / p) for p in ("method.json", "draw.json"))
    assert all(cfg[k] == v for k, v in metadata(stage).items())
    assert set(cfg["files"]) == set(SOURCES) and all(sha(Path(p)) == h for p, h in cfg["files"].items())
    assert sha256(canonical(cfg["previous_fit"])).hexdigest() == cfg["previous_fit_sha256"]
    if lib is not None:
        assert sha(lib) == cfg["library"]
        use(lib.resolve())
    assert len(set(draw["seeds"])) == COUNT and all(s in range(*INTERVAL[stage]) for s in draw["seeds"])
    assert len(draw["nonce"]) == len(draw["suffix"]) == 48
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(draw["seeds"])}
    return cfg | ({"fit": read(root / "fit.json")} if stage == "held" else {}), draw


def prepare(root, stage, prior, lib, development):
    sealed = read(prior / "input.json")
    parent = sha(prior / "input.json")
    assert read(prior / "audit.json")["input"] == parent
    assert all(sha(prior / p) == h for p, h in sealed.items())
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES])
    root.mkdir()
    cfg = metadata(stage) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                             "files": {p: sha(Path(p)) for p in SOURCES}, "parent": parent,
                             "price": read(prior / "method.json")["price"], "library": sha(lib),
                             "previous_fit": read(prior / "fit.json"), "previous_fit_sha256": sealed["fit.json"]}
    names = ["method.json", "draw.json"]
    if stage == "held":
        assert development is not None
        initial, drawer = inputs(development, "development", lib)
        assert cfg["files"] == initial["files"] and cfg["parent"] == initial["parent"]
        cfg |= {"development": sha(development / "input.json"), "branches": sha(development / "capture.json")}
        durable(root / "fit.json", train(records(development, drawer, "branch")))
        names.append("fit.json")
    durable(root / "method.json", cfg)
    seeds = draw_history_keys(INTERVAL[stage], COUNT)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24), "suffix": token_hex(24),
                                "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {f: sha(root / f) for f in names})
    print("Sealed purchase forecast study", stage, sha(root / "input.json"), flush=True)


def capture(root, stage, lib, jobs):
    cfg, draw = inputs(root, stage, lib)
    task = develop if stage == "development" else held_history
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        result = list(pool.map(task, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"]))
    durable(root / "capture.json", {"history": result, "workers": jobs})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("prepare", "capture"):
        q = sub.add_parser(command)
        q.add_argument("root", type=Path)
        q.add_argument("stage", choices=tuple(INTERVAL))
        q.add_argument("--library", type=Path, required=True)
        if command == "prepare":
            q.add_argument("prior", type=Path)
            q.add_argument("--development", type=Path)
        else:
            q.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.root, a.stage, a.prior, a.library, a.development)
    else:
        capture(a.root, a.stage, a.library, a.jobs)
