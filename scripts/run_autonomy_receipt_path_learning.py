"""Separate opening effects and learn actions that transfer across legal futures."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import FIXED, MASS, WIDTH, support
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import canonical, durable
from scripts.autonomy_opening_parameter_control import pick
from scripts.autonomy_rank_factor_posterior import use
from scripts.autonomy_receipt_path_learning import (
    CHECK, TRAIN, choose_probe, fit_development, purchase_node, write_node,
)
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, sample_span, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import CONTROLS, Driver as CovarianceDriver
from scripts.run_autonomy_early_factor_learning import EARLY, ROOTS, STAGES, Driver as EarlyDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_moment_proof import FEE_CAP, fork, switch_session
from scripts.run_autonomy_opening_parameter_control import PRIMARY as PREVIOUS, evaluate as previous_evaluate
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "matched-receipt-paths-and-repeated-futures-v1"
FIXED_WRITE = "current-only-second-write"
LEARN_WRITE = "learned-second-write"
EVSI = "public-probe-purchase"
LEARN_BUY = "learned-suffix-purchase"
PRIMARY = "learned-suffix-purchase-and-write"
ARMS = (COMBINED, EARLY, PREVIOUS, FIXED_WRITE, LEARN_WRITE, EVSI, LEARN_BUY, PRIMARY, *CONTROLS)
BUY = (EVSI, LEARN_BUY, PRIMARY)
WRITE = (FIXED_WRITE, LEARN_WRITE, PRIMARY)
MATRIX = tuple(product((0, 1), repeat=3))
TAILS = (0, *TRAIN, *CHECK)
COUNT = 24
INTERVAL = {"development": (4_013_000_000, 4_014_000_000), "held": (4_014_000_000, 4_015_000_000)}
BOOTSTRAP = 38104419
SOURCES = (
    "docs/autonomy-receipt-path-learning.md", "scripts/autonomy_receipt_path_learning.py",
    "scripts/run_autonomy_receipt_path_learning.py", "scripts/verify_autonomy_receipt_path_learning.py",
    "scripts/run_autonomy_opening_parameter_control.py", "scripts/autonomy_opening_parameter_control.py",
    "scripts/run_autonomy_early_factor_learning.py", "scripts/autonomy_early_factor_learning.py",
    "scripts/run_autonomy_composed_multisuffix.py", "scripts/autonomy_blocked_factor_posterior.cpp",
    "scripts/autonomy_blocked_factor_posterior.py", "scripts/autonomy_rank_factor_posterior.cpp",
    "scripts/autonomy_rank_factor_posterior.py", "scripts/verify_autonomy_covariance_calibration.py",
)


class Driver(EarlyDriver):
    def __init__(self, seed, variant, world, truth, faults, cfg):
        super().__init__(seed, COMBINED if variant == COMBINED else EARLY, world, truth, faults, cfg)
        self.variant = variant
        self.factorial = None
        self.fixed_choices = {}
        self.menu_at = None

    def refresh(self, clock):
        if self.factorial is None or not self.factorial[0]:
            return super().refresh(clock)
        offset = clock % PERIOD
        if offset in (0, FIXED[-1]):
            slot = int(offset == FIXED[-1])
            self.train(clock, "ordinary", support(self.learner), window=slot)
            self.write_windows.add(slot)

    def compact_opening(self):
        if self.factorial is not None and self.factorial[1] and self.certificates == 0:
            points, mass, _ = self.early.view(self.learner)
            return reduced_support(points, mass, WIDTH)
        return None

    def prediction(self, card, closed=False):
        if not closed and card["date"] == self.epoch:
            compact = self.compact_opening()
            if compact is not None:
                item = example(card)
                return int(score_set(compact, MASS, item[3], item[-1], item[4])), "compact-intervention"
        return super().prediction(card, closed)

    def panel(self, era, closed=False):
        compact = None if closed else self.compact_opening()
        if compact is None:
            return super().panel(era, closed)
        x, tie, codes, truth = self.grading[era]
        return int((score_set(compact, MASS, x, tie, codes) == truth).sum())

    def train(self, clock, evidence, points, **fields):
        enabled = self.use_head and clock % PERIOD == CLOCK[1]
        if not enabled or (self.factorial is None and self.variant not in WRITE):
            return super().train(clock, evidence, points, **fields)
        full, mass, law = self.early.view(self.learner)
        shared = reduced_support(full, mass, WIDTH)
        node = write_node(self.learner, full, mass, law, shared, points)
        if self.factorial is not None:
            selected = self.factorial[2]
        elif self.variant == FIXED_WRITE:
            selected = 1
        else:
            selected = pick(node, self.recipe["fit"]["profile"]["write"])
        self.decisions.append({"clock": clock, "write": node, "selected": selected})
        chosen = points if selected else shared
        CovarianceDriver.train(self, clock, evidence, chosen, early_write=law,
                               changed_write=not np.array_equal(chosen, points), **fields)

    def buy(self, clock):
        learned = self.use_head and self.variant in BUY
        if not learned and clock != self.menu_at and clock not in self.fixed_choices:
            return super().buy(clock)
        cards = self.world["offer"][str(clock)]
        offers = [example(c) for c in cards]
        node = None
        if learned or clock == self.menu_at:
            card = self.world["tasks"][clock]
            present = example(card) if card["date"] >= 0 else (-1,)
            node = purchase_node(self.learner, self.early, offers, present, clock)
        if clock in self.fixed_choices:
            selected = self.fixed_choices[clock]
        elif self.variant == EVSI:
            selected = choose_probe(node)
        else:
            selected = pick(node, self.recipe["fit"]["profile"][str(clock % PERIOD)])
        if node is not None:
            self.decisions.append({"clock": clock, "buy": node, "selected": selected})
        verdict = independent_answer(cards[selected], self.truth)
        self.learner.certify_raw(offers[selected], verdict)
        self.certificates += 1
        self.cost += 1
        self.actions.append([clock, selected, selected, None])
        self.train(clock, "certificate", support(self.learner), paid=selected, verdict=verdict, card=stamp(cards[selected]))
        return selected, verdict


def take(driver, begin, end):
    for t in range(begin, end):
        driver.step(t)


def outcome(run, era, key, target):
    theta, mass = run.fake_factors[key], run.published_mass[key]
    reached = run.milestones[era]
    result = [sum(row[1] == row[2] for row in run.rows), FEE_CAP if reached is None else reached[1],
              assess(target, np.asarray(theta), np.asarray(mass), run.truth)]
    return {"rows": run.rows, "target": reached, "points": theta, "mass": mass, "result": result,
            "writes": [e["clock"] for e in run.events if "write" in e]}


def matched_matrix(origin, begin, factual, target, key):
    end = begin + PERIOD
    fixed = {begin + c: factual[c][4] for c in CLOCK}
    matrix, anchor = [], None
    for assignment in MATRIX:
        child = fork(origin)
        child.factorial = assignment
        child.fixed_choices = fixed
        take(child, begin, end)
        cell = outcome(child, begin // PERIOD, key, target)
        matrix.append(cell)
        if assignment in MATRIX[:2]:
            node = child.decisions[0]["write"]
            if anchor is None:
                anchor = node
                assert cell["rows"] == factual
            else:
                assert node == anchor
    return {"clock": begin, "prefix": stamp(origin.checkpoint()), "write": anchor, "matrix": matrix, "menus": []}


def suffix_world(world, faults, draw, seed, clock, tail):
    if tail == 0:
        return world, faults
    era, step = divmod(clock, PERIOD)
    end = (era + 1) * PERIOD
    salt = draw["suffix"]
    tasks = sample_span(world["tasks"], seed, era, salt, "receipt-path", step, tail, clock + 1, end)
    rng = Random(f"receipt-path-noise:{salt}:{seed}:{clock}:{tail}")
    before = {t for t in faults if t < clock or t >= end}
    new = rng.sample(range(clock, end), len(faults) - len(before))
    return world | {"tasks": tasks}, before.union(new)


def matched_menus(origin, draw, seed, clock, target, key, factual):
    era = clock // PERIOD
    end = (era + 1) * PERIOD
    ledger = []
    node = None
    for tail in TAILS:
        world, faults = suffix_world(origin.world, origin.faults, draw, seed, clock, tail)
        branches = []
        for option in range(4):
            trial = fork(origin)
            trial.world, trial.faults = world, faults
            trial.fixed_choices = {clock: option}
            trial.menu_at = clock if option == 0 else None
            take(trial, clock, end)
            if option == 0:
                observed = trial.decisions[0]["buy"]
                if node is None:
                    node = observed
                assert node == observed
            result = outcome(trial, era, key, target)
            if tail == 0 and option == factual[0][4]:
                assert result["rows"] == factual and node["base"] == option
            branches.append(result)
        ledger.append(branches)
    return {"clock": clock, "decision": node, "tails": ledger}


def develop(root, cfg, draw, seed):
    started = monotonic()
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, EARLY, *fixture, cfg)

    live = create()
    roots, prefix = [], []
    for era in range(EPOCHS):
        begin, end = era * PERIOD, (era + 1) * PERIOD
        if begin == MID:
            prefix = live.rows
            live, middle = switch_session(live, create)
        if era not in ROOTS:
            take(live, begin, end)
            continue
        opening = fork(live)
        choices = []
        for clock in range(begin, end):
            if clock % PERIOD in CLOCK:
                choices.append((clock, fork(live)))
            live.step(clock)
        factual = live.rows[-PERIOD:]
        card = live.world["tasks"][begin]
        target, key = witness(draw, seed, era, card), scope(card)
        branch = matched_matrix(opening, begin, factual, target, key)
        branch["menus"] = [matched_menus(parent, draw, seed, t, target, key, factual[t - begin:])
                           for t, parent in choices]
        roots.append(branch)
    path = root / f"branch-{seed}.json.gz"
    save_gzip(path, {"seed": seed, "rows": prefix + live.rows, "roots": roots, "mid": middle,
                     "terminal": stamp(live.checkpoint()), "milestones": live.milestones, "error_count": len(fixture[2])})
    print("Completed causal and repeated-future histories", seed, flush=True)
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
    bank = [last.panel(e, closed=True) for e in range(EPOCHS)]
    assert bank == [last.released[str(e)] for e in range(EPOCHS)]
    return {"rows": first.rows + last.rows, "events": first.events + last.events, "actions": first.actions + last.actions,
            "decisions": first.decisions + last.decisions, "mid": middle, "closed": bank, "terminal": last.checkpoint(),
            "milestones": last.milestones}


def held_history(root, cfg, draw, seed):
    started = monotonic()
    path = root / f"run-{seed}.json.gz"
    save_gzip(path, {arm: evaluate(cfg, draw, seed, arm) for arm in ARMS})
    print("Completed frozen receipt path comparison", seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - started, 6)}


def metadata(stage):
    return {"name": NAME, "stage": stage, "tasks": STEPS, "periods": EPOCHS, "mid": MID, "count": COUNT,
            "interval": list(INTERVAL[stage]), "arms": list(ARMS), "roots": list(ROOTS), "steps": list(STAGES),
            "train": list(TRAIN), "check": list(CHECK), "matrix": [list(x) for x in MATRIX], "bootstrap": BOOTSTRAP}


def inputs(root, stage, lib):
    sealed = read(root / "input.json")
    assert set(sealed) == {"method.json", "draw.json", *(["fit.json"] if stage == "held" else [])}
    assert all(sha(root / name) == h for name, h in sealed.items())
    cfg, draw = (read(root / name) for name in ("method.json", "draw.json"))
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


def records(root, draw, name):
    descriptors = read(root / "capture.json")["history"]
    assert [x["seed"] for x in descriptors] == draw["seeds"]
    data = []
    for x in descriptors:
        p = root / f"{name}-{x['seed']}.json.gz"
        assert sha(p) == x["file"]
        data.append(load_gzip(p))
    return data


def prepare(root, stage, prior, lib, development):
    parent = sha(prior / "input.json")
    sealed = read(prior / "input.json")
    assert read(prior / "audit.json")["input"] == parent
    assert all(sha(prior / name) == h for name, h in sealed.items())
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES])
    cfg = metadata(stage) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                             "files": {p: sha(Path(p)) for p in SOURCES}, "parent": parent,
                             "previous_fit": read(prior / "fit.json"), "previous_fit_sha256": sealed["fit.json"],
                             "price": read(prior / "method.json")["price"], "library": sha(lib)}
    names = ["method.json", "draw.json"]
    root.mkdir()
    if stage == "held":
        assert development is not None
        initial, drawer = inputs(development, "development", lib)
        assert initial["files"] == cfg["files"] and initial["parent"] == parent
        cfg |= {"development": sha(development / "input.json"), "branches": sha(development / "capture.json")}
        durable(root / "fit.json", fit_development(records(development, drawer, "branch")))
        names.append("fit.json")
    durable(root / "method.json", cfg)
    seeds = draw_history_keys(INTERVAL[stage], COUNT)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24), "suffix": token_hex(24),
                                "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in names})
    print("Sealed causal and repeated-future experiment", stage, sha(root / "input.json"), flush=True)


def capture(root, stage, lib, jobs):
    cfg, draw = inputs(root, stage, lib)
    worker = develop if stage == "development" else held_history
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(worker, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"]))
    durable(root / "capture.json", {"history": results, "workers": jobs})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    for command in ("prepare", "capture"):
        q = subs.add_parser(command)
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
