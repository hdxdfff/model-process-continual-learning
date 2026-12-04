"""Fork the opening write and both legal purchases at identical prefixes."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import FIXED, support
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import canonical, durable
from scripts.autonomy_opening_parameter_control import (
    GUARDS, PENALTY, acquisition_features, blocked_profile, opening_features, pick,
)
from scripts.autonomy_rank_factor_posterior import use
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import CONTROLS
from scripts.run_autonomy_early_factor_learning import (
    EARLY, PRIMARY as PREVIOUS, ROOTS, STAGES, Driver as EarlyDriver, development_rows,
    evaluate as evaluate_previous,
)
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_moment_proof import FEE_CAP, fork, switch_session
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "opening-write-counterfactual-controller-v1"
OPEN = "fixed-opening"
RANDOM = "random-opening"
TIMING = "learned-opening"
BUY = "learned-purchases"
PRIMARY = "learned-opening-purchases"
MODES = (COMBINED, EARLY, OPEN, RANDOM, TIMING, BUY, PRIMARY)
ARMS = (*MODES, PREVIOUS, *CONTROLS)
COUNT = 24
INTERVAL = {"development": (4_011_000_000, 4_012_000_000), "held": (4_012_000_000, 4_013_000_000)}
BOOTSTRAP = 39251706
SOURCES = (
    "docs/autonomy-opening-parameter-control.md", "scripts/autonomy_opening_parameter_control.py",
    "scripts/run_autonomy_opening_parameter_control.py", "scripts/verify_autonomy_opening_parameter_control.py",
    "scripts/run_autonomy_early_factor_learning.py", "scripts/autonomy_early_factor_learning.py",
    "scripts/autonomy_rank_factor_posterior.cpp", "scripts/autonomy_rank_factor_posterior.py",
    "scripts/autonomy_blocked_factor_posterior.cpp", "scripts/autonomy_blocked_factor_posterior.py",
    "scripts/verify_autonomy_covariance_calibration.py", "scripts/run_autonomy_moment_proof.py",
)


class Driver(EarlyDriver):
    def __init__(self, seed, variant, world, truth, faults, cfg):
        super().__init__(seed, COMBINED if variant == COMBINED else EARLY, world, truth, faults, cfg)
        self.variant = variant
        self.opening_write = 0
        self.force_open = None
        self.record_nodes = False

    def start(self, era, card):
        super().start(era, card)
        self.opening_write = 0
        if self.early.active is None:
            assert self.force_open is None
            return
        if self.force_open is not None:
            self.opening_write = self.force_open
            self.force_open = None
        elif self.variant == OPEN:
            self.opening_write = 1
        elif self.variant == RANDOM:
            self.opening_write = Random(f"opening-budget:{self.seed}:{era}").randrange(2)
        node = None
        if self.record_nodes or self.variant in (TIMING, PRIMARY):
            current = example(card) if card["date"] >= 0 else (-1,)
            node = {"base": 0, "features": opening_features(self.learner, self.early, current)}
            if self.variant in (TIMING, PRIMARY):
                self.opening_write = pick(node, self.recipe["fit"]["profile"]["open"])
        self.decisions.append({"clock": era * PERIOD, "selected": self.opening_write, "open": node})

    def refresh(self, clock):
        offset = clock % PERIOD
        early = 0 if self.opening_write else FIXED[0]
        if offset == early or offset == FIXED[-1]:
            slot = int(offset == FIXED[-1])
            self.train(clock, "ordinary", support(self.learner), window=slot)
            self.write_windows.add(slot)

    def prediction(self, card, closed=False):
        if self.opening_write and self.certificates == 0 and card["date"] == self.epoch and not closed:
            item = example(card)
            theta = np.asarray(self.coefficients[self.active])
            return int(score_set(theta, self.active_mass, item[3], item[-1], item[4])), "parameters"
        return super().prediction(card, closed)

    def panel(self, era, closed=False):
        if self.opening_write and self.certificates == 0 and not closed:
            theta = np.asarray(self.coefficients[self.active])
            x, tie, codes, truth = self.grading[era]
            return int((score_set(theta, self.active_mass, x, tie, codes) == truth).sum())
        return super().panel(era, closed)

    def buy(self, clock):
        learned = self.early.active is not None and self.variant in (BUY, PRIMARY)
        if not learned and self.forced is None and not self.record_nodes:
            return super().buy(clock)
        cards = self.world["offer"][str(clock)]
        offered = [example(x) for x in cards]
        node = None
        stage = "first" if clock % PERIOD == CLOCK[0] else "second"
        if learned or self.record_nodes:
            present = self.world["tasks"][clock]
            current = example(present) if present["date"] >= 0 else (-1,)
            base, features = acquisition_features(self.learner, self.early, offered, current, clock)
            node = {"base": base, "features": features}
        if self.forced is not None:
            assert self.forced[0] == clock
            selected = self.forced[1]
            self.forced = None
        else:
            selected = pick(node, self.recipe["fit"]["profile"][stage]) if learned else node["base"]
        if node is not None:
            self.decisions.append({"clock": clock, "selected": selected, stage: node})
        verdict = independent_answer(cards[selected], self.truth)
        self.learner.certify_raw(offered[selected], verdict)
        self.certificates += 1
        self.cost += 1
        self.actions.append([clock, selected, selected, None])
        self.train(clock, "certificate", support(self.learner), paid=selected, verdict=verdict, card=stamp(cards[selected]))
        return selected, verdict

    def release(self, clock, panel):
        super().release(clock, panel)
        self.opening_write = 0


def take(driver, begin, end):
    for clock in range(begin, end):
        driver.step(clock)


def fork_period(driver, draw, seed, era, begin):
    end = begin + PERIOD
    marks = [begin + t for t in CLOCK]
    target = witness(draw, seed, era, driver.world["tasks"][begin])
    root = {"clock": begin, "prefix": stamp(driver.checkpoint()), "timings": []}
    for writing in (0, 1):
        opened = fork(driver)
        opened.record_nodes = True
        opened.force_open = writing
        take(opened, begin, marks[0])
        node = opened.decisions[0]["open"]
        assert opened.opening_write == writing and node["base"] == 0
        if writing == 1:
            assert root["node"] == node
        timing = {"opening": opened.rows, "purchases": []}
        root["node"] = node
        for option in range(4):
            purchased = fork(opened)
            purchased.record_nodes = option == 0
            purchased.forced = (marks[0], option)
            take(purchased, marks[0], marks[1])
            if option == 0:
                timing["next"] = purchased.decisions[0]["first"]
            first = {"middle": purchased.rows, "leaves": []}
            for tail in range(4):
                attempt = fork(purchased)
                attempt.record_nodes = tail == 0
                attempt.forced = (marks[1], tail)
                take(attempt, marks[1], end)
                if tail == 0:
                    first["next"] = attempt.decisions[0]["second"]
                key = scope(driver.world["tasks"][begin])
                theta = attempt.fake_factors[key]
                mass = attempt.published_mass[key]
                recall = assess(target, np.asarray(theta), np.asarray(mass), attempt.truth)
                rows = opened.rows + purchased.rows + attempt.rows
                bought = attempt.milestones[era]
                result = [sum(r[1] == r[2] for r in rows), FEE_CAP if bought is None else bought[1], recall]
                writes = [e["clock"] for d in (opened, purchased, attempt) for e in d.events if "write" in e]
                first["leaves"].append({"tail": attempt.rows, "result": result, "target": bought,
                                        "points": theta, "mass": mass, "writes": writes})
            timing["purchases"].append(first)
        root["timings"].append(timing)
    return root


def reference(root):
    timing = root["timings"][0]
    first = timing["purchases"][timing["next"]["base"]]
    leaf = first["leaves"][first["next"]["base"]]
    return timing["opening"] + first["middle"] + leaf["tail"], leaf


def develop(root, cfg, draw, seed):
    start = monotonic()
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, EARLY, *fixture, cfg)

    original = create()
    prior, roots = [], []
    for t in range(STEPS):
        if t == MID:
            prior = original.rows
            original, mid = switch_session(original, create)
        if t % PERIOD == 0 and t // PERIOD in ROOTS:
            roots.append(fork_period(original, draw, seed, t // PERIOD, t))
        original.step(t)
    rows = prior + original.rows
    for r in roots:
        archived, leaf = reference(r)
        first = r["clock"]
        assert archived == rows[first:first + PERIOD] and leaf["target"] == original.milestones[first // PERIOD]
    name = root / f"branch-{seed}.json.gz"
    data = {"seed": seed, "roots": roots, "rows": rows, "milestones": original.milestones, "mid": mid,
            "terminal": stamp(original.checkpoint()), "error_count": len(fixture[2])}
    save_gzip(name, data)
    print("Completed funding-matched opening/first/second branches", seed, flush=True)
    return {"seed": seed, "file": sha(name), "seconds": round(monotonic() - start, 6)}


def evaluate(cfg, draw, seed, variant):
    if variant in CONTROLS:
        return closed(cfg, draw, seed, variant)
    if variant == PREVIOUS:
        return evaluate_previous(cfg | {"fit": cfg["previous_fit"]}, draw, seed, variant)
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, variant, *fixture, cfg)

    first = create()
    take(first, 0, MID)
    last, mid = switch_session(first, create)
    take(last, MID, STEPS)
    archived = [last.panel(e, closed=True) for e in range(EPOCHS)]
    assert archived == list(last.released.values())
    return {"rows": first.rows + last.rows, "events": first.events + last.events, "actions": first.actions + last.actions,
            "choices": first.decisions + last.decisions, "mid": mid, "closed": archived, "terminal": last.checkpoint(),
            "milestones": last.milestones}


def evaluate_history(root, cfg, draw, seed):
    start = monotonic()
    file = root / f"run-{seed}.json.gz"
    save_gzip(file, {k: evaluate(cfg, draw, seed, k) for k in ARMS})
    print("Completed frozen opening-control closed history", seed, flush=True)
    return {"seed": seed, "file": sha(file), "seconds": round(monotonic() - start, 6)}


def metadata(stage):
    return {"name": NAME, "stage": stage, "tasks": STEPS, "periods": EPOCHS, "mid": MID, "count": COUNT,
            "interval": list(INTERVAL[stage]), "arms": list(ARMS), "roots": list(ROOTS), "steps": list(STAGES),
            "guards": list(GUARDS), "penalty": PENALTY, "bootstrap": BOOTSTRAP}


def inputs(root, stage, lib):
    sealed = read(root / "input.json")
    assert set(sealed) == {"method.json", "draw.json", *(["fit.json"] if stage == "held" else [])}
    assert all(sha(root / name) == h for name, h in sealed.items())
    cfg, draw = (read(root / name) for name in ("method.json", "draw.json"))
    assert all(cfg[k] == v for k, v in metadata(stage).items())
    assert set(cfg["files"]) == set(SOURCES) and all(sha(Path(p)) == h for p, h in cfg["files"].items())
    assert sha256(canonical(cfg["previous_fit"])).hexdigest() == cfg["previous_fit_sha256"]
    if lib is not None:
        assert cfg["library"] == sha(lib)
        use(lib.resolve())
    assert len(set(draw["seeds"])) == COUNT and all(INTERVAL[stage][0] <= s < INTERVAL[stage][1] for s in draw["seeds"])
    assert draw["errors"] == {str(seed): 16 * (i % 3) for i, seed in enumerate(draw["seeds"])}
    return cfg | ({"fit": read(root / "fit.json")} if stage == "held" else {}), draw


def prepare(root, prior, lib, stage, development):
    parent = sha(prior / "input.json")
    sealed = read(prior / "input.json")
    assert read(prior / "audit.json")["input"] == parent
    assert all(sha(prior / name) == h for name, h in sealed.items())
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES])
    root.mkdir()
    cfg = metadata(stage) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                             "files": {p: sha(Path(p)) for p in SOURCES}, "parent": parent,
                             "previous_fit": read(prior / "fit.json"), "previous_fit_sha256": sealed["fit.json"],
                             "price": read(prior / "method.json")["price"], "library": sha(lib)}
    names = ["method.json", "draw.json"]
    if stage == "held":
        assert development is not None
        previous, draw = inputs(development, "development", lib)
        assert previous["parent"] == parent and previous["files"] == cfg["files"]
        cfg |= {"development": sha(development / "input.json"), "branches": sha(development / "capture.json")}
        durable(root / "fit.json", blocked_profile(development_rows(development, draw)))
        names.append("fit.json")
    durable(root / "method.json", cfg)
    seeds = draw_history_keys(INTERVAL[stage], COUNT)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                "errors": {str(seed): 16 * (i % 3) for i, seed in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in names})
    print("Frozen joint opening-control study", stage, sha(root / "input.json"), flush=True)


def capture(root, stage, lib, jobs):
    cfg, draw = inputs(root, stage, lib)
    worker = develop if stage == "development" else evaluate_history
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(worker, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"]))
    durable(root / "capture.json", {"history": results, "workers": jobs})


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
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.prior, args.library, args.stage, args.development)
    else:
        capture(args.root, args.stage, args.library, args.jobs)
