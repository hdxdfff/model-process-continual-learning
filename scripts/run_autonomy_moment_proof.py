"""Fork one lawful certificate from matched states, then test frozen choices."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from json import loads
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_contract_prior_ablation import fresh_scope
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_moment_proof import FEE_WEIGHT, FOLDS, MARGINS, OBSERVER_POINTS, REGULARIZATION, compact_forecast, fit_branches, policy_choice
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_covariance_calibration import CONTROLS, Driver as CovarianceDriver, inputs as prior_inputs
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "lawful-compact-first-certificate-v1"
PRIMARY = "branch-fit"
CHOICES = ("same-observer", "fresh-observer", PRIMARY)
ARMS = (COMBINED, *CHOICES, *CONTROLS)
COUNT = 24
RANGE = (4_003_000_000, 4_004_000_000)
WINDOW = (5, 15)
FEE_CAP = PERIOD + len(CLOCK)
BOOTSTRAP = 51366149
SOURCES = (
    "docs/autonomy-moment-proof.md",
    "scripts/autonomy_moment_proof.py", "scripts/run_autonomy_moment_proof.py",
    "scripts/verify_autonomy_moment_proof.py", "scripts/run_autonomy_covariance_calibration.py",
    "scripts/autonomy_covariance_calibration.py", "scripts/run_autonomy_composed_weight_refresh.py",
    "scripts/run_autonomy_composed_receipt_model.py", "scripts/autonomy_composed_receipt_model.py",
    "scripts/autonomy_composed_refresh_schedule.py", "scripts/verify_autonomy_covariance_calibration.py",
)


def eligible(learner, clock):
    era, offset = divmod(clock, PERIOD)
    return offset == CLOCK[0] and WINDOW[0] <= era < WINDOW[1] and fresh_scope(learner)


class Driver(CovarianceDriver):
    def __init__(self, seed, policy, world, truth, faults, cfg):
        super().__init__(seed, COMBINED, world, truth, faults, cfg)
        self.policy = policy
        self.forced = None
        self.decisions = []

    def buy(self, clock):
        if self.forced is None and (self.policy == COMBINED or not eligible(self.learner, clock)):
            return super().buy(clock)
        cards = self.world["offer"][str(clock)]
        offered = [example(item) for item in cards]
        if self.forced is not None:
            assert self.forced[0] == clock
            pick = self.forced[1]
            self.forced = None
        else:
            baseline = int(first_passage(self.learner, offered, clock)[1:, -2].argmin())
            public = self.world["tasks"][clock]
            scores, work = compact_forecast(
                self.learner, offered, None if public["date"] < 0 else example(public), self.recipe["price"])
            pick = policy_choice(self.policy, baseline, scores, self.recipe["fit"])
            self.decisions.append({"clock": clock, "original": baseline, "choice": pick,
                                   "forecast": scores.tolist(), "work": work})
        # Everything below this point evaluates just the single legal choice.
        verdict = independent_answer(cards[pick], self.truth)
        self.learner.certify_raw(offered[pick], verdict)
        self.certificates += 1
        self.cost += 1
        self.actions.append([clock, pick, pick, None])
        self.train(clock, "certificate", support(self.learner), paid=pick, verdict=verdict, card=stamp(cards[pick]))
        return pick, verdict


class DevelopmentDriver(Driver):
    def __init__(self, seed, world, truth, faults, cfg):
        super().__init__(seed, COMBINED, world, truth, faults, cfg)
        self.forecast_at = None
        self.openings = []

    def buy(self, clock):
        if clock == self.forecast_at:
            self.forecast_at = None
            public = self.world["tasks"][clock]
            offers = [example(item) for item in self.world["offer"][str(clock)]]
            self.openings.append(compact_forecast(
                self.learner, offers, None if public["date"] < 0 else example(public), self.recipe["price"]))
        return super().buy(clock)


def fork(driver):
    shared = (driver.world, driver.truth, driver.faults, driver.recipe, driver.grading)
    memo = {id(value): value for value in shared}
    memo.update({id(value): [] for value in
                 (driver.events, driver.rows, driver.actions, driver.rpcs, driver.openings, driver.decisions)})
    return deepcopy(driver, memo)


def switch_session(driver, factory):
    state = loads(canonical(driver.checkpoint()))
    restored = factory()
    restored.restore(state)
    assert restored.checkpoint() == state
    return restored, stamp(state)


def development_history(prior, cfg, draw, seed, archived_sha):
    started = monotonic()
    source = prior / f"run-{seed}.json.gz"
    assert sha(source) == archived_sha
    archived = load_gzip(source)[COMBINED]
    fixture = binding(draw, seed)

    def create():
        return DevelopmentDriver(seed, *fixture, cfg)

    driver = create()
    windows = []
    for t in range(STEPS):
        if t == MID:
            driver, digest = switch_session(driver, create)
            assert digest == archived["mid"]
        if eligible(driver.learner, t):
            era = t // PERIOD
            last = (era + 1) * PERIOD
            original = archived["rows"][t][4]
            results = []
            for pick in range(len(fixture[0]["offer"][str(t)])):
                branch = fork(driver)
                branch.forced = t, pick
                if pick == original:
                    branch.forecast_at = t
                for clock in range(t, last):
                    branch.step(clock)
                assert branch.rows[0][4] == pick and branch.certificates == len(CLOCK)
                assert sum(row[4] is not None for row in branch.rows) == len(CLOCK)
                reached = branch.milestones[era]
                results.append({"hits": sum(row[1] == row[2] for row in branch.rows),
                                "early": sum(row[1] == row[2] for row in branch.rows[:CLOCK[1] - CLOCK[0]]),
                                "fee": FEE_CAP if reached is None else reached[1],
                                "target": reached, "panel": branch.released[str(era)],
                                "second": branch.rows[CLOCK[1] - CLOCK[0]][4],
                                "trajectory": stamp(branch.rows), "rows": branch.rows})
                if pick == original:
                    assert branch.rows == archived["rows"][t:last]
                    assert reached == archived["milestones"][era]
                    forecast, work = branch.openings[0]
            assert len(results) == 4
            windows.append({"clock": t, "original": original, "forecast": forecast.tolist(),
                            "work": work, "prefix_fee": driver.cost, "prefix_target": driver.milestones[era],
                            "open": stamp(driver.learner.save()), "results": results})
        driver.step(t)
        assert driver.rows[-1] == archived["rows"][t]
    assert driver.checkpoint() == archived["terminal"]
    print("Forked archived development history", seed, len(windows), flush=True)
    return {"seed": seed, "error_count": len(fixture[2]), "source": archived_sha, "windows": windows,
            "seconds": round(monotonic() - started, 6)}


def develop(prior, target, jobs):
    cfg, draw = prior_inputs(prior)
    records = read(prior / "capture.json")["history"]
    seeds = [r["seed"] for r in records]
    assert seeds == draw["seeds"] and not target.exists()
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES])
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        n = len(records)
        rows = list(pool.map(development_history, [prior] * n, [cfg] * n, [draw] * n,
                             seeds, [r["file"] for r in records]))
    durable(target, {"previous": sha(prior / "input.json"), "histories": rows})


def study_config():
    return {"name": NAME, "arms": list(ARMS), "tasks": STEPS, "phases": EPOCHS, "resume": MID,
            "count": COUNT, "draw_range": list(RANGE), "window": list(WINDOW), "bootstrap": BOOTSTRAP,
            "observers": OBSERVER_POINTS, "folds": FOLDS, "fee_weight": FEE_WEIGHT,
            "penalties": list(REGULARIZATION), "margins": list(MARGINS), "fee_cap": FEE_CAP}


def prepare(root, prior, development):
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES])
    branches = read(development)
    parent = sha(prior / "input.json")
    assert branches["previous"] == parent
    profile = fit_branches(branches["histories"])
    root.mkdir()
    durable(root / "fit.json", profile)
    durable(root / "method.json", study_config() | {
        "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {p: sha(Path(p)) for p in SOURCES}, "parent": parent,
        "development": sha(development), "price": read(prior / "method.json")["price"],
    })
    seeds = draw_history_keys(RANGE, COUNT)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                 "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {name: sha(root / name) for name in ("fit.json", "method.json", "draw.json")})
    print("Sealed first-certificate comparison", sha(root / "input.json"), flush=True)


def inputs(root):
    hashes = read(root / "input.json")
    assert set(hashes) == {"method.json", "draw.json", "fit.json"}
    assert all(sha(root / p) == h for p, h in hashes.items())
    cfg, draw = (read(root / p) for p in ("method.json", "draw.json"))
    assert all(cfg[k] == v for k, v in study_config().items())
    assert set(cfg["files"]) == set(SOURCES) and all(sha(Path(p)) == h for p, h in cfg["files"].items())
    assert len(set(draw["seeds"])) == COUNT and all(RANGE[0] <= s < RANGE[1] for s in draw["seeds"])
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(draw["seeds"])}
    return cfg | {"fit": read(root / "fit.json")}, draw


def evaluate(cfg, draw, seed, arm):
    if arm in CONTROLS:
        return closed(cfg, draw, seed, arm)
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, arm, *fixture, cfg)

    first = create()
    for t in range(MID):
        first.step(t)
    last, digest = switch_session(first, create)
    for t in range(MID, STEPS):
        last.step(t)
    panels = [last.panel(e, closed=True) for e in range(EPOCHS)]
    assert panels == [last.released[str(e)] for e in range(EPOCHS)]
    return {"rows": first.rows + last.rows, "actions": first.actions + last.actions,
            "events": first.events + last.events, "decisions": first.decisions + last.decisions,
            "milestones": last.milestones, "mid": digest, "terminal": last.checkpoint(), "closed": panels}


def held_history(root, cfg, draw, seed):
    started = monotonic()
    result = {arm: evaluate(cfg, draw, seed, arm) for arm in ARMS}
    file = root / f"run-{seed}.json.gz"
    save_gzip(file, result)
    print("Completed new first-certificate history", seed, flush=True)
    return {"seed": seed, "file": sha(file), "seconds": round(monotonic() - started, 6)}


def capture(root, jobs):
    cfg, draw = inputs(root)
    assert not (root / "capture.json").exists()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(held_history, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"]))
    durable(root / "capture.json", {"history": rows, "workers": jobs})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("develop", "prepare", "capture"):
        mode = sub.add_parser(action)
        mode.add_argument("root", type=Path)
        if action in ("develop", "prepare"):
            mode.add_argument("prior", type=Path)
        if action in ("develop", "capture"):
            mode.add_argument("--jobs", type=int, default=8)
        if action == "prepare":
            mode.add_argument("development", type=Path)
    args = parser.parse_args()
    if args.command == "develop":
        develop(args.prior, args.root, args.jobs)
    elif args.command == "prepare":
        prepare(args.root, args.prior, args.development)
    else:
        capture(args.root, args.jobs)
