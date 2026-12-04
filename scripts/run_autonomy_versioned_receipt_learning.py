"""Learn from arrived receipts owned by older contracts, under the same slot budget."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from json import loads
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed as receipt_closed
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL
from scripts.run_autonomy_composed_weight_refresh import NUMERIC, WeightDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_weight_receipt_forks import forecast
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_weight_receipt_forks import candidate


STUDY = "late-version-evidence-and-learned-acquisition-v1"
ARMS = ("fast-rule", "fast-learned", "fast-late", "fast-late-reuse", "fast-learned-late-reuse")
PRIMARY = ARMS[-1]
LEARNED = (ARMS[1], PRIMARY)
LATE = ARMS[2:]
REUSE = ARMS[-2:]
HISTORIES = 18
RANGE = (3_984_000_000, 3_985_000_000)
LATE_TEMPER = .5
REUSE_LEVEL = .65
SOURCES = ("scripts/run_autonomy_versioned_receipt_learning.py",
           "scripts/run_autonomy_composed_weight_refresh.py", "scripts/run_autonomy_weight_receipt_forks.py",
           "scripts/verify_autonomy_weight_receipt_forks.py", "scripts/autonomy_composed_receipt_model.py",
           "scripts/autonomy_composed_rank.py", "docs/autonomy-versioned-receipt-learning.md")


def seal(root, parent):
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES], text=True).strip()
    fit = read(parent / "fit.json")
    assert fit["parent"] == sha(parent / "input.json")
    assert set(fit["model"]) == set(map(str, CLOCK))
    assert sha(parent / "fit.json") == sha(parent / "replayed-fit.json")
    root.mkdir()
    cfg = {"name": STUDY, "source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "files": {p: sha(Path(p)) for p in SOURCES}, "parent": fit["parent"],
           "training_audit": sha(parent / "audit.json"), "price": read(parent / "method.json")["price"],
           "arms": [*ARMS, NUMERIC, *NUMERICAL], "phases": EPOCHS, "tasks": STEPS, "restart": MID,
           "late_temper": LATE_TEMPER, "reuse_level": REUSE_LEVEL, "bootstrap": 1869171456}
    durable(root / "method.json", cfg)
    durable(root / "fit.json", fit)
    seeds = draw_history_keys(RANGE, HISTORIES)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in ("method.json", "fit.json", "draw.json")})
    print("Sealed version and late-receipt development", sha(root / "input.json"), flush=True)


def inputs(root):
    assert all(sha(root / p) == h for p, h in read(root / "input.json").items())
    cfg, fit, draw = (read(root / p) for p in ("method.json", "fit.json", "draw.json"))
    assert cfg["name"] == STUDY and cfg["parent"] == fit["parent"] and cfg["arms"] == [*ARMS, NUMERIC, *NUMERICAL]
    assert (cfg["tasks"], cfg["phases"], cfg["restart"]) == (STEPS, EPOCHS, MID)
    assert (cfg["late_temper"], cfg["reuse_level"]) == (LATE_TEMPER, REUSE_LEVEL)
    assert len(set(draw["seeds"])) == HISTORIES
    assert sorted(draw["errors"].values()) == [16 * k for k in range(3) for _ in range(HISTORIES // 3)]
    assert all(sha(Path(p)) == h for p, h in cfg["files"].items())
    return cfg | {"profile": fit["model"]}, draw


def contract(item):
    era, left, right = item[:3]
    return f"{chr(65 + left)}/{chr(75 + right)}:{era}"


def reweight(mass, expected, result, error):
    tilt = np.where(expected == result, 1. - error, error) ** LATE_TEMPER
    return (mass * tilt) / float(mass @ tilt)


class VersionDriver(WeightDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg):
        super().__init__(seed, "quantile-fast", world, truth, faults, cfg)
        self.policy = arm
        self.old_attempts = 0
        self.old_updates = 0
        self.reuses = 0

    def update_older(self, clock, bit, item, answer):
        key = contract(item)
        if key not in self.published_mass:
            return
        weights = np.asarray(self.published_mass[key])
        vectors = np.asarray(self.fake_factors[key])
        agrees = item[4][choices(vectors, item[3], item[-1])] == answer
        error = float(self.learner.rates @ self.learner.prior)
        assert 0. < error < .5
        belief = float(error + (1. - 2. * error) * (weights @ agrees))
        updated = bool(agrees.any() and not agrees.all())
        self.old_attempts += 1
        if updated:
            final = reweight(weights, agrees, bit, error)
            self.published_mass[key] = final.tolist()
            self.old_updates += 1
        self.events.append({"older": key, "clock": clock, "sample": clock - DELAY,
                            "answer": answer, "received": bit, "probability": round(belief, 11),
                            "error": round(error, 14), "updated": updated,
                            "mass": stamp(self.published_mass[key])})

    def step(self, clock):
        arrived = self.pending.get(clock)
        if self.policy in LATE and arrived is not None:
            item, answer = self.learner.pending[clock - DELAY]
            if item is not None and (item[0] != self.epoch or self.learner.closed):
                self.update_older(clock, arrived, item, answer)
        super().step(clock)

    def start(self, era, card):
        super().start(era, card)
        if self.policy not in REUSE:
            return
        actor = self.learner
        assert not actor.samples and not actor.log_weight.any()
        prefix = self.active.rsplit(":", 1)[0] + ":"
        matched = [name for name in self.published_mass if name.startswith(prefix)]
        if not matched or actor.enabled:
            return
        key = max(matched, key=lambda k: int(k.rsplit(":", 1)[1]))
        refined = np.asarray(self.published_mass[key]) @ np.asarray(self.fake_factors[key])
        base = actor.prior_mean.copy()
        actor.prior_mean = np.round((1. - REUSE_LEVEL) * base + REUSE_LEVEL * .88 * refined, 8)
        actor.points = np.round(actor.prior_mean + actor.rng(0).normal(size=actor.points.shape) @ actor.chol.T, 8)
        self.reuses += 1
        self.events.append({"clock": era * PERIOD, "reopen": key, "position": self.active,
                            "old_mean": base.tolist(), "new_mean": actor.prior_mean.tolist()})

    def buy(self, clock):
        raw = self.world["offer"][str(clock)]
        menu = [example(card) for card in raw]
        learned = self.policy in LEARNED and self.recipe["profile"][str(clock % PERIOD)]["eligible"]
        if learned:
            baseline, x, _ = forecast(self.learner, menu, clock)
            choice, evaluation = candidate(self.recipe["profile"][str(clock % PERIOD)], baseline, x)
        else:
            baseline = choice = int(first_passage(self.learner, menu, clock)[1:, -2].argmin())
            evaluation = None
        answer = independent_answer(raw[choice], self.truth)
        self.learner.certify_raw(menu[choice], answer)
        self.certificates += 1
        self.cost += 1
        self.actions.append([clock, baseline, choice, evaluation])
        self.train(clock, "certificate", support(self.learner), paid=choice, verdict=answer,
                   card=stamp(raw[choice]))
        return choice, answer

    def checkpoint(self):
        return super().checkpoint() | {"policy": self.policy, "late_counts": [self.old_attempts, self.old_updates, self.reuses]}

    def restore(self, state):
        assert self.policy == state["policy"]
        self.old_attempts, self.old_updates, self.reuses = state["late_counts"]
        super().restore(state)


def evaluate(cfg, draw, seed, arm):
    if arm not in ARMS:
        return receipt_closed(cfg, draw, seed, arm)
    world, truth, errors = binding(draw, seed)
    driver = VersionDriver(seed, arm, world, truth, errors, cfg)
    for t in range(MID):
        driver.step(t)
    frozen = loads(canonical(driver.checkpoint()))
    earlier = driver.rows, driver.actions, driver.events
    driver = VersionDriver(seed, arm, world, truth, errors, cfg)
    driver.restore(frozen)
    assert driver.checkpoint() == frozen
    for t in range(MID, STEPS):
        driver.step(t)
    final = [driver.panel(e, closed=True) for e in range(EPOCHS)]
    return {"rows": earlier[0] + driver.rows, "actions": earlier[1] + driver.actions,
            "events": earlier[2] + driver.events, "milestones": driver.milestones,
            "mid": stamp(frozen), "terminal": driver.checkpoint(), "old_final": final}


def work(root, cfg, draw, seed):
    start = monotonic()
    block = {arm: evaluate(cfg, draw, seed, arm) for arm in cfg["arms"]}
    path = root / f"run-{seed}.json.gz"
    save_gzip(path, block)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6)}


def run(root, jobs):
    cfg, draw = inputs(root)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        trace = list(pool.map(work, [root] * HISTORIES, [cfg] * HISTORIES, [draw] * HISTORIES, draw["seeds"]))
    for item in trace:
        print("Versioned receipt history complete", item, flush=True)
    durable(root / "capture.json", {"jobs": jobs, "history": trace})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare","run"))
    p.add_argument("root", type=lambda path: Path(path).resolve())
    p.add_argument("--parent", type=lambda path: Path(path).resolve())
    p.add_argument("--jobs", type=int, default=5)
    a = p.parse_args()
    if a.command == "prepare":
        seal(a.root, a.parent)
    else:
        run(a.root, a.jobs)
