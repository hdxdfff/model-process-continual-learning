"""Test a learned ordinal factor posterior on fixed receipts and fresh trajectories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from json import loads
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_joint_prior import pack_history, summary_source, unpack_history
from scripts.autonomy_composed_posterior import choices, score_set
from scripts.autonomy_composed_rank import CAP, CLOCK, DELAY, EPOCHS, PERIOD, canonical, example, stamp
from scripts.autonomy_composed_refresh_schedule import MASS
from scripts.autonomy_contract_prior_ablation import fresh_scope
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_rank_factor_posterior import (
    CALENDAR, JOINT_STEPS, KEPT, LADDERS, MODES, OPEN_STEPS, REFITS, TEMPERATURES, RankFactors, use,
)
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_covariance_calibration import CONTROLS, Driver as BaseDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_physical_reserved_write import ARMS as PHYSICAL_MODES, Driver as PhysicalDriver, inputs as physical_inputs
from scripts.verify_autonomy_physical_late_receipts import Trace
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "matched-posterior-transfer-v1"
PRIMARY = MODES[-1]
ARMS = (COMBINED, *MODES, *CONTROLS)
SHADOW = ("physical", "numerical", *(f"{m}/{width}" for m in MODES for width in ("full", "24")))
INTERVAL = (4_006_000_000, 4_007_000_000)
COUNT = 24
BOOTSTRAP = 64984314
SOURCES = (
    "docs/autonomy-rank-factor-posterior.md",
    "scripts/autonomy_rank_factor_posterior.cpp", "scripts/autonomy_rank_factor_posterior.py",
    "scripts/run_autonomy_rank_factor_posterior.py", "scripts/verify_autonomy_rank_factor_posterior.py",
    "scripts/autonomy_composed_joint_prior.py", "scripts/autonomy_composed_rank.py",
    "scripts/autonomy_composed_finite_prior.py", "scripts/autonomy_composed_receipt_model.py",
    "scripts/run_autonomy_covariance_calibration.py", "scripts/run_autonomy_physical_reserved_write.py",
    "scripts/run_autonomy_composed_weight_refresh.py", "scripts/verify_autonomy_covariance_calibration.py",
)


@dataclass(frozen=True)
class Study:
    name: str
    interval: tuple
    modes: tuple
    sources: tuple
    bootstrap: int
    posterior: type
    lanes: int = 1

    @property
    def arms(self):
        return (COMBINED, *self.modes, *CONTROLS)

    @property
    def shadow(self):
        return ("physical", "numerical", *(f"{m}/{w}" for m in self.modes for w in ("full", "24")))

    @property
    def primary(self):
        return self.modes[-1]


ORIGINAL = Study(NAME, INTERVAL, MODES, SOURCES, BOOTSTRAP, RankFactors)


def permitted(actor):
    return 5 <= actor.epoch < CALENDAR and fresh_scope(actor)


class Driver(BaseDriver):
    def __init__(self, seed, mode, world, truth, faults, cfg, study=ORIGINAL):
        super().__init__(seed, COMBINED, world, truth, faults, cfg)
        self.transfer_mode = mode
        self.factor_posterior = study.posterior(seed)
        self.study = study

    def start(self, era, card):
        super().start(era, card)
        if self.transfer_mode in self.study.modes and permitted(self.learner):
            self.events.append({"factor_open": self.factor_posterior.start(era, self.learner.scope,
                                                                          self.covariance.history)})
            assert self.covariance.maximum_private + self.factor_posterior.peak <= CAP

    def train(self, clock, evidence, points, **fields):
        mass = None
        if self.factor_posterior.active is not None and clock % PERIOD in REFITS:
            alternatives, trace = self.factor_posterior.refit(clock, self.learner, self.covariance.history)
            different, mass = alternatives[self.transfer_mode][1]
            weighted = not np.array_equal(mass, MASS)
            fields |= {"ordinal_factor": trace, "changed_write": weighted or not np.array_equal(points, different)}
            if weighted:
                fields["initial_mass"] = mass.tolist()
            points = different
        super().train(clock, evidence, points, **fields)
        if mass is not None:
            self.active_mass = mass.copy()

    def release(self, clock, panel):
        self.factor_posterior.close()
        super().release(clock, panel)

    def checkpoint(self):
        assert self.covariance.maximum_private + self.factor_posterior.peak <= CAP
        return super().checkpoint() | {"factor_posterior": self.factor_posterior.save()}

    def restore(self, state):
        self.factor_posterior.restore(state["factor_posterior"])
        super().restore(state)


class Shadow(PhysicalDriver):
    def __init__(self, *args, posterior, history, names=SHADOW):
        super().__init__(*args)
        self.transfer = posterior
        self.names = names
        self.history = history
        self.clock = None
        self.shadow = {}
        self.trace = []
        self.shadow_rows = []

    def start(self, era, card):
        super().start(era, card)
        if permitted(self.learner):
            self.trace.append({"opening": self.transfer.start(era, self.learner.scope, self.history)})

    def train(self, clock, evidence, points, **fields):
        super().train(clock, evidence, points, **fields)
        if self.transfer.active is not None and clock % PERIOD in REFITS:
            variants, mark = self.transfer.refit(clock, self.learner, self.history)
            self.trace.append({"refit": mark})
            self.shadow = {f"{name}/{width}": packed for name, prediction in variants.items()
                           for width, packed in zip(("full", "24"), prediction, strict=True)}

    def step(self, clock):
        self.clock = clock
        arriving = self.pending.get(clock)
        if self.shadow and arriving is not None:
            item, answer = self.learner.pending[clock - DELAY]
            if item is not None and item[0] == clock // PERIOD:
                rate = float(self.learner.rates @ self.learner.prior)
                for key, (points, mass) in self.shadow.items():
                    label = item[4][choices(points, item[3], item[-1])]
                    updated = mass * np.where((label == answer) == arriving, 1. - rate, rate)
                    self.shadow[key] = points, updated / updated.sum()
        super().step(clock)

    def prediction(self, card, closed=False):
        actual, route = super().prediction(card, closed)
        if self.shadow and card["date"] == self.epoch:
            item = example(card)
            alternatives = [int(score_set(*self.shadow[name], item[3], item[-1], item[4])) for name in self.names[2:]]
            self.shadow_rows.append([self.clock, [actual, self.learner.predict(item), *alternatives]])
        return actual, route

    def release(self, clock, panel):
        if self.epoch < CALENDAR:
            self.history[self.epoch] = summary_source(self.learner.scope, self.learner.samples)
        self.shadow.clear()
        self.transfer.close()
        super().release(clock, panel)


def physical_history(root, cfg, draw, record_hash, seed, study=ORIGINAL):
    started = monotonic()
    world = binding(draw, seed)
    output = {}
    for arm in PHYSICAL_MODES:
        rows, original, traces, history = [], [], [], {}
        posterior = study.posterior(seed)
        previous = None
        for half in (0, 1):
            path = root / f"run-{seed}-{arm}-{half}.json.gz"
            assert sha(path) == record_hash[path.name]
            archived = load_gzip(path)
            rpc = Trace(archived)
            shadow = Shadow(seed, arm, *world, cfg, rpc, posterior=posterior, history=history, names=study.shadow)
            if previous is None:
                assert shadow.call("reset") is True
            else:
                shadow.restore(previous["state"])
                assert shadow.call("restore", name=f"{seed}-{arm}-{MID}") == shadow.slots
                assert shadow.call("audit") == previous["audit"]
            for t in range(half * MID, (half + 1) * MID):
                shadow.step(t)
            assert shadow.rows == archived["rows"] and shadow.events == archived["events"]
            assert shadow.actions == archived["actions"] and shadow.allocations == archived["allocations"]
            assert shadow.checkpoint() == archived["state"] and shadow.call("audit") == archived["audit"]
            assert shadow.call("save", name=f"{seed}-{arm}-{(half + 1) * MID}") == archived["weights"]
            rpc.complete()
            for t, answers in shadow.shadow_rows:
                actual = archived["rows"][t - half * MID]
                assert [actual[1], actual[-1]] == answers[:2]
                rows.append([t, actual[2], answers])
            traces.extend(shadow.trace)
            original.extend(archived["rows"])
            archive = loads(canonical(posterior.save()))
            posterior = study.posterior(seed)
            posterior.restore(archive)
            assert posterior.save() == archive
            history = unpack_history(pack_history(history))
            previous = archived
        output[arm] = {"rows": rows, "traces": traces, "actual": stamp(original), "bytes": posterior.peak}
    print("Replayed fixed archived receipts through the ordinal posterior", seed, flush=True)
    return {"seed": seed, "cohort": "fixed-physical", "error_count": len(world[2]), "arms": output,
            "seconds": round(monotonic() - started, 6)}


def evaluate(cfg, draw, seed, arm, study=ORIGINAL):
    if arm in CONTROLS:
        return closed(cfg, draw, seed, arm)
    world = binding(draw, seed)

    def create():
        return Driver(seed, arm, *world, cfg, study)

    first = create()
    for t in range(MID):
        first.step(t)
    last, digest = switch_session(first, create)
    for t in range(MID, STEPS):
        last.step(t)
    panels = [last.panel(era, closed=True) for era in range(EPOCHS)]
    assert panels == [last.released[str(era)] for era in range(EPOCHS)]
    return {"rows": first.rows + last.rows, "events": first.events + last.events,
            "actions": first.actions + last.actions, "closed": panels, "mid": digest,
            "terminal": last.checkpoint(), "milestones": last.milestones}


def new_history(root, cfg, draw, seed, study=ORIGINAL):
    start = monotonic()
    data = {arm: evaluate(cfg, draw, seed, arm, study) for arm in study.arms}
    file = root / f"run-{seed}.json.gz"
    save_gzip(file, data)
    print("Completed matched-factor posterior closed history", seed, flush=True)
    return {"seed": seed, "file": sha(file), "seconds": round(monotonic() - start, 6)}


def metadata(study=ORIGINAL):
    return {"name": study.name, "tasks": STEPS, "periods": EPOCHS, "resume": MID, "count": COUNT,
            "interval": list(study.interval), "arms": list(study.arms), "shadow": list(study.shadow), "refits": list(REFITS),
            "ladders": LADDERS, "temperatures": TEMPERATURES, "kept": KEPT,
            "open_steps": OPEN_STEPS, "joint_steps": JOINT_STEPS, "bootstrap": study.bootstrap}


def prepare(root, physical, lib, study=ORIGINAL):
    cfg, previous = physical_inputs(physical)
    assert read(physical / "audit.json")["input"] == sha(physical / "input.json")
    assert not check_output(["git", "status", "--porcelain", "--", *study.sources])
    root.mkdir()
    info = metadata(study) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                         "files": {name: sha(Path(name)) for name in study.sources}, "price": cfg["price"],
                         "library": sha(lib), "physical": sha(physical / "input.json"),
                         "physical_capture": sha(physical / "capture.json")}
    durable(root / "method.json", info)
    seeds = draw_history_keys(study.interval, COUNT)
    assert not set(seeds) & set(previous["seeds"])
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {name: sha(root / name) for name in ("method.json", "draw.json")})
    print("Frozen rank-factor posterior and new full histories", sha(root / "input.json"), flush=True)


def inputs(root, physical, lib, study=ORIGINAL):
    frozen = read(root / "input.json")
    assert set(frozen) == {"method.json", "draw.json"}
    assert all(sha(root / p) == h for p, h in frozen.items())
    cfg, draw = (read(root / key) for key in ("method.json", "draw.json"))
    assert all(cfg[k] == v for k, v in metadata(study).items())
    assert set(cfg["files"]) == set(study.sources) and all(sha(Path(p)) == h for p, h in cfg["files"].items())
    assert cfg["physical"] == sha(physical / "input.json") and cfg["physical_capture"] == sha(physical / "capture.json")
    if lib is not None:
        assert cfg["library"] == sha(lib)
        use(lib.resolve())
    assert len(set(draw["seeds"])) == COUNT and all(study.interval[0] <= s < study.interval[1] for s in draw["seeds"])
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(draw["seeds"])}
    return cfg, draw


def capture(root, physical, lib, jobs, layer, study=ORIGINAL):
    cfg, draw = inputs(root, physical, lib, study)
    if layer == "physical":
        prior, previous = physical_inputs(physical)
        ledger = read(physical / "capture.json")["records"]
        seeds = previous["seeds"]
        n = len(seeds)
        with ProcessPoolExecutor(max_workers=min(jobs, n)) as pool:
            rows = list(pool.map(physical_history, [physical] * n, [prior] * n, [previous] * n,
                                 [ledger] * n, seeds, [study] * n))
        durable(root / "shadow.json", {"input": sha(root / "input.json"), "histories": rows})
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(new_history, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"], [study] * COUNT))
        durable(root / "capture.json", {"history": rows, "workers": jobs})


def main(study=ORIGINAL):
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "capture"):
        p = sub.add_parser(command)
        p.add_argument("root", type=Path)
        p.add_argument("physical", type=Path)
        p.add_argument("--library", type=Path, required=True)
        if command == "capture":
            p.add_argument("--jobs", type=int, default=8)
            p.add_argument("--layer", choices=("physical", "program"), required=True)
    a = parser.parse_args()
    if a.command == "prepare":
        prepare(a.root, a.physical, a.library, study)
    else:
        capture(a.root, a.physical, a.library, a.jobs, a.layer, study)


if __name__ == "__main__":
    main()
