"""Capture matched lawful receipt actions and independently drawn long streams."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_output_factors import CAPACITY, WIDTH
from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, stamp
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_temperature import POWERS, decide, effective_error, fit_policy, statistics
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_condition_before_projection import Driver as OpeningDriver, WRITE, transport_inputs
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_hidden_rank_bank import FullDriver, MID, STEPS, binding
from scripts.run_autonomy_late_numeric_long import CONTROLS, REFERENCE as OPENING_REFERENCE, fields, physical_state, readback
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_physical_projection_init import device
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "lawful-receipt-power-and-preservation-v1"
REFERENCE = "compressed-full"
CONDITIONED = "conditioned-full"
HALF = "conditioned-half"
KEEP = "conditioned-keep"
RANDOM = "conditioned-random"
PRIMARY = "conditioned-learned"
COMPRESSED = "compressed-learned"
MODES = {REFERENCE: "full", CONDITIONED: "full", HALF: "half", KEEP: "keep",
         RANDOM: "random", PRIMARY: "learned", COMPRESSED: "learned"}
PROGRAM_ARMS = (*MODES, *CONTROLS)
CUDA_ARMS = (REFERENCE, CONDITIONED, HALF, PRIMARY, *CONTROLS)
RANGES = {"development": (4_029_000_000, 4_030_000_000), "program": (4_030_000_000, 4_031_000_000),
          "cuda": (4_031_000_000, 4_032_000_000)}
COUNTS = {"development": 24, "program": 24, "cuda": 6}
ROOTS = (2, 5, 7, 9, 11, 13, 16, 18)
OFFSETS = (4, 5, 7, 10, 12, 15, 16, 18, 20, 22, 23)
BOOTSTRAP = 51072263
TRACE_FIELDS = ("rows", "events", "actions", "receipts", "opens", "proofs", "first_writes", "decisions")
FILES = ("docs/autonomy-receipt-temperature.md", "scripts/autonomy_receipt_temperature.py",
         "scripts/run_autonomy_receipt_temperature.py", "scripts/verify_autonomy_receipt_temperature.py",
         "scripts/run_autonomy_condition_before_projection.py", "scripts/autonomy_condition_before_projection.py",
         "scripts/run_autonomy_late_numeric_long.py", "scripts/autonomy_composed_initialized_bank.py",
         "scripts/autonomy_composed_weighted_output_factors.py", "scripts/run_autonomy_physical_projection_init.py")


class Driver(OpeningDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        opening = OPENING_REFERENCE if arm in (REFERENCE, COMPRESSED) else WRITE
        super().__init__(seed, opening, world, truth, faults, cfg, invoke)
        self.receipt_arm = arm
        self.fit = cfg.get("receipt_fit", {"enabled": False})
        self.receipts = []
        self.forced_receipt = None

    def arriving(self, clock):
        bit = self.pending.get(clock)
        if bit is not None and self.active is not None and self.certificates and self.epoch == clock // PERIOD:
            item, answer = self.learner.pending[clock - DELAY]
            if item is not None and item[0] == self.epoch:
                return item, answer, bit
        return None

    def train(self, clock, evidence, points, **detail):
        super().train(clock, evidence, points, **detail)
        assert self.events[-1]["clock"] == clock and "write" in self.events[-1]
        self.events[-1]["support"] = self.coefficients[self.active]
        self.events[-1]["start_mass"] = self.active_mass.tolist()

    def step(self, clock):
        self.clock = clock
        release = self.arriving(clock)
        if release is not None:
            self.update_receipt(clock, *release)
        FullDriver.step(self, clock)

    def update_receipt(self, clock, item, answer, bit):
        weights = self.active_mass
        learner = self.learner
        side = np.asarray(self.coefficients[self.active])
        mask = item[4][choices(side, item[3], item[-1])] == answer
        numeric_mask = item[4][choices(learner.points, item[3], item[-1])] == answer
        error = float(learner.rates @ learner.prior)
        numeric = float(learner.weights() @ numeric_mask)
        conditioned = bool(self.first_writes and self.first_writes[-1]["clock"] // PERIOD == self.epoch
                           and self.first_writes[-1]["used"])
        offset = clock % PERIOD
        signal = statistics(weights, mask, numeric, bit, error, offset, conditioned)
        action, values = (0, [0.] * len(POWERS)) if offset in SCHEDULE else decide(
            MODES[self.receipt_arm], signal, self.fit, self.seed, clock)
        if self.forced_receipt is not None:
            assert self.forced_receipt[0] == clock and offset not in SCHEDULE
            action = self.forced_receipt[1]
            self.forced_receipt = None
        power = POWERS[action]
        adjusted = effective_error(error, power)
        if self.physical_mode:
            reply = self.call("observe", scope=self.active, **fields(item), answer=answer, bit=bit,
                              error=adjusted, power=1., enable=power != 0.)
            self.active_mass = np.asarray(reply["mass"])
        elif power:
            self.active_mass = weights * np.where(mask == bit, 1. - adjusted, adjusted)
            self.active_mass /= self.active_mass.sum()
        self.weight_updates += int(power != 0.)
        self.receipts.append({"clock": clock, "answer": answer, "bit": bit, "signal": signal, "error": error,
                              "numeric": numeric, "action": action, "values": values})

    def checkpoint(self):
        return super().checkpoint() | {"receipt_arm": self.receipt_arm}

    def restore(self, state):
        assert state["receipt_arm"] == self.receipt_arm
        super().restore(state)


def fork_receipt(parent, clock, draw, seed):
    state = stamp(parent.learner.save()), stamp(parent.active_mass.tolist())
    era = clock // PERIOD
    limit = (era + 1) * PERIOD
    samples = witness(draw, seed, era, parent.world["tasks"][era * PERIOD])
    branches = []
    for action in range(len(POWERS)):
        child = fork(parent)
        child.receipts, child.opens, child.proofs, child.first_writes = [], [], [], parent.first_writes[-1:]
        child.forced_receipt = clock, action
        for t in range(clock, limit):
            child.step(t)
        key = scope(child.world["tasks"][era * PERIOD])
        settled = child.fake_factors[key], child.published_mass[key]
        saved = assess(samples, *map(np.asarray, settled), child.truth)
        reached = child.milestones[era]
        info = child.receipts[0]
        branches.append({"receipt": info, "rows": child.rows, "milestone": reached, "head": list(settled),
                         "value": [sum(r[1] == r[2] for r in child.rows),
                                   PERIOD + len(CLOCK) if reached is None else reached[1], saved]})
    assert all(leaf["receipt"]["signal"] == branches[0]["receipt"]["signal"] for leaf in branches)
    assert state == (stamp(parent.learner.save()), stamp(parent.active_mass.tolist()))
    return {"clock": clock, "state": list(state), "receipt": branches[0]["receipt"], "branches": branches}


def make(cfg, draw, seed, arm, invoke=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, invoke)


def simulate(cfg, draw, seed, arm, develop=False):
    run = make(cfg, draw, seed, arm)
    anchors = []
    for t in range(STEPS):
        if t == MID:
            first = run
            run, middle = switch_session(run, lambda: make(cfg, draw, seed, arm))
        era, offset = divmod(t, PERIOD)
        if develop and era in ROOTS and offset in OFFSETS and run.arriving(t) is not None:
            anchors.append(fork_receipt(run, t, draw, seed))
        run.step(t)
    result = {k: getattr(first, k) + getattr(run, k) for k in TRACE_FIELDS}
    for anchor in anchors:
        t = anchor["clock"]
        assert anchor["branches"][0]["rows"] == result["rows"][t:(t // PERIOD + 1) * PERIOD]
    return result | {"mid": middle, "terminal": run.checkpoint(),
                     "milestones": run.milestones, "closed": [run.panel(e, closed=True) for e in range(EPOCHS)],
                     "anchors": anchors}


def physical_part(cfg, draw, seed, arm, index, call, first=None):
    run = make(cfg, draw, seed, arm, call)
    assert (first is None) == (index == 0)
    if first is None:
        assert run.call("reset") is True
    else:
        run.restore(first["state"])
        assert run.checkpoint() == first["state"]
        assert run.call("restore", name=f"{seed}-{arm}-{MID}") == run.slots
        assert run.call("audit") == first["audit"]
    for t in range(index * MID, (index + 1) * MID):
        run.step(t)
    state, audit = physical_state(run)
    saved = run.call("save", name=f"{seed}-{arm}-{(index + 1) * MID}")
    return {"seed": seed, "arm": arm, "part": index, "state": state, "audit": audit,
            "weights": saved, "rpcs": run.rpcs} | {k: getattr(run, k) for k in TRACE_FIELDS}


def metadata(stage):
    arms = CUDA_ARMS if stage == "cuda" else PROGRAM_ARMS
    return {"name": NAME, "stage": stage, "range": list(RANGES[stage]), "count": COUNTS[stage],
            "arms": list(arms), "tasks": STEPS, "periods": EPOCHS, "restart": MID, "slots": CAPACITY, "width": WIDTH,
            "roots": list(ROOTS), "offsets": list(OFFSETS), "bootstrap": BOOTSTRAP}


def inputs(root, parent, physical, library):
    method, draw = (read(root / n) for n in ("method.json", "draw.json"))
    stage = method["stage"]
    wanted = ["draw.json", "method.json"] + ([] if stage == "development" else ["fit.json"])
    assert read(root / "input.json") == {k: sha(root / k) for k in wanted}
    assert all(method[k] == v for k, v in metadata(stage).items())
    assert set(method["files"]) == set(FILES) and all(sha(Path(k)) == v for k, v in method["files"].items())
    assert method["parent"] == sha(parent / "input.json") and method["physical"] == sha(physical / "input.json")
    cfg, _ = transport_inputs(parent, "held", library)
    assert method["library"] == cfg["library"] and method["base"] == read(physical / "method.json")["base"]
    keys = draw["seeds"]
    assert len(keys) == len(set(keys)) == COUNTS[stage] and all(k in range(*RANGES[stage]) for k in keys)
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(keys)}
    if stage != "development":
        cfg["receipt_fit"] = read(root / "fit.json")
    return method, draw, cfg


def records(root, draw, stage):
    captured = read(root / "capture.json")
    assert captured["input"] == sha(root / "input.json")
    assert [q["seed"] for q in captured["history"]] == draw["seeds"]
    for i, record in enumerate(captured["history"]):
        stem = "branch" if stage == "development" else "run"
        path = root / f"{stem}-{record['seed']}.json.gz"
        assert sha(path) == record["file"]
        yield i, record["seed"], load_gzip(path)


def training(root, draw):
    return [{"fold": i // 3 % 4, "anchors": raw["anchors"]}
            for i, _, raw in records(root, draw, "development")]


def prepare(args):
    cfg, _ = transport_inputs(args.parent, "held", args.library)
    assert read(args.parent / "audit.json")["input"] == sha(args.parent / "input.json")
    assert read(args.physical / "input.json")["method.json"] == sha(args.physical / "method.json")
    assert not check_output(["git", "status", "--porcelain", "--", *FILES])
    method = metadata(args.stage) | {"parent": sha(args.parent / "input.json"), "library": cfg["library"],
                                    "physical": sha(args.physical / "input.json"),
                                    "base": read(args.physical / "method.json")["base"],
                                    "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                                    "files": {p: sha(Path(p)) for p in FILES}}
    root = args.root
    root.mkdir()
    names = ["method.json", "draw.json"]
    if args.stage != "development":
        dev, draw, _ = inputs(args.development, args.parent, args.physical, args.library)
        assert dev["stage"] == "development" and dev["files"] == method["files"]
        method |= {"development": sha(args.development / "input.json"),
                   "training": sha(args.development / "capture.json")}
        durable(root / "fit.json", fit_policy(training(args.development, draw)))
        names.append("fit.json")
    durable(root / "method.json", method)
    keys = draw_history_keys(RANGES[args.stage], COUNTS[args.stage])
    durable(root / "draw.json", {"seeds": keys, "nonce": token_hex(24),
                                 "errors": {str(s): 16 * (i % 3) for i, s in enumerate(keys)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {k: sha(root / k) for k in names})
    print("Sealed receipt weighting", args.stage, sha(root / "input.json"), flush=True)


def numeric(root, cfg, draw, seed, mode):
    started = monotonic()
    if mode == "development":
        result = simulate(cfg, draw, seed, CONDITIONED, True)
    else:
        arms = PROGRAM_ARMS if mode == "program" else CONTROLS
        result = {a: closed(cfg, draw, seed, a) if a in CONTROLS else simulate(cfg, draw, seed, a) for a in arms}
    stem = "branch" if mode == "development" else "run"
    file = root / f"{stem}-{seed}.json.gz"
    save_gzip(file, result)
    print("Sealed program records", mode, seed, flush=True)
    return {"seed": seed, "file": sha(file), "seconds": round(monotonic() - started, 6)}


def capture_cuda(args, method, draw, cfg):
    data, workers = {}, []
    (args.root / "weights").mkdir()
    arms = [k for k in method["arms"] if k not in CONTROLS]
    for half in (0, 1):
        with device(args, half, method) as (identity, call):
            workers.append(identity)
            for seed in draw["seeds"]:
                for arm in arms:
                    name = f"{seed}-{arm}"
                    previous = load_gzip(args.root / f"{name}-0.json.gz") if half else None
                    result = physical_part(cfg, draw, seed, arm, half, call, previous)
                    file = args.root / f"{name}-{half}.json.gz"
                    save_gzip(file, result)
                    data[file.name] = sha(file)
                print("Captured CUDA receipt weighting", half, seed, flush=True)
    with device(args, 2, method) as (identity, call):
        workers.append(identity)
        for seed in draw["seeds"]:
            for arm in arms:
                name = f"{seed}-{arm}"
                prior = load_gzip(args.root / f"{name}-1.json.gz")
                file = args.root / f"{name}-readback.json.gz"
                save_gzip(file, readback(call, draw, seed, arm, prior))
                data[file.name] = sha(file)
            print("Verified real CUDA restore and cold votes", seed, flush=True)
    return data, workers


def capture(args):
    started = monotonic()
    method, draw, cfg = inputs(args.root, args.parent, args.physical, args.library)
    assert method["stage"] == args.stage and not (args.root / "capture.json").exists()
    if args.stage == "cuda":
        assert all(sha(args.source / k) == v for k, v in method["files"].items())
        catalog, workers = capture_cuda(args, method, draw, cfg)
    else:
        catalog, workers = {}, []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(numeric, args.root, cfg, draw, seed, args.stage) for seed in draw["seeds"]]
        history = [f.result() for f in futures]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": history, "physical": catalog,
                                        "workers": workers, "seconds": round(monotonic() - started, 6)})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=tuple(RANGES))
    for option in ("parent", "library", "development", "physical", "model", "source", "launcher"):
        p.add_argument("--" + option, type=Path)
    p.add_argument("--site", type=Path, action="append", default=[])
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    (prepare if a.command == "prepare" else capture)(a)
