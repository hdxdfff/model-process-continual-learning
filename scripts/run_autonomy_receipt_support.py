"""Capture period-level receipt strength and late support ablations."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_posterior import choices as winning
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, stamp
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_full_evidence_preflight import proposal
from scripts.autonomy_receipt_support_policy import HALF, choices, choose, encode, fit_policy
from scripts.autonomy_receipt_temperature import statistics
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_early_factor_learning import STAGES
from scripts.run_autonomy_full_evidence_development import reweight
from scripts.run_autonomy_late_numeric_long import CONTROLS, physical_state, readback
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_physical_projection_init import device
from scripts.run_autonomy_receipt_temperature import (
    CONDITIONED, HALF as RECEIPT_HALF, MID, STEPS, TRACE_FIELDS, Driver as ReceiptDriver, binding, scope, transport_inputs,
)
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "joint-receipt-and-late-support-v1"
DECISION = DELAY
LATE = (8, 17)
CAP = PERIOD + len(CLOCK)
FULL_ARM = "full-ordinary"
HALF_ARM = "half-ordinary"
PRIMARY = "learned-period"
MODES = dict(zip((FULL_ARM, HALF_ARM, "full-second", "half-second", "full-final",
                  "half-final", "full-both", "half-both"), range(8), strict=True))
MODES |= {"random-period": "random", "rule-period": "rule", PRIMARY: "learned"}
PROGRAM_ARMS = (*MODES, *CONTROLS)
CUDA_ARMS = (FULL_ARM, HALF_ARM, "full-both", "half-both", PRIMARY, *CONTROLS)
RANGES = {"development": (4_033_000_000, 4_034_000_000), "program": (4_034_000_000, 4_035_000_000),
          "cuda": (4_035_000_000, 4_036_000_000)}
COUNTS = {"development": 24, "program": 24, "cuda": 6}
BOOTSTRAP = 294604348
FIELDS = (*TRACE_FIELDS, "regimes", "late")
FILES = ("docs/autonomy-receipt-support.md", "scripts/autonomy_receipt_support_policy.py",
         "scripts/run_autonomy_receipt_support.py", "scripts/verify_autonomy_receipt_support.py",
         "scripts/run_autonomy_receipt_temperature.py", "scripts/verify_autonomy_receipt_temperature.py",
         "scripts/autonomy_full_evidence_preflight.py", "scripts/run_autonomy_full_evidence_development.py",
         "scripts/run_autonomy_condition_before_projection.py", "scripts/autonomy_composed_initialized_bank.py",
         "scripts/autonomy_composed_weighted_output_factors.py", "scripts/run_autonomy_physical_projection_init.py",
         "scripts/autonomy_receipt_support_pressure.py")


class Driver(ReceiptDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, CONDITIONED, world, truth, faults, cfg, invoke)
        self.regime = HALF
        self.receipt_arm = RECEIPT_HALF
        self.period_arm = arm
        self.period_fit = cfg.get("period_fit", {"enabled": False})
        self.override_regime = None
        self.regimes, self.late = [], []

    def commit_regime(self, t):
        item, answer, bit = self.arriving(t)
        learner = self.learner
        hits = item[4][winning(np.asarray(self.coefficients[self.active]), item[3], item[-1])] == answer
        expected = item[4][winning(learner.points, item[3], item[-1])] == answer
        probability = float(learner.weights() @ expected)
        conditioned = bool(self.first_writes and self.first_writes[-1]["clock"] == t - DECISION + CLOCK[0]
                           and self.first_writes[-1]["used"])
        error = float(learner.rates @ learner.prior)
        signal = statistics(self.active_mass, hits, probability, bit, error, DECISION, conditioned)
        eligible, age = self.use_head, self.epoch / (EPOCHS - 1)
        predict = encode(signal, eligible, age).round(10)
        action, values = choose(MODES[self.period_arm], predict, eligible, self.seed, t, self.period_fit)
        if self.override_regime is not None:
            assert self.override_regime[0] == t and self.override_regime[1] in choices(eligible)
            action = self.override_regime[1]
            self.override_regime = None
        self.regime = action
        self.receipt_arm = RECEIPT_HALF if action % 2 else CONDITIONED
        self.regimes.append({"clock": t, "signal": signal, "features": predict.tolist(),
                             "eligible": eligible, "action": action, "values": values})

    def step(self, clock):
        if clock % PERIOD == DECISION:
            self.commit_regime(clock)
        super().step(clock)

    def train(self, clock, evidence, points, **detail):
        offset = clock % PERIOD
        if not self.use_head or offset not in LATE:
            return super().train(clock, evidence, points, **detail)
        actor = self.learner
        n = len(actor.points)
        base = self.early.view(actor)
        extended, work = proposal(self.early, actor)
        share = float(base[1][n:].sum())
        formed = None if extended is None else reweight(base, extended, n, share)
        chosen = bool(self.regime & (2 << LATE.index(offset)))
        used = chosen and formed is not None
        self.late.append({"clock": clock, "origin": stamp(actor.save()), "share": share,
                          "work": work, "selected": chosen, "available": formed is not None, "used": used})
        self.early.conditional = formed if used else None
        try:
            return super().train(clock, evidence, points, **detail)
        finally:
            self.early.conditional = None

    def checkpoint(self):
        return super().checkpoint() | {"period_arm": self.period_arm, "regime": self.regime}

    def restore(self, state):
        assert state["period_arm"] == self.period_arm
        self.receipt_arm = state["receipt_arm"]
        self.regime = state["regime"]
        assert self.receipt_arm == (RECEIPT_HALF if self.regime % 2 else CONDITIONED)
        super().restore(state)


def make(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def matched(origin, draw, seed, t):
    era = t // PERIOD
    low, end = era * PERIOD, (era + 1) * PERIOD
    probe = witness(draw, seed, era, origin.world["tasks"][low])
    stamp0 = [stamp(origin.learner.save()), stamp(origin.active_mass.tolist())]
    paths, features, first = {}, None, None
    for action in choices(origin.use_head):
        clone = fork(origin)
        clone.regimes, clone.late, clone.receipts, clone.first_writes = [], [], [], origin.first_writes[-1:]
        clone.override_regime = t, action
        for c in range(t, end):
            clone.step(c)
        plan = clone.regimes[0]
        assert plan["action"] == action
        if features is None:
            features, first = plan["features"], plan["signal"]
        assert (features, first) == (plan["features"], plan["signal"])
        key = scope(origin.world["tasks"][low])
        head = [clone.fake_factors[key], clone.published_mass[key]]
        mark = clone.milestones[era]
        score = [sum(r[1] == r[2] for r in clone.rows), CAP if mark is None else mark[1],
                 assess(probe, *map(np.asarray, head), clone.truth)]
        paths[str(action)] = {"head": head, "rows": clone.rows, "value": score, "target": mark,
                              "late": clone.late, "actions": [q["action"] for q in clone.receipts]}
    assert stamp0 == [stamp(origin.learner.save()), stamp(origin.active_mass.tolist())]
    return {"clock": t, "state": stamp0, "features": features, "signal": first, "paths": paths}


def simulate(cfg, draw, seed, arm, developing=False):
    live = make(cfg, draw, seed, arm)
    anchors = []
    for t in range(STEPS):
        if t == MID:
            first = live
            live, middle = switch_session(live, lambda: make(cfg, draw, seed, arm))
        if developing and t % PERIOD == DECISION:
            anchors.append(matched(live, draw, seed, t))
        live.step(t)
    body = {key: getattr(first, key) + getattr(live, key) for key in FIELDS}
    for item in anchors:
        t = item["clock"]
        assert item["paths"][str(HALF)]["rows"] == body["rows"][t:(t // PERIOD + 1) * PERIOD]
    return body | {"mid": middle, "terminal": live.checkpoint(), "milestones": live.milestones, "anchors": anchors,
                   "closed": [live.panel(e, closed=True) for e in range(EPOCHS)]}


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
    start, end = index * MID, (index + 1) * MID
    for t in range(start, end):
        run.step(t)
    state, audit = physical_state(run)
    return {"seed": seed, "arm": arm, "part": index, "state": state, "audit": audit,
            "weights": run.call("save", name=f"{seed}-{arm}-{end}"), "rpcs": run.rpcs} | {
                k: getattr(run, k) for k in FIELDS}


def metadata(stage):
    return {"name": NAME, "stage": stage, "range": list(RANGES[stage]), "count": COUNTS[stage],
            "arms": list(CUDA_ARMS if stage == "cuda" else PROGRAM_ARMS), "tasks": STEPS, "periods": EPOCHS,
            "restart": MID, "decision_clock": DECISION, "late": list(LATE), "bootstrap": BOOTSTRAP}


def active_arms(fit):
    return [arm for arm in CUDA_ARMS if arm not in CONTROLS and (arm != PRIMARY or fit["enabled"])]


def inputs(root, parent, prior, library=None):
    method, draw = (read(root / n) for n in ("method.json", "draw.json"))
    stage = method["stage"]
    names = ["method.json", "draw.json"] + ([] if stage == "development" else ["fit.json"])
    assert read(root / "input.json") == {n: sha(root / n) for n in names}
    assert all(method[k] == v for k, v in metadata(stage).items())
    assert method["files"] == {k: sha(Path(k)) for k in FILES}
    assert method["parent"] == sha(parent / "input.json") and method["prior"] == sha(prior / "input.json")
    cfg, _ = transport_inputs(parent, "held", library)
    assert method["base"] == read(prior / "method.json")["base"] and method["library"] == cfg["library"]
    keys = draw["seeds"]
    assert len(keys) == len(set(keys)) == COUNTS[stage] and all(k in range(*RANGES[stage]) for k in keys)
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(keys)}
    if stage != "development":
        cfg["period_fit"] = read(root / "fit.json")
    if stage == "cuda":
        assert method["physical_arms"] == active_arms(cfg["period_fit"])
    return method, draw, cfg


def records(root, draw, stage):
    sealed = read(root / "capture.json")
    assert sealed["input"] == sha(root / "input.json")
    assert [q["seed"] for q in sealed["history"]] == draw["seeds"]
    for item in sealed["history"]:
        seed = item["seed"]
        file = root / f"{'branch' if stage == 'development' else 'run'}-{seed}.json.gz"
        assert item["file"] == sha(file)
        yield seed, load_gzip(file)


def training(root, draw):
    return [rec for _, rec in records(root, draw, "development")]


def prepare(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES])
    assert read(args.parent / "audit.json")["input"] == sha(args.parent / "input.json")
    assert read(args.prior / "input.json")["method.json"] == sha(args.prior / "method.json")
    cfg, _ = transport_inputs(args.parent, "held", args.library)
    m = metadata(args.stage) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                                "parent": sha(args.parent / "input.json"), "prior": sha(args.prior / "input.json"),
                                "library": cfg["library"], "base": read(args.prior / "method.json")["base"],
                                "files": {k: sha(Path(k)) for k in FILES}}
    root = args.root
    root.mkdir()
    names = ["method.json", "draw.json"]
    if args.stage != "development":
        dev, draw, _ = inputs(args.development, args.parent, args.prior, args.library)
        assert dev["stage"] == "development" and dev["files"] == m["files"]
        m |= {"development": sha(args.development / "input.json"), "training": sha(args.development / "capture.json")}
        fit = fit_policy(training(args.development, draw))
        if args.stage == "cuda":
            m["physical_arms"] = active_arms(fit)
        durable(root / "fit.json", fit)
        names.append("fit.json")
    durable(root / "method.json", m)
    keys = draw_history_keys(RANGES[args.stage], COUNTS[args.stage])
    durable(root / "draw.json", {"seeds": keys, "nonce": token_hex(24),
                                 "errors": {str(s): 16 * (i % 3) for i, s in enumerate(keys)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {k: sha(root / k) for k in names})
    print("Sealed period decision", args.stage, sha(root / "input.json"), flush=True)


def numeric(root, cfg, draw, seed, stage):
    started = monotonic()
    if stage == "development":
        result = simulate(cfg, draw, seed, HALF_ARM, True)
    else:
        arms = PROGRAM_ARMS if stage == "program" else CONTROLS
        result = {a: closed(cfg, draw, seed, a) if a in CONTROLS else simulate(cfg, draw, seed, a) for a in arms}
    name = root / f"{'branch' if stage == 'development' else 'run'}-{seed}.json.gz"
    save_gzip(name, result)
    print("Captured period decision", stage, seed, flush=True)
    return {"seed": seed, "file": sha(name), "seconds": round(monotonic() - started, 6)}


def captured_cuda(args, method, draw, cfg):
    from scripts.autonomy_receipt_support_pressure import run_pressure

    inventory, workers = {}, []
    arms = method["physical_arms"]
    (args.root / "weights").mkdir()

    def record(name, data):
        path = args.root / name
        save_gzip(path, data)
        inventory[name] = sha(path)

    for part in (0, 1):
        with device(args, part, method) as (identity, call):
            workers.append(identity)
            for seed in draw["seeds"]:
                for arm in arms:
                    key = f"{seed}-{arm}"
                    prev = load_gzip(args.root / f"{key}-0.json.gz") if part else None
                    record(f"{key}-{part}.json.gz", physical_part(cfg, draw, seed, arm, part, call, prev))
                print("Captured CUDA period decisions", part, seed, flush=True)
    with device(args, 2, method) as (identity, call):
        workers.append(identity)
        for seed in draw["seeds"]:
            for arm in arms:
                key = f"{seed}-{arm}"
                final = load_gzip(args.root / f"{key}-1.json.gz")
                record(f"{key}-readback.json.gz", readback(call, draw, seed, arm, final))
                if arm == (PRIMARY if PRIMARY in arms else HALF_ARM):
                    record(f"{seed}-pressure.json.gz", run_pressure(draw, seed, arm, final, call))
            print("CUDA cold read and capacity pressure verified", seed, flush=True)
    return inventory, workers


def capture(args):
    started = monotonic()
    method, draw, cfg = inputs(args.root, args.parent, args.prior, args.library)
    assert method["stage"] == args.stage and not (args.root / "capture.json").exists()
    inventory, workers = {}, []
    if args.stage == "cuda":
        assert all(sha(args.source / k) == v for k, v in method["files"].items())
        inventory, workers = captured_cuda(args, method, draw, cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        work = [pool.submit(numeric, args.root, cfg, draw, s, args.stage) for s in draw["seeds"]]
        histories = [f.result() for f in work]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": histories,
                                        "physical": inventory, "workers": workers, "seconds": round(monotonic() - started, 6)})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=tuple(RANGES))
    for name in ("parent", "prior", "library", "development", "source", "launcher", "model"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--site", type=Path, action="append", default=[])
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
