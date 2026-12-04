"""Record conditionally valued first-certificate choices and independent long flows."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_first_proof_value import decide, fit, forecast
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_physical_projection_init import device
from scripts.run_autonomy_receipt_support import (
    CAP, CONTROLS, FIELDS, FULL_ARM, HALF_ARM, MID, STEPS, Driver as PeriodDriver, binding, closed, scope, transport_inputs,
)
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "factored-first-certificate-controller-v1"
REF = "proof-rule"
PRIMARY = "proof-conditional"
MODES = {REF: "base", "proof-full-strength": "base", "proof-direct": "direct", PRIMARY: "conditional",
         "proof-proxy": "proxy", "proof-fixed": "fixed", "proof-uniform": "uniform"}
PROGRAM_ARMS = (*MODES, *CONTROLS)
PHYSICAL = (REF, "proof-direct", PRIMARY)
CUDA_ARMS = (*PHYSICAL, *CONTROLS)
RANGES = {"development": (4_037_000_000, 4_038_000_000), "program": (4_038_000_000, 4_039_000_000),
          "cuda": (4_039_000_000, 4_040_000_000)}
COUNTS = {"development": 72, "program": 24, "cuda": 6}
BOOTSTRAP = 851631201
TAPES = (*FIELDS, "acquisitions")
FILES = ("docs/autonomy-first-proof-value.md", "scripts/autonomy_first_proof_value.py",
         "scripts/run_autonomy_first_proof_value.py", "scripts/verify_autonomy_first_proof_value.py",
         "scripts/run_autonomy_receipt_support.py", "scripts/verify_autonomy_receipt_support.py",
         "scripts/run_autonomy_condition_before_projection.py", "scripts/autonomy_receipt_support_pressure.py",
         "scripts/autonomy_composed_initialized_bank.py", "scripts/autonomy_composed_weighted_output_factors.py",
         "scripts/run_autonomy_physical_projection_init.py")


def period_arm(arm):
    return FULL_ARM if arm == "proof-full-strength" else HALF_ARM


class Driver(PeriodDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, period_arm(arm), world, truth, faults, cfg, invoke)
        self.proof_arm = arm
        self.proof_fit = cfg.get("proof_fit", {})
        self.acquisitions = []
        self.forced_choice = None
        self.prepared_choice = None

    def recipe_for_menu(self, t, menu, present):
        actor = self.learner
        start = int(first_passage(actor, menu, t)[1:, -2].argmin())
        shared = None
        if self.use_head:
            data, _ = self.early.expanded_view(actor, compact=True)
            shared = data[:2]
        key = scope(present).rsplit(":", 1)[0]
        revisiting = any(old and old.rsplit(":", 1)[0] == key for old in self.slots)
        fact = forecast(actor, shared, menu, example(present), t, self.epoch, revisiting)
        return start, fact

    def buy(self, t):
        if t % PERIOD != CLOCK[0]:
            return super().buy(t)
        origin = stamp(self.learner.save())
        cards = self.world["offer"][str(t)]
        present = self.world["tasks"][t]
        menu = [example(card) for card in cards]
        if self.prepared_choice is None:
            base, fact = self.recipe_for_menu(t, menu, present)
        else:
            previous, base, fact = self.prepared_choice
            assert previous == origin
            self.prepared_choice = None
        mode = MODES[self.proof_arm]
        chosen, estimate = decide(mode, fact, base, self.seed, t, self.proof_fit)
        if self.forced_choice is not None:
            assert self.forced_choice[0] == t
            chosen = self.forced_choice[1]
            self.forced_choice = None
        if self.use_head:
            self.force_proof = chosen
            taken, label = super().buy(t)
            assert taken == chosen and self.proofs[-1]["base"] == base
        elif chosen == base:
            taken, label = super().buy(t)
            assert taken == chosen
        else:
            card = cards[chosen]
            label = independent_answer(card, self.truth)
            self.learner.certify_raw(menu[chosen], label)
            self.certificates += 1
            self.cost += 1
            self.actions.append([t, base, chosen, None])
            self.train(t, "certificate", support(self.learner), paid=chosen, verdict=label, card=stamp(card))
        self.acquisitions.append({"clock": t, "origin": origin, "base": base, "action": chosen,
                                  "label": label, "design": fact, "estimate": estimate})
        return chosen, label

    def checkpoint(self):
        return super().checkpoint() | {"first_proof_arm": self.proof_arm}

    def restore(self, state):
        assert state["first_proof_arm"] == self.proof_arm
        super().restore(state)


def build(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def matched(origin, draw, seed, t):
    era = t // PERIOD
    card = origin.world["tasks"][era * PERIOD]
    target = witness(draw, seed, era, card)
    key = scope(card)
    hit, ready = [], None
    for option in range(4):
        copy = fork(origin)
        copy.acquisitions, copy.opens, copy.proofs, copy.first_writes = [], [], [], []
        copy.regimes, copy.receipts, copy.late = [], [], []
        copy.forced_choice = t, option
        copy.prepared_choice = ready
        for clock in range(t, (era + 1) * PERIOD):
            copy.step(clock)
        what = copy.acquisitions[0]
        if ready is None:
            ready = what["origin"], what["base"], what["design"]
        assert ready == (what["origin"], what["base"], what["design"]) and what["action"] == option
        shelf = [copy.fake_factors[key], copy.published_mass[key]]
        reached = copy.milestones[era]
        outcome = [sum(r[1] == r[2] for r in copy.rows), CAP if reached is None else reached[1],
                   assess(target, *[np.asarray(v) for v in shelf], copy.truth)]
        hit.append({"option": option, "label": what["label"], "rows": copy.rows,
                    "target": reached, "shelf": shelf, "value": outcome})
    origin.prepared_choice = ready
    return {"clock": t, "origin": ready[0], "base": ready[1], "design": ready[2], "branches": hit}


def simulate(cfg, draw, seed, arm, developing=False):
    actor = build(cfg, draw, seed, arm)
    anchors = []
    for t in range(STEPS):
        if t == MID:
            first = actor
            actor, digest = switch_session(actor, lambda: build(cfg, draw, seed, arm))
        if developing and t % PERIOD == CLOCK[0]:
            anchors.append(matched(actor, draw, seed, t))
        actor.step(t)
    raw = {name: getattr(first, name) + getattr(actor, name) for name in TAPES}
    for x in anchors:
        t = x["clock"]
        assert x["branches"][x["base"]]["rows"] == raw["rows"][t:(t // PERIOD + 1) * PERIOD]
    return raw | {"mid": digest, "terminal": actor.checkpoint(), "anchors": anchors,
                  "milestones": actor.milestones, "closed": [actor.panel(e, closed=True) for e in range(EPOCHS)]}


def physical_part(cfg, draw, seed, arm, i, call, first=None):
    run = build(cfg, draw, seed, arm, call)
    if i:
        run.restore(first["state"])
        assert run.checkpoint() == first["state"]
        assert run.call("restore", name=f"{seed}-{arm}-{MID}") == run.slots
        assert run.call("audit") == first["audit"]
    else:
        assert first is None and run.call("reset") is True
    for t in range(i * MID, (i + 1) * MID):
        run.step(t)
    state, audit = physical_state(run)
    return {"seed": seed, "arm": arm, "part": i, "state": state, "audit": audit,
            "weights": run.call("save", name=f"{seed}-{arm}-{(i + 1)*MID}"), "rpcs": run.rpcs} | {
                k: getattr(run, k) for k in TAPES}


def specification(stage):
    return {"name": NAME, "stage": stage, "range": list(RANGES[stage]), "count": COUNTS[stage],
            "arms": list(CUDA_ARMS if stage == "cuda" else PROGRAM_ARMS),
            "physical_arms": list(PHYSICAL if stage == "cuda" else ()), "tasks": STEPS, "periods": EPOCHS,
            "restart": MID, "bootstrap": BOOTSTRAP}


def read_inputs(root, parent, prior, lib):
    method, draw = [read(root / x) for x in ("method.json", "draw.json")]
    stage = method["stage"]
    paths = ["method.json", "draw.json"] + ([] if stage == "development" else ["fit.json"])
    assert read(root / "input.json") == {k: sha(root / k) for k in paths}
    assert all(method[k] == v for k, v in specification(stage).items())
    assert method["files"] == {f: sha(Path(f)) for f in FILES}
    assert method["parent"] == sha(parent / "input.json") and method["prior"] == sha(prior / "input.json")
    cfg, _ = transport_inputs(parent, "held", lib)
    assert method["base"] == read(prior / "method.json")["base"] and cfg["library"] == method["library"]
    keys = draw["seeds"]
    assert len(keys) == len(set(keys)) == COUNTS[stage] and all(x in range(*RANGES[stage]) for x in keys)
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(keys)}
    if stage != "development":
        cfg["proof_fit"] = read(root / "fit.json")
    return method, draw, cfg


def artifacts(root, draw, stage):
    ledger = read(root / "capture.json")
    assert ledger["input"] == sha(root / "input.json") and [x["seed"] for x in ledger["history"]] == draw["seeds"]
    for row in ledger["history"]:
        seed = row["seed"]
        path = root / f"{'branch' if stage == 'development' else 'run'}-{seed}.json.gz"
        assert row["file"] == sha(path)
        yield seed, load_gzip(path)


def training(root, draw):
    return [x for _, x in artifacts(root, draw, "development")]


def prepare(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES])
    assert read(args.parent / "audit.json")["input"] == sha(args.parent / "input.json")
    assert read(args.prior / "input.json")["method.json"] == sha(args.prior / "method.json")
    cfg, _ = transport_inputs(args.parent, "held", args.library)
    root = args.root
    root.mkdir()
    method = specification(args.stage) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                                          "files": {p: sha(Path(p)) for p in FILES},
                                          "parent": sha(args.parent / "input.json"), "prior": sha(args.prior / "input.json"),
                                          "base": read(args.prior / "method.json")["base"], "library": cfg["library"]}
    names = ["method.json", "draw.json"]
    if args.stage != "development":
        dev, earlier, _ = read_inputs(args.development, args.parent, args.prior, args.library)
        assert dev["stage"] == "development" and dev["files"] == method["files"]
        method |= {"development": sha(args.development / "input.json"), "training": sha(args.development / "capture.json")}
        durable(root / "fit.json", fit(training(args.development, earlier), SHIFTS))
        names.append("fit.json")
    durable(root / "method.json", method)
    keys = draw_history_keys(RANGES[args.stage], COUNTS[args.stage])
    durable(root / "draw.json", {"seeds": keys, "nonce": token_hex(24),
                                 "errors": {str(k): 16 * (i % 3) for i, k in enumerate(keys)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {k: sha(root / k) for k in names})
    print("Sealed first-proof study", args.stage, sha(root / "input.json"), flush=True)


def program(root, cfg, draw, seed, stage):
    start = monotonic()
    if stage == "development":
        raw = simulate(cfg, draw, seed, REF, True)
    else:
        arms = PROGRAM_ARMS if stage == "program" else CONTROLS
        raw = {a: closed(cfg, draw, seed, a) if a in CONTROLS else simulate(cfg, draw, seed, a) for a in arms}
    path = root / f"{'branch' if stage == 'development' else 'run'}-{seed}.json.gz"
    save_gzip(path, raw)
    print("Captured first-proof history", stage, seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6)}


def collect_cuda(args, method, draw, cfg):
    paths, workers = {}, []
    (args.root / "weights").mkdir()

    def save(name, raw):
        p = args.root / name
        save_gzip(p, raw)
        paths[name] = sha(p)

    for i in (0, 1):
        with device(args, i, method) as (idn, call):
            workers.append(idn)
            for seed in draw["seeds"]:
                for arm in PHYSICAL:
                    prefix = f"{seed}-{arm}"
                    prev = load_gzip(args.root / f"{prefix}-0.json.gz") if i else None
                    save(f"{prefix}-{i}.json.gz", physical_part(cfg, draw, seed, arm, i, call, prev))
                print("Captured CUDA first-proof trajectory", i, seed, flush=True)
    with device(args, 2, method) as (idn, call):
        workers.append(idn)
        for seed in draw["seeds"]:
            for arm in PHYSICAL:
                prefix = f"{seed}-{arm}"
                final = load_gzip(args.root / f"{prefix}-1.json.gz")
                save(f"{prefix}-readback.json.gz", readback(call, draw, seed, arm, final))
                if arm == PRIMARY:
                    save(f"{seed}-pressure.json.gz", run_pressure(draw, seed, arm, final, call))
            print("CUDA restore and physical eviction", seed, flush=True)
    return paths, workers


def capture(args):
    started = monotonic()
    method, draw, cfg = read_inputs(args.root, args.parent, args.prior, args.library)
    assert args.stage == method["stage"] and not (args.root / "capture.json").exists()
    physical, workers = {}, []
    if args.stage == "cuda":
        assert all(sha(args.source / f) == v for f, v in method["files"].items())
        physical, workers = collect_cuda(args, method, draw, cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = [pool.submit(program, args.root, cfg, draw, s, args.stage) for s in draw["seeds"]]
        results = [r.result() for r in runs]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": results,
                                        "physical": physical, "workers": workers, "seconds": round(monotonic() - started, 6)})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=tuple(RANGES))
    for k in ("parent", "prior", "library", "development", "source", "launcher", "model"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--site", type=Path, action="append", default=[])
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
