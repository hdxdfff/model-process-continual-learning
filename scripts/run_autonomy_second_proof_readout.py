"""Capture equal-budget proof and readout interventions on new histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.autonomy_second_proof_readout import MODES, advance, answer, decoder_weights, fit, observed, offer_features, pick, probabilities
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_physical_projection_init import device
from scripts.run_autonomy_receipt_support import (
    CAP, CONTROLS, FIELDS, FULL_ARM, HALF_ARM, MID, STEPS, Driver as PeriodDriver, binding, closed, scope, transport_inputs,
)
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "lawful-second-certificate-with-readout-v1"
REF = "second-rule-bank"
FULL = "second-rule-full"
LIVE = "second-rule-live"
ONLINE = "second-rule-receipt"
PRIMARY = "second-joint"
POLICIES = {
    REF: ("base", 0), FULL: ("base", 0), LIVE: ("base", 1), "second-rule-half": ("base", 2),
    ONLINE: ("base", 3), "second-fixed-receipt": ("fixed", 3),
    "second-random-receipt": ("random", 3), "second-risk-receipt": ("risk", 3), PRIMARY: ("learned", 0),
}
PROGRAM_ARMS = (*POLICIES, *CONTROLS)
PHYSICAL = (REF, LIVE, ONLINE, PRIMARY)
CUDA_ARMS = (*PHYSICAL, *CONTROLS)
RANGES = {"development": (4_041_000_000, 4_042_000_000), "program": (4_042_000_000, 4_043_000_000),
          "cuda": (4_043_000_000, 4_044_000_000)}
COUNTS = {"development": 36, "program": 24, "cuda": 6}
BOOTSTRAP = 228794490
TAPES = (*FIELDS, "plans", "opinions", "settled")
FILES = (
    "docs/autonomy-second-proof-readout.md", "scripts/autonomy_second_proof_readout.py",
    "scripts/run_autonomy_second_proof_readout.py", "scripts/verify_autonomy_second_proof_readout.py",
    "scripts/run_autonomy_receipt_support.py", "scripts/run_autonomy_first_proof_value.py",
    "scripts/verify_autonomy_receipt_temperature.py", "scripts/run_autonomy_late_numeric_long.py",
    "scripts/autonomy_composed_initialized_bank.py", "scripts/autonomy_composed_weighted_output_factors.py",
    "scripts/autonomy_receipt_support_pressure.py", "scripts/run_autonomy_physical_projection_init.py",
)


def mode_for(arm, design, base, clock, seed, trained):
    mode, decoder = POLICIES[arm]
    scores = []
    if mode == "learned":
        selected, decoder, scores = pick(base, design, trained)
    elif mode == "risk":
        selected = int(np.argmax(design["risk"]))
    elif mode == "fixed":
        selected = (clock // PERIOD) % 4
    elif mode == "random":
        selected = Random(f"second-readout-choice:{seed}:{clock}").randrange(4)
    else:
        selected = base
    return selected, decoder, scores


class Driver(PeriodDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, FULL_ARM if arm == FULL else HALF_ARM, world, truth, faults, cfg, invoke)
        self.research_arm = arm
        self.plans, self.opinions, self.settled = [], [], []
        self.outstanding = {}
        self.odds = 0.
        self.readout = 0
        self.forced_pair = self.prepared_plan = None

    def label_laws(self, task):
        parameters = np.asarray(self.coefficients[self.active]), self.active_mass
        live = self.learner.points, self.learner.weights()
        return np.array([probabilities(*parameters, task), probabilities(*live, task)])

    def menu_plan(self, clock, menu, task):
        actor = self.learner
        state = stamp([actor.save(), self.active_mass.tolist(), self.odds])
        if self.prepared_plan is not None:
            prepared, self.prepared_plan = self.prepared_plan, None
            assert prepared["state"] == state and prepared["clock"] == clock
            return prepared
        baseline = int(first_passage(actor, menu, clock)[1:, -2].argmin())
        parameters = np.asarray(self.coefficients[self.active]), self.active_mass
        live = actor.points, actor.weights()
        family = self.active.rsplit(":", 1)[0]
        recurring = any(k is not None and k.rsplit(":", 1)[0] == family for k in self.slots)
        design = offer_features(parameters, live, menu, task, float(actor.rates @ actor.prior),
                                self.odds, self.epoch / (EPOCHS - 1), recurring)
        return {"state": state, "clock": clock, "base": baseline, "design": design}

    def buy(self, clock):
        if clock % PERIOD != CLOCK[1]:
            return super().buy(clock)
        cards = self.world["offer"][str(clock)]
        menu = [example(card) for card in cards]
        plan = self.menu_plan(clock, menu, example(self.world["tasks"][clock]))
        base, design = plan["base"], plan["design"]
        selected, decoder, score = mode_for(self.research_arm, design, base, clock, self.seed,
                                           self.recipe.get("readout_fit"))
        if self.forced_pair is not None:
            when, selected, decoder = self.forced_pair
            assert when == clock
            self.forced_pair = None
        if self.use_head or selected == base:
            if self.use_head:
                self.forced = clock, selected
            actual, label = super().buy(clock)
            assert actual == selected
        else:
            card = cards[selected]
            label = independent_answer(card, self.truth)
            self.learner.certify_raw(menu[selected], label)
            self.certificates += 1
            self.cost += 1
            self.actions.append([clock, base, selected, None])
            self.train(clock, "certificate", support(self.learner), paid=selected, verdict=label, card=stamp(card))
        prior = self.odds
        self.odds = advance(prior, observed(design["law"][selected], label, design["error"]))
        self.readout = decoder
        self.plans.append(plan | {
            "selected": selected, "decoder": decoder, "estimate": score, "label": label,
            "prior": prior, "later": self.odds,
        })
        return selected, label

    def prediction(self, card, closed=False):
        baseline, route = super().prediction(card, closed)
        if closed or card["date"] != self.epoch or self.certificates == 0:
            return baseline, route
        laws = self.label_laws(example(card))
        candidates = [answer(laws, mode, self.odds) for mode in range(len(MODES))]
        assert route == "parameters" and baseline == candidates[0]
        assert candidates[1] == self.learner.predict(example(card))
        label = candidates[self.readout]
        error = float(self.learner.rates @ self.learner.prior)
        entry = {"clock": self.clock, "scope": self.active, "laws": laws.tolist(), "error": round(error, 12),
                 "readout": self.readout, "odds": self.odds,
                 "live_weight": round(float(decoder_weights(self.odds)[self.readout]), 12),
                 "bank": baseline, "submitted": label, "candidates": candidates}
        self.outstanding[self.clock] = entry
        assert len(self.outstanding) <= DELAY
        self.opinions.append(entry)
        return label, ("parameters", "numeric-active", "mixed-active", "mixed-active")[self.readout]

    def step(self, clock):
        if clock % PERIOD == 0:
            self.odds, self.readout = 0., 0
            self.outstanding.clear()
        record = self.outstanding.pop(clock - DELAY, None)
        if record is not None:
            bit = self.pending[clock]
            assert type(bit) is bool and record["scope"] == self.active
            item, submitted = self.learner.pending[clock - DELAY]
            assert item[0] == self.epoch and submitted == record["submitted"]
            p = observed(record["laws"], submitted, record["error"], bit)
            before = self.odds
            self.odds = advance(self.odds, p)
            self.settled.append({"clock": clock, "source": record["clock"], "submitted": submitted, "bit": bit,
                                 "likelihood": p.round(12).tolist(), "prior": before, "later": self.odds})
        super().step(clock)

    def checkpoint(self):
        return super().checkpoint() | {"research_arm": self.research_arm, "readout_mode": self.readout,
                                      "log_odds": self.odds, "outstanding": {
                                          str(k): v for k, v in self.outstanding.items()}}

    def restore(self, state):
        assert state["research_arm"] == self.research_arm
        self.readout = state["readout_mode"]
        self.odds = state["log_odds"]
        self.outstanding = {int(k): v for k, v in state["outstanding"].items()}
        super().restore(state)


def factory(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def branches(origin, draw, seed, t):
    era = t // PERIOD
    start, end = era * PERIOD, (era + 1) * PERIOD
    contract = origin.world["tasks"][start]
    key = scope(contract)
    probes = witness(draw, seed, era, contract)
    results, plan = [], None
    # Preserve the prior first-write status and pending predictions from the common prefix.
    shared = origin.world, origin.truth, origin.faults, origin.recipe, origin.grading
    memo = {id(x): x for x in shared}
    names = set(TAPES) | {"openings", "choices", "transport", "rpcs"}
    ids = [id(getattr(origin, k)) for k in names if hasattr(origin, k)]
    for option in range(4):
        for decoder in range(len(MODES)):
            child = deepcopy(origin, memo | {k: [] for k in ids})
            child.first_writes = origin.first_writes[-1:].copy()
            child.forced_pair = t, option, decoder
            child.prepared_plan = plan
            for clock in range(t, end):
                child.step(clock)
            entry = child.plans[0]
            fresh = {k: entry[k] for k in ("state", "clock", "base", "design")}
            if plan is None:
                plan = fresh
            assert fresh == plan and entry["selected"] == option and entry["decoder"] == decoder
            mark = child.milestones[era]
            head = child.fake_factors[key], child.published_mass[key]
            totals = [sum(row[1] == row[2] for row in child.rows), CAP if mark is None else mark[1],
                      assess(probes, *map(np.asarray, head), child.truth)]
            results.append({"option": option, "decoder": decoder, "plan": entry, "mark": mark, "head": head,
                            "value": totals, "rows": child.rows, "opinions": child.opinions,
                            "settled": child.settled})
    origin.prepared_plan = plan
    # The prefix binds forecasts for tasks whose bits are still undelivered.
    return {"plan": plan, "outstanding": list(origin.outstanding.values()), "odds": origin.odds,
            "early_mark": origin.milestones[era], "branches": results}


def simulate(cfg, draw, seed, arm, develop=False):
    def create():
        return factory(cfg, draw, seed, arm)

    run = create()
    matched = []
    for t in range(STEPS):
        if t == MID:
            first = run
            run, mid = switch_session(run, create)
        if develop and t % PERIOD == CLOCK[1]:
            matched.append(branches(run, draw, seed, t))
        run.step(t)
    raw = {k: getattr(first, k) + getattr(run, k) for k in TAPES}
    for case in matched:
        plan = case["plan"]
        t = plan["clock"]
        assert case["branches"][plan["base"] * 4]["rows"] == raw["rows"][t:(t // PERIOD + 1) * PERIOD]
    end = run.checkpoint()
    return raw | {"mid": mid, "terminal": end, "anchors": matched, "milestones": run.milestones,
                  "closed": [run.panel(era, closed=True) for era in range(EPOCHS)]}


def physical_part(cfg, draw, seed, arm, index, call, previous=None):
    run = factory(cfg, draw, seed, arm, call)
    if index:
        run.restore(previous["state"])
        assert run.checkpoint() == previous["state"]
        assert run.call("restore", name=f"{seed}-{arm}-{MID}") == run.slots
        assert run.call("audit") == previous["audit"]
    else:
        assert previous is None and run.call("reset") is True
    for t in range(index * MID, (index + 1) * MID):
        run.step(t)
    state, audit = physical_state(run)
    saved = run.call("save", name=f"{seed}-{arm}-{(index + 1) * MID}")
    return {"seed": seed, "arm": arm, "part": index, "state": state, "audit": audit, "rpcs": run.rpcs,
            "weights": saved} | {k: getattr(run, k) for k in TAPES}


def specification(stage):
    return {"name": NAME, "stage": stage, "tasks": STEPS, "periods": EPOCHS, "mid": MID,
            "counts": COUNTS[stage], "range": list(RANGES[stage]), "bootstrap": BOOTSTRAP,
            "modes": list(MODES), "physical_arms": list(PHYSICAL) if stage == "cuda" else [],
            "arms": list(CUDA_ARMS if stage == "cuda" else PROGRAM_ARMS)}


def records(root, draw, stage):
    capture = read(root / "capture.json")
    assert capture["input"] == sha(root / "input.json")
    files = capture["history"]
    assert [row["seed"] for row in files] == draw["seeds"]
    for s, rec in zip(draw["seeds"], files, strict=True):
        path = root / f"{'branch' if stage == 'development' else 'run'}-{s}.json.gz"
        assert sha(path) == rec["file"]
        yield s, load_gzip(path)


def training(root, draw):
    return [trace for _, trace in records(root, draw, "development")]


def inputs(root, parent, prior, library):
    method, draw = [read(root / p) for p in ("method.json", "draw.json")]
    stage = method["stage"]
    names = ("method.json", "draw.json") if stage == "development" else ("method.json", "draw.json", "fit.json")
    assert read(root / "input.json") == {p: sha(root / p) for p in names}
    assert all(method[k] == v for k, v in specification(stage).items())
    assert method["files"] == {f: sha(Path(f)) for f in FILES}
    assert method["parent"] == sha(parent / "input.json") and method["prior"] == sha(prior / "input.json")
    cfg, _ = transport_inputs(parent, "held", library)
    assert method["base"] == read(prior / "method.json")["base"] and cfg["library"] == method["library"]
    seeds = draw["seeds"]
    assert len(seeds) == len(set(seeds)) == COUNTS[stage] and all(RANGES[stage][0] <= s < RANGES[stage][1] for s in seeds)
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}
    if stage != "development":
        cfg["readout_fit"] = read(root / "fit.json")
    return method, draw, cfg


def prepare(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    cfg, _ = transport_inputs(args.parent, "held", args.library)
    assert read(args.prior / "input.json")["method.json"] == sha(args.prior / "method.json")
    root = args.root
    method = specification(args.stage) | {
        "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {f: sha(Path(f)) for f in FILES}, "parent": sha(args.parent / "input.json"),
        "prior": sha(args.prior / "input.json"), "base": read(args.prior / "method.json")["base"],
        "library": cfg["library"],
    }
    if args.stage == "cuda":
        held, distinct, _ = inputs(args.held, args.parent, args.prior, args.library)
        score = read(args.held / "audit.json")
        select = read(args.held / "mechanism.json")
        assert held["stage"] == "program" and distinct["seeds"]
        assert score["input"] == select["input"] == sha(args.held / "input.json") and select["cuda_entry"]
        method["entry"] = [score["input"], sha(args.held / "mechanism.json")]
    root.mkdir()
    names = ["method.json", "draw.json"]
    if args.stage != "development":
        dev, draw, _ = inputs(args.development, args.parent, args.prior, args.library)
        assert dev["stage"] == "development" and dev["files"] == method["files"]
        recipe = fit(training(args.development, draw))
        method |= {"development": sha(args.development / "input.json"), "training": sha(args.development / "capture.json")}
        durable(root / "fit.json", recipe)
        names.append("fit.json")
    durable(root / "method.json", method)
    keys = draw_history_keys(RANGES[args.stage], COUNTS[args.stage])
    durable(root / "draw.json", {"seeds": keys, "nonce": token_hex(24),
                                 "errors": {str(k): 16 * (i % 3) for i, k in enumerate(keys)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {k: sha(root / k) for k in names})
    print("Sealed readout and certificate study", args.stage, sha(root / "input.json"), flush=True)


def program(root, cfg, draw, seed, stage):
    start = monotonic()
    if stage == "development":
        data = simulate(cfg, draw, seed, REF, True)
    else:
        arms = PROGRAM_ARMS if stage == "program" else CONTROLS
        data = {a: closed(cfg, draw, seed, a) if a in CONTROLS else simulate(cfg, draw, seed, a) for a in arms}
    path = root / f"{'branch' if stage == 'development' else 'run'}-{seed}.json.gz"
    save_gzip(path, data)
    print("Captured readout history", stage, seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6)}


def collect_cuda(args, method, draw, cfg):
    paths, workers = {}, []
    (args.root / "weights").mkdir()

    def save(name, raw):
        path = args.root / name
        save_gzip(path, raw)
        paths[name] = sha(path)

    for i in (0, 1):
        with device(args, i, method) as (identity, call):
            workers.append(identity)
            for seed in draw["seeds"]:
                for arm in PHYSICAL:
                    name = f"{seed}-{arm}"
                    previous = load_gzip(args.root / f"{name}-0.json.gz") if i else None
                    save(f"{name}-{i}.json.gz", physical_part(cfg, draw, seed, arm, i, call, previous))
                print("CUDA readout trajectory", i, seed, flush=True)
    with device(args, 2, method) as (identity, call):
        workers.append(identity)
        for seed in draw["seeds"]:
            for arm in PHYSICAL:
                name = f"{seed}-{arm}"
                final = load_gzip(args.root / f"{name}-1.json.gz")
                save(f"{name}-readback.json.gz", readback(call, draw, seed, arm, final))
                if arm == PRIMARY:
                    save(f"{seed}-pressure.json.gz", run_pressure(draw, seed, arm, final, call))
            print("CUDA readout cold restore and eviction", seed, flush=True)
    return paths, workers


def capture(args):
    start = monotonic()
    method, draw, cfg = inputs(args.root, args.parent, args.prior, args.library)
    assert method["stage"] == args.stage and not (args.root / "capture.json").exists()
    catalog, workers = {}, []
    if args.stage == "cuda":
        assert all(sha(args.source / f) == v for f, v in method["files"].items())
        catalog, workers = collect_cuda(args, method, draw, cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(program, args.root, cfg, draw, seed, args.stage) for seed in draw["seeds"]]
        observed = [f.result() for f in futures]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": observed,
                                        "physical": catalog, "workers": workers, "seconds": round(monotonic() - start, 6)})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=tuple(RANGES))
    for field in ("parent", "prior", "library", "development", "held", "source", "launcher", "model"):
        p.add_argument("--" + field, type=Path)
    p.add_argument("--site", type=Path, action="append", default=[])
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
