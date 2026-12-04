"""Run matched opening interventions before any current-scope label is visible."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CAP as PRIVATE_LIMIT, CLOCK, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_conditioned_protocol_projection import CONDITIONED, project
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_opening_reissue_prior import (
    OPTIONS, PHYSICAL_WRITES, SAMPLE, features, fit, forecast, mixture, plan, predict, proposals, quantiles,
)
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_hidden_rank_bank import MAX_FIT_ERROR, MID, STEPS
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_physical_projection_init import device
from scripts.run_autonomy_receipt_support import CAP, CONTROLS, binding, closed, scope, transport_inputs
from scripts.run_autonomy_second_proof_readout import TAPES as PARENT_TAPES, Driver as MixedDriver
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "opening-reissue-and-response-forecast-v1"
PARENT = "second-rule-half"
REF = "open-parent"
PRIMARY = "open-learned"
FIXED = dict(zip(("open-parent", "open-greedy", "open-matched", "open-transfer", "open-planned"),
                 range(len(OPTIONS)), strict=True))
TREATMENTS = (*FIXED, "open-random", "open-rule", PRIMARY)
PROGRAM_ARMS = (*TREATMENTS, *CONTROLS)
PHYSICAL = (REF, "open-transfer", PRIMARY)
RANGES = {"development": (4_044_000_000, 4_045_000_000), "program": (4_045_000_000, 4_046_000_000),
          "cuda": (4_046_000_000, 4_047_000_000)}
COUNTS = {"development": 36, "program": 24, "cuda": 6}
BOOTSTRAP = 153145203
TAPES = (*PARENT_TAPES, "opening_plans", "opening_votes", "opening_writes")
FILES = (
    "docs/autonomy-opening-reissue-prior.md", "scripts/autonomy_opening_reissue_prior.py",
    "scripts/run_autonomy_opening_reissue_prior.py", "scripts/verify_autonomy_opening_reissue_prior.py",
    "scripts/run_autonomy_second_proof_readout.py", "scripts/verify_autonomy_second_proof_readout.py",
    "scripts/run_autonomy_receipt_support.py", "scripts/autonomy_composed_rank.py",
    "scripts/autonomy_conditioned_protocol_projection.py", "scripts/autonomy_rank_factor_posterior.py",
    "scripts/autonomy_composed_initialized_bank.py", "scripts/autonomy_receipt_support_pressure.py",
    "scripts/run_autonomy_physical_projection_init.py",
)


def select(arm, table, source, clock, seed, fit):
    if arm in FIXED:
        return FIXED[arm], []
    if arm == "open-random":
        return Random(f"opening-action-v1:{seed}:{clock}").randrange(len(OPTIONS)), []
    if arm == "open-rule":
        return (3 if source[0] is not None else 0), []
    return predict(table, fit)


class Driver(MixedDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, PARENT, world, truth, faults, cfg, invoke)
        self.open_arm_name = arm
        self.opening_plans, self.opening_votes, self.opening_writes = [], [], []
        self.opening_model = None
        self.forced_opening = None
        self.opening_action = 0
        self.opening_bytes = 0

    def reference_law(self):
        learner = self.learner
        if self.use_head:
            return self.early.view(learner)[:2]
        return learner.points, learner.weights()

    def start(self, era, card):
        super().start(era, card)
        actor = self.learner
        family = self.active.rsplit(":", 1)[0]
        previous = [p for p in self.slots if p is not None and p.rsplit(":", 1)[0] == family]
        prior = previous[-1] if previous else None
        carried = (np.asarray(self.fake_factors[prior]), np.asarray(self.published_mass[prior])) if prior else None
        alternatives, spread = proposals(carried)
        model = actor.points.copy()
        origin = None if carried is None else stamp([x.tolist() for x in carried])
        source = [prior, len(previous), origin]
        self.opening_model = model, alternatives
        meter = model.nbytes + sum(x.nbytes for q in alternatives for x in q)
        use = self.early.maximum + self.covariance.maximum_private + meter
        self.opening_bytes = max(self.opening_bytes, use)
        assert use <= PRIVATE_LIMIT
        item = example(card)
        reference = self.reference_law()
        baseline = int(forecast(*reference, item).round(11).argmax())
        table, laws = features(*alternatives, reference, spread, item, baseline, era,
                               float(actor.rates @ actor.prior), source)
        clock = era * PERIOD
        chosen, scores = select(self.open_arm_name, table, source, clock, self.seed, self.recipe.get("opening_fit"))
        if self.forced_opening is not None:
            tick, chosen = self.forced_opening
            assert tick == clock
            self.forced_opening = None
        self.opening_action = chosen
        opening = {"clock": clock, "source": source, "base": baseline, "features": table, "laws": laws,
                   "plan": chosen, "scores": scores, "meter": meter,
                   "prior": stamp([q[0].round(10).tolist() for q in alternatives])}
        self.opening_plans.append(opening)

    def combined(self):
        origin, alternatives = self.opening_model
        layout = int(self.opening_action == 2)
        return mixture(self.learner, origin, alternatives[layout], self.reference_law())

    def prediction(self, card, closed=False):
        baseline, route = super().prediction(card, closed)
        if closed or card["date"] != self.epoch or self.certificates:
            return baseline, route
        item = example(card)
        actor = self.learner
        model, _ = self.combined()
        law = forecast(*model, item)
        greedy = int(law.round(11).argmax())
        option, utility, planned_law = greedy, [], []
        if self.opening_action == 4:
            earlier = actor.pending.get(self.clock - 1) if self.clock % PERIOD else None
            option, utility, planned_law = plan(model, item, earlier, float(actor.rates @ actor.prior))
        chosen = option if self.opening_action else baseline
        self.opening_votes.append({"clock": self.clock, "law": law.tolist(), "base": baseline,
                                   "greedy": greedy, "chosen": chosen, "utility": utility, "planned_law": planned_law})
        return (chosen, "inference") if self.opening_action else (baseline, route)

    def panel(self, era, closed=False):
        if closed or self.certificates or not self.opening_action:
            return super().panel(era, closed)
        (points, mass), _ = self.combined()
        x, tie, codes, truth = self.grading[era]
        return int((score_set(points, mass, x, tie, codes) == truth).sum())

    def train(self, clock, evidence, points, **detail):
        slot = clock % PERIOD
        if self.opening_action < 2 or slot not in PHYSICAL_WRITES:
            return super().train(clock, evidence, points, **detail)
        actor = self.learner
        (full, weight), law = self.combined()
        if not law[0]:
            return super().train(clock, evidence, points, **detail)
        if len(full) > 2 * SAMPLE:
            full = full[quantiles(weight, 2 * SAMPLE)]
            weight = np.full(len(full), 1. / len(full))
        summary = [law[0], law[0], law[1], law[3], law[2], len(actor.samples),
                   sum(not exact for _, _, exact in actor.samples)]
        slate, _, work = project(actor, full, weight, summary)
        chosen, initial = slate[CONDITIONED]
        sample, weight = chosen.tolist(), initial.tolist()
        result = self.call("fit", support=sample, initial_mass=weight)
        assert result["max_error"] <= MAX_FIT_ERROR
        self.coefficients[self.active] = result["support"]
        self.active_mass = initial.copy()
        self.events.append({"clock": clock, "write": evidence, "support_sha": stamp(sample),
                            "prediction_sha": stamp(result["support"]), "error": result["max_error"],
                            "support": result["support"], "start_mass": weight, "initial_mass": weight} | detail)
        self.opening_writes.append({"clock": clock, "law": law, "work": work,
                                    "samples": len(actor.samples), "source": self.opening_plans[-1]["source"]})
        if slot == CLOCK[0] and self.use_head:
            self.first_writes.append({"clock": clock, "used": True,
                                      "head": [result["support"], weight], "rate": float(actor.rates @ actor.prior)})

    def release(self, clock, panel):
        super().release(clock, panel)
        self.opening_model = None

    def checkpoint(self):
        assert self.opening_model is None
        return super().checkpoint() | {"opening_arm": self.open_arm_name, "opening_action": self.opening_action,
                                       "opening_private": self.opening_bytes}

    def restore(self, state):
        assert state["opening_arm"] == self.open_arm_name
        self.opening_action = state["opening_action"]
        self.opening_bytes = state["opening_private"]
        super().restore(state)


def factory(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def matched(origin, draw, seed, t):
    era = t // PERIOD
    card = origin.world["tasks"][t]
    target = witness(draw, seed, era, card)
    key = scope(card)
    branches, common = [], None
    shared = (origin.world, origin.truth, origin.faults, origin.recipe, origin.grading)
    memo = {id(x): x for x in shared}
    names = set(TAPES) | {"openings", "choices", "transport", "rpcs"}
    ids = [id(getattr(origin, k)) for k in names if hasattr(origin, k)]
    for i in range(len(OPTIONS)):
        clone = deepcopy(origin, memo | {k: [] for k in ids})
        clone.forced_opening = t, i
        for clock in range(t, t + PERIOD):
            clone.step(clock)
        entry = clone.opening_plans[0]
        assert entry["plan"] == i
        plain = {k: v for k, v in entry.items() if k != "plan"}
        if common is None:
            common = plain
        assert common == plain
        mark, rows = clone.milestones[era], clone.rows
        shelf = [clone.fake_factors[key], clone.published_mass[key]]
        grade = [sum(r[1] == r[2] for r in rows), CAP if mark is None else mark[1],
                 assess(target, *map(np.asarray, shelf), clone.truth), sum(r[1] == r[2] for r in rows[:2])]
        branches.append({"mode": i, "value": grade, "rows": rows, "mark": mark, "head": shelf,
                         "votes": clone.opening_votes, "writes": clone.opening_writes})
    return {"plan": common, "branches": branches}


def simulate(cfg, draw, seed, arm, developing=False):
    def create():
        return factory(cfg, draw, seed, arm)

    active, anchors = create(), []
    for t in range(STEPS):
        if t == MID:
            first = active
            active, digest = switch_session(active, create)
        if developing and t % PERIOD == 0:
            anchors.append(matched(active, draw, seed, t))
        active.step(t)
    body = {k: getattr(first, k) + getattr(active, k) for k in TAPES}
    for row in anchors:
        t = row["plan"]["clock"]
        assert row["branches"][0]["rows"] == body["rows"][t:t + PERIOD]
    return body | {"mid": digest, "terminal": active.checkpoint(), "milestones": active.milestones,
                   "anchors": anchors, "closed": [active.panel(e, closed=True) for e in range(EPOCHS)]}


def physical_part(cfg, draw, seed, arm, part, call, before=None):
    run = factory(cfg, draw, seed, arm, call)
    if part:
        run.restore(before["state"])
        assert run.checkpoint() == before["state"]
        assert run.call("restore", name=f"{seed}-{arm}-{MID}") == run.slots
        assert run.call("audit") == before["audit"]
    else:
        assert before is None and run.call("reset") is True
    for clock in range(part * MID, (part + 1) * MID):
        run.step(clock)
    state, audit = physical_state(run)
    saved = run.call("save", name=f"{seed}-{arm}-{(part + 1) * MID}")
    return {"seed": seed, "arm": arm, "part": part, "state": state, "audit": audit, "rpcs": run.rpcs,
            "weights": saved} | {k: getattr(run, k) for k in TAPES}


def specification(stage):
    physical = PHYSICAL if stage == "cuda" else ()
    return {"name": NAME, "stage": stage, "tasks": STEPS, "periods": EPOCHS, "mid": MID,
            "count": COUNTS[stage], "range": list(RANGES[stage]), "bootstrap": BOOTSTRAP,
            "options": list(OPTIONS), "physical_arms": list(physical),
            "arms": list((*PHYSICAL, *CONTROLS) if physical else PROGRAM_ARMS)}


def inputs(root, parent, prior, previous, library):
    method, draw = [read(root / (k + ".json")) for k in ("method", "draw")]
    stage = method["stage"]
    names = ("method.json", "draw.json") if stage == "development" else ("method.json", "draw.json", "fit.json")
    assert read(root / "input.json") == {k: sha(root / k) for k in names}
    assert all(method[k] == v for k, v in specification(stage).items())
    assert method["files"] == {f: sha(Path(f)) for f in FILES}
    assert method["parent"] == sha(parent / "input.json") and method["prior"] == sha(prior / "input.json")
    assert method["previous"] == sha(previous / "audit.json")
    assert read(previous / "audit.json")["best"] == PARENT
    cfg, _ = transport_inputs(parent, "held", library)
    assert method["library"] == cfg["library"] and method["base"] == read(prior / "method.json")["base"]
    seeds = draw["seeds"]
    assert len(seeds) == len(set(seeds)) == COUNTS[stage] and all(RANGES[stage][0] <= s < RANGES[stage][1] for s in seeds)
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}
    if stage != "development":
        cfg["opening_fit"] = read(root / "fit.json")
    return method, draw, cfg


def records(root, draw, stage):
    catalogue = read(root / "capture.json")
    assert sha(root / "input.json") == catalogue["input"]
    assert [q["seed"] for q in catalogue["history"]] == draw["seeds"]
    for entry in catalogue["history"]:
        seed = entry["seed"]
        path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
        assert sha(path) == entry["file"]
        yield seed, load_gzip(path)


def fit_saved(root, draw):
    return fit([row for _, row in records(root, draw, "development")])


def prepare(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    assert read(args.prior / "input.json")["method.json"] == sha(args.prior / "method.json")
    old = read(args.previous / "audit.json")
    assert old["input"] == sha(args.previous / "input.json") and old["best"] == PARENT
    cfg, _ = transport_inputs(args.parent, "held", args.library)
    root, stage = args.root, args.stage
    proof = specification(stage) | {
        "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {f: sha(Path(f)) for f in FILES}, "parent": sha(args.parent / "input.json"),
        "prior": sha(args.prior / "input.json"), "base": read(args.prior / "method.json")["base"],
        "library": cfg["library"], "previous": sha(args.previous / "audit.json"),
    }
    if stage == "cuda":
        parent_run, _, _ = inputs(args.held, args.parent, args.prior, args.previous, args.library)
        assert parent_run["stage"] == "program"
        entry = read(args.held / "mechanism.json")
        assert entry["cuda_entry"] and entry["input"] == sha(args.held / "input.json")
        proof["entry"] = [entry["input"], sha(args.held / "mechanism.json")]
    root.mkdir()
    files = ["method.json", "draw.json"]
    if stage != "development":
        md, draw, _ = inputs(args.development, args.parent, args.prior, args.previous, args.library)
        assert md["stage"] == "development" and md["files"] == proof["files"]
        durable(root / "fit.json", fit_saved(args.development, draw))
        proof |= {"development": sha(args.development / "input.json"), "training": sha(args.development / "capture.json")}
        files.append("fit.json")
    durable(root / "method.json", proof)
    seeds = draw_history_keys(RANGES[stage], COUNTS[stage])
    durable(root / "draw.json", {"seeds": seeds, "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)},
                                 "nonce": token_hex(24)})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {name: sha(root / name) for name in files})
    print("Sealed opening intervention", stage, sha(root / "input.json"), flush=True)


def program(root, cfg, draw, seed, stage):
    started = monotonic()
    if stage == "development":
        raw = simulate(cfg, draw, seed, REF, True)
    else:
        arms = PROGRAM_ARMS if stage == "program" else CONTROLS
        raw = {arm: closed(cfg, draw, seed, arm) if arm in CONTROLS else simulate(cfg, draw, seed, arm) for arm in arms}
    path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
    save_gzip(path, raw)
    print("Captured opening trajectory", stage, seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - started, 6)}


def hardware(args, method, draw, cfg):
    paths, workers = {}, []
    (args.root / "weights").mkdir()

    def save(name, data):
        save_gzip(args.root / name, data)
        paths[name] = sha(args.root / name)

    for part in (0, 1):
        with device(args, part, method) as (handle, call):
            workers.append(handle)
            for seed in draw["seeds"]:
                for arm in PHYSICAL:
                    name = f"{seed}-{arm}"
                    before = load_gzip(args.root / f"{name}-0.json.gz") if part else None
                    save(f"{name}-{part}.json.gz", physical_part(cfg, draw, seed, arm, part, call, before))
                print("Captured CUDA opening trajectory", part, seed, flush=True)
    with device(args, 2, method) as (handle, call):
        workers.append(handle)
        for seed in draw["seeds"]:
            for arm in PHYSICAL:
                name = f"{seed}-{arm}"
                final = load_gzip(args.root / f"{name}-1.json.gz")
                save(f"{name}-readback.json.gz", readback(call, draw, seed, arm, final))
                if arm == PRIMARY:
                    save(f"{seed}-pressure.json.gz", run_pressure(draw, seed, arm, final, call))
            print("Captured CUDA opening cold recovery and eviction", seed, flush=True)
    return paths, workers


def capture(args):
    start = monotonic()
    method, draw, cfg = inputs(args.root, args.parent, args.prior, args.previous, args.library)
    assert method["stage"] == args.stage and not (args.root / "capture.json").exists()
    catalog, workers = {}, []
    if args.stage == "cuda":
        assert all(sha(args.source / f) == v for f, v in method["files"].items())
        catalog, workers = hardware(args, method, draw, cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = [pool.submit(program, args.root, cfg, draw, s, args.stage) for s in draw["seeds"]]
        completed = [job.result() for job in results]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": completed,
                                         "physical": catalog, "workers": workers, "seconds": round(monotonic() - start, 6)})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=tuple(RANGES))
    for k in ("parent", "prior", "previous", "library", "development", "held", "source", "launcher", "model"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--site", type=Path, action="append", default=[])
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
