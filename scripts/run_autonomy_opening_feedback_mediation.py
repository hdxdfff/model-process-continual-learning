"""Collect matched opening paths and independent certificate-and-write histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CAP as PRIVATE_LIMIT, CLOCK, DELAY, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_opening_feedback_policy import OPTIONS, compress, decision, design, fit
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_opening_reissue_prior import (
    CAP, CONTROLS, FILES as ANCESTORS, MID, REF, STEPS, TAPES as OPENING_TAPES,
    Driver as OpeningDriver, binding, closed, inputs as opening_inputs, scope,
)
from scripts.run_autonomy_physical_projection_init import device
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "first-certificate-and-opening-receipt-mediation-v1"
GREEDY = "open-greedy"
OLD_LEARNED = "open-learned"
PRIMARY = "learned-certificate-write"
FIXED = (REF, GREEDY, OLD_LEARNED, "mask-first-write", "forecast-pending", "forecast-mask")
PROGRAM = (*FIXED, "random-certificate-write", PRIMARY, *CONTROLS)
PHYSICAL = (*FIXED, "random-certificate-write", PRIMARY)
RANGES = {"development": (4_047_000_000, 4_048_000_000), "program": (4_048_000_000, 4_049_000_000),
          "cuda": (4_049_000_000, 4_050_000_000)}
COUNTS = {"development": 36, "program": 24, "cuda": 6}
BOOTSTRAP = 237745101
TAPES = (*OPENING_TAPES, "certificate_decisions")
FILES = (
    "docs/autonomy-opening-feedback-mediation.md",
    "scripts/autonomy_opening_feedback_policy.py",
    "scripts/run_autonomy_opening_feedback_mediation.py",
    "scripts/verify_autonomy_opening_feedback_mediation.py",
    *ANCESTORS,
    "scripts/autonomy_composed_passage.py",
    "scripts/run_autonomy_hidden_rank_bank.py",
    "scripts/run_autonomy_condition_before_projection.py",
    "scripts/run_autonomy_late_numeric_long.py",
    "scripts/run_autonomy_receipt_temperature.py",
)


class Driver(OpeningDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, arm if arm in (REF, OLD_LEARNED) else GREEDY, world, truth, faults, cfg, invoke)
        self.certificate_arm = arm
        self.certificate_decisions = []
        self.first_override = None
        self.project_override = None
        self.cached_plan = None
        self.mask_projection = False

    def certificate_plan(self, clock, menu):
        actor = self.learner
        base = int(first_passage(actor, menu, clock)[1:, -2].argmin())
        numeric = compress(actor.points, actor.weights())
        (opening_points, opening_mass), _ = self.combined()
        opening = compress(opening_points, opening_mass)
        heads = [numeric, opening]
        waiting = [actor.pending[t] for t in range(clock - CLOCK[0], clock)]
        assert all(item[0] == self.epoch for item, _ in waiting)
        card = self.world["tasks"][clock]
        task = example(card) if card["date"] == self.epoch else None
        rate = float(actor.rates @ actor.prior)
        source = self.opening_plans[-1]["source"]
        plan = design(heads, menu, task, waiting, rate, base, self.epoch, source[0] is not None)
        return {"clock": clock, "base": base, "state": stamp(actor.save()), "plan": plan, "heads": heads,
                "rate": rate, "submitted": [int(q) for _, q in waiting], "recurring": source[0] is not None}

    def buy(self, clock):
        if clock % PERIOD != CLOCK[0]:
            return super().buy(clock)
        cards = self.world["offer"][str(clock)]
        menu = [example(card) for card in cards]
        if self.cached_plan is None:
            record = self.certificate_plan(clock, menu)
        else:
            record, self.cached_plan = self.cached_plan, None
            assert record["clock"] == clock and record["state"] == stamp(self.learner.save())
        base = record["base"]
        action, score = decision(self.certificate_arm, base, record["plan"], self.seed, clock,
                                 self.recipe.get("certificate_fit"))
        if self.first_override is not None:
            action, self.first_override = self.first_override, None
        bought, masked = divmod(action, 2)
        self.mask_projection = bool(masked)
        try:
            if bought == base:
                choice, verdict = super().buy(clock)
                assert choice == bought
            else:
                card = cards[bought]
                verdict = independent_answer(card, self.truth)
                self.learner.certify_raw(menu[bought], verdict)
                self.certificates += 1
                self.cost += 1
                self.actions.append([clock, base, bought, None])
                self.train(clock, "certificate", support(self.learner),
                           paid=bought, verdict=verdict, card=stamp(card))
        finally:
            self.mask_projection = False
        self.certificate_decisions.append(record | {"action": action, "estimate": score, "label": verdict})
        return bought, verdict

    def train(self, clock, evidence, points, **detail):
        if clock % PERIOD != CLOCK[0] or (not self.mask_projection and self.project_override is None):
            return super().train(clock, evidence, points, **detail)
        actor = self.learner
        ledger = actor.pending
        projected = ledger.copy()
        for tick in range(clock - CLOCK[0], clock):
            item, answer = ledger[tick]
            assert item[0] == self.epoch
            if self.mask_projection:
                del projected[tick]
            else:
                projected[tick] = item, self.project_override[tick - clock + CLOCK[0]]
        self.project_override = None
        # Only compression sees the shadow view. The stream still delivers its own receipts.
        actor.pending = projected
        try:
            return super().train(clock, evidence, points, **detail)
        finally:
            actor.pending = ledger

    def checkpoint(self):
        assert self.first_override is self.project_override is self.cached_plan is None
        return super().checkpoint() | {"certificate_arm": self.certificate_arm}

    def restore(self, state):
        assert state["certificate_arm"] == self.certificate_arm
        super().restore(state)


def factory(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def matched(origin, draw, seed, clock):
    era = clock // PERIOD
    card = origin.world["tasks"][clock]
    probes = witness(draw, seed, era, card)
    key = scope(card)
    shared = (origin.world, origin.truth, origin.faults, origin.recipe, origin.grading)
    memo = {id(x): x for x in shared}
    names = set(TAPES) | {"openings", "choices", "transport", "rpcs"}
    tapes = [id(getattr(origin, name)) for name in names if hasattr(origin, name)]
    before = stamp(origin.checkpoint())

    def run(option=None, *, parent=False, projection=None, planning=None):
        unit = deepcopy(origin, memo | {k: [] for k in tapes})
        unit.forced_opening = clock, int(not parent)
        unit.first_override = option
        unit.project_override = projection
        unit.cached_plan = planning
        for t in range(clock, clock + PERIOD):
            unit.step(t)
        record, = unit.certificate_decisions
        write, = [q for q in unit.events if q["clock"] == clock + CLOCK[0] and "write" in q]
        assert unit.first_override is unit.project_override is None
        rows = unit.rows
        first = [write["support"], write["start_mass"]]
        head = [unit.fake_factors[key], unit.published_mass[key]]
        mark = unit.milestones[era]
        value = [sum(q[1] == q[2] for q in rows), CAP if mark is None else mark[1],
                 assess(probes, *map(np.asarray, head), unit.truth), sum(q[1] == q[2] for q in rows[:CLOCK[0]])]
        return record, {"action": record["action"], "rows": rows, "write": first, "head": head,
                        "mark": mark, "value": value}

    record, natural = run()
    reference, ref = run(parent=True)
    branches = [natural if k == natural["action"] else run(k, planning=record)[1] for k in range(OPTIONS)]
    pinned = run(ref["action"], projection=reference["submitted"], planning=record)[1]
    assert pinned["write"] == ref["write"]
    assert [r[1] for r in ref["rows"][CLOCK[0]:DELAY]] == [r[1] for r in pinned["rows"][CLOCK[0]:DELAY]]
    assert stamp(origin.checkpoint()) == before
    return {"clock": clock, "prefix": before, "record": record, "choices": branches,
            "reference": ref, "pinned": pinned}


def simulate(cfg, draw, seed, arm, development=False):
    def create():
        return factory(cfg, draw, seed, arm)

    run, anchors = create(), []
    for t in range(STEPS):
        if t == MID:
            first = run
            run, digest = switch_session(run, create)
        if development and t % PERIOD == 0:
            anchors.append(matched(run, draw, seed, t))
        run.step(t)
    trace = {k: getattr(first, k) + getattr(run, k) for k in TAPES}
    for anchor in anchors:
        clock, record = anchor["clock"], anchor["record"]
        assert anchor["choices"][record["action"]]["rows"] == trace["rows"][clock:clock + PERIOD]
        assert record == trace["certificate_decisions"][clock // PERIOD]
    return trace | {"mid": digest, "terminal": run.checkpoint(), "milestones": run.milestones,
                    "anchors": anchors, "closed": [run.panel(e, closed=True) for e in range(EPOCHS)]}


def specification(stage):
    arms = (*PHYSICAL, *CONTROLS) if stage == "cuda" else PROGRAM if stage == "program" else (GREEDY,)
    return {"name": NAME, "stage": stage, "tasks": STEPS, "periods": EPOCHS, "mid": MID,
            "count": COUNTS[stage], "range": list(RANGES[stage]), "bootstrap": BOOTSTRAP,
            "arms": list(arms), "physical_arms": list(PHYSICAL if stage == "cuda" else ())}


def parents(args):
    old, _, cfg = opening_inputs(args.opening, args.parent, args.prior, args.previous, args.library)
    assert old["stage"] == "program"
    audit = read(args.opening / "audit.json")
    assert audit["best"] == GREEDY and audit["input"] == sha(args.opening / "input.json")
    tags = {"parent": sha(args.parent / "input.json"), "prior": sha(args.prior / "input.json"),
            "opening": audit["input"], "opening_score": sha(args.opening / "audit.json"),
            "base": old["base"], "library": old["library"]}
    return tags, cfg


def inputs(root, args):
    method, draw = [read(root / (n + ".json")) for n in ("method", "draw")]
    stage = method["stage"]
    volumes = ["method.json", "draw.json"] + (["fit.json"] if stage != "development" else [])
    assert read(root / "input.json") == {n: sha(root / n) for n in volumes}
    assert method["files"] == {f: sha(Path(f)) for f in FILES}
    tags, cfg = parents(args)
    assert all(method[k] == v for k, v in (specification(stage) | tags).items())
    seeds = draw["seeds"]
    assert len(seeds) == len(set(seeds)) == COUNTS[stage] and all(s in range(*RANGES[stage]) for s in seeds)
    assert len(draw["nonce"]) == 48 and draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}
    if stage != "development":
        cfg["certificate_fit"] = read(root / "fit.json")
    return method, draw, cfg


def records(root, draw, stage):
    manifest = read(root / "capture.json")
    assert manifest["input"] == sha(root / "input.json")
    assert [q["seed"] for q in manifest["history"]] == draw["seeds"]
    for entry in manifest["history"]:
        seed = entry["seed"]
        path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
        assert sha(path) == entry["file"]
        yield seed, load_gzip(path)


def fit_saved(root, draw):
    return fit([data for _, data in records(root, draw, "development")])


def prepare(args):
    stage, root = args.stage, args.root
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    tags, _ = parents(args)
    method = specification(stage) | tags | {
        "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {f: sha(Path(f)) for f in FILES},
    }
    if stage == "cuda":
        gate = read(args.held / "mechanism.json")
        assert gate["input"] == sha(args.held / "input.json") and gate["cuda_entry"]
        method["entry"] = [gate["input"], sha(args.held / "mechanism.json")]
    if stage != "development":
        previous, draw, _ = inputs(args.development, args)
        assert previous["stage"] == "development" and previous["files"] == method["files"]
        fitted = fit_saved(args.development, draw)
        method |= {"development": sha(args.development / "input.json"), "training": sha(args.development / "capture.json")}
    root.mkdir()
    files = ["method.json", "draw.json"]
    if stage != "development":
        durable(root / "fit.json", fitted)
        files.append("fit.json")
    durable(root / "method.json", method)
    seeds = draw_history_keys(RANGES[stage], COUNTS[stage])
    durable(root / "draw.json", {"seeds": seeds, "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)},
                                 "nonce": token_hex(24)})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {f: sha(root / f) for f in files})
    print("Sealed opening mediation", stage, sha(root / "input.json"), flush=True)


def program(root, cfg, draw, seed, stage):
    start = monotonic()
    timings = {}
    if stage == "development":
        content = simulate(cfg, draw, seed, GREEDY, True)
    else:
        arms = PROGRAM if stage == "program" else CONTROLS
        content = {}
        for arm in arms:
            started = monotonic()
            if arm in CONTROLS:
                content[arm] = closed(cfg, draw, seed, arm)
            else:
                content[arm] = simulate(cfg, draw, seed, arm)
            timings[arm] = round(monotonic() - started, 6)
    path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
    save_gzip(path, content)
    print("Captured opening mediation", stage, seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6), "arms": timings}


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


def hardware(args, method, draw, cfg):
    paths, workers = {}, []
    (args.root / "weights").mkdir()

    def save(name, data):
        path = args.root / name
        save_gzip(path, data)
        paths[name] = sha(path)

    for part in (0, 1):
        with device(args, part, method) as (handle, call):
            workers.append(handle)
            for seed in draw["seeds"]:
                for arm in PHYSICAL:
                    name = f"{seed}-{arm}"
                    before = load_gzip(args.root / f"{name}-0.json.gz") if part else None
                    save(f"{name}-{part}.json.gz", physical_part(cfg, draw, seed, arm, part, call, before))
                print("Captured CUDA certificate and write", part, seed, flush=True)
    with device(args, 2, method) as (handle, call):
        workers.append(handle)
        for seed in draw["seeds"]:
            for arm in PHYSICAL:
                name = f"{seed}-{arm}"
                final = load_gzip(args.root / f"{name}-1.json.gz")
                save(f"{name}-readback.json.gz", readback(call, draw, seed, arm, final))
                if arm == PRIMARY:
                    save(f"{seed}-pressure.json.gz", run_pressure(draw, seed, arm, final, call))
            print("Captured cold recovery and capacity pressure", seed, flush=True)
    return paths, workers


def capture(args):
    start = monotonic()
    method, draw, cfg = inputs(args.root, args)
    assert method["stage"] == args.stage and not (args.root / "capture.json").exists()
    catalog, workers = {}, []
    if args.stage == "cuda":
        assert all(sha(args.source / f) == h for f, h in method["files"].items())
        catalog, workers = hardware(args, method, draw, cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(program, args.root, cfg, draw, seed, args.stage) for seed in draw["seeds"]]
        done = [job.result() for job in jobs]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": done,
                                         "physical": catalog, "workers": workers, "seconds": round(monotonic() - start, 6)})


def arguments(parser):
    parser.add_argument("root", type=Path)
    for k in ("parent", "prior", "previous", "opening", "library", "development", "held"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--jobs", type=int, default=8)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "capture"))
    arguments(parser)
    parser.add_argument("stage", choices=RANGES)
    for k in ("source", "launcher", "model"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--site", type=Path, action="append", default=[])
    args = parser.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
