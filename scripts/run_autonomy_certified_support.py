"""Collect matched coordinate and mass interventions without changing feedback budgets."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_certified_support import CHOICES, PRIMARY, RANDOM, RULE, choose_policy, construct, fit, use
from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_disagreement_calibration import CALIBRATED, NUMERIC, PRIMARY as OLD_MAIN, PUBLIC, RAW
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.run_autonomy_candidate_geometry import (
    FILES as ANCESTORS, RANDOM as GEOMETRY_RANDOM, inputs as geometry_inputs,
    physical_part as geo_hardware, simulate as geo_simulate,
)
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_disagreement_calibration import OLD_LEARNED, physical_part as choice_hardware, simulate as choice_simulate
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_opening_reissue_prior import CAP, CONTROLS, MID, REF, STEPS, TAPES as ANCESTOR_TAPES
from scripts.run_autonomy_opening_reissue_prior import Driver as OpeningDriver, binding, closed, scope
from scripts.run_autonomy_physical_projection_init import device
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "conditional-coordinate-mass-and-preservation-v1"
REFERENCE = CHOICES[0]
CURRENT = (*CHOICES, RANDOM, RULE, PRIMARY)
OLDER = (OLD_MAIN, PUBLIC, NUMERIC, CALIBRATED, RAW, OLD_LEARNED)
GEOMETRY = (GEOMETRY_RANDOM, "line-vote")
PROGRAM = (*CURRENT, *OLDER, *GEOMETRY, *CONTROLS)
PHYSICAL = (*CURRENT, *OLDER, *GEOMETRY)
RANGES = {"development": (4_056_000_000, 4_057_000_000), "program": (4_057_000_000, 4_058_000_000),
          "cuda": (4_058_000_000, 4_059_000_000)}
COUNTS = {"development": 36, "program": 24, "cuda": 6}
BOOTSTRAP = 709573235
TAPES = (*ANCESTOR_TAPES, "coordinate_writes")
FILES = (
    "docs/autonomy-certified-support.md", "scripts/autonomy_certified_support.py",
    "scripts/autonomy_certified_support.cpp", "scripts/run_autonomy_certified_support.py",
    "scripts/verify_autonomy_certified_support.py", *ANCESTORS,
)


class Driver(OpeningDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, REF, world, truth, faults, cfg, invoke)
        self.support_arm = arm
        self.coordinate_writes = []
        self.active_write = None
        self.previous_head = None
        self.force_support = None
        self.branch_clock = None

    def candidates(self, clock, points, mass):
        item = example(self.world["tasks"][clock])
        record = construct(self.learner, item, points, mass, self.previous_head, self.epoch, clock)
        model = self.recipe.get("support_fit", {}).get(str(clock % PERIOD))
        choice, score = choose_policy(self.support_arm, record, self.seed, model)
        if self.force_support is not None:
            expected, choice = self.force_support
            assert expected == clock and record["options"][choice] is not None
            self.force_support = None
        return record | {"chosen": choice, "estimate": score}

    def call(self, op, **data):
        if self.physical_mode and op == "fit" and (self.branch_clock is None or self.branch_clock == self.clock):
            assert self.active_write is None
            decision = self.candidates(self.clock, data["support"], data["initial_mass"])
            self.active_write = decision
            if decision["chosen"]:
                support, mass = decision["options"][decision["chosen"]]
                data = {"support": support, "initial_mass": mass}
        return super().call(op, **data)

    def train(self, clock, evidence, points, **detail):
        tracked = self.branch_clock is None or self.branch_clock == clock
        if tracked and clock % PERIOD not in CLOCK:
            self.previous_head = deepcopy(self.coefficients[self.active]), self.active_mass.tolist()
        try:
            super().train(clock, evidence, points, **detail)
            if not tracked:
                return
            event = self.events[-1]
            assert event["clock"] == clock and "write" in event
            if self.physical_mode:
                record, self.active_write = self.active_write, None
            else:
                record = self.candidates(clock, event["support"], self.active_mass)
            choice = record["chosen"]
            head, mass = record["options"][choice]
            if choice:
                if not self.physical_mode:
                    self.coefficients[self.active] = head
                fitted = deepcopy(self.coefficients[self.active])
                self.active_mass = np.asarray(mass)
                event.update({"support": fitted, "support_sha": stamp(head), "prediction_sha": stamp(fitted),
                              "start_mass": mass, "initial_mass": mass})
                if self.first_writes and self.first_writes[-1]["clock"] == clock:
                    self.first_writes[-1]["head"] = [fitted, mass]
            self.coordinate_writes.append(record | {"request": [head, mass], "predicted": self.coefficients[self.active]})
        finally:
            self.previous_head = None

    def checkpoint(self):
        assert self.force_support is self.active_write is self.previous_head is None
        return super().checkpoint() | {"support_arm": self.support_arm}

    def restore(self, state):
        assert state["support_arm"] == self.support_arm
        super().restore(state)


def factory(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def clone(origin):
    shared = (origin.world, origin.truth, origin.faults, origin.recipe, origin.grading)
    memo = {id(x): x for x in shared}
    for key in set(TAPES) | {"openings", "choices", "transport", "rpcs"}:
        if hasattr(origin, key):
            log = getattr(origin, key)
            memo[id(log)] = log[-1:] if key == "first_writes" else []
    return deepcopy(origin, memo)


def alternate(origin, draw, seed, clock, source):
    era, slot = divmod(clock, PERIOD)
    begin, end = era * PERIOD, (era + 1) * PERIOD
    task = origin.world["tasks"][begin]
    probes = witness(draw, seed, era, task)
    key = scope(task)
    bodies = {}
    for action, option in enumerate(source["options"][1:], 1):
        if option is None:
            continue
        unit = clone(origin)
        unit.branch_clock = clock
        unit.force_support = clock, action
        for t in range(clock, end):
            unit.step(t)
        entry, = unit.coordinate_writes
        assert all(entry[k] == source[k] for k in ("options", "metrics", "features", "clock", "moves"))
        assert entry["chosen"] == action and unit.force_support is None
        rows = unit.rows
        mark = unit.milestones[era]
        head = [unit.fake_factors[key], unit.published_mass[key]]
        goals = [sum(r[1] == r[2] for r in rows), CAP if mark is None else mark[1],
                 assess(probes, *map(np.asarray, head), unit.truth)]
        bodies[str(action)] = {"rows": rows, "mark": mark, "head": head, "value": goals}
    return {"record": source, "branches": bodies}


def simulate(cfg, draw, seed, arm, developing=False):
    def create():
        return factory(cfg, draw, seed, arm)

    live, trials = create(), []
    for clock in range(STEPS):
        if clock == MID:
            front = live
            live, digest = switch_session(live, create)
        origin = clone(live) if developing and clock % PERIOD in SCHEDULE else None
        live.step(clock)
        if origin is not None:
            source = live.coordinate_writes[-1]
            assert source["clock"] == clock and source["chosen"] == 0
            trials.append(alternate(origin, draw, seed, clock, source))
    raw = {k: getattr(front, k) + getattr(live, k) for k in TAPES}
    state = live.checkpoint()
    for anchor in trials:
        clock = anchor["record"]["clock"]
        era = clock // PERIOD
        card = live.world["tasks"][era * PERIOD]
        key = scope(card)
        rows = raw["rows"][clock:(era + 1) * PERIOD]
        mark = live.milestones[era]
        head = [live.fake_factors[key], live.published_mass[key]]
        keep = assess(witness(draw, seed, era, card), *map(np.asarray, head), live.truth)
        anchor["branches"]["0"] = {"rows": rows, "mark": mark, "head": head,
                                    "value": [sum(r[1] == r[2] for r in rows), CAP if mark is None else mark[1], keep]}
    return raw | {"anchors": trials, "terminal": state, "mid": digest, "milestones": live.milestones,
                   "closed": [live.panel(era, closed=True) for era in range(EPOCHS)]}


def specification(stage):
    return {"stage": stage, "name": NAME, "count": COUNTS[stage], "range": list(RANGES[stage]),
            "arms": [REFERENCE] if stage == "development" else list(PROGRAM),
            "physical_arms": list(PHYSICAL) if stage == "cuda" else [], "bootstrap": BOOTSTRAP,
            "tasks": STEPS, "periods": EPOCHS, "mid": MID, "manual_per_task": 0}


def parents(args):
    root = args.geometry_study
    tech, _, cfg = geometry_inputs(root, args)
    rating = read(root / "audit.json")
    assert tech["stage"] == "program" and rating["best"] == OLD_MAIN
    assert rating["input"] == sha(root / "input.json")
    return {"geometry": rating["input"], "geometry_score": sha(root / "audit.json"),
            "base": tech["base"], "library": tech["library"], "line_library": tech["line_library"]}, cfg


def inputs(root, args):
    method, draw = (read(root / k) for k in ("method.json", "draw.json"))
    stage = method["stage"]
    names = ("method.json", "draw.json") if stage == "development" else ("method.json", "draw.json", "fit.json")
    assert read(root / "input.json") == {n: sha(root / n) for n in names}
    keys, cfg = parents(args)
    assert all(method[k] == v for k, v in (specification(stage) | keys).items())
    assert method["files"] == {p: sha(Path(p)) for p in FILES}
    if args.support_library is not None:
        assert method["support_library"] == sha(args.support_library)
        use(args.support_library)
    seeds = draw["seeds"]
    assert len(seeds) == len(set(seeds)) == COUNTS[stage] and all(s in range(*RANGES[stage]) for s in seeds)
    assert len(draw["nonce"]) == 48 and draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}
    if stage != "development":
        cfg["support_fit"] = read(root / "fit.json")
    return method, draw, cfg


def records(root, draw, stage):
    manifest = read(root / "capture.json")
    assert manifest["input"] == sha(root / "input.json")
    assert [line["seed"] for line in manifest["history"]] == draw["seeds"]
    for info in manifest["history"]:
        seed = info["seed"]
        path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
        assert sha(path) == info["file"]
        yield seed, load_gzip(path)


def fit_saved(root, draw):
    # Only pre-action features and independently scored suffixes enter this trainer.
    data = []
    for _, raw in records(root, draw, "development"):
        data.append({"anchors": [
            {"record": {k: a["record"][k] for k in ("clock", "features")},
             "branches": {s: {"value": q["value"]} for s, q in a["branches"].items()}}
            for a in raw["anchors"]]})
    return fit(data, SCHEDULE)


def prepare(args):
    stage, root = args.stage, args.root
    tags, _ = parents(args)
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    document = specification(stage) | tags | {
        "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {p: sha(Path(p)) for p in FILES}, "support_library": sha(args.support_library),
    }
    if stage == "cuda":
        gate = read(args.held / "mechanism.json")
        assert gate["cuda_entry"] and gate["input"] == sha(args.held / "input.json")
        document["entry"] = [gate["input"], sha(args.held / "mechanism.json")]
    list_of_files = ["method.json", "draw.json"]
    if stage != "development":
        record, _, _ = inputs(args.development, args)
        assert record["stage"] == "development" and record["files"] == document["files"]
        recipe = args.development / "fit.json"
        pair = {"input": sha(args.development / "input.json"), "capture": sha(args.development / "capture.json")}
        assert read(args.development / "fit-verified.json") == pair | {"fit": sha(recipe)}
        learned = read(recipe)
        document |= {"development": pair["input"], "training": pair["capture"]}
        list_of_files.append("fit.json")
    root.mkdir()
    if stage != "development":
        durable(root / "fit.json", learned)
    durable(root / "method.json", document)
    seeds = draw_history_keys(RANGES[stage], COUNTS[stage])
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                 "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {k: sha(root / k) for k in list_of_files})
    print("Sealed certified-support cohort", stage, sha(root / "input.json"), flush=True)


def program_trace(cfg, draw, seed, arm):
    if arm in CONTROLS:
        return closed(cfg, draw, seed, arm)
    if arm in OLDER:
        return choice_simulate(cfg, draw, seed, arm)
    if arm in GEOMETRY:
        return geo_simulate(cfg, draw, seed, arm)
    return simulate(cfg, draw, seed, arm)


def program(root, cfg, draw, seed, stage):
    start = monotonic()
    times = {}
    if stage == "development":
        output = simulate(cfg, draw, seed, REFERENCE, True)
    else:
        output = {}
        for arm in PROGRAM if stage == "program" else CONTROLS:
            begins = monotonic()
            output[arm] = program_trace(cfg, draw, seed, arm)
            times[arm] = round(monotonic() - begins, 6)
    path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
    save_gzip(path, output)
    print("Captured certified-support history", stage, seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6), "arms": times}


def physical_part(cfg, draw, seed, arm, part, call, before=None):
    if arm in OLDER:
        return choice_hardware(cfg, draw, seed, arm, part, call, before)
    if arm in GEOMETRY:
        return geo_hardware(cfg, draw, seed, arm, part, call, before)
    run = factory(cfg, draw, seed, arm, call)
    if part:
        run.restore(before["state"])
        assert run.checkpoint() == before["state"]
        assert run.call("restore", name=f"{seed}-{arm}-{MID}") == run.slots
        assert run.call("audit") == before["audit"]
    else:
        assert before is None and run.call("reset") is True
    for t in range(part * MID, (part + 1) * MID):
        run.step(t)
    state, audit = physical_state(run)
    weights = run.call("save", name=f"{seed}-{arm}-{(part + 1) * MID}")
    return {"seed": seed, "arm": arm, "part": part, "state": state, "audit": audit, "rpcs": run.rpcs,
            "weights": weights} | {k: getattr(run, k) for k in TAPES}


def hardware(args, method, draw, cfg):
    root, files, workers = args.root, {}, []
    (root / "weights").mkdir()

    def save(name, content):
        save_gzip(root / name, content)
        files[name] = sha(root / name)

    for part in (0, 1):
        with device(args, part, method) as (worker, call):
            workers.append(worker)
            for s in draw["seeds"]:
                for a in PHYSICAL:
                    key = f"{s}-{a}"
                    start = load_gzip(root / f"{key}-0.json.gz") if part else None
                    save(f"{key}-{part}.json.gz", physical_part(cfg, draw, s, a, part, call, start))
                print("Captured actual certified-support writes", part, s, flush=True)
    with device(args, 2, method) as (worker, call):
        workers.append(worker)
        for s in draw["seeds"]:
            for a in PHYSICAL:
                key = f"{s}-{a}"
                final = load_gzip(root / f"{key}-1.json.gz")
                save(f"{key}-readback.json.gz", readback(call, draw, s, a, final))
                if a == PRIMARY:
                    save(f"{s}-pressure.json.gz", run_pressure(draw, s, a, final, call))
            print("Verified live readback and capacity intervention", s, flush=True)
    return files, workers


def capture(args):
    start = monotonic()
    method, draw, cfg = inputs(args.root, args)
    assert method["stage"] == args.stage and not (args.root / "capture.json").exists()
    files, workers = {}, []
    if args.stage == "cuda":
        assert all(sha(args.source / k) == v for k, v in method["files"].items())
        files, workers = hardware(args, method, draw, cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = [pool.submit(program, args.root, cfg, draw, s, args.stage) for s in draw["seeds"]]
        rows = [job.result() for job in runs]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": rows,
                                        "physical": files, "workers": workers, "seconds": round(monotonic() - start, 6)})


def arguments(parser):
    parser.add_argument("root", type=Path)
    for name in ("parent", "prior", "previous", "opening", "mediation", "previous-study", "geometry-study", "library",
                 "line-library", "support-library", "development", "held"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--jobs", type=int, default=8)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    arguments(p)
    p.add_argument("stage", choices=RANGES)
    for name in ("source", "launcher", "model"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--site", action="append", default=[])
    a = p.parse_args()
    (prepare if a.command == "prepare" else capture)(a)
