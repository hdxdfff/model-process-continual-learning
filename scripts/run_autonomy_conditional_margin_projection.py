"""Run fixed-width conditional vote experiments in the original composed stream."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_rank import EPOCHS, PERIOD, stamp
from scripts.autonomy_conditional_margin_projection import METHODS, WRITES, construct, preferred, train
from scripts.autonomy_conditioned_protocol_projection import project
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_early_evidence_transfer import (
    CAP, COMPARATORS as OLD, CONTROLS, FILES as ANCESTORS, MID, STEPS,
    TAPES as PREVIOUS_TAPES, Driver as OpeningDriver, arguments as old_arguments, binding,
    fork as clone, inputs as old_inputs, records, scope, trace as earlier,
)
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_physical_projection_init import device
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "conditional-vote-margin-v1"
REFERENCE = METHODS[0]
PRIMARY = "margin-learned"
TREATMENTS = (*METHODS, "margin-random", "margin-rule", PRIMARY)
COMPARATORS = ("opening-joint-shape", "opening-shape-learned", *OLD)
PROGRAM = (*TREATMENTS, *COMPARATORS, *CONTROLS)
TAPES = (*PREVIOUS_TAPES, "margin_writes")
ANCHOR_PERIODS = (3, 5, 8, 11, 14, 17)
RANGES = {"development": (4_067_000_000, 4_068_000_000), "program": (4_068_000_000, 4_069_000_000),
          "cuda": (4_069_000_000, 4_070_000_000)}
COUNTS = {"development": 24, "program": 24, "cuda": 6}
BOOTSTRAP = 146091452
FILES = ("docs/autonomy-conditional-margin-projection.md", "scripts/autonomy_conditional_margin_projection.py",
         "scripts/run_autonomy_conditional_margin_projection.py", "scripts/verify_autonomy_conditional_margin_projection.py",
         "scripts/check_autonomy_conditional_margin_device.py",
         *ANCESTORS)


class Driver(OpeningDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, "opening-reference", world, truth, faults, cfg, invoke)
        self.margin_arm = arm
        self.margin_writes = []
        self.margin_forced = self.margin_pending = self.margin_result = None

    def train(self, clock, evidence, points, **detail):
        if clock % PERIOD not in WRITES:
            return super().train(clock, evidence, points, **detail)
        existing = self.coefficients.get(self.active)
        previous = None if clock % PERIOD == WRITES[0] or existing is None else (
            np.asarray(existing), self.active_mass.copy())
        self.margin_pending = clock, previous
        try:
            super().train(clock, evidence, points, **detail)
            entry, mass, support = self.margin_result
            self.margin_writes.append(entry)
            if entry["choice"]:
                self.active_mass = mass.copy()
                event = self.events[-1]
                assert event["clock"] == clock and "write" in event
                event["support_sha"] = stamp(support.tolist())
                if "support" in event:
                    event["support"] = self.coefficients[self.active]
                for name in ("initial_mass", "start_mass"):
                    if name in event:
                        event[name] = mass.tolist()
                # Keep the conditioned writer's actual delivered head in its tape.
                if self.first_writes and self.first_writes[-1]["clock"] == clock:
                    self.first_writes[-1]["head"] = [self.coefficients[self.active], mass.tolist()]
        finally:
            self.margin_pending = self.margin_result = None

    def call(self, op, **packet):
        if op != "fit" or self.margin_pending is None:
            return super().call(op, **packet)
        clock, previous = self.margin_pending
        assert self.margin_result is None
        actor = self.learner
        points = np.asarray(packet["support"])
        base_mass = np.asarray(packet.get("initial_mass", self.active_mass))
        if self.use_head:
            teacher, weight, summary = self.early.view(actor)
            if "initial_mass" not in packet:
                # The program parent attaches its projected mass after fit returns.
                projected, _, _ = project(actor, teacher, weight, summary)
                ordinary, base_mass = projected[SCHEDULE[clock % PERIOD]]
                assert np.array_equal(points, ordinary)
        else:
            teacher, weight = actor.points, actor.weights()
        options, info = construct(actor, teacher, weight, (points, base_mass), previous, clock)
        selected = preferred(self.margin_arm, info, self.seed, self.recipe.get("margin_fit"))
        if self.margin_forced is not None:
            tick, selected = self.margin_forced
            assert clock == tick and 0 <= selected < len(options)
            self.margin_forced = None
        wanted, mass = options[selected]
        info |= {"choice": selected, "raw": [stamp(points.tolist()), stamp(base_mass.tolist())],
                 "selected": [stamp(wanted.tolist()), stamp(mass.tolist())],
                 "legal": stamp(actor.save()), "mass": mass.tolist()}
        self.margin_result = info, mass, wanted
        if selected:
            packet = packet | {"support": wanted.tolist(), "initial_mass": mass.tolist()}
        return super().call(op, **packet)

    def checkpoint(self):
        assert self.margin_forced is self.margin_pending is self.margin_result is None
        return super().checkpoint() | {"margin_arm": self.margin_arm}

    def restore(self, state):
        assert state["margin_arm"] == self.margin_arm
        super().restore(state)


def make(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def fork(live):
    new = clone(live)
    new.margin_writes = []
    if live.first_writes:
        # The weight update logs whether this period had the conditioned first write.
        new.first_writes = list(live.first_writes[-1:])
    return new


def published(actor, card):
    key = scope(card)
    return [actor.fake_factors[key], actor.published_mass[key]]


def visit_score(rows, marks, probe, head, truth):
    return [sum(row[1] == row[2] for row in rows),
            sum(CAP if marker is None else marker[1] for marker in marks),
            assess(probe, *map(np.asarray, head), truth)]


def matched(origin, draw, seed, clock):
    cycle = clock // PERIOD
    end = (cycle + 2) * PERIOD
    card = origin.world["tasks"][cycle * PERIOD]
    board = witness(draw, seed, cycle, card)
    paths, record = [], None
    for action in range(len(METHODS)):
        if record is not None and action >= len(record["metrics"]):
            break
        child = fork(origin)
        child.margin_forced = clock, action
        for t in range(clock, end):
            child.step(t)
        opening = child.margin_writes[0]
        assert opening["clock"] == clock and opening["choice"] == action and child.margin_forced is None
        design = {k: opening[k] for k in ("clock", "base", "features", "metrics", "rate", "sources",
                                         "paths", "teacher", "retention", "work", "raw", "legal")}
        if record is None:
            record = design
        else:
            assert design == record
        settled = published(child, card)
        marks = child.milestones[cycle:cycle + 2]
        writes = [e for e in child.events if "write" in e]
        paths.append({
            "rows": child.rows, "mark": marks, "head": settled, "choice": opening, "writes": writes,
            "score": visit_score(child.rows, marks, board, settled, child.truth),
        })
    return {"design": record, "paths": paths}


def simulate(cfg, draw, seed, arm, development=False, anchors=ANCHOR_PERIODS):
    def create():
        return make(cfg, draw, seed, arm)

    live = create()
    pairs = []
    for t in range(STEPS):
        if t == MID:
            first = live
            live, middle = switch_session(live, create)
        cycle, clock = divmod(t, PERIOD)
        if development and cycle in anchors and clock in WRITES:
            pairs.append(matched(live, draw, seed, t))
        live.step(t)
    raw = {k: getattr(first, k) + getattr(live, k) for k in TAPES}
    for pair in pairs:
        t = pair["design"]["clock"]
        end = (t // PERIOD + 2) * PERIOD
        assert pair["paths"][0]["rows"] == raw["rows"][t:end]
    return raw | {"mid": middle, "terminal": live.checkpoint(), "milestones": live.milestones,
                  "closed": [live.panel(i, closed=True) for i in range(EPOCHS)], "pairs": pairs}


def trace(cfg, draw, seed, arm):
    return simulate(cfg, draw, seed, arm) if arm in TREATMENTS else earlier(cfg, draw, seed, arm)


def base(args):
    prior, _, cfg = old_inputs(args.early_study, args)
    assert prior["stage"] == "program"
    audit = read(args.early_study / "audit.json")
    assert audit["input"] == sha(args.early_study / "input.json")
    tags = {k: prior[k] for k in ("base", "library", "line_library", "support_library")}
    return tags | {"early_study": audit["input"], "early_score": sha(args.early_study / "audit.json")}, cfg


def device_arms(score):
    sorted_others = sorted(COMPARATORS, key=lambda a: (-score["arms"][a]["first"][0], COMPARATORS.index(a)))
    return (REFERENCE, PRIMARY, METHODS[2], *sorted_others[:2])


def gate(held):
    tag = sha(held / "input.json")
    data, result = (read(held / name) for name in ("audit.json", "mechanism.json"))
    assert data["input"] == result["input"] == tag and result["cuda_entry"]
    return {"input": tag, "mechanism": sha(held / "mechanism.json")}, device_arms(data)


def specification(stage, physical=()):
    arms = (REFERENCE,) if stage == "development" else PROGRAM if stage == "program" else (*physical, *CONTROLS)
    return {"name": NAME, "stage": stage, "range": list(RANGES[stage]), "count": COUNTS[stage],
            "tasks": STEPS, "periods": EPOCHS, "resume": MID, "physical_arms": list(physical),
            "arms": list(arms), "anchors": list(ANCHOR_PERIODS), "writes": list(WRITES), "bootstrap": BOOTSTRAP}


def inputs(root, args):
    method, draw = (read(root / n) for n in ("method.json", "draw.json"))
    stage = method["stage"]
    names = ("method.json", "draw.json") + (() if stage == "development" else ("fit.json",))
    assert read(root / "input.json") == {n: sha(root / n) for n in names}
    tags, cfg = base(args)
    physical = ()
    if stage == "cuda":
        anchor, physical = gate(args.held)
        assert method["entry"] == anchor
    assert all(method[k] == value for k, value in (specification(stage, physical) | tags).items())
    assert method["files"] == {k: sha(Path(k)) for k in FILES}
    seeds = draw["seeds"]
    assert len(seeds) == len(set(seeds)) == COUNTS[stage] and all(s in range(*RANGES[stage]) for s in seeds)
    assert len(draw["nonce"]) == 48 and draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}
    if stage != "development":
        cfg["margin_fit"] = read(root / "fit.json")
    return method, draw, cfg


def fit_saved(root, draw):
    histories = []
    for _, data in records(root, draw, "development"):
        pairs = [{"design": row["design"], "paths": [{"score": path["score"]} for path in row["paths"]]}
                 for row in data["pairs"]]
        histories.append({"pairs": pairs})
    return train(histories)


def prepare(args):
    stages, out = args.stage, args.root
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    tags, _ = base(args)
    physical, entry = (), {}
    if stages == "cuda":
        proof, physical = gate(args.held)
        entry = {"entry": proof}
    method = specification(stages, physical) | tags | entry | {
        "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {k: sha(Path(k)) for k in FILES},
    }
    names = ["method.json", "draw.json"]
    if stages != "development":
        parent, _, _ = inputs(args.development, args)
        assert parent["stage"] == "development" and parent["files"] == method["files"]
        fit = args.development / "fit.json"
        tag = {"input": sha(args.development / "input.json"), "capture": sha(args.development / "capture.json")}
        assert read(args.development / "fit-verified.json") == tag | {"fit": sha(fit)}
        method |= {"development": tag["input"], "training": tag["capture"]}
        names.append("fit.json")
    out.mkdir()
    if stages != "development":
        durable(out / "fit.json", read(fit))
    durable(out / "method.json", method)
    seeds = draw_history_keys(RANGES[stages], COUNTS[stages])
    durable(out / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                               "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (out / "draw.json").chmod(0o600)
    durable(out / "input.json", {key: sha(out / key) for key in names})
    print("Frozen conditional vote cohort", stages, sha(out / "input.json"), flush=True)


def history(root, cfg, draw, seed, stage):
    started = monotonic()
    costs = {}
    if stage == "development":
        raw = simulate(cfg, draw, seed, REFERENCE, True)
    else:
        raw = {}
        for arm in PROGRAM if stage == "program" else CONTROLS:
            begin = monotonic()
            raw[arm] = trace(cfg, draw, seed, arm)
            costs[arm] = round(monotonic() - begin, 6)
    path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
    save_gzip(path, raw)
    print("Captured conditional vote", stage, seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - started, 6), "arms": costs}


def physical_part(cfg, draw, seed, arm, part, call, before=None):
    from scripts.run_autonomy_early_evidence_transfer import physical_part as prior_part
    if arm not in TREATMENTS:
        return prior_part(cfg, draw, seed, arm, part, call, before)
    unit = make(cfg, draw, seed, arm, call)
    assert (before is None) == (part == 0)
    name = f"{seed}-{arm}-{MID}"
    if before is None:
        assert unit.call("reset") is True
    else:
        unit.restore(before["state"])
        assert unit.checkpoint() == before["state"] and unit.call("restore", name=name) == unit.slots
        assert unit.call("audit") == before["audit"]
    for t in range(part * MID, (part + 1) * MID):
        unit.step(t)
    state, audit = physical_state(unit)
    weights = unit.call("save", name=f"{seed}-{arm}-{(part + 1) * MID}")
    return {"seed": seed, "arm": arm, "part": part, "state": state, "audit": audit, "weights": weights,
            "rpcs": unit.rpcs, **{k: getattr(unit, k) for k in TAPES}}


def hardware(args, cfg, method, draw, pressure_arm=PRIMARY):
    assert all(sha(args.source / k) == h for k, h in method["files"].items())
    (args.root / "weights").mkdir()
    phases, files, middles = [], {}, {}

    def save(filename, raw):
        path = args.root / f"{filename}.json.gz"
        save_gzip(path, raw)
        files[path.name] = sha(path)

    for i in range(3):
        with device(args, i, cfg) as (meta, call):
            phases.append(meta)
            for seed in draw["seeds"]:
                for arm in method["physical_arms"]:
                    key = seed, arm
                    if i == 0:
                        middles[key] = physical_part(cfg, draw, seed, arm, 0, call)
                        save(f"{seed}-{arm}-0", middles[key])
                    elif i == 1:
                        save(f"{seed}-{arm}-1", physical_part(cfg, draw, seed, arm, 1, call, middles[key]))
                    else:
                        from scripts.run_autonomy_composed_multisuffix import load_gzip
                        full = load_gzip(args.root / f"{seed}-{arm}-1.json.gz")
                        save(f"{seed}-{arm}-readback", readback(call, draw, seed, arm, full))
                        if arm == pressure_arm:
                            save(f"{seed}-pressure", run_pressure(draw, seed, arm, full, call))
                print("Captured conditional vote device", seed, i, flush=True)
    return phases, files


def capture(args):
    method, draw, cfg = inputs(args.root, args)
    assert method["stage"] == args.stage and not (args.root / "capture.json").exists()
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        seeds = draw["seeds"]
        n = len(seeds)
        rows = list(pool.map(history, [args.root] * n, [cfg] * n, [draw] * n, seeds, [args.stage] * n))
    phases, files = hardware(args, cfg, method, draw) if args.stage == "cuda" else ([], {})
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": rows,
                                        "processes": phases, "device": files, "seconds": round(monotonic() - started, 6)})
    if args.stage == "development":
        durable(args.root / "fit.json", fit_saved(args.root, draw))


def arguments(parser):
    old_arguments(parser)
    parser.add_argument("--early-study", type=Path, required=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    arguments(p)
    p.add_argument("stage", choices=tuple(RANGES))
    for name in ("source", "model", "launcher"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--site", action="append", default=[])
    args = p.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
