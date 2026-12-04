"""Collect equal-budget conditional geometry interventions and independent streams."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_candidate_line_integral import (
    ACTIONS, FLAGS, LAST, PRIMARY, RANDOM, RULE, WRITE, choose, conditional_law, design, fit, fit_mass, proof_features, use,
)
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_disagreement_calibration import PRIMARY as OLD_MAIN, RAW, CALIBRATED, NUMERIC, PUBLIC
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_disagreement_calibration import (
    FILES as ANCESTORS, OLD_LEARNED, inputs as old_inputs, physical_part as old_physical, simulate as old_simulate,
)
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_opening_reissue_prior import CAP, CONTROLS, MID, REF, STEPS, TAPES as PARENT_TAPES
from scripts.run_autonomy_opening_reissue_prior import Driver as OpeningDriver, binding, closed, scope
from scripts.run_autonomy_physical_projection_init import device
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "conditional-candidate-geometry-v1"
REFERENCE = ACTIONS[0]
CURRENT = (*ACTIONS, RANDOM, RULE, PRIMARY)
PREVIOUS = (OLD_MAIN, RAW, CALIBRATED, NUMERIC, PUBLIC, OLD_LEARNED)
PROGRAM = (*CURRENT, *PREVIOUS, *CONTROLS)
PHYSICAL = (*ACTIONS, RANDOM, RULE, PRIMARY, *PREVIOUS)
RANGES = {"development": (4_053_000_000, 4_054_000_000), "program": (4_054_000_000, 4_055_000_000),
          "cuda": (4_055_000_000, 4_056_000_000)}
COUNTS = {"development": 36, "program": 24, "cuda": 6}
BOOTSTRAP = 321937104
TAPES = (*PARENT_TAPES, "line_plans", "line_votes", "line_writes")
FILES = (
    "docs/autonomy-candidate-geometry.md", "scripts/autonomy_candidate_line_integral.py",
    "scripts/autonomy_candidate_line_integral.cpp", "scripts/run_autonomy_candidate_geometry.py",
    "scripts/verify_autonomy_candidate_geometry.py", *ANCESTORS,
    "scripts/autonomy_composed_feasible.py", "scripts/autonomy_composed_receipt_model.py",
    "scripts/autonomy_composed_weighted_projection.py",
)


class Driver(OpeningDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, REF, world, truth, faults, cfg, invoke)
        self.geometry_arm = arm
        self.geometry_mode = 0
        self.forced_regime = None
        self.plan_cache = None
        self.geometry_write = None
        self.line_plans, self.line_votes, self.line_writes = [], [], []

    def plan(self, clock, menu, current):
        actor = self.learner
        base = int(first_passage(actor, menu, clock)[1:, -2].argmin())
        law, joint, bill, byte_count = conditional_law(actor, current, menu)
        recurring = self.opening_plans[-1]["source"][0] is not None
        weak = sum(not q[2] for q in actor.samples)
        rate = float(actor.rates @ actor.prior)
        if law is None:
            scores, chosen, shape = [], base, [0.] * 14
        else:
            law, joint = law.round(12), joint.round(12)
            scores, chosen, shape = proof_features(law, joint, base, self.epoch, recurring, weak, rate)
        return {"clock": clock, "state": stamp(actor.save()), "original": base, "proposal": chosen, "scores": scores,
                "features": design(shape), "law": [] if law is None else law.round(12).tolist(),
                "joint": [] if joint is None else joint.round(12).tolist(),
                "recurring": recurring, "weak": weak, "error": rate, "work": bill, "packet_bytes": byte_count}

    def buy(self, clock):
        offset = clock % PERIOD
        cards = self.world["offer"][str(clock)]
        offered = [example(x) for x in cards]
        active = example(self.world["tasks"][clock])
        if self.plan_cache is None:
            event = self.plan(clock, offered, active)
        else:
            event, self.plan_cache = self.plan_cache, None
            assert event["clock"] == clock and event["state"] == stamp(self.learner.save())
        outcome = []
        if offset == CLOCK[0]:
            self.opening_model = None
            mode, outcome = choose(self.geometry_arm, event["features"], self.seed, clock, self.recipe.get("geometry_fit"))
            if self.forced_regime is not None:
                when, mode = self.forced_regime
                assert clock == when
                self.forced_regime = None
            self.geometry_mode = mode
        expected = event["proposal"] if FLAGS[self.geometry_mode] & 1 else event["original"]
        if offset == CLOCK[1]:
            self.forced_pair = clock, expected, 2
            selected, label = super().buy(clock)
        elif expected == event["original"]:
            selected, label = super().buy(clock)
        else:
            selected = expected
            label = independent_answer(cards[selected], self.truth)
            self.learner.certify_raw(offered[selected], label)
            self.cost += 1
            self.certificates += 1
            self.actions.append([clock, event["original"], selected, None])
            self.train(clock, "certificate", support(self.learner), paid=selected, verdict=label, card=stamp(cards[selected]))
        assert selected == expected
        self.line_plans.append(event | {"regime": self.geometry_mode, "policy_scores": outcome, "selected": selected, "label": label})
        return selected, label

    def prediction(self, card, closed=False):
        base, route = super().prediction(card, closed)
        if closed or not self.certificates or card["date"] != self.epoch or self.clock % PERIOD > LAST:
            return base, route
        item = example(card)
        law, _, bill, byte_count = conditional_law(self.learner, item)
        opinion = self.opinions[-1]
        assert opinion["clock"] == self.clock and opinion["submitted"] == base
        integrated = opinion["laws"][1] if law is None else law[0].round(12).tolist()
        mixed = .25 * np.asarray(opinion["laws"][0]) + .75 * np.asarray(integrated)
        alt = int(mixed.round(11).argmax())
        chosen = alt if FLAGS[self.geometry_mode] & 2 and law is not None else base
        opinion["submitted"] = chosen
        self.line_votes.append({"clock": self.clock, "mode": self.geometry_mode, "base": base, "proposal": alt, "chosen": chosen,
                                "law": integrated, "work": bill, "packet_bytes": byte_count})
        return (base, route) if base == chosen else (chosen, "integrated-active")

    def consolidation(self, clock, points, weights):
        card = self.world["tasks"][clock]
        law, _, bill, byte_count = conditional_law(self.learner, example(card), probes=True)
        former = np.asarray(weights)
        if law is None:
            fitted, errors, better = former, [], False
        else:
            fitted, errors, better = fit_mass(np.asarray(points), former, law[1:].round(12))
        chosen = bool(better and FLAGS[self.geometry_mode] & 4)
        mass = fitted.tolist() if chosen else former.tolist()
        return {"clock": clock, "former": former.tolist(), "candidate": fitted.tolist(),
                "used": chosen, "mass": mass, "error": errors, "support": points,
                "target": [] if law is None else law[1:].round(12).tolist(),
                "work": bill, "packet_bytes": byte_count}

    def call(self, op, **data):
        if self.physical_mode and op == "fit" and self.clock % PERIOD == WRITE:
            assert self.geometry_write is None
            self.geometry_write = self.consolidation(self.clock, data["support"], data["initial_mass"])
            if self.geometry_write["used"]:
                data = data | {"initial_mass": self.geometry_write["mass"]}
        return super().call(op, **data)

    def train(self, clock, evidence, points, **detail):
        super().train(clock, evidence, points, **detail)
        if clock % PERIOD == WRITE:
            last = self.events[-1]
            assert last["clock"] == clock
            if self.physical_mode:
                record, self.geometry_write = self.geometry_write, None
            else:
                record = self.consolidation(clock, last["support"], self.active_mass)
            assert record["clock"] == clock
            if record["used"]:
                self.active_mass = np.asarray(record["mass"])
                last.update({"start_mass": record["mass"], "initial_mass": record["mass"]})
            self.line_writes.append(record)

    def checkpoint(self):
        assert self.forced_regime is self.plan_cache is self.geometry_write is None
        return super().checkpoint() | {"geometry_arm": self.geometry_arm, "geometry_regime": self.geometry_mode}

    def restore(self, state):
        assert state["geometry_arm"] == self.geometry_arm
        self.geometry_mode = state["geometry_regime"]
        super().restore(state)


def factory(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def matched(origin, draw, seed, clock):
    era = clock // PERIOD
    card = origin.world["tasks"][clock]
    board = witness(draw, seed, era, card)
    contract = scope(card)
    shared = (origin.world, origin.truth, origin.faults, origin.recipe, origin.grading)
    memo = {id(x): x for x in shared}
    tapes = [id(getattr(origin, name)) for name in set(TAPES) | {"openings", "choices", "transport", "rpcs"}
             if hasattr(origin, name)]
    before = stamp(origin.checkpoint())
    plan, reference, output = None, None, []
    for mode in range(len(ACTIONS)):
        unit = deepcopy(origin, memo | {key: [] for key in tapes})
        unit.forced_regime = clock + CLOCK[0], mode
        if plan is not None:
            unit.plan_cache = plan
        for t in range(clock, clock + PERIOD):
            unit.step(t)
        current = {k: v for k, v in unit.line_plans[0].items() if k not in ("regime", "policy_scores", "selected", "label")}
        if plan is None:
            plan = current
            reference = unit.rows[:CLOCK[0]]
        assert plan == current and reference == unit.rows[:CLOCK[0]]
        head = [unit.fake_factors[contract], unit.published_mass[contract]]
        mark = unit.milestones[era]
        rows = unit.rows
        split = sum(r[1] == r[2] for r in rows[CLOCK[1]:])
        value = [sum(r[1] == r[2] for r in rows), CAP if mark is None else mark[1],
                 assess(board, *map(np.asarray, head), unit.truth), split]
        output.append({"mode": mode, "value": value, "rows": rows, "mark": mark, "head": head,
                       "votes": unit.line_votes, "proofs": unit.line_plans, "writes": unit.line_writes})
    assert stamp(origin.checkpoint()) == before
    return {"plan": plan, "prefix": before, "branches": output}


def simulate(cfg, draw, seed, arm, development=False):
    def create():
        return factory(cfg, draw, seed, arm)

    live, anchors = create(), []
    for clock in range(STEPS):
        if clock == MID:
            first = live
            live, digest = switch_session(live, create)
        if development and not clock % PERIOD:
            anchors.append(matched(live, draw, seed, clock))
        live.step(clock)
    raw = {name: getattr(first, name) + getattr(live, name) for name in TAPES}
    for era, record in enumerate(anchors):
        t = era * PERIOD
        assert record["branches"][0]["rows"] == raw["rows"][t:t + PERIOD]
        assert record["branches"][0]["proofs"] == raw["line_plans"][2 * era:2 * era + 2]
    return raw | {"mid": digest, "terminal": live.checkpoint(), "milestones": live.milestones, "anchors": anchors,
                  "closed": [live.panel(era, closed=True) for era in range(EPOCHS)]}


def specification(stage):
    device_arms = PHYSICAL if stage == "cuda" else ()
    arms = (REFERENCE,) if stage == "development" else PROGRAM
    return {"name": NAME, "stage": stage, "count": COUNTS[stage], "range": list(RANGES[stage]),
            "tasks": STEPS, "periods": EPOCHS, "mid": MID, "bootstrap": BOOTSTRAP,
            "arms": list(arms), "physical_arms": list(device_arms), "manual_per_task": 0}


def parents(args):
    path = args.previous_study
    method, _, cfg = old_inputs(path, args)
    score = read(path / "audit.json")
    assert method["stage"] == "program"
    assert score["input"] == sha(path / "input.json") and score["best"] == PUBLIC
    return {"previous_study": score["input"], "previous_score": sha(path / "audit.json"),
            "base": method["base"], "library": method["library"]}, cfg


def inputs(root, args):
    method, draw = (read(root / n) for n in ("method.json", "draw.json"))
    stage = method["stage"]
    names = ("method.json", "draw.json") if stage == "development" else ("method.json", "draw.json", "fit.json")
    assert read(root / "input.json") == {n: sha(root / n) for n in names}
    prefix, cfg = parents(args)
    assert all(method[k] == v for k, v in (specification(stage) | prefix).items())
    assert method["files"] == {name: sha(Path(name)) for name in FILES}
    if args.line_library is not None:
        assert method["line_library"] == sha(args.line_library)
        use(args.line_library)
    seeds = draw["seeds"]
    assert len(seeds) == len(set(seeds)) == COUNTS[stage] and all(s in range(*RANGES[stage]) for s in seeds)
    assert len(draw["nonce"]) == 48 and draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}
    if stage != "development":
        cfg["geometry_fit"] = read(root / "fit.json")
    return method, draw, cfg


def records(root, draw, stage):
    manifest = read(root / "capture.json")
    assert manifest["input"] == sha(root / "input.json")
    assert [c["seed"] for c in manifest["history"]] == draw["seeds"]
    for row in manifest["history"]:
        seed = row["seed"]
        path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
        assert sha(path) == row["file"]
        yield seed, load_gzip(path)


def fit_saved(root, draw):
    return fit([data for _, data in records(root, draw, "development")])


def prepare(args):
    root, stage = args.root, args.stage
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    keys, _ = parents(args)
    method = specification(stage) | keys | {
        "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {p: sha(Path(p)) for p in FILES}, "line_library": sha(args.line_library),
    }
    if stage == "cuda":
        gate = read(args.held / "mechanism.json")
        assert gate["input"] == sha(args.held / "input.json") and gate["cuda_entry"]
        method["entry"] = [gate["input"], sha(args.held / "mechanism.json")]
    volumes = ["method.json", "draw.json"]
    if stage != "development":
        md, draw, _ = inputs(args.development, args)
        assert md["stage"] == "development" and md["files"] == method["files"]
        certificate = args.development / "fit.json"
        archive = sha(args.development / "capture.json")
        trigger = sha(args.development / "input.json")
        assert read(args.development / "fit-verified.json") == {
            "input": trigger, "capture": archive, "fit": sha(certificate)}
        fitted = read(certificate)
        method |= {"development": trigger, "training": archive}
        volumes.append("fit.json")
    root.mkdir()
    if len(volumes) == 3:
        durable(root / "fit.json", fitted)
    durable(root / "method.json", method)
    seeds = draw_history_keys(RANGES[stage], COUNTS[stage])
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                 "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {n: sha(root / n) for n in volumes})
    print("Frozen candidate geometry histories", stage, sha(root / "input.json"), flush=True)


def program(root, cfg, draw, seed, stage):
    start = monotonic()
    costs = {}
    if stage == "development":
        answer = simulate(cfg, draw, seed, REFERENCE, True)
    else:
        answer = {}
        for arm in PROGRAM if stage == "program" else CONTROLS:
            start_arm = monotonic()
            if arm in CONTROLS:
                answer[arm] = closed(cfg, draw, seed, arm)
            elif arm in PREVIOUS:
                answer[arm] = old_simulate(cfg, draw, seed, arm)
            else:
                answer[arm] = simulate(cfg, draw, seed, arm)
            costs[arm] = round(monotonic() - start_arm, 6)
    path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
    save_gzip(path, answer)
    print("Recorded candidate geometry", stage, seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6), "arms": costs}


def physical_part(cfg, draw, seed, arm, part, call, before=None):
    if arm in PREVIOUS:
        return old_physical(cfg, draw, seed, arm, part, call, before)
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
    root, files, workers = args.root, {}, []
    (root / "weights").mkdir()

    def save(name, content):
        save_gzip(root / name, content)
        files[name] = sha(root / name)

    for part in (0, 1):
        with device(args, part, method) as (worker, call):
            workers.append(worker)
            for seed in draw["seeds"]:
                for arm in PHYSICAL:
                    prefix = f"{seed}-{arm}"
                    before = load_gzip(root / f"{prefix}-0.json.gz") if part else None
                    save(f"{prefix}-{part}.json.gz", physical_part(cfg, draw, seed, arm, part, call, before))
                print("Recorded actual candidate geometry arms", part, seed, flush=True)
    with device(args, 2, method) as (worker, call):
        workers.append(worker)
        for seed in draw["seeds"]:
            for arm in PHYSICAL:
                prefix = f"{seed}-{arm}"
                end = load_gzip(root / f"{prefix}-1.json.gz")
                save(f"{prefix}-readback.json.gz", readback(call, draw, seed, arm, end))
                if arm == PRIMARY:
                    save(f"{seed}-pressure.json.gz", run_pressure(draw, seed, arm, end, call))
            print("Recorded candidate geometry cold restore and capacity", seed, flush=True)
    return files, workers


def capture(args):
    start = monotonic()
    method, draw, cfg = inputs(args.root, args)
    assert args.stage == method["stage"] and not (args.root / "capture.json").exists()
    files, workers = {}, []
    if args.stage == "cuda":
        assert all(sha(args.source / p) == digest for p, digest in method["files"].items())
        files, workers = hardware(args, method, draw, cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        processes = [pool.submit(program, args.root, cfg, draw, s, args.stage) for s in draw["seeds"]]
        history = [q.result() for q in processes]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": history,
                                         "physical": files, "workers": workers, "seconds": round(monotonic() - start, 6)})


def arguments(parser):
    parser.add_argument("root", type=Path)
    for name in ("parent", "prior", "previous", "opening", "mediation", "previous-study", "library", "line-library",
                 "development", "held"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--jobs", type=int, default=8)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "capture"))
    arguments(parser)
    parser.add_argument("stage", choices=RANGES)
    for name in ("source", "launcher", "model"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--site", action="append", type=Path, default=[])
    args = parser.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
