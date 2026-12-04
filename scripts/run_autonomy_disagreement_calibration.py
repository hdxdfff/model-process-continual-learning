"""Fork individual answer choices and capture independent, receipt-matched streams."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_disagreement_calibration import (
    PRIMARY, RULES, action_map, context, deadline, decide, fit, forecasts,
)
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.autonomy_second_proof_readout import decoder_weights
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_opening_feedback_mediation import FILES as ANCESTORS, GREEDY, OLD_LEARNED, parents as prior_inputs
from scripts.run_autonomy_opening_reissue_prior import (
    CAP, CONTROLS, MID, REF, STEPS, TAPES as OPENING_TAPES, Driver as OpeningDriver, binding, closed, scope,
)
from scripts.run_autonomy_physical_projection_init import device
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "paired-readout-confidence-and-causal-selection-v1"
CANDIDATES = (REF, GREEDY, OLD_LEARNED, *RULES)
PROGRAM = (*CANDIDATES, *CONTROLS)
PHYSICAL_MECHANISM = (REF, PRIMARY)
RANGES = {"development": (4_050_000_000, 4_051_000_000), "program": (4_051_000_000, 4_052_000_000),
          "cuda": (4_052_000_000, 4_053_000_000)}
COUNTS = {"development": 36, "program": 24, "cuda": 6}
BOOTSTRAP = 51565471
TAPES = (*OPENING_TAPES, "readout_decisions")
ROUTES = ("parameters", "numeric-active", "mixed-active", "mixed-active")
FILES = (
    "docs/autonomy-disagreement-calibration.md", "scripts/autonomy_disagreement_calibration.py",
    "scripts/run_autonomy_disagreement_calibration.py", "scripts/verify_autonomy_disagreement_calibration.py",
    *ANCESTORS, "scripts/autonomy_second_proof_readout.py", "scripts/autonomy_composed_posterior.py",
)


class Driver(OpeningDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, arm if arm in (REF, GREEDY, OLD_LEARNED) else REF, world, truth, faults, cfg, invoke)
        self.answer_arm = arm
        self.readout_decisions = []
        self.forced_answer = None
        self.confidence = cfg.get("confidence_fit")
        self.causal = cfg.get("selection_fit")

    def prediction(self, card, closed=False):
        label, route = super().prediction(card, closed)
        if closed or not deadline(self.clock) or card["date"] != self.epoch or not self.certificates:
            return label, route
        opinion = self.opinions[-1]
        assert opinion["clock"] == self.clock
        base = self.readout
        assert opinion["submitted"] == label and opinion["readout"] == base
        seen = self.opening_plans[-1]["source"][0] is not None
        data = context(example(card), opinion, seen, len(self.learner.samples)).tolist()
        predicted = forecasts(opinion, data, self.confidence)
        mode, scores = decide(self.answer_arm, opinion, data, base, predicted, self.causal, self.seed)
        if self.forced_answer is not None:
            tick, mode = self.forced_answer
            assert tick == self.clock
            self.forced_answer = None
        self.readout_decisions.append({
            "clock": self.clock, "base": base, "features": data, "forecast": predicted,
            "used": mode, "scores": scores,
        })
        chosen = opinion["candidates"][mode]
        opinion.update({"readout": mode, "submitted": chosen,
                        "live_weight": round(float(decoder_weights(opinion["odds"])[mode]), 12)})
        return chosen, ROUTES[mode]

    def checkpoint(self):
        assert self.forced_answer is None
        return super().checkpoint() | {"answer_arm": self.answer_arm}

    def restore(self, state):
        assert state["answer_arm"] == self.answer_arm
        super().restore(state)


def factory(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def clone(origin):
    resident = (origin.world, origin.truth, origin.faults, origin.recipe,
                origin.grading, origin.confidence, origin.causal)
    memory = {id(x): x for x in resident}
    logs = set(TAPES) | {"openings", "choices", "transport", "rpcs"}
    for name in logs:
        if hasattr(origin, name):
            keep = -1 if name in ("first_writes", "opening_plans") else len(getattr(origin, name))
            memory[id(getattr(origin, name))] = getattr(origin, name)[keep:]
    return deepcopy(origin, memory)


def branch_value(rows, mark, head, probes, truth):
    return [sum(q[1] == q[2] for q in rows), CAP if mark is None else mark[1],
            assess(probes, *map(np.asarray, head), truth), int(rows[0][1] == rows[0][2]),
            sum(q[1] == q[2] for q in rows[DELAY:])]


def fork_answers(origin, record, opinion, probes):
    t, base = record["clock"], record["base"]
    era = t // PERIOD
    end = (era + 1) * PERIOD
    household = scope(origin.world["tasks"][era * PERIOD])
    mapped = action_map(opinion["candidates"], base)
    cells = {}
    for action in sorted(set(mapped) - {base}):
        unit = clone(origin)
        unit.forced_answer = t, action
        for clock in range(t, end):
            unit.step(clock)
        decision = unit.readout_decisions[0]
        assert decision == record | {"used": action}
        assert unit.forced_answer is None and unit.rows[0][1] == opinion["candidates"][action]
        assert unit.opinions[0]["laws"] == opinion["laws"] and unit.opinions[0]["odds"] == opinion["odds"]
        mark = unit.milestones[era]
        head = [unit.fake_factors[household], unit.published_mass[household]]
        cells[str(action)] = {"mode": action, "rows": unit.rows, "mark": mark, "head": head,
                              "value": branch_value(unit.rows, mark, head, probes, unit.truth)}
    return cells


def simulate(cfg, draw, seed, arm, development=False):
    def create():
        return factory(cfg, draw, seed, arm)

    active, choices, samples = create(), {}, {}
    for t in range(STEPS):
        if t == MID:
            first = active
            active, digest = switch_session(active, create)
        card = active.world["tasks"][t]
        era = t // PERIOD
        look = development and deadline(t) and card["date"] == era
        origin = clone(active) if look else None
        active.step(t)
        if look:
            entry = active.readout_decisions[-1]
            opinion = active.opinions[-1]
            assert entry["clock"] == t and entry["used"] == entry["base"]
            if len(set(opinion["candidates"])) > 1:
                if era not in samples:
                    samples[era] = witness(draw, seed, era, active.world["tasks"][era * PERIOD])
                choices[str(t)] = fork_answers(origin, entry, opinion, samples[era])
    tape = {k: getattr(first, k) + getattr(active, k) for k in TAPES}
    return tape | {"mid": digest, "terminal": active.checkpoint(), "milestones": active.milestones,
                   "branches": choices, "closed": [active.panel(e, closed=True) for e in range(EPOCHS)]}


def training_data(trace, draw, seed, world, truth):
    """Join actually arrived receipts and independently judged development action values."""
    root = trace["terminal"]
    opinions = {o["clock"]: o for o in trace["opinions"]}
    rows = trace["rows"]
    examples, panels, old = [], {}, {}
    for record in trace["readout_decisions"]:
        t, base = record["clock"], record["base"]
        o = opinions[t]
        era = t // PERIOD
        end = (era + 1) * PERIOD
        if era not in panels:
            card = world["tasks"][era * PERIOD]
            panels[era] = witness(draw, seed, era, card)
            key = scope(card)
            artifact = [root["simulated_output"][key], root["published_mass"][key]]
            old[era] = artifact
        natural = rows[t:end]
        caret = trace["milestones"][era]
        reference = branch_value(natural, caret, old[era], panels[era], truth)
        options = trace["branches"].get(str(t), {})
        assert set(options) == {str(k) for k in action_map(o["candidates"], base) if k != base}
        values = {base: reference} | {int(k): v["value"] for k, v in options.items()}
        bits = {base: natural[DELAY][3]} | {int(k): v["rows"][DELAY][3] for k, v in options.items()}
        mapped = action_map(o["candidates"], base)
        examples.append({"opinion": o, "features": record["features"], "base": base,
                         "bits": [bits[k] for k in mapped], "value": [values[k] for k in mapped],
                         "branches": options | {"ref": base}})
    return {"training": examples}


def specification(stage, kind=None):
    physical = CANDIDATES if kind == "joint" else PHYSICAL_MECHANISM if kind == "confidence" else ()
    arms = (REF,) if stage == "development" else (*physical, *CONTROLS) if stage == "cuda" else PROGRAM
    return {"name": NAME, "stage": stage, "kind": kind, "count": COUNTS[stage], "range": list(RANGES[stage]),
            "tasks": STEPS, "periods": EPOCHS, "mid": MID, "bootstrap": BOOTSTRAP,
            "arms": list(arms), "physical_arms": list(physical), "manual_per_task": 0}


def parents(args):
    tags, cfg = prior_inputs(args)
    path = args.mediation
    links = read(path / "input.json")
    previous = read(path / "audit.json")
    assert all(sha(path / k) == value for k, value in links.items())
    assert previous["input"] == sha(path / "input.json") and previous["best"] == REF
    assert previous["arms"][REF]["first"] == previous["arms"][OLD_LEARNED]["first"]
    return tags | {"mediation": previous["input"], "latest_score": sha(path / "audit.json")}, cfg


def inputs(root, args):
    method, draw = (read(root / k) for k in ("method.json", "draw.json"))
    stage, kind = method["stage"], method["kind"]
    kid = ("method.json", "draw.json") if stage == "development" else ("method.json", "draw.json", "fit.json")
    assert read(root / "input.json") == {k: sha(root / k) for k in kid}
    assert method["files"] == {f: sha(Path(f)) for f in FILES}
    tags, cfg = parents(args)
    assert all(method[k] == v for k, v in (specification(stage, kind) | tags).items())
    seeds = draw["seeds"]
    assert len(seeds) == len(set(seeds)) == COUNTS[stage] and all(q in range(*RANGES[stage]) for q in seeds)
    assert len(draw["nonce"]) == 48 and draw["errors"] == {str(q): 16 * (k % 3) for k, q in enumerate(seeds)}
    if stage != "development":
        fitted = read(root / "fit.json")
        cfg |= {"confidence_fit": fitted["calibration"], "selection_fit": fitted["selection"]}
    return method, draw, cfg


def records(root, draw, stage):
    manifest = read(root / "capture.json")
    assert manifest["input"] == sha(root / "input.json")
    assert [o["seed"] for o in manifest["history"]] == draw["seeds"]
    for row in manifest["history"]:
        seed = row["seed"]
        path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
        assert sha(path) == row["file"]
        yield seed, load_gzip(path)


def fit_saved(root, draw):
    collection = []
    for seed, tape in records(root, draw, "development"):
        world, truth, _ = binding(draw, seed)
        collection.append(training_data(tape, draw, seed, world, truth))
    return fit(collection)


def prepare(args):
    stage, root = args.stage, args.root
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    tags, _ = parents(args)
    kind, extra = None, {}
    if stage == "cuda":
        proof = read(args.held / "mechanism.json")
        assert proof["input"] == sha(args.held / "input.json")
        assert proof["joint_entry"] or proof["confidence_entry"]
        kind = "joint" if proof["joint_entry"] else "confidence"
        extra["entry"] = [proof["input"], sha(args.held / "mechanism.json")]
    method = specification(stage, kind) | tags | extra | {
        "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "files": {f: sha(Path(f)) for f in FILES},
    }
    if stage != "development":
        old, train, _ = inputs(args.development, args)
        assert old["stage"] == "development" and old["files"] == method["files"]
        fit_path = args.development / "fit.json"
        assert read(args.development / "fit-verified.json") == {
            "input": sha(args.development / "input.json"), "capture": sha(args.development / "capture.json"),
            "fit": sha(fit_path),
        }
        fitted = read(fit_path)
        method |= {"development": sha(args.development / "input.json"), "training": sha(args.development / "capture.json")}
    root.mkdir()
    names = ["method.json", "draw.json"]
    if stage != "development":
        durable(root / "fit.json", fitted)
        names.append("fit.json")
    durable(root / "method.json", method)
    seeds = draw_history_keys(RANGES[stage], COUNTS[stage])
    durable(root / "draw.json", {"seeds": seeds, "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)},
                                 "nonce": token_hex(24)})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {k: sha(root / k) for k in names})
    print("Sealed causal readout experiment", stage, kind, sha(root / "input.json"), flush=True)


def program(root, cfg, draw, seed, stage):
    begin = monotonic()
    times = {}
    if stage == "development":
        data = simulate(cfg, draw, seed, REF, True)
    else:
        data = {}
        for x in PROGRAM if stage == "program" else CONTROLS:
            started = monotonic()
            data[x] = closed(cfg, draw, seed, x) if x in CONTROLS else simulate(cfg, draw, seed, x)
            times[x] = round(monotonic() - started, 6)
    path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
    save_gzip(path, data)
    print("Captured readout history", stage, seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - begin, 6), "arms": times}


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
    folder, files, workers = args.root, {}, []
    (folder / "weights").mkdir()
    arms = method["physical_arms"]

    def save(name, content):
        save_gzip(folder / name, content)
        files[name] = sha(folder / name)

    for number in (0, 1):
        with device(args, number, method) as (handle, call):
            workers.append(handle)
            for seed in draw["seeds"]:
                for arm in arms:
                    prefix = f"{seed}-{arm}"
                    before = load_gzip(folder / f"{prefix}-0.json.gz") if number else None
                    save(f"{prefix}-{number}.json.gz", physical_part(cfg, draw, seed, arm, number, call, before))
                print("Captured actual isolated readout history", number, seed, flush=True)
    with device(args, 2, method) as (handle, call):
        workers.append(handle)
        for seed in draw["seeds"]:
            for arm in arms:
                prefix = f"{seed}-{arm}"
                end = load_gzip(folder / f"{prefix}-1.json.gz")
                save(f"{prefix}-readback.json.gz", readback(call, draw, seed, arm, end))
                if arm == PRIMARY:
                    save(f"{seed}-pressure.json.gz", run_pressure(draw, seed, arm, end, call))
            print("Captured actual cold readback and version-21 pressure", seed, flush=True)
    return files, workers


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
        complete = [job.result() for job in jobs]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": complete,
                                         "physical": catalog, "workers": workers, "seconds": round(monotonic() - start, 6)})


def arguments(parser):
    parser.add_argument("root", type=Path)
    for k in ("parent", "prior", "previous", "opening", "mediation", "library", "development", "held"):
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
