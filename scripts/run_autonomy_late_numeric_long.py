"""Pair late numerical proposals and consensus certificate selection in full histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_output_factors import CAPACITY, WIDTH
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_composed_refresh_schedule import MASS
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_conditioned_protocol_projection import project
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_factor_learning import choice_scores
from scripts.autonomy_prequential_protocol_calibration import stage
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import CONTROLS
from scripts.run_autonomy_early_factor_learning import ROOTS
from scripts.run_autonomy_hidden_rank_bank import FullDriver, MAX_FIT_ERROR, MID, STEPS, ZERO, binding
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_physical_late_receipts import check_physical, fields
from scripts.run_autonomy_physical_projection_init import device
from scripts.run_autonomy_protocol_candidate_transport import MAJOR, SCHEDULE, STATIC, Driver as Transport, inputs as transport_inputs
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "late-numeric-and-consensus-long-v1"
REFERENCE = "passage-base"
WRITE = "passage-late-numeric"
CHOICE = "consensus-base"
PRIMARY = "consensus-late-numeric"
LEARNING = (REFERENCE, WRITE, CHOICE, PRIMARY)
ARMS = (*LEARNING, *CONTROLS)
LATE = (WRITE, PRIMARY)
CONSENSUS = (CHOICE, PRIMARY)
INTERVALS = {"program": (4_024_000_000, 4_025_000_000), "cuda": (4_025_000_000, 4_026_000_000)}
COUNTS = {"program": 24, "cuda": 6}
FILES = (
    "docs/autonomy-late-numeric-long.md",
    "scripts/run_autonomy_late_numeric_long.py",
    "scripts/verify_autonomy_late_numeric_long.py",
    "scripts/run_autonomy_protocol_candidate_transport.py",
    "scripts/autonomy_protocol_candidate_transport.py",
    "scripts/autonomy_composed_initialized_bank.py",
    "scripts/autonomy_early_factor_learning.py",
    "scripts/autonomy_composed_receipt_planning.py",
    "scripts/run_autonomy_physical_projection_init.py",
)


def consensus(actor, data, menu, task, clock):
    base = int(first_passage(actor, menu, clock)[1:, -2].argmin())
    numeric = choice_scores(actor, menu, task, clock, (actor.points, actor.weights()))
    calibrated = choice_scores(actor, menu, task, clock, data)
    gain = np.minimum(numeric - numeric[base], calibrated - calibrated[base])
    best = int(gain.argmax())
    return base, best if gain[best] > 0. else base, np.stack((numeric, calibrated)).tolist()


class Driver(Transport):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, STATIC, world, truth, faults, cfg)
        self.study_arm = arm
        self.invoke = invoke
        self.choices = []
        self.physical_mode = invoke is not None

    def buy(self, clock):
        if not self.use_head:
            return super().buy(clock)
        menu = [example(card) for card in self.world["offer"][str(clock)]]
        present = self.world["tasks"][clock]
        public = example(present) if present["date"] >= 0 else (-1,)
        base, preferred, scores = consensus(self.learner, self.early.view(self.learner)[:2], menu, public, clock)
        chosen = preferred if self.study_arm in CONSENSUS else base
        self.choices.append({"clock": clock, "base": base, "preferred": preferred, "chosen": chosen, "scores": scores})
        self.forced = clock, chosen
        return super().buy(clock)

    def call(self, op, **data):
        if not self.physical_mode:
            return super().call(op, **data)
        result = FullDriver.call(self, op, **data)
        if op == "commit":
            np.testing.assert_allclose(result["mass"], self.active_mass, atol=2e-12, rtol=0.)
            self.fake_factors[self.active] = result["support"]
            assert result["evicted"] is None
        return result

    def train(self, clock, evidence, points, **detail):
        due = clock % PERIOD == CLOCK[1] and self.use_head
        if not self.physical_mode:
            if due and self.study_arm in LATE:
                self.temporary = clock, "numeric"
            return super().train(clock, evidence, points, **detail)
        mass = MASS
        if self.use_head:
            assert not due or stage(self.learner) == 2
            self.early.source = "numeric" if due and self.study_arm in LATE else None
            try:
                prior, weights, law, work = self.early.full(self.learner)
            finally:
                self.early.source = None
            candidates, node, charge = project(self.learner, prior, weights, law)
            selected = SCHEDULE[clock % PERIOD]
            points, mass = candidates[selected]
            self.decisions.append({"clock": clock, "mode": selected, "node": node, "work": charge})
            detail["early_write"] = law
            if due and self.study_arm in LATE:
                self.transport.append({"clock": clock, "source": "numeric", "ratio": MAJOR if work[2] else 0., "work": work})
        fit = self.call("fit", support=points.tolist(), initial_mass=mass.tolist())
        assert fit["max_error"] <= MAX_FIT_ERROR
        self.coefficients[self.active] = fit["support"]
        self.active_mass = mass.copy()
        self.events.append({"clock": clock, "write": evidence, "support_sha": stamp(points.tolist()),
                            "prediction_sha": stamp(fit["support"]), "error": fit["max_error"],
                            "initial_mass": mass.tolist()} | detail)

    def step(self, clock):
        if not self.physical_mode:
            return super().step(clock)
        self.clock = clock
        bit = self.pending.get(clock)
        if bit is not None and self.active is not None and self.certificates and self.epoch == clock // PERIOD:
            item, answer = self.learner.pending[clock - DELAY]
            if item is not None and item[0] == self.epoch:
                result = self.call("observe", scope=self.active, **fields(item), answer=answer, bit=bit,
                                   error=float(self.learner.rates @ self.learner.prior), power=1., enable=True)
                self.active_mass = np.asarray(result["mass"])
                self.weight_updates += 1
        FullDriver.step(self, clock)

    def prediction(self, card, closed=False):
        if self.physical_mode and card["date"] >= 0:
            key = scope(card)
            if key in self.slots or key == self.active and self.certificates:
                return self.call("vote", scope=key, **fields(example(card))), "parameters"
        return super().prediction(card, closed)

    def checkpoint(self):
        return super().checkpoint() | {"study_arm": self.study_arm}

    def restore(self, state):
        assert state["study_arm"] == self.study_arm
        super().restore(state)


def switchpoint(parent, clock):
    origin = stamp(parent.learner.save())
    branches = {}
    for arm in LEARNING:
        branch = fork(parent)
        branch.study_arm = arm
        branch.choices, branch.transport = [], []
        for t in range(clock, (clock // PERIOD + 1) * PERIOD):
            branch.step(t)
        branches[arm] = {"rows": branch.rows, "choices": branch.choices, "transport": branch.transport,
                         "milestone": branch.milestones[clock // PERIOD]}
    return {"clock": clock, "origin": origin, "branches": branches}


def trace(cfg, draw, seed, arm, branches=False):
    def create():
        return Driver(seed, arm, *fixture, cfg)

    fixture = binding(draw, seed)
    run = create()
    cases = []
    for t in range(STEPS):
        if t == MID:
            first = run
            run, middle = switch_session(run, create)
        if branches and t // PERIOD in ROOTS and t % PERIOD == CLOCK[1] and run.use_head:
            cases.append(switchpoint(run, t))
        run.step(t)
    rows = first.rows + run.rows
    for case in cases:
        t = case["clock"]
        assert case["branches"][REFERENCE]["rows"] == rows[t:(t // PERIOD + 1) * PERIOD]
    return {"rows": rows, "events": first.events + run.events, "actions": first.actions + run.actions,
            "choices": first.choices + run.choices, "decisions": first.decisions + run.decisions,
            "transport": first.transport + run.transport, "mid": middle, "terminal": run.checkpoint(),
            "closed": [run.panel(e, closed=True) for e in range(EPOCHS)], "milestones": run.milestones, "branches": cases}


def prelude(cfg, draw, seed, target, cohort):
    started = monotonic()
    data = {mode: closed(cfg, draw, seed, mode) for mode in CONTROLS}
    if cohort == "program":
        for arm in LEARNING:
            data[arm] = trace(cfg, draw, seed, arm, branches=arm == REFERENCE)
    file = target / f"program-{seed}.json.gz"
    save_gzip(file, data)
    print("Sealed matched program histories", cohort, seed, flush=True)
    return {"seed": seed, "file": sha(file), "seconds": round(monotonic() - started, 6)}


def physical_state(run):
    snapshot = run.checkpoint()
    shadows = {"published_hashes": snapshot["published_hashes"], "slots": snapshot["slots"],
               "mass_hashes": {k: stamp(v) for k, v in snapshot["published_mass"].items()}}
    saved = run.call("audit")
    check_physical(shadows, saved)
    return snapshot, saved


def physical_part(cfg, draw, seed, arm, index, call, previous=None):
    run = Driver(seed, arm, *binding(draw, seed), cfg, call)
    assert (index == 0) == (previous is None)
    if index == 0:
        assert run.call("reset") is True
    else:
        run.restore(previous["state"])
        assert run.checkpoint() == previous["state"]
        assert run.call("restore", name=f"{seed}-{arm}-{MID}") == run.slots
        assert run.call("audit") == previous["audit"]
    for t in range(index * MID, (index + 1) * MID):
        run.step(t)
    state, audit = physical_state(run)
    name = f"{seed}-{arm}-{(index + 1) * MID}"
    saved = run.call("save", name=name)
    return {"seed": seed, "arm": arm, "part": index, "state": state, "audit": audit, "weights": saved,
            "rows": run.rows, "events": run.events, "actions": run.actions, "rpcs": run.rpcs,
            "choices": run.choices, "decisions": run.decisions, "transport": run.transport}


def readback(call, draw, seed, arm, last):
    body = []

    def rpc(op, **field):
        q = field | {"op": op}
        r = call(q)
        body.append([q, r])
        return r["reply"]

    assert rpc("restore", name=f"{seed}-{arm}-{STEPS}") == last["state"]["slots"]
    state = rpc("audit")
    assert state == last["audit"]
    world, _, _ = binding(draw, seed)
    votes = []
    for era in range(EPOCHS):
        card = world["tasks"][era * PERIOD]
        key = scope(card)
        for question in witness(draw, seed, era, card)[:2]:
            votes.append(rpc("vote", scope=key, **fields(example(question))))
    return {"state": state, "votes": votes, "rpcs": body}


def metadata(cohort):
    return {"name": NAME, "cohort": cohort, "arms": list(ARMS), "physical_arms": list(LEARNING), "tasks": STEPS,
            "phases": EPOCHS, "scope_slots": CAPACITY, "width": WIDTH, "restart": MID, "bootstrap": 14072621,
            "counts": COUNTS[cohort], "range": list(INTERVALS[cohort]), "roots": list(ROOTS)}


def prepare(args):
    prior, _ = transport_inputs(args.parent, "held", args.library)
    assert read(args.parent / "audit.json")["input"] == sha(args.parent / "input.json")
    assert not check_output(["git", "status", "--porcelain", "--", *FILES])
    root = args.root
    root.mkdir()
    physical = read(args.physical / "input.json")
    assert physical["method.json"] == sha(args.physical / "method.json")
    base = read(args.physical / "method.json")["base"]
    method = metadata(args.cohort) | {"base": base, "parent": sha(args.parent / "input.json"),
              "physical": sha(args.physical / "input.json"), "library": prior["library"],
              "git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "files": {p: sha(Path(p)) for p in FILES}}
    durable(root / "method.json", method)
    keys = draw_history_keys(INTERVALS[args.cohort], COUNTS[args.cohort])
    draw = {"seeds": keys, "nonce": token_hex(24), "errors": {str(s): 16 * (i % 3) for i, s in enumerate(keys)}}
    durable(root / "draw.json", draw)
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in ("method.json", "draw.json")})
    print("Frozen complete matched histories", args.cohort, sha(root / "input.json"), flush=True)


def inputs(root, parent, physical, lib):
    assert read(root / "input.json") == {n: sha(root / n) for n in ("method.json", "draw.json")}
    method, draw = (read(root / n) for n in ("method.json", "draw.json"))
    assert all(method[k] == v for k, v in metadata(method["cohort"]).items())
    assert set(method["files"]) == set(FILES) and all(sha(Path(p)) == h for p, h in method["files"].items())
    assert method["parent"] == sha(parent / "input.json") and method["physical"] == sha(physical / "input.json")
    assert read(physical / "input.json")["method.json"] == sha(physical / "method.json")
    assert method["base"] == read(physical / "method.json")["base"]
    cfg, _ = transport_inputs(parent, "held", lib)
    assert method["library"] == cfg["library"]
    assert len(set(draw["seeds"])) == method["counts"]
    assert all(s in range(*method["range"]) for s in draw["seeds"]) and len(draw["nonce"]) == 48
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(draw["seeds"])}
    return method, draw, cfg


def capture(args):
    root = args.root
    method, draw, cfg = inputs(root, args.parent, args.physical, args.library)
    assert args.cohort == method["cohort"] and not (root / "capture.json").exists()
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(prelude, cfg, draw, seed, root, args.cohort) for seed in draw["seeds"]]
        program = [f.result() for f in futures]
    workers, files = [], {}
    if args.cohort == "cuda":
        assert all(sha(args.source / p) == h for p, h in method["files"].items())
        (root / "weights").mkdir()
        for half in (0, 1):
            with device(args, half, method) as (meta, call):
                workers.append(meta)
                for seed in draw["seeds"]:
                    for arm in LEARNING:
                        name = f"{seed}-{arm}"
                        prior = load_gzip(root / f"{name}-0.json.gz") if half else None
                        run = physical_part(cfg, draw, seed, arm, half, call, prior)
                        file = root / f"{name}-{half}.json.gz"
                        save_gzip(file, run)
                        files[file.name] = sha(file)
                    print("Recorded live CUDA half", half, seed, flush=True)
        with device(args, 2, method) as (meta, call):
            workers.append(meta)
            for seed in draw["seeds"]:
                for arm in LEARNING:
                    name = f"{seed}-{arm}"
                    row = readback(call, draw, seed, arm, load_gzip(root / f"{name}-1.json.gz"))
                    file = root / f"{name}-readback.json.gz"
                    save_gzip(file, row)
                    files[file.name] = sha(file)
                print("Read-only final checkpoint verified", seed, flush=True)
    durable(root / "capture.json", {"input": sha(root / "input.json"), "program": program, "workers": workers,
                                    "physical": files, "seconds": round(monotonic() - started, 6)})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("root", type=lambda x: Path(x).resolve())
    p.add_argument("cohort", choices=tuple(INTERVALS))
    for option in ("parent", "physical", "model", "source", "launcher", "library"):
        p.add_argument("--" + option, type=lambda x: Path(x).resolve())
    p.add_argument("--site", type=lambda x: Path(x).resolve(), action="append", default=[])
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    (prepare if a.command == "prepare" else capture)(a)
