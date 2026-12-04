"""Separate opening prediction, first-certificate choice, and the first write."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_condition_before_projection import FullBeforeProjection, first_certificate_values, forecast
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_early_factor_learning import Driver as EarlyDriver, ROOTS
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_late_numeric_long import CONTROLS, Driver as LongDriver, REFERENCE
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_protocol_candidate_transport import inputs as transport_inputs
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "first-certificate-condition-before-projection-v1"
OPENING = "dense-opening"
CHOOSE = "full-first-certificate"
WRITE = "condition-first-write"
FIXED = "early-interventions-fixed"
PRIMARY = "early-interventions-learned"
LEARNING = (REFERENCE, OPENING, CHOOSE, WRITE, FIXED, PRIMARY)
ARMS = (*LEARNING, *CONTROLS)
RANGES = {"development": (4_026_000_000, 4_027_000_000), "held": (4_027_000_000, 4_028_000_000)}
COUNT = 24
BOOTSTRAP = 71052439
CHOICE_GRID = (None, .002, .005, .01, .025)
WRITE_GRID = (0, 8, 16, 24, 48, 96, 385)
FIXED_THRESHOLD = .002
FILES = (
    "docs/autonomy-condition-before-projection.md",
    "scripts/autonomy_condition_before_projection.py",
    "scripts/run_autonomy_condition_before_projection.py",
    "scripts/verify_autonomy_condition_before_projection.py",
    "scripts/run_autonomy_late_numeric_long.py",
    "scripts/run_autonomy_protocol_candidate_transport.py",
    "scripts/autonomy_rank_factor_posterior.py",
    "scripts/autonomy_blocked_factor_posterior.py",
    "scripts/autonomy_composed_initialized_bank.py",
)


def pick(record, threshold):
    if threshold is None:
        return record["base"]
    base = record["base"]
    values = np.array(record["values"])
    gain = np.min(values - values[:, base, None], axis=0)
    best = int(gain.argmax())
    return best if gain[best] > threshold else base


class Driver(LongDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, REFERENCE, world, truth, faults, cfg, invoke)
        self.open_arm = arm
        self.early = FullBeforeProjection(seed, cfg["source_fit"]["joint"]["mix"])
        self.opens, self.proofs, self.first_writes = [], [], []
        self.force_proof = self.force_write = None

    def prediction(self, card, closed=False):
        if self.use_head and self.certificates == 0 and card["date"] == self.epoch and not closed:
            item = example(card)
            base = self.early.view(self.learner)
            prior, work = self.early.expanded_view(self.learner, compact=False, original=base)
            laws = [forecast(p, w, item).round(11).tolist() for p, w, _ in (base, prior)]
            answers = [int(np.argmax(p)) for p in laws]
            use = self.open_arm in (OPENING, FIXED) or (
                self.open_arm == PRIMARY and self.recipe["opening_fit"]["opening"])
            self.opens.append({"clock": self.clock, "answers": answers, "laws": laws, "used": use, "work": work})
            return answers[use], "inference"
        return super().prediction(card, closed)

    def buy(self, t):
        if not self.use_head or t % PERIOD != CLOCK[0]:
            return EarlyDriver.buy(self, t)
        menu = [example(card) for card in self.world["offer"][str(t)]]
        present = self.world["tasks"][t]
        public = example(present) if present["date"] >= 0 else None
        actor = self.learner
        base = int(first_passage(actor, menu, t)[1:, -2].argmin())
        original = self.early.view(actor)
        full, work = self.early.expanded_view(actor, compact=False, original=original)
        values = [first_certificate_values(p, menu, public).tolist() for p in (original, full)]
        laws = [[forecast(p, w, q).round(11).tolist() for q in menu] for p, w, _ in (original, full)]
        event = {"clock": t, "base": base, "values": values, "laws": laws, "work": work}
        if self.open_arm in (CHOOSE, FIXED):
            threshold = FIXED_THRESHOLD
        elif self.open_arm == PRIMARY:
            threshold = self.recipe["opening_fit"]["threshold"]
        else:
            threshold = None
        chosen = pick(event, threshold) if self.force_proof is None else self.force_proof
        self.force_proof = None
        self.forced = t, chosen
        option, award = EarlyDriver.buy(self, t)
        assert option == chosen
        self.proofs.append(event | {"chosen": chosen, "seen": award, "threshold": threshold})
        return option, award

    def train(self, t, evidence, points, **detail):
        if not self.use_head or t % PERIOD != CLOCK[0]:
            return super().train(t, evidence, points, **detail)
        old = self.early.view(self.learner)
        new, work = self.early.expanded_view(self.learner, compact=True, original=old)
        effective = old[2][2]
        selected = self.open_arm in (WRITE, FIXED) or (
            self.open_arm == PRIMARY and effective < self.recipe["opening_fit"]["ess"])
        if self.force_write is not None:
            selected = self.force_write
            self.force_write = None
        used = bool(selected and work[-1])
        if used:
            self.early.conditional = new
        try:
            result = super().train(t, evidence, points, **detail)
        finally:
            self.early.conditional = None
        self.first_writes.append({"clock": t, "baseline_ess": effective, "eligible": selected, "used": used,
                                  "work": work, "head": [deepcopy(self.coefficients[self.active]), self.active_mass.tolist()],
                                  "rate": float(self.learner.rates @ self.learner.prior)})
        return result

    def checkpoint(self):
        return super().checkpoint() | {"open_arm": self.open_arm}

    def restore(self, state):
        assert state["open_arm"] == self.open_arm
        super().restore(state)


def branch_result(origin, draw, seed, t, option, use):
    branch = fork(origin)
    branch.opens, branch.proofs, branch.first_writes = [], [], []
    branch.force_proof, branch.force_write = option, use
    era = t // PERIOD
    for q in range(t, (era + 1) * PERIOD):
        branch.step(q)
    key = scope(origin.world["tasks"][era * PERIOD])
    target = witness(draw, seed, era, origin.world["tasks"][era * PERIOD])
    head = [branch.fake_factors[key], branch.published_mass[key]]
    measure = assess(target, *map(np.asarray, head), branch.truth)
    return {"rows": branch.rows, "proof": branch.proofs[0], "write": branch.first_writes[0],
            "milestone": branch.milestones[era], "retained": measure, "final_head": head}


def trace(cfg, draw, seed, arm, dev=False):
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, arm, *fixture, cfg)

    child = create()
    anchors = []
    for t in range(STEPS):
        if t == MID:
            first = child
            child, proof = switch_session(child, create)
        if dev and t // PERIOD in ROOTS and t % PERIOD == CLOCK[0]:
            assert child.use_head
            cases = [[branch_result(child, draw, seed, t, i, used) for used in (False, True)] for i in range(4)]
            ledger = cases[0][0]["proof"]
            anchors.append({"clock": t, "state": stamp(child.learner.save()), "cases": cases,
                            "base": ledger["base"], "values": ledger["values"]})
        child.step(t)
    result = {name: getattr(first, name) + getattr(child, name) for name in
              ("rows", "events", "actions", "decisions", "opens", "proofs", "first_writes")}
    for a in anchors:
        t = a["clock"]
        assert a["cases"][a["base"]][0]["rows"] == result["rows"][t:(t // PERIOD + 1) * PERIOD]
    return result | {"mid": proof, "terminal": child.checkpoint(),
                     "closed": [child.panel(e, closed=True) for e in range(EPOCHS)],
                     "milestones": child.milestones, "anchors": anchors}


def utility(leaf):
    first = sum(r[1] == r[2] for r in leaf["rows"])
    fee = PERIOD + len(CLOCK) if leaf["milestone"] is None else leaf["milestone"][1]
    return np.asarray([first, fee, leaf["retained"]], dtype=int)


def evaluate_fit(tapes, threshold, ess):
    units = np.zeros(5, dtype=int)
    for history in tapes:
        for q in history["anchors"]:
            base = q["cases"][q["base"]][0]
            option = pick(q, threshold)
            candidates = q["cases"][option]
            used = candidates[0]["write"]["baseline_ess"] < ess
            chosen = candidates[used]
            units[:3] += utility(chosen) - utility(base)
            units[3:] += int(option != q["base"]), int(chosen["write"]["used"])
    return units.tolist()


def fit(tapes):
    def net(value):
        hits, cost, retained, _, _ = value
        return round(hits - .35 * cost + .05 * retained, 9)

    def choose(tiny):
        grid = [{"threshold": x, "ess": y, "value": evaluate_fit(tiny, x, y)} for x in CHOICE_GRID for y in WRITE_GRID]
        def rank(r):
            hits, cost, retained, chosen, writes = r["value"]
            return net(r["value"]), hits, -cost, -chosen, -writes
        return max(grid, key=rank), grid

    def opening(tiny):
        advantage = 0
        for raw in tiny:
            rows = raw["rows"]
            for q in raw["opens"]:
                result = rows[q["clock"]][2]
                advantage += int(q["answers"][1] == result) - int(q["answers"][0] == result)
        return advantage

    best, grid = choose(tapes)
    fold_ids = [i // 3 % 4 for i in range(len(tapes))]
    tests = []
    for i in range(4):
        train = [raw for raw, f in zip(tapes, fold_ids, strict=True) if f != i]
        validation = [raw for raw, f in zip(tapes, fold_ids, strict=True) if f == i]
        model, _ = choose(train)
        tests.append({"choice": model, "value": evaluate_fit(validation, model["threshold"], model["ess"]),
                      "opening": opening(validation) if opening(train) > 0 else 0})
    accepted = sum(net(row["value"]) for row in tests) > 0
    return {"threshold": best["threshold"] if accepted else None, "ess": best["ess"] if accepted else 0,
            "opening": opening(tapes) > 0 and sum(row["opening"] for row in tests) > 0,
            "fit_passed": accepted, "grid": grid, "folds": tests}


def metadata(stage):
    return {"name": NAME, "stage": stage, "range": list(RANGES[stage]), "count": COUNT, "arms": list(ARMS),
            "tasks": STEPS, "periods": EPOCHS, "roots": list(ROOTS), "bootstrap": BOOTSTRAP}


def records(root, draw, stage):
    data = read(root / "capture.json")["history"]
    assert [x["seed"] for x in data] == draw["seeds"]
    wanted = "branch" if stage == "development" else "run"
    rows = []
    for item in data:
        file = root / f"{wanted}-{item['seed']}.json.gz"
        assert sha(file) == item["file"]
        rows.append(load_gzip(file))
    return rows


def inputs(root, parent, library):
    seal = read(root / "input.json")
    method, draw = (read(root / p) for p in ("method.json", "draw.json"))
    wanted = {"method.json", "draw.json"} | ({"fit.json"} if method["stage"] == "held" else set())
    assert set(seal) == wanted and all(sha(root / p) == v for p, v in seal.items())
    assert method["parent"] == sha(parent / "input.json")
    assert all(method[k] == v for k, v in metadata(method["stage"]).items())
    assert set(method["files"]) == set(FILES) and all(sha(Path(p)) == v for p, v in method["files"].items())
    cfg, _ = transport_inputs(parent, "held", library)
    assert method["library"] == cfg["library"] and method["source_fit"] == cfg["source_fit_sha256"]
    assert len(set(draw["seeds"])) == COUNT and all(s in range(*method["range"]) for s in draw["seeds"])
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(draw["seeds"])}
    if method["stage"] == "held":
        cfg["opening_fit"] = read(root / "fit.json")
    return method, draw, cfg


def prepare(args):
    cfg, _ = transport_inputs(args.parent, "held", args.library)
    assert read(args.parent / "audit.json")["input"] == sha(args.parent / "input.json")
    assert not check_output(["git", "status", "--porcelain", "--", *FILES])
    root = args.root
    root.mkdir()
    method = metadata(args.stage) | {"parent": sha(args.parent / "input.json"), "library": cfg["library"],
                                     "source_fit": cfg["source_fit_sha256"], "git": check_output(
                                         ["git", "rev-parse", "HEAD"], text=True).strip(),
                                     "files": {p: sha(Path(p)) for p in FILES}}
    names = ["method.json", "draw.json"]
    if args.stage == "held":
        dev, draw, _ = inputs(args.development, args.parent, args.library)
        assert dev["stage"] == "development" and dev["files"] == method["files"]
        method |= {"development": sha(args.development / "input.json"), "observations": sha(args.development / "capture.json")}
        durable(root / "fit.json", fit(records(args.development, draw, "development")))
        names.append("fit.json")
    durable(root / "method.json", method)
    keys = draw_history_keys(RANGES[args.stage], COUNT)
    durable(root / "draw.json", {"seeds": keys, "nonce": token_hex(24),
                                 "errors": {str(s): 16 * (i % 3) for i, s in enumerate(keys)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in names})
    print("Sealed first-certificate study", args.stage, sha(root / "input.json"), flush=True)


def capture_one(root, stage, cfg, draw, seed):
    launched = monotonic()
    if stage == "development":
        body = trace(cfg, draw, seed, REFERENCE, True)
        stem = "branch"
    else:
        body = {arm: closed(cfg, draw, seed, arm) if arm in CONTROLS else trace(cfg, draw, seed, arm) for arm in ARMS}
        stem = "run"
    file = root / f"{stem}-{seed}.json.gz"
    save_gzip(file, body)
    print("Sealed opening and first-certificate history", stage, seed, flush=True)
    return {"seed": seed, "file": sha(file), "seconds": round(monotonic() - launched, 6)}


def capture(args):
    method, draw, cfg = inputs(args.root, args.parent, args.library)
    assert method["stage"] == args.stage
    start = monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(capture_one, args.root, args.stage, cfg, draw, s) for s in draw["seeds"]]
        rows = [job.result() for job in jobs]
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "history": rows,
                                         "seconds": round(monotonic() - start, 6)})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=tuple(RANGES))
    for option in ("parent", "library", "development"):
        p.add_argument("--" + option, type=Path)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    (prepare if a.command == "prepare" else capture)(a)
