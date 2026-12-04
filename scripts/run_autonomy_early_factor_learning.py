"""Develop budget-matched first and second proof choices using early factor inference."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CAP, CLOCK, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import WIDTH, support
from scripts.autonomy_contract_prior_ablation import fresh_scope
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_factor_learning import POSTERIOR_POINTS, THRESHOLDS, EarlyFactors, choice_scores, choose, fit_thresholds
from scripts.autonomy_rank_factor_posterior import use
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import CONTROLS, Driver as CovarianceDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_moment_proof import FEE_CAP, fork, switch_session
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "early-shared-factor-certificate-decisions-v1"
EARLY = "early-factors"
CHOICE = "factor-purchase"
DIRECT = "direct-early-purchase"
PRIMARY = "learned-early-purchase"
MODES = (COMBINED, EARLY, CHOICE, DIRECT, PRIMARY)
ARMS = (*MODES, *CONTROLS)
STAGES = tuple(range(5, 15))
ROOTS = (5, 7, 9, 11, 13)
COUNT = 24
INTERVAL = {"development": (4_009_000_000, 4_010_000_000), "held": (4_010_000_000, 4_011_000_000)}
BOOTSTRAP = 487091983
SOURCES = (
    "docs/autonomy-early-factor-learning.md", "scripts/autonomy_early_factor_learning.py",
    "scripts/run_autonomy_early_factor_learning.py", "scripts/verify_autonomy_early_factor_learning.py",
    "scripts/autonomy_rank_factor_posterior.py", "scripts/autonomy_rank_factor_posterior.cpp",
    "scripts/autonomy_blocked_factor_posterior.py", "scripts/autonomy_blocked_factor_posterior.cpp",
    "scripts/autonomy_composed_receipt_planning.py", "scripts/run_autonomy_covariance_calibration.py",
    "scripts/verify_autonomy_covariance_calibration.py", "scripts/run_autonomy_moment_proof.py",
    "scripts/autonomy_composed_rank.py", "scripts/run_autonomy_consolidation_timing.py",
)


class Driver(CovarianceDriver):
    def __init__(self, seed, mode, world, truth, faults, cfg):
        super().__init__(seed, COMBINED, world, truth, faults, cfg)
        self.mode = mode
        self.early = EarlyFactors(seed)
        self.forced = None
        self.probe_at = None
        self.openings = []
        self.decisions = []
        self.clock = -1

    @property
    def use_head(self):
        return self.mode in (EARLY, DIRECT, PRIMARY) and self.early.active is not None

    def start(self, era, card):
        super().start(era, card)
        if self.mode != COMBINED and era in STAGES and fresh_scope(self.learner):
            record = self.early.open(self.learner, self.covariance.history)
            assert self.early.maximum + self.covariance.maximum_private <= CAP
            self.events.append({"clock": era * PERIOD, "early_open": record})

    def buy(self, clock):
        planned = self.early.active is not None and (
            self.mode in (CHOICE, DIRECT, PRIMARY) or self.probe_at == clock or self.forced is not None)
        if not planned:
            return super().buy(clock)
        cards = self.world["offer"][str(clock)]
        menu = [example(card) for card in cards]
        if self.forced is None or self.probe_at == clock:
            base = int(first_passage(self.learner, menu, clock)[1:, -2].argmin())
            points, mass, law = self.early.view(self.learner)
            card = self.world["tasks"][clock]
            public = example(card) if card["date"] >= 0 else (-1,)
            scores = choice_scores(self.learner, menu, public, clock, (points, mass)).tolist()
        if self.probe_at == clock:
            picked = base
            self.openings.append({"clock": clock, "original": base, "scores": scores, "law": law})
            self.probe_at = None
        elif self.forced is not None:
            assert self.forced[0] == clock
            picked = self.forced[1]
            self.forced = None
        else:
            threshold = 0. if self.mode == DIRECT else self.recipe["fit"][str(clock % PERIOD)]["threshold"]
            picked = choose(base, scores, threshold)
            self.decisions.append({"clock": clock, "original": base, "choice": picked,
                                   "scores": scores, "law": law})
        verdict = independent_answer(cards[picked], self.truth)
        self.learner.certify_raw(menu[picked], verdict)
        self.certificates += 1
        self.cost += 1
        self.actions.append([clock, picked, picked, None])
        self.train(clock, "certificate", support(self.learner), paid=picked, verdict=verdict, card=stamp(cards[picked]))
        return picked, verdict

    def train(self, clock, evidence, points, **fields):
        if self.use_head:
            data, mass, law = self.early.view(self.learner)
            different = reduced_support(data, mass, WIDTH)
            fields |= {"early_write": law, "changed_write": not np.array_equal(points, different)}
            points = different
        super().train(clock, evidence, points, **fields)

    def step(self, clock):
        self.clock = clock
        super().step(clock)

    def prediction(self, card, closed=False):
        if self.use_head and self.certificates == 0 and card["date"] == self.epoch:
            data, mass, law = self.early.view(self.learner)
            q = example(card)
            self.events.append({"clock": self.clock, "prior_live": law})
            return int(score_set(data, mass, q[3], q[-1], q[4])), "inference"
        return super().prediction(card, closed)

    def panel(self, era, closed=False):
        if self.use_head and self.certificates == 0 and not closed:
            data, mass, _ = self.early.view(self.learner)
            x, ties, labels, gold = self.grading[era]
            return int((score_set(data, mass, x, ties, labels) == gold).sum())
        return super().panel(era, closed)

    def release(self, clock, panel):
        self.early.close()
        super().release(clock, panel)

    def checkpoint(self):
        return super().checkpoint() | {"early": self.early.save()}

    def restore(self, state):
        self.early.restore(state["early"])
        super().restore(state)


def branch_result(child, draw, seed, period, first_card):
    key = scope(first_card)
    points = child.fake_factors[key]
    mass = child.published_mass[key]
    recall = assess(witness(draw, seed, period, first_card), np.asarray(points), np.asarray(mass), child.truth)
    rows = child.rows
    when = child.milestones[period]
    return {"first": sum(row[1] == row[2] for row in rows), "fee": FEE_CAP if when is None else when[1],
            "target": when, "recall": recall, "rows": rows, "points": points, "mass": mass}


def develop(root, cfg, draw, seed):
    started = monotonic()
    world = binding(draw, seed)

    def create():
        return Driver(seed, EARLY, *world, cfg)

    factual = create()
    previous = []
    anchors = []
    for t in range(STEPS):
        if t == MID:
            previous = factual.rows
            factual, mid = switch_session(factual, create)
        era, offset = divmod(t, PERIOD)
        if era in ROOTS and offset in CLOCK:
            assert factual.early.active is not None
            stop = (era + 1) * PERIOD
            preview = fork(factual)
            preview.probe_at = t
            for clock in range(t, stop):
                preview.step(clock)
            mark = preview.openings[0]
            branches = []
            for i in range(4):
                trajectory = fork(factual)
                trajectory.forced = (t, i)
                for clock in range(t, stop):
                    trajectory.step(clock)
                assert trajectory.rows[0][4] == i and trajectory.certificates == len(CLOCK)
                result = branch_result(trajectory, draw, seed, era, world[0]["tasks"][era * PERIOD])
                branches.append(result)
                if i == mark["original"]:
                    assert trajectory.rows == preview.rows and trajectory.checkpoint() == preview.checkpoint()
            anchors.append(mark | {"branches": branches})
        factual.step(t)
    rows = previous + factual.rows
    assert [x[0] for x in rows] == list(range(STEPS))
    record = {"seed": seed, "anchors": anchors, "rows": rows, "mid": mid, "archive": stamp(factual.checkpoint()),
              "milestones": factual.milestones, "fault_count": len(world[2])}
    file = root / f"branch-{seed}.json.gz"
    save_gzip(file, record)
    print("Completed matched first and second purchase branches", seed, flush=True)
    return {"seed": seed, "file": sha(file), "seconds": round(monotonic() - started, 6)}


def evaluate(cfg, draw, seed, mode):
    if mode in CONTROLS:
        return closed(cfg, draw, seed, mode)
    world = binding(draw, seed)

    def create():
        return Driver(seed, mode, *world, cfg)

    first = create()
    for t in range(MID):
        first.step(t)
    last, middle = switch_session(first, create)
    for t in range(MID, STEPS):
        last.step(t)
    panels = [last.panel(e, closed=True) for e in range(EPOCHS)]
    assert panels == [last.released[str(e)] for e in range(EPOCHS)]
    return {"rows": first.rows + last.rows, "events": first.events + last.events, "actions": first.actions + last.actions,
            "decisions": first.decisions + last.decisions, "closed": panels, "mid": middle,
            "terminal": last.checkpoint(), "milestones": last.milestones}


def assess_one(root, cfg, draw, seed):
    start = monotonic()
    records = {mode: evaluate(cfg, draw, seed, mode) for mode in ARMS}
    file = root / f"run-{seed}.json.gz"
    save_gzip(file, records)
    print("Completed early factor closed history", seed, flush=True)
    return {"seed": seed, "file": sha(file), "seconds": round(monotonic() - start, 6)}


def inputs(root, stage, lib):
    f = read(root / "input.json")
    assert set(f) == {"method.json", "draw.json", *(["fit.json"] if stage == "held" else [])}
    assert all(sha(root / name) == value for name, value in f.items())
    cfg, draw = (read(root / name) for name in ("method.json", "draw.json"))
    assert all(cfg[k] == v for k, v in metadata(stage).items())
    assert set(cfg["files"]) == set(SOURCES) and all(sha(Path(p)) == h for p, h in cfg["files"].items())
    if lib is not None:
        assert sha(lib) == cfg["library"]
        use(lib.resolve())
    assert len(set(draw["seeds"])) == COUNT and all(INTERVAL[stage][0] <= x < INTERVAL[stage][1] for x in draw["seeds"])
    assert draw["errors"] == {str(seed): 16 * (i % 3) for i, seed in enumerate(draw["seeds"])}
    if stage == "held":
        cfg["fit"] = read(root / "fit.json")
    return cfg, draw


def metadata(stage):
    return {"name": NAME, "stage": stage, "tasks": STEPS, "periods": EPOCHS, "resume": MID, "count": COUNT,
            "interval": list(INTERVAL[stage]), "arms": list(ARMS), "anchors": list(ROOTS), "stages": list(STAGES),
            "particles": POSTERIOR_POINTS, "thresholds": list(THRESHOLDS), "bootstrap": BOOTSTRAP}


def development_rows(root, draw):
    ledger = read(root / "capture.json")["history"]
    assert [p["seed"] for p in ledger] == draw["seeds"]
    data = []
    for p in ledger:
        path = root / f"branch-{p['seed']}.json.gz"
        assert sha(path) == p["file"]
        value = load_gzip(path)
        assert value["seed"] == p["seed"]
        data.append(value)
    return data


def prepare(root, prior, lib, stage, development):
    old = read(prior / "method.json")
    source = sha(prior / "input.json")
    assert read(prior / "audit.json")["input"] == source
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES])
    root.mkdir()
    cfg = metadata(stage) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                             "files": {p: sha(Path(p)) for p in SOURCES}, "parent": source,
                             "price": old["price"], "library": sha(lib)}
    names = ["method.json", "draw.json"]
    if stage == "held":
        previous, draw = inputs(development, "development", lib)
        assert previous["parent"] == source and previous["files"] == cfg["files"]
        cfg |= {"development": sha(development / "input.json"), "branches": sha(development / "capture.json")}
        durable(root / "fit.json", fit_thresholds(development_rows(development, draw), PERIOD))
        names.append("fit.json")
    durable(root / "method.json", cfg)
    seeds = draw_history_keys(INTERVAL[stage], COUNT)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                "errors": {str(seed): 16 * (i % 3) for i, seed in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in names})
    print("Frozen early inference and certificate study", stage, sha(root / "input.json"), flush=True)


def capture(root, lib, stage, jobs):
    cfg, draw = inputs(root, stage, lib)
    worker = develop if stage == "development" else assess_one
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        result = list(pool.map(worker, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"]))
    durable(root / "capture.json", {"history": result, "workers": jobs})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("prepare", "capture"):
        action = sub.add_parser(command)
        action.add_argument("root", type=Path)
        action.add_argument("stage", choices=tuple(INTERVAL))
        action.add_argument("--library", type=Path, required=True)
        if command == "prepare":
            action.add_argument("prior", type=Path)
            action.add_argument("--development", type=Path)
        else:
            action.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.root, a.prior, a.library, a.stage, a.development)
    else:
        capture(a.root, a.library, a.stage, a.jobs)
