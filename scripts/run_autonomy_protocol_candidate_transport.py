"""Test time-only projection and lawful expansion on fresh complete histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_conditioned_protocol_projection import CONDITIONED, GEOMETRY, QUANTILE
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import canonical, durable
from scripts.autonomy_prequential_protocol_calibration import stage
from scripts.autonomy_protocol_candidate_transport import MAJOR, ExpandedFactors, fit_development, probabilities
from scripts.autonomy_rank_factor_posterior import use
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_conditioned_protocol_projection import PRIMARY as OLD_PRIMARY, Driver as ProjectionDriver
from scripts.run_autonomy_covariance_calibration import CONTROLS
from scripts.run_autonomy_early_factor_learning import EARLY, ROOTS, STAGES
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_receipt_path_learning import outcome, records, take
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "protocol-transport-and-time-policy-v1"
STATIC = "time-only"
ADAPTIVE = "frozen-adaptive"
NUMERIC = "numeric-expansion-fixed"
SHARED = "shared-expansion-fixed"
FITTED = "shared-expansion-fitted"
PRIMARY = "shared-expansion-and-adaptive"
STATIC_ARMS = (STATIC, NUMERIC, SHARED, FITTED)
ADAPTIVE_ARMS = (ADAPTIVE, PRIMARY)
EXPANDED = (NUMERIC, SHARED, FITTED, PRIMARY)
ARMS = (COMBINED, EARLY, QUANTILE, *STATIC_ARMS, *ADAPTIVE_ARMS, *CONTROLS)
SCHEDULE = {2: CONDITIONED, 6: QUANTILE, 8: GEOMETRY, 17: QUANTILE}
BRANCH_MODES = (None, "numeric", "shared")
COUNT = 24
INTERVAL = {"development": (4_021_000_000, 4_022_000_000), "held": (4_022_000_000, 4_023_000_000)}
BOOTSTRAP = 79145023
FILES = (
    "docs/autonomy-protocol-candidate-transport.md", "scripts/autonomy_protocol_candidate_transport.py",
    "scripts/run_autonomy_protocol_candidate_transport.py", "scripts/verify_autonomy_protocol_candidate_transport.py",
    "scripts/autonomy_conditioned_protocol_projection.py", "scripts/run_autonomy_conditioned_protocol_projection.py",
    "scripts/autonomy_composed_feasible.py", "scripts/autonomy_prequential_protocol_calibration.py",
    "scripts/autonomy_early_factor_learning.py", "scripts/run_autonomy_early_factor_learning.py",
    "scripts/autonomy_rank_factor_posterior.py", "scripts/autonomy_rank_factor_posterior.cpp",
    "scripts/autonomy_blocked_factor_posterior.py", "scripts/autonomy_blocked_factor_posterior.cpp",
)


class Driver(ProjectionDriver):
    def __init__(self, seed, mode, world, truth, faults, cfg):
        parent = OLD_PRIMARY if mode in ADAPTIVE_ARMS else QUANTILE if mode in STATIC_ARMS else mode
        super().__init__(seed, parent, world, truth, faults, cfg | {"fit": cfg["projection_fit"]})
        self.mode_name = mode
        if mode not in (EARLY, COMBINED):
            source = None if mode not in EXPANDED else "numeric" if mode == NUMERIC else "shared"
            ratio = cfg["fit"]["profile"] if mode in (FITTED, PRIMARY) else (MAJOR,) * 3
            self.early = ExpandedFactors(seed, cfg["source_fit"]["joint"]["mix"], source, ratio)
        self.track_laws = False
        self.laws = []
        self.transport = []
        self.temporary = None
        self.changed_head = None

    def step(self, t):
        if self.use_head and self.track_laws and t in self.pending:
            item, answer = self.learner.pending[t - DELAY]
            if item is not None and item[0] == self.epoch == t // PERIOD:
                entry = probabilities(self.learner, self.early, item, answer)
                self.laws.append(entry | {"clock": t, "kind": "receipt", "observed": int(self.pending[t])})
        super().step(t)

    def buy(self, t):
        if self.use_head and self.track_laws:
            menu = [example(x) for x in self.world["offer"][str(t)]]
            k = int(first_passage(self.learner, menu, t)[1:, -2].argmin())
            entry = probabilities(self.learner, self.early, menu[k])
            self.forced = t, k
            bought, result = super().buy(t)
            assert bought == k
            self.laws.append(entry | {"clock": t, "kind": "certificate", "observed": result, "action": k})
            return bought, result
        return super().buy(t)

    def train(self, t, evidence, points, **detail):
        if not self.use_head or self.mode_name in (EARLY, COMBINED):
            return super().train(t, evidence, points, **detail)
        if self.mode_name in STATIC_ARMS:
            self.forced_projection = t, SCHEDULE[t % PERIOD]
        matched = self.temporary is not None and self.temporary[0] == t
        old_source = self.early.source
        if matched:
            self.early.source = self.temporary[1]
        try:
            if self.early.source is not None:
                _, _, _, work = self.early.full(self.learner)
                served = self.early.ratio[stage(self.learner)] if work[2] else 0.
                self.transport.append({"clock": t, "source": self.early.source, "ratio": served, "work": work})
            if matched:
                fingerprint = stamp(self.learner.save())
            due = super().train(t, evidence, points, **detail)
            if matched:
                self.changed_head = {"origin": fingerprint, "points": self.coefficients[self.active],
                                     "mass": self.active_mass.tolist()}
                self.temporary = None
            return due
        finally:
            self.early.source = old_source


def matched_views(parent, t, draw, seed):
    era = t // PERIOD
    end = (era + 1) * PERIOD
    start = parent.world["tasks"][era * PERIOD]
    probe = witness(draw, seed, era, start)
    groups = []
    for proposed in BRANCH_MODES:
        trial = fork(parent)
        trial.track_laws = False
        trial.laws, trial.transport = [], []
        trial.temporary = t, proposed
        take(trial, t, end)
        assert trial.temporary is None
        groups.append({"head": trial.changed_head, "result": outcome(trial, era, scope(start), probe),
                       "work": trial.transport[0]["work"] if trial.transport else [0, 0, 0, 0.]})
    assert len({x["head"]["origin"] for x in groups}) == 1
    return {"clock": t, "branches": groups}


def develop(root, cfg, draw, seed):
    launched = monotonic()
    fixture = binding(draw, seed)

    def create():
        model = Driver(seed, STATIC, *fixture, cfg)
        model.track_laws = True
        return model

    live = create()
    prefix, laws, interventions = [], [], []
    for t in range(STEPS):
        if t == MID:
            prefix, laws = live.rows, live.laws
            live, middle = switch_session(live, create)
        if t // PERIOD in ROOTS and t % PERIOD in CLOCK:
            interventions.append(matched_views(live, t, draw, seed))
        live.step(t)
    rows = prefix + live.rows
    for q in interventions:
        t = q["clock"]
        assert q["branches"][0]["result"]["rows"] == rows[t:(t // PERIOD + 1) * PERIOD]
    path = root / f"branch-{seed}.json.gz"
    data = {"seed": seed, "rows": rows, "laws": laws + live.laws, "middle": middle, "anchors": interventions,
            "milestones": live.milestones, "error_count": len(fixture[2])}
    save_gzip(path, data)
    print("Recorded legal posterior proposals and same-state interventions", seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - launched, 6)}


def evaluate(cfg, draw, seed, mode):
    if mode in CONTROLS:
        return closed(cfg, draw, seed, mode)
    fixture = binding(draw, seed)

    def create():
        model = Driver(seed, mode, *fixture, cfg)
        model.track_laws = mode == STATIC
        return model

    first = create()
    take(first, 0, MID)
    last, middle = switch_session(first, create)
    take(last, MID, STEPS)
    bank = [last.panel(e, closed=True) for e in range(EPOCHS)]
    assert bank == [last.released[str(e)] for e in range(EPOCHS)]
    return {"rows": first.rows + last.rows, "events": first.events + last.events, "actions": first.actions + last.actions,
            "decisions": first.decisions + last.decisions, "transport": first.transport + last.transport,
            "laws": first.laws + last.laws, "closed": bank, "mid": middle, "terminal": last.checkpoint(),
            "milestones": last.milestones}


def held_history(root, cfg, draw, seed):
    started = monotonic()
    path = root / f"run-{seed}.json.gz"
    save_gzip(path, {arm: evaluate(cfg, draw, seed, arm) for arm in ARMS})
    print("Recorded time-only, conditional expansion, and adaptive controls", seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - started, 6)}


def metadata(stage):
    return {"name": NAME, "stage": stage, "count": COUNT, "tasks": STEPS, "phases": EPOCHS, "mid": MID,
            "interval": list(INTERVAL[stage]), "arms": list(ARMS), "schedule": {str(t): s for t, s in SCHEDULE.items()},
            "roots": list(ROOTS), "bootstrap": BOOTSTRAP}


def inputs(root, stage, lib):
    sealed = read(root / "input.json")
    expected = {"method.json", "draw.json"}
    if stage == "held":
        expected.add("fit.json")
    assert set(sealed) == expected and all(sha(root / p) == h for p, h in sealed.items())
    cfg, draw = (read(root / n) for n in ("method.json", "draw.json"))
    assert all(cfg[k] == v for k, v in metadata(stage).items())
    assert set(cfg["files"]) == set(FILES) and all(sha(Path(p)) == v for p, v in cfg["files"].items())
    for k in ("source_fit", "projection_fit"):
        assert sha256(canonical(cfg[k])).hexdigest() == cfg[k + "_sha256"]
    if lib is not None:
        assert sha(lib) == cfg["library"]
        use(lib.resolve())
    assert len(set(draw["seeds"])) == COUNT and all(s in range(*INTERVAL[stage]) for s in draw["seeds"])
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(draw["seeds"])}
    return cfg | ({"fit": read(root / "fit.json")} if stage == "held" else {}), draw


def prepare(root, stage, parent, lib, development):
    previous = sha(parent / "input.json")
    seals = read(parent / "input.json")
    assert read(parent / "audit.json")["input"] == previous
    assert all(sha(parent / p) == digest for p, digest in seals.items())
    assert not check_output(["git", "status", "--porcelain", "--", *FILES])
    lineage = read(parent / "method.json")
    root.mkdir()
    cfg = metadata(stage) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                             "files": {p: sha(Path(p)) for p in FILES}, "parent": previous, "library": sha(lib),
                             "source_fit": lineage["source_fit"], "source_fit_sha256": lineage["source_fit_sha256"],
                             "projection_fit": read(parent / "fit.json"), "projection_fit_sha256": seals["fit.json"],
                             "price": lineage["price"]}
    names = ["method.json", "draw.json"]
    if stage == "held":
        assert development is not None
        dev, source = inputs(development, "development", lib)
        assert dev["files"] == cfg["files"] and dev["parent"] == previous
        cfg |= {"development": sha(development / "input.json"), "branches": sha(development / "capture.json")}
        durable(root / "fit.json", fit_development(records(development, source, "branch")))
        names.append("fit.json")
    durable(root / "method.json", cfg)
    seeds = draw_history_keys(INTERVAL[stage], COUNT)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in names})
    print("Frozen matched candidate transport and time-only controls", stage, sha(root / "input.json"), flush=True)


def capture(root, stage, lib, jobs):
    cfg, draw = inputs(root, stage, lib)
    worker = develop if stage == "development" else held_history
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        result = list(pool.map(worker, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"]))
    durable(root / "capture.json", {"history": result, "workers": jobs})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("prepare", "capture"):
        q = sub.add_parser(command)
        q.add_argument("root", type=Path)
        q.add_argument("stage", choices=tuple(INTERVAL))
        q.add_argument("--library", type=Path, required=True)
        if command == "prepare":
            q.add_argument("parent", type=Path)
            q.add_argument("--development", type=Path)
        else:
            q.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.stage, args.parent, args.library, args.development)
    else:
        capture(args.root, args.stage, args.library, args.jobs)
