"""Measure fixed-width projection at identical writes and in new closed histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_rank import EPOCHS, PERIOD, stamp
from scripts.autonomy_conditioned_protocol_projection import METHODS, QUANTILE, SCHEDULE, fit_development, project
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import canonical, durable
from scripts.autonomy_opening_parameter_control import pick
from scripts.autonomy_prequential_protocol_calibration import CalibratedFactors
from scripts.autonomy_rank_factor_posterior import use
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import CONTROLS, Driver as CovarianceDriver
from scripts.run_autonomy_early_factor_learning import EARLY, ROOTS, STAGES, Driver as EarlyDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_receipt_path_learning import outcome, records, take
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "conditional-protocol-projection-v1"
PRIMARY = "learned-projection"
PROJECTORS = (*METHODS, PRIMARY)
ARMS = (COMBINED, EARLY, *PROJECTORS, *CONTROLS)
COUNT = 24
INTERVAL = {"development": (4_019_000_000, 4_020_000_000), "held": (4_020_000_000, 4_021_000_000)}
BOOTSTRAP = 81775329
FILES = (
    "docs/autonomy-conditioned-protocol-projection.md", "scripts/autonomy_conditioned_protocol_projection.py",
    "scripts/run_autonomy_conditioned_protocol_projection.py", "scripts/verify_autonomy_conditioned_protocol_projection.py",
    "scripts/audit_autonomy_composed_projection_freshness.py", "scripts/autonomy_composed_weighted_projection.py",
    "scripts/autonomy_prequential_protocol_calibration.py", "scripts/run_autonomy_prequential_protocol_calibration.py",
    "scripts/run_autonomy_early_factor_learning.py", "scripts/autonomy_early_factor_learning.py",
    "scripts/run_autonomy_composed_weight_refresh.py", "scripts/autonomy_opening_parameter_control.py",
    "scripts/autonomy_blocked_factor_posterior.cpp", "scripts/autonomy_blocked_factor_posterior.py",
    "scripts/autonomy_rank_factor_posterior.cpp", "scripts/autonomy_rank_factor_posterior.py",
)


class Driver(EarlyDriver):
    def __init__(self, seed, variant, world, truth, faults, cfg):
        super().__init__(seed, COMBINED if variant == COMBINED else EARLY, world, truth, faults, cfg)
        self.variant = variant
        if variant in PROJECTORS:
            self.early = CalibratedFactors(seed, cfg["source_fit"]["joint"]["mix"])
        self.capture_at = None
        self.cached = None
        self.forced_projection = None
        self.single_write = False

    def train(self, clock, evidence, points, **fields):
        if (not self.use_head or self.variant not in PROJECTORS
                or self.single_write and self.forced_projection is None):
            return super().train(clock, evidence, points, **fields)
        proposed, belief, law = self.early.view(self.learner)
        if self.cached is None:
            candidates, node, work = project(self.learner, proposed, belief, law)
        else:
            t, origin, candidates, node, work = self.cached
            assert clock == t and stamp(self.learner.save()) == origin
            self.cached = None
        if self.capture_at == clock:
            self.cached = (clock, stamp(self.learner.save()), candidates, node, work)
        if self.forced_projection is not None:
            tick, mode = self.forced_projection
            assert tick == clock and mode in METHODS
            self.forced_projection = None
        elif self.variant == PRIMARY:
            mode = METHODS[pick(node, self.recipe["fit"][str(clock % PERIOD)]["predictor"])]
        else:
            mode = self.variant
        theta, mass = candidates[mode]
        self.decisions.append({"clock": clock, "mode": mode, "node": node, "work": work})
        CovarianceDriver.train(self, clock, evidence, theta, early_write=law, initial_mass=mass.tolist(), **fields)
        self.active_mass = mass.copy()


def anchor(parent, clock, cached, draw, seed, key, target):
    era = clock // PERIOD
    result = []
    for method in METHODS:
        child = fork(parent)
        child.capture_at = None
        child.forced_projection = clock, method
        child.cached = cached
        child.single_write = True
        take(child, clock, (era + 1) * PERIOD)
        result.append(outcome(child, era, key, target))
    heads = [[theta.tolist(), mass.tolist()] for theta, mass in cached[2].values()]
    return {"clock": clock, "origin": cached[1], "node": cached[3], "work": cached[4], "heads": heads,
            "branches": result}


def develop(root, cfg, draw, seed):
    started = monotonic()
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, QUANTILE, *fixture, cfg)

    live, prefix, collection = create(), [], []
    for t in range(STEPS):
        era, tick = divmod(t, PERIOD)
        if t == MID:
            prefix = live.rows
            live, middle = switch_session(live, create)
        if era in ROOTS and tick in SCHEDULE:
            parent = fork(live)
            live.capture_at = t
            live.step(t)
            cached = live.cached
            live.cached, live.capture_at = None, None
            first = live.world["tasks"][era * PERIOD]
            target = witness(draw, seed, era, first)
            collection.append(anchor(parent, t, cached, draw, seed, scope(first), target))
        else:
            live.step(t)
    rows = prefix + live.rows
    for q in collection:
        t = q["clock"]
        assert q["branches"][0]["rows"] == rows[t:(t // PERIOD + 1) * PERIOD]
    raw = {"seed": seed, "rows": rows, "mid": middle, "milestones": live.milestones, "anchors": collection,
           "error_count": len(fixture[2]), "terminal": stamp(live.checkpoint())}
    path = root / f"branch-{seed}.json.gz"
    save_gzip(path, raw)
    print("Recorded equal-write projection branches", seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - started, 6)}


def evaluate(cfg, draw, seed, arm):
    if arm in CONTROLS:
        return closed(cfg, draw, seed, arm)
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, arm, *fixture, cfg)

    head = create()
    take(head, 0, MID)
    tail, middle = switch_session(head, create)
    take(tail, MID, STEPS)
    bank = [tail.panel(e, closed=True) for e in range(EPOCHS)]
    assert bank == [tail.released[str(e)] for e in range(EPOCHS)]
    return {"rows": head.rows + tail.rows, "events": head.events + tail.events, "actions": head.actions + tail.actions,
            "decisions": head.decisions + tail.decisions, "closed": bank, "mid": middle,
            "terminal": tail.checkpoint(), "milestones": tail.milestones}


def held_history(root, cfg, draw, seed):
    started = monotonic()
    path = root / f"run-{seed}.json.gz"
    save_gzip(path, {arm: evaluate(cfg, draw, seed, arm) for arm in ARMS})
    print("Recorded independent same-budget projection histories", seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - started, 6)}


def metadata(stage):
    return {"name": NAME, "stage": stage, "count": COUNT, "tasks": STEPS, "phases": EPOCHS, "mid": MID,
            "interval": list(INTERVAL[stage]), "arms": list(ARMS), "schedule": list(SCHEDULE), "roots": list(ROOTS),
            "bootstrap": BOOTSTRAP}


def inputs(root, stage, lib):
    sealed = read(root / "input.json")
    expected = {"method.json", "draw.json"}
    if stage == "held":
        expected.add("fit.json")
    assert set(sealed) == expected and all(sha(root / p) == h for p, h in sealed.items())
    cfg, draw = (read(root / p) for p in ("method.json", "draw.json"))
    assert all(cfg[k] == v for k, v in metadata(stage).items())
    assert set(cfg["files"]) == set(FILES) and all(sha(Path(p)) == v for p, v in cfg["files"].items())
    assert sha256(canonical(cfg["source_fit"])).hexdigest() == cfg["source_fit_sha256"]
    if lib is not None:
        assert sha(lib) == cfg["library"]
        use(lib.resolve())
    assert len(set(draw["seeds"])) == COUNT and all(s in range(*INTERVAL[stage]) for s in draw["seeds"])
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(draw["seeds"])}
    return cfg | ({"fit": read(root / "fit.json")} if stage == "held" else {}), draw


def prepare(root, stage, prior, lib, development):
    parent = sha(prior / "input.json")
    sealed = read(prior / "input.json")
    assert read(prior / "audit.json")["input"] == parent
    assert all(sha(prior / p) == h for p, h in sealed.items())
    assert not check_output(["git", "status", "--porcelain", "--", *FILES])
    root.mkdir()
    cfg = metadata(stage) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                             "files": {p: sha(Path(p)) for p in FILES}, "parent": parent, "library": sha(lib),
                             "source_fit": read(prior / "fit.json"), "source_fit_sha256": sealed["fit.json"],
                             "price": read(prior / "method.json")["price"]}
    names = ["method.json", "draw.json"]
    if stage == "held":
        assert development is not None
        method, draw = inputs(development, "development", lib)
        assert method["files"] == cfg["files"] and method["parent"] == parent
        cfg |= {"development": sha(development / "input.json"), "branches": sha(development / "capture.json")}
        durable(root / "fit.json", fit_development(records(development, draw, "branch")))
        names.append("fit.json")
    durable(root / "method.json", cfg)
    seeds = draw_history_keys(INTERVAL[stage], COUNT)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in names})
    print("Frozen same-capacity projection study", stage, sha(root / "input.json"), flush=True)


def capture(root, stage, library, jobs):
    cfg, draw = inputs(root, stage, library)
    worker = develop if stage == "development" else held_history
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        done = list(pool.map(worker, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"]))
    durable(root / "capture.json", {"history": done, "workers": jobs})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("prepare", "capture"):
        q = sub.add_parser(command)
        q.add_argument("root", type=Path)
        q.add_argument("stage", choices=tuple(INTERVAL))
        q.add_argument("--library", type=Path, required=True)
        if command == "prepare":
            q.add_argument("prior", type=Path)
            q.add_argument("--development", type=Path)
        else:
            q.add_argument("--jobs", type=int, default=12)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.root, a.stage, a.prior, a.library, a.development)
    else:
        capture(a.root, a.stage, a.library, a.jobs)
