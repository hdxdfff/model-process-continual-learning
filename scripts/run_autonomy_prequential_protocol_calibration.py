"""Fit protocol probabilities from revealed feedback and test frozen learners."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_covariance_calibration import COMBINED
from scripts.autonomy_dual_project_isolated import canonical, durable
from scripts.autonomy_posterior_receipt_rollout import DRAWS, direct
from scripts.autonomy_prequential_protocol_calibration import EXPERTS, CalibratedFactors, case, fit_development, forecast
from scripts.autonomy_rank_factor_posterior import use
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import CONTROLS
from scripts.run_autonomy_early_factor_learning import EARLY, STAGES, Driver as EarlyDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_moment_proof import fork, switch_session
from scripts.run_autonomy_posterior_receipt_rollout import PRIMARY as PREVIOUS, evaluate as previous_evaluate
from scripts.run_autonomy_receipt_path_learning import outcome, records, suffix_world, take
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "lawful-prequential-protocol-calibration-v1"
CERT = "certificate-calibration"
JOINT = "feedback-calibration"
RAW_PURCHASE = "uncalibrated-rollout"
CAL_PURCHASE = "calibrated-rollout"
PRIMARY = "calibrated-readout-and-rollout"
PLANNERS = (RAW_PURCHASE, CAL_PURCHASE, PRIMARY)
ARMS = (COMBINED, EARLY, PREVIOUS, CERT, JOINT, *PLANNERS, *CONTROLS)
AUDIT_STAGES = (7, 11)
AUDIT_TAILS = (0, 1, 2)
COUNT = 24
INTERVAL = {"development": (4_017_000_000, 4_018_000_000), "held": (4_018_000_000, 4_019_000_000)}
BOOTSTRAP = 61298815
FILES = (
    "docs/autonomy-prequential-protocol-calibration.md", "scripts/autonomy_prequential_protocol_calibration.py",
    "scripts/run_autonomy_prequential_protocol_calibration.py", "scripts/verify_autonomy_prequential_protocol_calibration.py",
    "scripts/autonomy_posterior_receipt_rollout.py", "scripts/run_autonomy_posterior_receipt_rollout.py",
    "scripts/autonomy_early_factor_learning.py", "scripts/run_autonomy_early_factor_learning.py",
    "scripts/autonomy_composed_receipt_model.py", "scripts/run_autonomy_receipt_path_learning.py",
    "scripts/autonomy_blocked_factor_posterior.cpp", "scripts/autonomy_blocked_factor_posterior.py",
    "scripts/autonomy_rank_factor_posterior.cpp", "scripts/autonomy_rank_factor_posterior.py",
)


class Driver(EarlyDriver):
    def __init__(self, seed, variant, world, truth, faults, cfg):
        super().__init__(seed, COMBINED if variant == COMBINED else EARLY, world, truth, faults, cfg)
        self.variant = variant
        readout = {CERT: "certificates", JOINT: "joint", PRIMARY: "joint"}.get(variant)
        profile = cfg["fit"][readout]["mix"] if readout else None
        self.early = CalibratedFactors(seed, profile)
        self.laws = []
        self.scout = None
        self.capture_laws = True

    def step(self, clock):
        if self.use_head and self.capture_laws and clock in self.pending:
            previous = clock - DELAY
            item, submitted = self.learner.pending[previous]
            if item is not None and item[0] == self.epoch and clock // PERIOD == self.epoch:
                entry = case(self.learner, self.early, item, submitted)
                self.laws.append(entry | {"clock": clock, "kind": "receipt", "observed": int(self.pending[clock])})
        super().step(clock)

    def calibrate(self):
        adjusted = copy(self.early)
        adjusted.profile = self.recipe["fit"]["joint"]["mix"]
        return adjusted

    def buy(self, clock):
        if not self.use_head:
            return super().buy(clock)
        cards = self.world["offer"][str(clock)]
        menu = [example(c) for c in cards]
        if self.scout == clock or self.variant in PLANNERS:
            current = example(self.world["tasks"][clock])
            prior = stamp(self.learner.save())
            if self.scout == clock:
                raw = forecast(self.learner, self.early, self.early, menu, current, clock)
                adjusted = forecast(self.learner, self.calibrate(), self.early, menu, current, clock)
                assert raw["base"] == adjusted["base"] and raw["visible"] == adjusted["visible"]
                selected = raw["base"]
                self.decisions.append({"clock": clock, "original": raw, "adjusted": adjusted, "origin": prior})
            else:
                proposal = self.calibrate() if self.variant == CAL_PURCHASE else self.early
                plan = forecast(self.learner, proposal, self.early, menu, current, clock)
                selected = direct(plan)
                self.decisions.append({"clock": clock, "plan": plan, "selected": selected, "origin": prior})
            assert stamp(self.learner.save()) == prior
        elif self.forced is not None:
            assert self.forced[0] == clock
            selected = self.forced[1]
            self.forced = None
        else:
            selected = int(first_passage(self.learner, menu, clock)[1:, -2].argmin())
        entry = case(self.learner, self.early, menu[selected]) if self.capture_laws else None
        verdict = independent_answer(cards[selected], self.truth)
        if entry is not None:
            self.laws.append(entry | {"clock": clock, "kind": "certificate", "observed": verdict, "action": selected})
        self.learner.certify_raw(menu[selected], verdict)
        self.certificates += 1
        self.cost += 1
        self.actions.append([clock, selected, selected, None])
        self.train(clock, "certificate", support(self.learner), paid=selected, verdict=verdict, card=stamp(cards[selected]))
        return selected, verdict


def evaluate(cfg, draw, seed, arm):
    if arm in CONTROLS:
        return closed(cfg, draw, seed, arm)
    if arm == PREVIOUS:
        return previous_evaluate(cfg | {"fit": cfg["previous_fit"]}, draw, seed, arm)
    fixture = binding(draw, seed)

    def create():
        return Driver(seed, arm, *fixture, cfg)

    first = create()
    take(first, 0, MID)
    last, middle = switch_session(first, create)
    take(last, MID, STEPS)
    bank = [last.panel(e, closed=True) for e in range(EPOCHS)]
    assert bank == [last.released[str(e)] for e in range(EPOCHS)]
    return {"rows": first.rows + last.rows, "events": first.events + last.events, "actions": first.actions + last.actions,
            "laws": first.laws + last.laws, "decisions": first.decisions + last.decisions, "mid": middle,
            "closed": bank, "terminal": last.checkpoint(), "milestones": last.milestones}


def develop(root, cfg, draw, seed):
    start = monotonic()
    life = evaluate(cfg, draw, seed, EARLY)
    path = root / f"branch-{seed}.json.gz"
    raw = {k: life[k] for k in ("rows", "laws", "milestones", "mid")}
    save_gzip(path, raw | {"seed": seed, "error_count": draw["errors"][str(seed)]})
    print("Recorded pre-reveal certificate and receipt probabilities", seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - start, 6)}


def branch_menu(origin, draw, seed, clock, factual, probe, key):
    era = clock // PERIOD
    end = (era + 1) * PERIOD
    preview = fork(origin)
    preview.scout = clock
    preview.step(clock)
    assert preview.rows == factual[:1]
    record = preview.decisions[0]
    pool = []
    for tail in AUDIT_TAILS:
        world, faults = suffix_world(origin.world, origin.faults, draw, seed, clock, tail)
        arms = []
        for option in range(4):
            child = fork(origin)
            child.world, child.faults = world, faults
            child.capture_laws = False
            child.forced = clock, option
            take(child, clock, end)
            seen = outcome(child, era, key, probe)
            if tail == 0 and option == record["original"]["base"]:
                assert seen["rows"] == factual
            arms.append(seen)
        pool.append(arms)
    return record | {"paths": pool}


def matched(cfg, draw, seed, factual):
    fixture = binding(draw, seed)

    def create():
        child = Driver(seed, EARLY, *fixture, cfg)
        child.capture_laws = False
        return child

    live, trace, results = create(), [], []
    for t in range(STEPS):
        if t == MID:
            trace = live.rows
            live, middle = switch_session(live, create)
            assert middle == factual["mid"]
        era, offset = divmod(t, PERIOD)
        if era in AUDIT_STAGES and offset in CLOCK:
            begin, end = era * PERIOD, (era + 1) * PERIOD
            card = fixture[0]["tasks"][begin]
            probe = witness(draw, seed, era, card)
            results.append(branch_menu(live, draw, seed, t, factual["rows"][t:end], probe, scope(card)))
        live.step(t)
    assert trace + live.rows == factual["rows"]
    return results


def held_history(root, cfg, draw, seed):
    started = monotonic()
    runs = {arm: evaluate(cfg, draw, seed, arm) for arm in ARMS}
    path = root / f"run-{seed}.json.gz"
    save_gzip(path, {"arms": runs, "matched": matched(cfg, draw, seed, runs[EARLY])})
    print("Recorded independent closed and same-state calibration tests", seed, flush=True)
    return {"seed": seed, "file": sha(path), "seconds": round(monotonic() - started, 6)}


def metadata(stage):
    return {"name": NAME, "stage": stage, "tasks": STEPS, "phases": EPOCHS, "mid": MID,
            "count": COUNT, "interval": list(INTERVAL[stage]), "arms": list(ARMS), "experts": list(EXPERTS),
            "audit_stages": list(AUDIT_STAGES), "audit_tails": list(AUDIT_TAILS), "draws": DRAWS, "bootstrap": BOOTSTRAP}


def inputs(root, stage, lib):
    sealed = read(root / "input.json")
    expected = {"method.json", "draw.json"}
    if stage == "held":
        expected.add("fit.json")
    assert set(sealed) == expected and all(sha(root / name) == h for name, h in sealed.items())
    cfg, draw = (read(root / k) for k in ("method.json", "draw.json"))
    assert all(cfg[k] == v for k, v in metadata(stage).items())
    assert set(cfg["files"]) == set(FILES) and all(sha(Path(p)) == v for p, v in cfg["files"].items())
    assert sha256(canonical(cfg["previous_fit"])).hexdigest() == cfg["previous_fit_sha256"]
    if lib is not None:
        assert sha(lib) == cfg["library"]
        use(lib.resolve())
    assert len(set(draw["seeds"])) == COUNT and all(s in range(*INTERVAL[stage]) for s in draw["seeds"])
    assert len(draw["nonce"]) == len(draw["suffix"]) == 48
    assert draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(draw["seeds"])}
    return cfg | ({"fit": read(root / "fit.json")} if stage == "held" else {}), draw


def prepare(root, stage, prior, lib, development):
    parent = sha(prior / "input.json")
    locked = read(prior / "input.json")
    assert read(prior / "audit.json")["input"] == parent
    assert all(sha(prior / p) == h for p, h in locked.items())
    assert not check_output(["git", "status", "--porcelain", "--", *FILES])
    root.mkdir()
    cfg = metadata(stage) | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                             "files": {p: sha(Path(p)) for p in FILES}, "parent": parent, "library": sha(lib),
                             "price": read(prior / "method.json")["price"], "previous_fit": read(prior / "fit.json"),
                             "previous_fit_sha256": locked["fit.json"]}
    names = ["method.json", "draw.json"]
    if stage == "held":
        assert development is not None
        old, draw = inputs(development, "development", lib)
        assert old["files"] == cfg["files"] and old["parent"] == parent
        cfg |= {"development": sha(development / "input.json"), "branches": sha(development / "capture.json")}
        durable(root / "fit.json", fit_development(records(development, draw, "branch")))
        names.append("fit.json")
    durable(root / "method.json", cfg)
    seeds = draw_history_keys(INTERVAL[stage], COUNT)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24), "suffix": token_hex(24),
                                "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {f: sha(root / f) for f in names})
    print("Frozen lawful prequential calibration study", stage, sha(root / "input.json"), flush=True)


def capture(root, stage, lib, jobs):
    cfg, draw = inputs(root, stage, lib)
    task = develop if stage == "development" else held_history
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(task, [root] * COUNT, [cfg] * COUNT, [draw] * COUNT, draw["seeds"]))
    durable(root / "capture.json", {"history": results, "workers": jobs})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    for command in ("prepare", "capture"):
        q = subs.add_parser(command)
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
