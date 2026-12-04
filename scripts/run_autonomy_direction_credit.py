"""Collect matched full-period geometry actions and independent learning histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic
from random import Random

import numpy as np

from scripts.autonomy_candidate_line_integral import proof_features
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_direction_credit import (
    LANES, MIX_BANK, PROOF_MARGIN, actor_error, confidence, guarded_mass,
    integrate_lanes, mixture, receipt_probability, update_credit,
)
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_second_proof_readout import probabilities
from scripts.run_autonomy_candidate_geometry import Driver as Geometry, OpeningDriver, TAPES, CAP, scope
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_first_proof_probe import (
    FILES as ANCESTORS, arguments as parent_arguments, inputs as parent_inputs, trace as prior_trace,
)
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_opening_reissue_prior import MID, STEPS, binding
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


SINGLE = "axes-single"
EQUAL = "axes-equal"
RESET = "axes-reset"
CARRY = "axes-carry"
PROOF = "axes-proof"
WRITE = "axes-write"
FULL = "axes-full"
RULE = "axes-rule"
RANDOM = "axes-random"
PRIMARY = "axes-learned"
FITTED = (EQUAL, RESET, CARRY, PROOF, WRITE, FULL)
CONTEXTS = 4
SPREAD = 1.
GATES = (*FITTED, SINGLE)
NEW = (PRIMARY, *GATES, RULE, RANDOM)
STRONGEST = "line-vote"
OLD = (
    STRONGEST, "early-contest-targeted-proof", "conditional-margin", "calibrated-confidence",
    "prepulse-learned", "proof-probe-write-only", "numeric-adaptive-noise", "fixed", "random", "rule",
)
PROGRAM = (*NEW, *OLD)
MODE = "direction-credit-across-periods-v1"
RANGES = {"development": (4_083_000_000, 4_084_000_000), "program": (4_084_000_000, 4_085_000_000)}
COUNTS = {"development": 12, "program": 24}
BOOTSTRAP = 342038719
FIELDS = ("axis_votes", "axis_settled", "axis_proofs")
FILES = (
    "docs/autonomy-direction-credit.md", "scripts/autonomy_direction_credit.py",
    "scripts/run_autonomy_direction_credit.py", "scripts/verify_autonomy_direction_credit.py", *ANCESTORS,
)


class Driver(Geometry):
    def __init__(self, seed, arm, world, truth, faults, cfg, call=None):
        super().__init__(seed, "line-all", world, truth, faults, cfg, call)
        self.axis_arm = arm
        self.axis_live = EQUAL if arm == PRIMARY else arm
        self.credit = [0.] * LANES
        self.local = [0.] * LANES
        self.axis_queue = {}
        self.axis_votes, self.axis_settled, self.axis_proofs = [], [], []

    def step(self, clock):
        if not clock % PERIOD:
            self.local = [0.] * LANES
            if self.axis_arm == PRIMARY:
                pair = scope(self.world["tasks"][clock]).rsplit(":", 1)[0]
                seen = any(slot and slot.rsplit(":", 1)[0] == pair for slot in self.slots)
                group = 2*int(seen) + int(max(self.credit)-min(self.credit) >= SPREAD)
                self.axis_live = self.recipe["axis_credit_fit"]["policy"][group]
        source = clock - DELAY
        earlier = self.axis_queue.pop(source, None)
        if earlier is not None:
            bit = self.pending[clock]
            item, actual = self.learner.pending[source]
            assert type(bit) is bool and item[0] == source // PERIOD and actual == earlier[0]
            previous = self.credit[:], self.local[:]
            self.credit = update_credit(self.credit, earlier[1], bit)
            if source // PERIOD == clock // PERIOD:
                self.local = update_credit(self.local, earlier[1], bit)
            self.axis_settled.append({
                "clock": clock, "source": source, "answer": earlier[0], "bit": bit, "probability": earlier[1],
                "before": previous, "after": [self.credit[:], self.local[:]],
            })
        super().step(clock)

    def preference(self, clock, purpose):
        mode = self.axis_live
        if mode == SINGLE:
            return [1.]
        if mode == RANDOM:
            rng = Random(f"direction-credit-v1:{self.seed}:{clock}:{purpose}")
            j = rng.randrange(LANES)
            return [float(i == j) for i in range(LANES)]
        if mode == EQUAL:
            return [1. / LANES] * LANES
        if mode == RULE:
            return [.5, .25, .25]
        return confidence(self.local if mode == RESET else self.credit).tolist()

    def plan(self, clock, menu, current):
        base = int(first_passage(self.learner, menu, clock)[1:, -2].argmin())
        lanes = integrate_lanes(self.learner, current, menu, single=self.axis_live == SINGLE)
        pref = self.preference(clock, "proof")
        law, joint, mass = mixture(lanes, pref)
        weak = sum(not q[2] for q in self.learner.samples)
        error = actor_error(self.learner)
        recur = self.opening_plans[-1]["source"][0] is not None
        scores, proposed = [], base
        if law is not None:
            scores, best, _ = proof_features(law, joint, base, self.epoch, recur, weak, error)
            if self.axis_live in (PROOF, FULL) and scores[best] - scores[base] > PROOF_MARGIN:
                proposed = best
        record = {
            "clock": clock, "mode": self.axis_live, "lanes": lanes, "preference": pref, "mass": mass,
            "risk": error, "weak": weak, "recurring": recur, "credit": [self.credit[:], self.local[:]],
            "base": base, "proposal": proposed, "scores": scores,
        }
        self.axis_proofs.append(record)
        return {"clock": clock, "original": base, "proposal": proposed, "features": []}

    def prediction(self, card, closed=False):
        base, route = OpeningDriver.prediction(self, card, closed)
        if closed or card["date"] != self.epoch:
            return base, route
        t = self.clock
        item = example(card)
        if self.certificates:
            opinion = self.opinions[-1]
            assert opinion["clock"] == t and opinion["submitted"] == base
            head = opinion["laws"][0]
        else:
            latest = self.opening_votes[-1]
            assert latest["clock"] == t and latest["chosen"] == base
            head = latest["law"] if self.opening_action else probabilities(*self.reference_law(), item).round(12).tolist()
        lanes = integrate_lanes(self.learner, item, single=self.axis_live == SINGLE)
        pref = self.preference(t, "reply")
        law, _, mass = mixture(lanes, pref)
        answer = base if law is None else int(np.round(MIX_BANK*np.asarray(head) + (1.-MIX_BANK)*law[0], 11).argmax())
        if self.certificates:
            opinion["submitted"] = answer
        r = actor_error(self.learner)
        values = [None if v["law"] is None else receipt_probability(v["law"][0], answer, r) for v in lanes]
        if len(values) == LANES:
            self.axis_queue[t] = [answer, values]
        self.axis_votes.append({
            "clock": t, "mode": self.axis_live, "head": head, "base": base, "label": answer,
            "lanes": lanes, "preference": pref, "mass": mass, "risk": r,
            "credit": [self.credit[:], self.local[:]],
        })
        return answer, "integrated-active" if self.certificates and answer != base else route

    def consolidation(self, clock, points, weights):
        q = example(self.world["tasks"][clock])
        lanes = integrate_lanes(self.learner, q, probes=True, single=self.axis_live == SINGLE)
        pref = self.preference(clock, "write")
        law, _, mass = mixture(lanes, pref)
        former = np.asarray(weights)
        proposal, error, better = (former.tolist(), [], False) if law is None else guarded_mass(
            np.asarray(points), former, law[1:]
        )
        used = bool(self.axis_live in (WRITE, FULL) and better)
        return {
            "clock": clock, "mode": self.axis_live, "support": points, "former": former.tolist(),
            "candidate": proposal, "error": error, "mass": proposal if used else former.tolist(),
            "used": used, "lanes": lanes, "preference": pref, "mixture": mass,
            "credit": [self.credit[:], self.local[:]],
        }

    def checkpoint(self):
        return super().checkpoint() | {
            "axis_arm": self.axis_arm, "axis_live": self.axis_live, "credit": self.credit,
            "local": self.local, "axis_queue": {str(t): v for t, v in self.axis_queue.items()},
        }

    def restore(self, state):
        assert state["axis_arm"] == self.axis_arm
        self.axis_live = state["axis_live"]
        self.credit, self.local = state["credit"], state["local"]
        self.axis_queue = {int(t): v for t, v in state["axis_queue"].items()}
        super().restore(state)


def same_period(origin, draw, seed, t, arm):
    shared = (origin.world, origin.truth, origin.faults, origin.recipe, origin.grading)
    memo = {id(v): v for v in shared}
    clear = set((*TAPES, *FIELDS, "openings", "choices", "transport", "rpcs"))
    memo |= {id(getattr(origin, label)): [] for label in clear if hasattr(origin, label)}
    branch = deepcopy(origin, memo)
    branch.axis_live = arm
    era = t // PERIOD
    for clock in range(t, t + PERIOD):
        branch.step(clock)
    card = branch.world["tasks"][t]
    contract = scope(card)
    private = branch.fake_factors[contract], branch.published_mass[contract]
    mark = branch.milestones[era]
    panel = witness(draw, seed, era, card)
    result = [sum(r[1] == r[2] for r in branch.rows), CAP if mark is None else mark[1],
              assess(panel, *map(np.asarray, private), branch.truth)]
    return {"rows": branch.rows, "mark": mark, "head": private, "score": result,
            "votes": branch.axis_votes, "proofs": branch.axis_proofs, "settled": branch.axis_settled,
            "write": branch.line_writes[0], "credit": [branch.credit, branch.local]}


def simulate(cfg, draw, seed, arm, development=False):
    def create():
        return Driver(seed, arm, *binding(draw, seed), cfg)

    live = create()
    anchors = []
    for t in range(STEPS):
        if t == MID:
            first = live
            live, digest = switch_session(live, create)
        if development and t % PERIOD == 0:
            before = stamp(live.checkpoint())
            paths = {m: same_period(live, draw, seed, t, m) for m in GATES}
            assert before == stamp(live.checkpoint())
            anchors.append({"clock": t, "prefix": before, "branches": paths})
        live.step(t)
    raw = {name: getattr(first, name) + getattr(live, name) for name in (*TAPES, *FIELDS)}
    for item in anchors:
        begin = item["clock"]
        assert item["branches"][EQUAL]["rows"] == raw["rows"][begin:begin+PERIOD]
    return raw | {"mid": digest, "terminal": live.checkpoint(), "milestones": live.milestones,
                  "matched": anchors, "closed": [live.panel(e, closed=True) for e in range(EPOCHS)]}


def trace(cfg, draw, seed, arm, development=False):
    return simulate(cfg, draw, seed, arm, development) if arm in NEW else prior_trace(cfg, draw, seed, arm)


def authority(args):
    options = copy(args)
    options.root = args.first_proof
    method, _, cfg = parent_inputs(options)
    digest = sha(options.root / "input.json")
    assert method["stage"] == "program" and read(options.root/"program.json")["input"] == digest
    return {"first_proof": digest, "first_proof_score": sha(options.root/"program.json")}, cfg


def registered(stage):
    return {
        "name": MODE, "stage": stage, "range": list(RANGES[stage]), "count": COUNTS[stage],
        "tasks": STEPS, "periods": EPOCHS, "mid": MID, "bootstrap": BOOTSTRAP,
        "arms": [EQUAL] if stage == "development" else list(PROGRAM),
        "branches": list(GATES), "contexts": CONTEXTS, "credit_spread": SPREAD,
        "files": {name: sha(Path(name)) for name in FILES}, "manual_per_task": 0,
    }


def inputs(args):
    root = args.root
    parent, cfg = authority(args)
    method, draw, identity = (read(root/name) for name in ("method.json", "draw.json", "input.json"))
    stage = method["stage"]
    assert all(method[k] == v for k, v in (registered(stage) | parent).items())
    needed = ["method.json", "draw.json"]
    if stage == "program":
        cfg["axis_credit_fit"] = read(root / "fit.json")
        needed.append("fit.json")
    assert identity == {n: sha(root/n) for n in needed}
    keys = draw["seeds"]
    assert len(keys) == len(set(keys)) == COUNTS[stage] and all(k in range(*RANGES[stage]) for k in keys)
    assert len(draw["nonce"]) == 48 and draw["errors"] == {str(k): 16*(i%3) for i, k in enumerate(keys)}
    return method, draw, cfg


def prepare(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    parent, _ = authority(args)
    root, stage = args.root, args.stage
    method = registered(stage) | parent | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    names = ["method.json", "draw.json"]
    root.mkdir()
    if stage == "program":
        origin = args.development
        tags = {n: sha(origin/f"{n}.json") for n in ("input", "capture", "fit")}
        assert tags == read(origin/"verified-fit.json")
        durable(root/"fit.json", read(origin/"fit.json"))
        method |= {"development": tags["input"], "development_capture": tags["capture"]}
        names.append("fit.json")
    durable(root/"method.json", method)
    seeds = draw_history_keys(RANGES[stage], COUNTS[stage])
    durable(root/"draw.json", {"seeds": seeds, "nonce": token_hex(24), "errors": {str(k):16*(i%3) for i,k in enumerate(seeds)}})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json", {n:sha(root/n) for n in names})
    print("Registered directional credit", stage, sha(root/"input.json"), flush=True)


def artifact(root, seed):
    return root/f"history-{seed}.json.gz"


def run_history(root, cfg, draw, seed, method):
    begin = monotonic()
    path = artifact(root, seed)
    assert not path.exists()
    save_gzip(path, {a: trace(cfg, draw, seed, a, method["stage"] == "development") for a in method["arms"]})
    print("Captured directional credit", seed, len(method["arms"]), round(monotonic()-begin, 2), flush=True)
    return {"seed": seed, "file": sha(path)}


def capture(args):
    method, draw, cfg = inputs(args)
    assert args.stage == method["stage"] and not (args.root/"capture.json").exists()
    begin = monotonic()
    n = len(draw["seeds"])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        entries = list(pool.map(run_history, [args.root]*n, [cfg]*n, [draw]*n, draw["seeds"], [method]*n))
    durable(args.root/"capture.json", {"input": sha(args.root/"input.json"), "histories": entries,
                                     "seconds": round(monotonic()-begin, 6)})


def arguments(parser):
    parent_arguments(parser)
    parser.add_argument("--first-proof", type=Path, required=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("command", choices=("prepare", "capture"))
    parser.add_argument("stage", choices=RANGES)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
