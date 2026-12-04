"""Run causal history replay and equal-budget online direction-transfer controls."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, DIM, EPOCHS, PERIOD, decode as selectors, example, stamp
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import CALIBRATED, TARGETED, probabilities as baseline_vote
from scripts.autonomy_prepulse_direction import (
    ENTRY_BYTES, ITERATIONS, MIN_HISTORY, MODES, RESTARTS, condition, coverage, encode, expanded,
    fit, hypotheses, probabilities, unpack_ledger,
)
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_early_contest import (
    CONTROLS, FILES as ANCESTORS, MID, STEPS, TAPES, Driver as Reference, arguments as shared_arguments,
    binding, inputs as earlier_inputs, trace as earlier_trace,
)
from scripts.run_autonomy_moment_proof import switch_session
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "marginal-pulse-direction-v1"
PRIMARY = "prepulse-learned"
FIXED = "prepulse-fixed"
UNSHIFTED = "prepulse-no-pulse"
PERMUTED = "prepulse-permuted"
SHADOW = "prepulse-development"
ARMS = (PRIMARY, FIXED, UNSHIFTED, PERMUTED)
USED = {PRIMARY: "marginal", FIXED: "marginal", UNSHIFTED: "unshifted", PERMUTED: "permuted"}
BASELINES = (TARGETED, CALIBRATED, "conditional-margin", "line-vote", "calibrated-confidence",
             "opening-joint-shape", *CONTROLS)
PROGRAM = (*ARMS, *BASELINES)
FILES = ("docs/autonomy-prepulse-direction.md", "scripts/autonomy_prepulse_direction.py",
         "scripts/run_autonomy_prepulse_direction.py", "scripts/verify_autonomy_prepulse_direction.py", *ANCESTORS)
COUNTS = {"development": 12, "program": 24}
RANGES = {"development": (4_073_000_000, 4_074_000_000), "program": (4_074_000_000, 4_075_000_000)}
BOOTSTRAP = 742234071
GRID = (0., .20, .40, .65, .90)
FIXED_MIX = (.40, .40)
POSITIVE_CUTOFF = .005
# Candidate interventions use only the phase before and the phase after the first certificate.
LAST_INTERVENTION = CLOCK[1]


def category(clock):
    return int(clock % PERIOD >= CLOCK[0])


def vote(reference, transfer, mixing, base):
    if not mixing or transfer is None:
        return base
    combined = np.asarray(reference) * (1. - mixing) + np.asarray(transfer) * mixing
    picked = int(combined.round(10).argmax())
    return picked if round(float(combined[picked] - combined[base]), 10) > POSITIVE_CUTOFF else base


class Driver(Reference):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, TARGETED, world, truth, faults, cfg, invoke)
        self.direction_arm = arm
        self.direction_modes = MODES if arm == SHADOW else (USED[arm],)
        self.direction_fit = []
        self.direction_votes = []
        self.direction_keys = []
        self.direction_ledger = bytearray()
        self.direction_queue = {}
        self.direction_state = {}
        self.direction_hypotheses = {}
        self.direction_max = self.direction_work = 0

    def start(self, era, card):
        super().start(era, card)
        current = selectors(card["selectors"])
        layout = current in self.direction_keys
        supported, connected = coverage(self.direction_keys, current)
        self.direction_hypotheses = {}
        # The factor transfer is defined on first occurrences. The parent owns revisits.
        if era >= MIN_HISTORY and not layout and supported:
            lawful = unpack_ledger(self.direction_ledger)
            trials = {}
            for mode in self.direction_modes:
                candidates = fit(lawful, self.direction_keys, mode, self.direction_state.get(mode, ()))
                self.direction_state[mode] = [theta.tolist() for theta, _ in candidates]
                self.direction_hypotheses[mode] = hypotheses(candidates, self.direction_keys, current)
                trials[mode] = {"loss": [loss for _, loss in candidates],
                                "center": self.direction_hypotheses[mode].tolist()}
            updates = len(self.direction_modes) * RESTARTS * (ITERATIONS + 1)
            self.direction_work += updates * len(lawful)
            loc = self.learner
            origin = np.einsum("p,pd->d", loc.weights(), loc.points).round(9).tolist()
            self.direction_fit.append({"clock": era * PERIOD, "key": list(current), "connected": connected,
                                       "ledger": sha256(self.direction_ledger).hexdigest(), "count": len(lawful),
                                       "origin": origin, "trials": trials, "gradient_calls": updates})
        self.direction_keys.append(current)

    def buy(self, clock):
        option, result = super().buy(clock)
        card = self.world["offer"][str(clock)][option]
        self.direction_ledger.extend(encode(card, result, 2))
        return option, result

    def remember(self):
        # Serialized numeric storage, including the in-flight public cards.
        modes = sum(len(theta) for fits in self.direction_state.values() for theta in fits)
        temporary = sum(values.nbytes for values in self.direction_hypotheses.values())
        queue = sum(len(blob) for blob in self.direction_queue.values())
        size = len(self.direction_ledger) + queue + modes * 8 + temporary + 2 * len(self.direction_keys)
        self.direction_max = max(size, self.direction_max)

    def step(self, clock):
        sent = self.direction_queue.pop(clock, None)
        if sent is not None:
            observed = self.pending[clock]
            assert type(observed) is bool
            sent[2] = int(observed)
            self.direction_ledger.extend(sent)
        super().step(clock)
        card = self.world["tasks"][clock]
        if card["date"] >= 0:
            self.direction_queue[clock + DELAY] = bytearray(encode(card, self.rows[-1][1], 0))
        self.remember()

    def release(self, clock, panel):
        super().release(clock, panel)
        self.direction_hypotheses = {}

    def prediction(self, card, closed=False):
        answer, route = super().prediction(card, closed)
        clock = self.clock
        if (closed or card["date"] != self.epoch or clock % PERIOD >= LAST_INTERVENTION
                or not self.direction_hypotheses):
            return answer, route
        base_law = self.base_vote_law(card)
        arrival = [record for record in unpack_ledger(self.direction_ledger) if record.era == self.epoch]
        law = {}
        for name, centers in self.direction_hypotheses.items():
            points, initial = expanded(centers)
            weights = condition(points, initial, arrival)
            law[name] = None if weights is None else probabilities(points, weights, card).tolist()
        choice = answer
        if self.direction_arm != SHADOW:
            mode = USED[self.direction_arm]
            mixing = FIXED_MIX if self.direction_arm == FIXED else self.recipe["direction_fit"]["mix"][mode]
            choice = vote(base_law, law[mode], mixing[category(clock)], answer)
        self.direction_votes.append({"clock": clock, "reference": answer, "law": base_law.tolist(),
                                     "transfer": law, "arrived": len(arrival), "answer": choice})
        if choice != answer:
            if self.certificates:
                assert self.opinions[-1]["clock"] == clock
                self.opinions[-1]["submitted"] = choice
            else:
                assert self.opening_votes[-1]["clock"] == clock
                self.opening_votes[-1]["chosen"] = choice
            route = "mixed-active" if self.certificates else "inference"
        return choice, route

    def base_vote_law(self, card):
        item = example(card)
        if not self.certificates:
            return baseline_vote(self.learner.points, self.learner.weights(), item).round(10)
        p = self.opinions[-1]
        assert p["clock"] == self.clock
        bank, numeric = np.asarray(p["laws"])
        return (bank * (1. - p["live_weight"]) + numeric * p["live_weight"]).round(10)

    def checkpoint(self):
        assert not self.direction_hypotheses
        return super().checkpoint() | {
            "direction_arm": self.direction_arm, "direction_keys": [list(pair) for pair in self.direction_keys],
            "direction_ledger": self.direction_ledger.hex(),
            "direction_queue": {str(key): sent.hex() for key, sent in self.direction_queue.items()},
            "direction_state": self.direction_state, "direction_max": self.direction_max,
            "direction_work": self.direction_work,
        }

    def restore(self, state):
        assert state["direction_arm"] == self.direction_arm
        self.direction_keys = [tuple(pair) for pair in state["direction_keys"]]
        self.direction_ledger = bytearray.fromhex(state["direction_ledger"])
        self.direction_queue = {int(key): bytearray.fromhex(sent) for key, sent in state["direction_queue"].items()}
        self.direction_state = state["direction_state"]
        self.direction_max = state["direction_max"]
        self.direction_work = state["direction_work"]
        super().restore(state)


def simulate(cfg, draw, seed, arm, invoke=None):
    def make():
        return Driver(seed, arm, *binding(draw, seed), cfg, invoke)

    fresh = make()
    for clock in range(MID):
        fresh.step(clock)
    live, midpoint = switch_session(fresh, make)
    for clock in range(MID, STEPS):
        live.step(clock)
    raw = {name: getattr(fresh, name) + getattr(live, name)
           for name in (*TAPES, "direction_fit", "direction_votes")}
    return raw | {"mid": midpoint, "terminal": live.checkpoint(), "milestones": live.milestones,
                  "closed": [live.panel(era, closed=True) for era in range(EPOCHS)], "matches": [], "menus": []}


def scenarios(args):
    method, _, cfg = earlier_inputs(args.early_contest, args)
    result = read(args.early_contest / "audit.json")
    assert method["stage"] == "program" and result["input"] == sha(args.early_contest / "input.json")
    prefix = {"early_input": result["input"], "early_score": sha(args.early_contest / "audit.json"),
              "early_fit": sha(args.early_contest / "fit.json")}
    return prefix, cfg


def registered(stage):
    return {"name": NAME, "stage": stage, "range": list(RANGES[stage]), "count": COUNTS[stage],
            "steps": STEPS, "periods": EPOCHS, "mid": MID, "bootstrap": BOOTSTRAP, "grid": list(GRID),
            "arms": [SHADOW] if stage == "development" else list(PROGRAM),
            "files": {name: sha(Path(name)) for name in FILES}}


def inputs(args):
    root = args.root
    source, cfg = scenarios(args)
    method, draw, identity = (read(root / name) for name in ("method.json", "draw.json", "input.json"))
    stage = method["stage"]
    for key, value in (registered(stage) | source).items():
        assert method[key] == value, key
    names = ("method.json", "draw.json")
    if stage == "program":
        names += ("fit.json",)
        cfg["direction_fit"] = read(root / "fit.json")
    assert identity == {key: sha(root / key) for key in names}
    keys = draw["seeds"]
    assert len(keys) == len(set(keys)) == COUNTS[stage] and all(key in range(*RANGES[stage]) for key in keys)
    assert len(draw["nonce"]) == 48 and draw["errors"] == {str(s): 16 * (i % 3) for i, s in enumerate(keys)}
    return method, draw, cfg


def prepare(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    src, _ = scenarios(args)
    stage, root = args.stage, args.root
    meta = registered(stage) | src | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    names = ("method.json", "draw.json")
    if stage == "program":
        source = args.development
        tag = sha(source / "input.json")
        fit_tag = sha(source / "fit.json")
        cap_tag = sha(source / "capture.json")
        checked = read(source / "verified-fit.json")
        assert checked == {"input": tag, "fit": fit_tag, "capture": cap_tag}
        meta |= {"development": tag, "development_run": cap_tag}
        names += ("fit.json",)
    root.mkdir()
    if stage == "program":
        durable(root / "fit.json", read(source / "fit.json"))
    durable(root / "method.json", meta)
    keys = draw_history_keys(RANGES[stage], COUNTS[stage])
    durable(root / "draw.json", {"seeds": keys, "nonce": token_hex(24),
                                 "errors": {str(s): 16 * (i % 3) for i, s in enumerate(keys)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {key: sha(root / key) for key in names})
    print(f"Registered {stage}", sha(root / "input.json"), flush=True)


def artifact(root, seed, arm):
    return root / f"history-{seed}-{arm}.json.gz"


def run_history(root, seed, arms, cfg, draw):
    start = monotonic()
    items = {}
    for arm in arms:
        path = artifact(root, seed, arm)
        assert not path.exists()
        if arm in (*ARMS, SHADOW):
            raw = simulate(cfg, draw, seed, arm)
        else:
            raw = earlier_trace(cfg, draw, seed, arm)
        save_gzip(path, raw)
        items[arm] = sha(path)
    print("Captured", seed, len(arms), round(monotonic() - start, 2), flush=True)
    return {"seed": seed, "archives": items}


def capture(args):
    meta, draw, cfg = inputs(args)
    assert not (args.root / "capture.json").exists()
    begin = monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        keys, arms = draw["seeds"], meta["arms"]
        histories = list(pool.map(run_history, [args.root] * len(keys), keys, [arms] * len(keys),
                                  [cfg] * len(keys), [draw] * len(keys)))
    durable(args.root / "capture.json", {"input": sha(args.root / "input.json"), "histories": histories,
                                         "wall_seconds": round(monotonic() - begin, 6)})


def records(args):
    method, draw, cfg = inputs(args)
    captured = read(args.root / "capture.json")
    assert captured["input"] == sha(args.root / "input.json")
    assert [c["seed"] for c in captured["histories"]] == draw["seeds"]
    for item in captured["histories"]:
        seed = item["seed"]
        assert set(item["archives"]) == set(method["arms"])
        result = {}
        for arm, tag in item["archives"].items():
            path = artifact(args.root, seed, arm)
            assert sha(path) == tag
            result[arm] = load_gzip(path)
        yield seed, result


def arguments(parser):
    shared_arguments(parser)
    parser.add_argument("--early-contest", type=Path, required=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("stage", choices=tuple(RANGES))
    args = p.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
