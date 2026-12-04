"""Estimate strict historical direction laws and test them in matched long streams."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_rank import EPOCHS, PERIOD, decode
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import CALIBRATED, TARGETED
from scripts.autonomy_hard_count_direction import (
    HORIZON, LAW_NAMES, from_table, hard_posterior, label_law, lawful_groups, search, support,
)
from scripts.autonomy_prepulse_direction import (
    MIN_HISTORY, condition, coverage, expanded, fit, hypotheses, probabilities, unpack_ledger,
)
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_early_contest import CONTROLS, TAPES, trace as frozen_trace
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_prepulse_direction import (
    FILES as ANCESTORS, LAST_INTERVENTION, MID, PRIMARY as SMOOTHER, SHADOW as OLD_SHADOW, Driver as LedgerDriver,
    Reference, arguments as parent_arguments, binding, category, inputs as parent_inputs, simulate as smooth_trace, vote,
)
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "hard-ranking-shared-count-direction-v1"
PRIMARY = "hard-count-learned"
FIXED = "hard-count-fixed"
IID_ARM = "hard-iid-fixed"
SHADOW = "hard-count-development"
AUGMENTED = (PRIMARY, FIXED, IID_ARM)
BUDGETED = (TARGETED, CALIBRATED, SMOOTHER, "conditional-margin", "calibrated-confidence", "line-vote", *CONTROLS)
ARMS = (*AUGMENTED, *BUDGETED)
GRID = (0., .20, .40, .65, .90)
FIXED_MIX = (.40, .40)
RANGES = {"development": (4_077_000_000, 4_078_000_000), "program": (4_078_000_000, 4_079_000_000)}
SIZE = {"development": 12, "program": 24}
FILES = ("docs/autonomy-hard-count-direction.md", "scripts/autonomy_hard_count_direction.cpp",
         "scripts/autonomy_hard_count_direction.py", "scripts/run_autonomy_hard_count_direction.py",
         "scripts/verify_autonomy_hard_count_direction.py", *ANCESTORS)
RECORDS = ("constraint_states", "constraint_votes")
BOOTSTRAP = 742254281


class Driver(LedgerDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg):
        super().__init__(seed, OLD_SHADOW, world, truth, faults, cfg)
        self.constraint_arm = arm
        self.constraint_states, self.constraint_votes = [], []
        self.warm = []
        self.active_constraint = None
        self.added_archive = 0
        self.search_bound = 0

    def start(self, era, card):
        Reference.start(self, era, card)
        key = decode(card["selectors"])
        supported, linked = coverage(self.direction_keys, key)
        if era >= MIN_HISTORY and supported and key not in self.direction_keys:
            snapshots = unpack_ledger(self.direction_ledger)
            modes = fit(snapshots, self.direction_keys, "marginal", self.direction_state.get("marginal", ()))
            smooth = [point.tolist() for point, _ in modes]
            self.direction_state["marginal"] = smooth
            groups, states, minimum, work, near = search(self.recipe["hard_library"], self.direction_keys,
                                                         self.direction_ledger, key, smooth, self.warm)
            self.warm = [near, *states[:1].tolist()]
            tensor, iid, n, check = support(groups, self.direction_keys, states)
            assert minimum == check.tolist()
            prior = hypotheses(modes, self.direction_keys, key)
            if linked:
                self.active_constraint = states, tensor, iid, n, prior
            self.added_archive = max(self.added_archive, sum(len(x) for x in self.warm))
            self.search_bound = max(self.search_bound, states.nbytes + tensor.nbytes + iid.nbytes + prior.nbytes)
            self.constraint_states.append({"clock": era * PERIOD, "pair": list(key), "linked": linked,
                                           "ledger": sha256(self.direction_ledger).hexdigest(), "arrived": n,
                                           "solutions": states.tolist(), "minima": minimum, "warm": self.warm,
                                           "smooth": prior.tolist(), "work": work})
        self.direction_keys.append(key)

    def release(self, clock, panel):
        super().release(clock, panel)
        self.active_constraint = None

    def prediction(self, card, closed=False):
        base, route = Reference.prediction(self, card, closed)
        clock = self.clock
        if (closed or card["date"] != self.epoch or clock % PERIOD >= LAST_INTERVENTION
                or self.active_constraint is None):
            return base, route
        states, tensor, iid, n, smooth = self.active_constraint
        current = lawful_groups(self.direction_ledger, self.epoch + 1)[-1]
        points, weight = hard_posterior(states, self.direction_keys[-1], tensor, iid, n, current)
        public = from_table(card["table"])
        laws = {name: label_law(points, weight[name], public) for name in LAW_NAMES}
        nonzero = {name: [int((value.sum(axis=1) > 0.).sum()), int((value > 0.).sum())]
                   for name, value in weight.items()}
        if self.constraint_arm == SHADOW:
            shots, initial = expanded(smooth)
            recent = [o for o in unpack_ledger(self.direction_ledger) if o.era == self.epoch]
            w = condition(shots, initial, recent)
            laws["smooth"] = None if w is None else probabilities(shots, w, card).tolist()
            answer = base
        else:
            mode = "iid" if self.constraint_arm == IID_ARM else "count"
            strength = self.recipe["hard_fit"]["mix"] if self.constraint_arm == PRIMARY else FIXED_MIX
            answer = vote(self.base_vote_law(card), laws[mode], strength[category(clock)], base)
        self.constraint_votes.append({"clock": clock, "base": base, "choice": answer,
                                      "reference": self.base_vote_law(card).tolist(), "laws": laws,
                                      "current": len(current[0]), "alive": nonzero})
        if answer != base:
            if self.certificates:
                assert self.opinions[-1]["clock"] == clock
                self.opinions[-1]["submitted"] = answer
            else:
                assert self.opening_votes[-1]["clock"] == clock
                self.opening_votes[-1]["chosen"] = answer
            return answer, "mixed-active" if self.certificates else "inference"
        return answer, route

    def checkpoint(self):
        assert self.active_constraint is None
        return super().checkpoint() | {"hard_arm": self.constraint_arm, "hard_warm": self.warm,
                                       "hard_archive": self.added_archive, "hard_search_bound": self.search_bound}

    def restore(self, state):
        assert state["hard_arm"] == self.constraint_arm
        self.warm = state["hard_warm"]
        self.added_archive = state["hard_archive"]
        self.search_bound = state["hard_search_bound"]
        super().restore(state)


def simulate(cfg, draw, seed, arm):
    def runner():
        return Driver(seed, arm, *binding(draw, seed), cfg)

    early = runner()
    for clock in range(MID):
        early.step(clock)
    late, midpoint = switch_session(early, runner)
    for clock in range(MID, HORIZON):
        late.step(clock)
    data = {name: getattr(early, name) + getattr(late, name) for name in (*TAPES, *RECORDS)}
    return data | {"mid": midpoint, "terminal": late.checkpoint(), "milestones": late.milestones,
                   "closed": [late.panel(e, closed=True) for e in range(EPOCHS)]}


def trace(cfg, draw, seed, arm):
    if arm in (*AUGMENTED, SHADOW):
        return simulate(cfg, draw, seed, arm)
    if arm == SMOOTHER:
        return smooth_trace(cfg, draw, seed, arm)
    return frozen_trace(cfg, draw, seed, arm)


def registration(stage):
    return {"label": NAME, "stage": stage, "range": list(RANGES[stage]), "count": SIZE[stage],
            "tasks": HORIZON, "periods": EPOCHS, "mid": MID, "bootstrap": BOOTSTRAP, "grid": list(GRID),
            "arms": [SHADOW] if stage == "development" else list(ARMS),
            "files": {path: sha(Path(path)) for path in FILES}}


def parent(args):
    # The preceding phase verifies its own hashes and supplies the frozen comparator fits.
    from copy import copy
    option = copy(args)
    option.root = args.prepulse
    method, _, cfg = parent_inputs(option)
    assert method["stage"] == "program"
    key = sha(args.prepulse / "input.json")
    result = read(args.prepulse / "program.json")
    assert result["input"] == key
    anchor = {"prepulse_input": key, "prepulse_result": sha(args.prepulse / "program.json")}
    if args.constraint_library is not None:
        cfg["hard_library"] = str(args.constraint_library)
        anchor["search_kernel"] = sha(args.constraint_library)
    return anchor, cfg


def inputs(args):
    identity, cfg = parent(args)
    root = args.root
    method, draw, tags = (read(root / name) for name in ("method.json", "draw.json", "input.json"))
    stage = method["stage"]
    for name, value in (registration(stage) | identity).items():
        assert method[name] == value, name
    names = ("method.json", "draw.json")
    if stage == "program":
        names += ("fit.json",)
        cfg["hard_fit"] = read(root / "fit.json")
    assert tags == {name: sha(root/name) for name in names}
    keys = draw["seeds"]
    assert len(keys) == len(set(keys)) == SIZE[stage] and all(key in range(*RANGES[stage]) for key in keys)
    assert len(draw["nonce"]) == 48 and draw["errors"] == {str(s): 16*(i % 3) for i, s in enumerate(keys)}
    return method, draw, cfg


def prepare(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    identity, _ = parent(args)
    stage, root = args.stage, args.root
    assert args.constraint_library is not None
    metadata = registration(stage) | identity | {"git": check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    names = ["method.json", "draw.json"]
    if stage == "program":
        source = args.development
        tags = {"input": sha(source/"input.json"), "capture": sha(source/"capture.json"), "fit": sha(source/"fit.json")}
        assert tags == read(source/"verified-fit.json")
        metadata |= {"development": tags["input"], "dev_capture": tags["capture"]}
        names.append("fit.json")
    root.mkdir()
    if stage == "program":
        durable(root/"fit.json", read(source/"fit.json"))
    durable(root/"method.json", metadata)
    keys = draw_history_keys(RANGES[stage], SIZE[stage])
    durable(root/"draw.json", {"seeds": keys, "nonce": token_hex(24), "errors": {str(s):16*(i % 3) for i,s in enumerate(keys)}})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json", {k: sha(root/k) for k in names})
    print("Registered strict evidence", stage, sha(root/"input.json"), flush=True)


def artifact(root, seed):
    return root / f"history-{seed}.json.gz"


def capture_history(root, cfg, draw, seed, roster):
    began = monotonic()
    path = artifact(root, seed)
    assert not path.exists()
    raw = {arm: trace(cfg, draw, seed, arm) for arm in roster}
    save_gzip(path, raw)
    print("Captured strict evidence", seed, len(roster), round(monotonic()-began, 2), flush=True)
    return {"seed": seed, "file": sha(path)}


def capture(args):
    root = args.root
    method, draw, cfg = inputs(args)
    assert not (root/"capture.json").exists()
    began = monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        n = len(draw["seeds"])
        output = list(pool.map(capture_history, [root]*n, [cfg]*n, [draw]*n, draw["seeds"], [method["arms"]]*n))
    durable(root/"capture.json", {"input": sha(root/"input.json"), "histories": output,
                                  "seconds": round(monotonic()-began, 6)})


def arguments(parser):
    parent_arguments(parser)
    parser.add_argument("--prepulse", type=Path, required=True)
    parser.add_argument("--constraint-library", type=Path)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("command", choices=("prepare", "capture"))
    p.add_argument("stage", choices=RANGES)
    args = p.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
