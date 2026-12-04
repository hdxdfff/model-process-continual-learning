"""Freeze legal certificate forecasts, then fork actual receipt and readout paths."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import PROXIES, choices, information
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_weight_refresh import WeightDriver
from scripts.run_autonomy_hidden_rank_bank import STEPS, binding
from scripts.verify_autonomy_verified_value_replay import read, sha


STUDY = "four-card-fast-weight-factorial-development-v1"
HISTORIES = 12
RANGE = (3_983_000_000, 3_984_000_000)
CARDS = 4
MODES = ("quantile-fast", "quantile")
FEATURES = ("passage_cost", "passage_accuracy", "immediate_gain", "outcome_entropy",
            "held_prediction_gain", "held_prediction_disagreement", "dominant_probability",
            "least_probability_supported", "positive_support", "distinct_outcomes",
            "weighted_row_separation", "supported_fraction")
SOURCES = ("scripts/run_autonomy_weight_receipt_forks.py",
           "scripts/run_autonomy_composed_weight_refresh.py",
           "scripts/autonomy_composed_receipt_model.py",
           "scripts/autonomy_composed_passage.py",
           "scripts/autonomy_composed_rank.py",
           "docs/autonomy-weight-receipt-forks.md")


def seal(root, parent):
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES], text=True).strip()
    root.mkdir()
    cfg = {"name": STUDY, "source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "files": {p: sha(Path(p)) for p in SOURCES}, "previous": sha(parent / "input.json"),
           "price": read(parent / "method.json")["price"], "phases": EPOCHS, "tasks": STEPS,
           "offsets": list(CLOCK), "features": list(FEATURES), "modes": list(MODES),
           "stratified_phases": 8, "bootstrap": 1868117259}
    durable(root / "method.json", cfg)
    seeds = draw_history_keys(RANGE, HISTORIES)
    durable(root / "draw.json", {"seeds": seeds, "nonce": token_hex(24),
                                "errors": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json", {p: sha(root / p) for p in ("method.json", "draw.json")})
    print("Sealed receipt and update fork experiment", sha(root / "input.json"), flush=True)


def inputs(root):
    assert all(sha(root / name) == digest for name, digest in read(root / "input.json").items())
    cfg, draw = (read(root / name) for name in ("method.json", "draw.json"))
    assert cfg["name"] == STUDY and cfg["features"] == list(FEATURES)
    assert (cfg["tasks"], cfg["phases"], cfg["offsets"]) == (STEPS, EPOCHS, list(CLOCK))
    assert len(set(draw["seeds"])) == HISTORIES
    assert sorted(draw["errors"].values()) == [16 * k for k in range(3) for _ in range(HISTORIES // 3)]
    assert all(sha(Path(name)) == digest for name, digest in cfg["files"].items())
    return cfg, draw


def selected_phases(seed):
    rng = Random(f"receipt-fork-clock-choice-v1:{seed}")
    return sorted(i for start in range(0, EPOCHS, 5) for i in rng.sample(range(start, start + 5), 2))


def held_prediction_value(mass, probe, menu_labels, seed, clock):
    """Fit the action's answer in one particle half, score it using the other."""
    order = np.random.default_rng([4123, seed, clock]).permutation(len(mass))
    right, left = np.array_split(order, 2)
    gains = np.zeros(len(menu_labels))
    disagreement = np.zeros(len(menu_labels))
    probes = np.arange(probe.shape[1])
    for train, test in ((left, right), (right, left)):
        train_mass, test_mass = (mass[k] / mass[k].sum() for k in (train, test))
        ballots = np.eye(6)[probe[train]].reshape(len(train), -1)
        initial = (train_mass @ ballots).reshape(-1, 6).argmax(axis=-1)
        initial_utility = ((probe[test] == initial) @ np.ones(len(probes)) / len(probes)) @ test_mass
        for card, responses in enumerate(menu_labels):
            by_outcome = responses[train] == np.arange(6)[:, None]
            fitted = ((by_outcome * train_mass) @ ballots).reshape(6, -1, 6)
            answer = np.where(by_outcome.any(axis=1)[:, None], fitted.argmax(axis=-1), initial)
            recovered = answer[responses[test]]
            gains[card] += .5 * (test_mass @ ((probe[test] == recovered).mean(axis=1)) - initial_utility)
            disagreement[card] += .5 * (test_mass @ ((recovered != initial).mean(axis=1)))
    return gains, disagreement


def forecast(actor, menu, clock):
    """The learner and published tables suffice to form all action inputs."""
    passage = first_passage(actor, menu, clock)[1:]
    gain, entropy, _ = information(PROXIES, menu, actor.points, actor.weights())
    mass = actor.weights()
    row, ties, codes = PROXIES
    outputs = np.take_along_axis(codes, choices(actor.points, row, ties), axis=1).T
    fields, offsets = (np.stack([q[i] for q in menu]) for i in (3, 5))
    logits = fields @ actor.points.T - offsets[..., None]
    winner = logits.argmax(axis=1)
    xgain, change = held_prediction_value(mass, outputs, winner, actor.seed, clock)
    law = (winner[:, None, :] == np.arange(6)[None, :, None]) @ mass
    margin = np.sort(logits, axis=1)
    positive = law > 1e-12
    layout = np.column_stack((passage[:, -2], passage[:, -3], gain, entropy, xgain, change,
                              law.max(axis=1), np.where(positive, law, 1.).min(axis=1),
                              positive.sum(axis=1) / 6, (law > .05).sum(axis=1) / 6,
                              (margin[:, -1] - margin[:, -2]) @ mass,
                              (law > .01).sum(axis=1) / 6))
    return int(passage[:, -2].argmin()), np.round(layout, 9), np.round(law, 10)


class ForkDriver(WeightDriver):
    def __init__(self, seed, world, truth, faults, cfg):
        super().__init__(seed, MODES[0], world, truth, faults, cfg)
        self.forced = None

    def buy(self, clock):
        cards = self.world["offer"][str(clock)]
        menu = [example(card) for card in cards]
        if self.forced is None:
            ref = int(first_passage(self.learner, menu, clock)[1:, -2].argmin())
            choice = ref
        else:
            when, ref, choice = self.forced
            assert when == clock
            self.forced = None
        verdict = independent_answer(cards[choice], self.truth)
        self.learner.certify_raw(menu[choice], verdict)
        self.certificates += 1
        self.cost += 1
        self.actions.append([clock, ref, choice, None])
        self.train(clock, "certificate", support(self.learner), paid=choice,
                   verdict=verdict, card=stamp(cards[choice]))
        return choice, verdict


def fork(driver):
    immutable = (driver.world, driver.truth, driver.faults, driver.recipe, driver.grading)
    memo = {id(x): x for x in immutable}
    memo.update({id(x): [] for x in (driver.rows, driver.actions, driver.events, driver.rpcs)})
    memo[id(driver.learner)] = deepcopy(driver.learner)
    return deepcopy(driver, memo)


def support_fingerprint(driver):
    return stamp({"agent": driver.learner.save(), "clock_cost": driver.cost, "active": driver.active,
                  "pending": sorted(driver.pending.items()), "current": driver.coefficients[driver.active],
                  "weights": driver.active_mass.tolist(), "paid": driver.certificates,
                  "windows": sorted(driver.write_windows), "milestone": driver.milestones[driver.epoch]})


def public_view(anchor, clock):
    actor = deepcopy(anchor.learner)
    bit = anchor.pending.get(clock)
    if bit is not None:
        actor.observe(clock - DELAY, bit)
    raw = anchor.world["offer"][str(clock)]
    ref, features, law = forecast(actor, [example(c) for c in raw], clock)
    return {"clock": clock, "reference": ref, "offers": [stamp(c) for c in raw],
            "likelihood": law.tolist(), "features": features.tolist(), "prefix": support_fingerprint(anchor),
            "already_attained": anchor.milestones[anchor.epoch],
            "receipts_before": anchor.cost, "arrived": bit}


def play_prefixes(cfg, draw, seed):
    main = ForkDriver(seed, *binding(draw, seed), cfg)
    selected = selected_phases(seed)
    anchor = {}
    views = []
    for clock in range(STEPS):
        era, offset = divmod(clock, PERIOD)
        if era in selected and offset in CLOCK:
            anchor[clock] = fork(main)
            views.append(public_view(anchor[clock], clock))
        main.step(clock)
    return anchor, {"seed": seed, "phases": selected, "anchors": views}, main


def branch_from(anchor, view, choose, mode):
    selected = fork(anchor)
    clock = view["clock"]
    selected.arm = mode
    selected.forced = (clock, view["reference"], choose)
    for t in range(clock, (clock // PERIOD + 1) * PERIOD):
        selected.step(t)
    return {"mode": mode, "choice": choose, "rows": selected.rows, "actions": selected.actions,
            "events": selected.events, "milestone": selected.milestones[clock // PERIOD],
            "weights_used": selected.weight_updates - anchor.weight_updates}


def play_forks(anchors, views, main):
    log = []
    for view in views["anchors"]:
        clock = view["clock"]
        rows = [branch_from(anchors[clock], view, card, mode) for mode in MODES for card in range(CARDS)]
        ref = rows[view["reference"]]["rows"]
        assert main.rows[clock:clock+len(ref)] == ref
        log.append({"clock": clock, "prefix": view["prefix"], "branches": rows})
    return {"seed": views["seed"], "main": {"rows": main.rows, "actions": main.actions,
            "milestones": main.milestones}, "forks": log}


def capture_one(root, cfg, draw, seed):
    start = monotonic()
    anchors, views, main = play_prefixes(cfg, draw, seed)
    view_path = root / f"forecast-{seed}.json"
    receipt_path = root / f"run-{seed}.json.gz"
    durable(view_path, views)
    result = play_forks(anchors, views, main)
    save_gzip(receipt_path, result)
    return {"seed": seed, "forecast": sha(view_path), "branches": sha(receipt_path),
            "seconds": round(monotonic() - start, 6)}


def capture(root, jobs):
    cfg, draw = inputs(root)
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        output = list(workers.map(capture_one, [root] * HISTORIES, [cfg] * HISTORIES,
                                  [draw] * HISTORIES, draw["seeds"]))
    for row in output:
        print("Paired fork history completed", row, flush=True)
    durable(root / "capture.json", {"jobs": jobs, "history": output})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("root", type=lambda path: Path(path).resolve())
    parser.add_argument("--parent", type=lambda path: Path(path).resolve())
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.command == "prepare":
        seal(args.root, args.parent)
    else:
        capture(args.root, args.jobs)
