"""Replay six controlled opening priors on the original physical evidence."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, example, stamp
from scripts.autonomy_composed_receipt_model import MIXED, ReceiptLearner
from scripts.autonomy_composed_refresh_schedule import MASS, support
from scripts.autonomy_contract_prior_ablation import MODES, REFERENCE, describe, features, fresh_scope, intervene
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_hidden_rank_bank import MID, binding
from scripts.run_autonomy_physical_reserved_write import ARMS, Driver, inputs
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_physical_late_receipts import Trace
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import posterior_for


NAMES = ("physical", *(f"{mode}:{width}" for mode in MODES for width in ("full", "24")))
BOOTSTRAP = 658614401
COHORT = "contract-opening-prior-factorial"


class Shadow(Driver):
    def __init__(self, *args):
        super().__init__(*args)
        self.variants = {}
        self.compact = {}
        self.rows_for_audit = []
        self.openings = []
        self.reference_checks = 0

    def start(self, era, card):
        super().start(era, card)
        self.variants = {}
        self.compact = {}
        if not fresh_scope(self.learner):
            return
        initial = self.learner.save()
        descriptions = {}
        for mode in MODES:
            copy = ReceiptLearner(self.seed, self.recipe["price"], MIXED)
            copy.restore(initial)
            intervene(copy, mode)
            descriptions[mode] = describe(copy)
            self.variants[mode] = copy
        assert self.variants[REFERENCE].save() == initial
        assert all(descriptions[g + "-carry"]["points"] == descriptions[g + "-reset"]["points"]
                   for g in ("selector", "shared", "base"))
        self.openings.append([era, features(self.learner), descriptions])

    def step(self, clock):
        self.clock = clock
        bit = self.pending.get(clock)
        if bit is not None:
            for mode, worker in self.variants.items():
                source = clock - DELAY
                item, answer = worker.pending[source]
                if item is not None and item[0] == worker.epoch and clock // PERIOD == worker.epoch:
                    if mode in self.compact:
                        points, mass = self.compact[mode]
                        earlier = self.world["tasks"][source]
                        rate = float(worker.rates @ worker.prior)
                        self.compact[mode] = (points, posterior_for(earlier, points, answer, bit, mass, rate, 1.)[0])
                worker.observe(source, bit)
        super().step(clock)
        card = self.world["tasks"][clock]
        for worker in self.variants.values():
            worker.store(clock, example(card) if card["date"] >= 0 else None, self.rows[-1][1])
        if clock % PERIOD == PERIOD - 1:
            self.variants.clear()
            self.compact.clear()

    def train(self, clock, evidence, points, **detail):
        if self.variants:
            if evidence == "certificate":
                card = self.world["offer"][str(clock)][detail["paid"]]
                for worker in self.variants.values():
                    worker.certify_raw(example(card), detail["verdict"])
            np.testing.assert_array_equal(self.variants[REFERENCE].points, self.learner.points)
            np.testing.assert_array_equal(self.variants[REFERENCE].weights(), self.learner.weights())
            for mode, worker in self.variants.items():
                self.compact[mode] = (support(worker), MASS.copy())
        super().train(clock, evidence, points, **detail)

    def prediction(self, card, closed=False):
        actual, route = super().prediction(card, closed)
        if self.variants and card["date"] == self.epoch:
            q = example(card)
            predictions = [actual]
            for mode, worker in self.variants.items():
                full = worker.predict(q)
                compact = self.compact.get(mode)
                short = full if compact is None else int(score_set(*compact, q[3], q[-1], q[4]))
                if mode == REFERENCE:
                    assert full == self.learner.predict(q)
                    self.reference_checks += 1
                predictions.extend((full, short))
            self.rows_for_audit.append([self.clock, predictions])
        return actual, route


def measure(root, cfg, draw, capture, seed):
    fixture = binding(draw, seed)
    world, truth, faults = fixture
    arms = {}
    for policy in ARMS:
        prior = None
        tracks, opening, entire = [], [], []
        count = 0
        for part in (0, 1):
            path = root / f"run-{seed}-{policy}-{part}.json.gz"
            assert sha(path) == capture["records"][path.name]
            archived = load_gzip(path)
            trace = Trace(archived)
            driver = Shadow(seed, policy, *fixture, cfg, trace)
            if part:
                driver.restore(prior["state"])
                assert driver.call("restore", name=f"{seed}-{policy}-{MID}") == driver.slots
                assert driver.call("audit") == prior["audit"]
            else:
                assert driver.call("reset") is True
            for t in range(part * MID, (part + 1) * MID):
                driver.step(t)
            assert driver.rows == archived["rows"] and driver.events == archived["events"]
            assert driver.actions == archived["actions"] and driver.allocations == archived["allocations"]
            assert driver.checkpoint() == archived["state"] and driver.call("audit") == archived["audit"]
            assert driver.call("save", name=f"{seed}-{policy}-{(part + 1) * MID}") == archived["weights"]
            trace.complete()
            for t, guesses in driver.rows_for_audit:
                row = archived["rows"][t - part * MID]
                assert guesses[:2] == [row[1], row[-1]]
                tracks.append([t, row[2], guesses])
            entire.extend(archived["rows"])
            opening.extend(driver.openings)
            count += driver.reference_checks
            prior = archived
        tally(entire, world, truth, faults)
        assert count == len(tracks) and [era for era, _, _ in opening] == list(range(15))
        arms[policy] = {"rows": tracks, "opens": opening, "anchor_checks": count}
    print("Original physical path reproduced for all opening interventions", seed, flush=True)
    return {"seed": seed, "error_count": len(faults), "cohort": COHORT, "arms": arms}


def groups(rows):
    pre, one, two = [], [], []
    for t, truth, guesses in rows:
        offset = t % PERIOD
        subset = pre if offset < CLOCK[0] else one if offset < CLOCK[1] else two
        subset.append((truth, guesses))
    return {"pre": pre, "one": one, "two": two, "all": pre + one + two}


def summarize(root, draw, histories, out):
    assert [h["seed"] for h in histories] == draw["seeds"]
    bootstrap = samples_by_history(histories, BOOTSTRAP)
    result = {}
    for arm in ARMS:
        selected = [groups(h["arms"][arm]["rows"]) for h in histories]
        recorded = {}
        for scope in ("pre", "one", "two", "all"):
            observed = [entry[scope] for entry in selected]
            sizes = np.asarray([len(region) for region in observed])
            values = np.asarray([[sum(guess[i] == truth for truth, guess in region)
                                  for i in range(len(NAMES))] for region in observed])
            denominator = int(sizes.sum())

            def paired(delta):
                return ci(100. * delta[bootstrap].sum(axis=1) / sizes[bootstrap].sum(axis=1),
                          100. * delta.sum() / denominator)

            reference_full = values[:, NAMES.index(REFERENCE + ":full")]
            reference_24 = values[:, NAMES.index(REFERENCE + ":24")]
            checks = {}
            for i, name in enumerate(NAMES):
                ref = reference_full if name.endswith(":full") else reference_24
                checks[name] = {"first": [int(values[:, i].sum()), denominator],
                                "vs_factorial_reference": paired(values[:, i] - ref)}
            contrasts = {}
            for width in ("full", "24"):
                def score(name):
                    return values[:, NAMES.index(f"{name}:{width}")]

                selector_vs_shared = score("selector-carry") - score("shared-carry")
                shared_vs_base = score("shared-carry") - score("base-carry")
                for key, delta in (("selector-given-shared", selector_vs_shared),
                                   ("shared-given-base", shared_vs_base),
                                   ("noise-given-selector", score("selector-carry") - score("selector-reset")),
                                   ("noise-given-base", score("base-carry") - score("base-reset"))):
                    contrasts[key + ":" + width] = paired(delta)
            recorded[scope] = {"scores": checks, "contrasts": contrasts}
        result[arm] = recorded
        print(arm, {phase: {k: x["first"][0] for k, x in table["scores"].items()}
                    for phase, table in recorded.items()}, flush=True)
    durable(out, {"input": sha(root / "input.json"), "physical_audit": sha(root / "audit.json"),
                  "stages": result, "histories": histories})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recorded", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    cfg, draw = inputs(a.root)
    assert read(a.root / "audit.json")["input"] == sha(a.root / "input.json")
    if a.recorded is None:
        capture = read(a.root / "capture.json")
        seeds = draw["seeds"]
        n = len(seeds)
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            results = list(pool.map(measure, [a.root] * n, [cfg] * n, [draw] * n, [capture] * n, seeds))
    else:
        saved = read(a.recorded)
        assert saved["input"] == sha(a.root / "input.json")
        assert saved["physical_audit"] == sha(a.root / "audit.json")
        results = saved["histories"]
    summarize(a.root, draw, results, a.out)
