"""Transfer the development-fitted early certificate ranker to whole legal histories."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_feasible import FeasibleLearner, FeasibleStream
from scripts.autonomy_composed_rank import make_world, stamp
from scripts.probe_autonomy_composed_feasible_menu import feature_matrix, train
from scripts.run_autonomy_composed_calibrated import track
from scripts.run_autonomy_composed_posterior_qwen import calls, committed
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_composed_acquisition import compare_feedback, resign
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


class Ranked(FeasibleLearner):
    def __init__(self, seed, method, recipe, hold):
        super().__init__(seed, "active-paid", method["price"], method["target_weight"])
        self.rank_coefficients = np.asarray(recipe["weight"])
        self.stop = recipe["stop"] if hold else None

    def buy(self, cards, t):
        selected = super().buy(cards, t)
        before, later, law, current, projected = self.last_forecast
        if t % PERIOD == CLOCK[0]:
            preference = np.round(feature_matrix(before, later, law) @ self.rank_coefficients, 9)
            chosen = int(preference.argmax())
            self.stats["rank_changes"] += int(chosen != selected)
            return chosen
        if self.stop is not None and projected >= self.stop[0] and later[selected] <= self.stop[1]:
            self.stats["learned_stop"] += 1
            return -1
        return selected


def fit_previous(menu):
    cases = [c for story in menu["examples"] if story["cohort"] == "previous" for c in story["cases"]]
    early = [c for c in cases if c["clock"] % PERIOD == CLOCK[0]]
    late = [c for c in cases if c["clock"] % PERIOD == CLOCK[1]]
    coeff = np.round(train(early), 9)
    control = [int(np.argmax(row["public_value"])) + 1 for row in late]
    table = []
    for confidence in (.62, .68, .74, .80, .86, 1.01):
        for benefit in (.008, .014, .025, .040, .060):
            choose = [0 if (row["base"][1] >= confidence and max(row["public_value"]) <= benefit)
                      else idx for row, idx in zip(late, control, strict=True)]
            branches = [(r["results"][a], r["results"][b])
                        for r, a, b in zip(late, choose, control, strict=True)]
            delta = sum(a["counts"][0] - b["counts"][0] for a, b in branches)
            attain = sum(int(a["attainment"] is not None) - int(b["attainment"] is not None)
                         for a, b in branches)
            common = [(a["attainment"][1], b["attainment"][1]) for a, b in branches
                      if a["attainment"] is not None and b["attainment"] is not None]
            fees = sum(b - a for a, b in common)
            table.append({"cutoff": [confidence, benefit], "skips": choose.count(0), "first_delta": delta,
                          "attainment_delta": attain, "feedback_saved": fees})
    passed = [x for x in table if x["first_delta"] >= -1 and x["attainment_delta"] >= -1]
    selected = max(passed, key=lambda a: (a["feedback_saved"], a["skips"],
                                           a["first_delta"], a["attainment_delta"]))
    return {"weight": coeff.tolist(), "stop": selected["cutoff"], "previous_windows": [len(early), len(late)],
            "selected": selected, "stopping_grid": table}


def full(root, menu):
    method, seal = committed(root)
    stage = read(menu)
    training = {row["seed"] for row in stage["examples"] if row["cohort"] == "previous"}
    assert len(training) == 6 and not training.intersection(method["seeds"])
    recipe = fit_previous(stage)
    examined = []
    ledger = []
    for seed in method["seeds"]:
        world, truth = make_world(seed, seal, method["errors"][str(seed)])
        raw = calls(root, seed, PART) | calls(root, seed, STEPS)
        tapes = [read(root / f"{seed}-{label}.json")["arms"] for label in ("first", "last")]
        row = {"seed": seed, "arms": {arm: tapes[1][arm] for arm in ("exact-fixed", "exact-random",
                                                                   "exact-paid", "exact-active")}}
        traces = {}
        for arm, hold in (("ranked-paid", False), ("ranked-stop", True)):
            def new():
                result = FeasibleStream(seed, "exact-paid", world, truth, method["price"],
                                        method["target_weight"], raw)
                result.actor = Ranked(seed, method, recipe, hold)
                return result

            first = new()
            track(first, PART)
            mid = first.snapshot()
            engine = new()
            engine.restore(mid)
            assert engine.snapshot() == mid
            track(engine, STEPS)
            result = engine.finish()
            result["records"] = first.records + result["records"]
            resign(world, truth, result)
            row["arms"][arm] = result
            traces[arm] = {"restore": stamp(mid), "records": result["records"],
                           "attainment": result["attainment"], "cost": result["cost"],
                           "uncompressed": result["uncompressed"], "closed": result["final"],
                           "erased": result["erased"]}
        examined.append(row)
        ledger.append({"seed": seed, "arms": traces})
        print("Full held-cohort ranker replay", seed, flush=True)
    n = len(examined)
    rng = np.random.default_rng(44053377)
    draw = np.hstack([rng.choice(np.arange(i, n, 3), size=(20000, n // 3)) for i in range(3)])
    counts = {a: np.asarray([v["arms"][a]["scores"]["first"] for v in examined])
              for a in examined[0]["arms"]}
    controls = ("exact-fixed", "exact-random", "exact-paid", "exact-active")
    comparator = max(controls, key=lambda a: counts[a].sum())
    results = {}
    for arm in ("ranked-paid", "ranked-stop"):
        best = np.maximum.reduce([counts[a][draw].sum(axis=1) for a in controls])
        diff = counts[arm][draw].sum(axis=1) - best
        rows = [row["arms"][arm] for row in examined]
        results[arm] = {"control": comparator, "first": int(counts[arm].sum()),
                        "effect": ci(100 * diff / (n * STEPS),
                                     100 * (counts[arm] - counts[comparator]).sum() / (n * STEPS)),
                        "exact_paid_reference": compare_feedback(examined, arm, "exact-paid"),
                        "same_target": compare_feedback(examined, arm, comparator),
                        "paid": sum(r["cost"]["paid"] for r in rows),
                        "changed_first_certificate": sum(r["cost"]["rank_changes"] for r in rows),
                        "parameter_paired": [sum(sum(r[k]) for r in rows) for k in ("final", "erased")],
                        "old_paired": [sum(sum(r[k][:-1]) for r in rows) for k in ("uncompressed", "final")]}
    return {"menu_sha": sha(menu), "training": sorted(training), "evaluation": method["seeds"],
            "context": "post-main fixed recipe, transferred to a held seed cohort using archived GPU readouts",
            "recipe": recipe, "scores": {k: int(v.sum()) for k, v in counts.items()},
            "results": results, "ledger": ledger}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("menu", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report = full(args.root, args.menu)
    store(args.out, report)
    print(report["recipe"]["selected"], report["results"], flush=True)
