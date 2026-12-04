"""Estimate receipt effects through actual future writes and a common paced continuation."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.fit_autonomy_affine_receipt_value import FEATURES, features
from scripts.run_autonomy_affine_contiguous_belief import Contiguous
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.study_autonomy_affine_value_pacing import PacedValue
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

FORKS = tuple(range(3, 20))
FEATURE_NAMES = (*FEATURES, "remaining_fraction", "remaining_uses", "behind_schedule", "retention")
L2 = (1., 10., 40.)
SCALE = 17.


class OneOpening(PacedValue):
    intervention = None

    def select(self, tick):
        if self.intervention is not None and (self.cycle, tick) == self.intervention[:2]:
            return self.intervention[2], "development-intervention"
        return super().select(tick)


def start_controller(recipe, forms, cls=OneOpening):
    return Contiguous(cls(recipe["price"], forms, recipe["gate"], np.asarray(recipe["coefficients"]),
                          *recipe["pacing"]), *recipe["opening_reuse"])


def clone(ctl):
    out = Contiguous(deepcopy(ctl.controller), ctl.mix, ctl.cutoff)
    out.reuses = ctl.reuses
    return out


def lawful_rows(core):
    public = (core.p, core.forms, core.active, core.stored, core.exposure, core.cycle, 0, (0, 1, 2))
    base = features(*public)
    uses = core.quota - core.spent
    phases = 20 - core.cycle
    target = 3 + round((core.cycle - 2) * (core.quota - 3) / SCALE)
    shares = ((phases - 1) / SCALE, uses / (2 * phases), (target - core.spent) / 4.)
    return np.column_stack((base, np.tile(shares, (3, 1)), [core.future(i) for i in range(3)]))


def execute(seed, frames, ctl, store=None, phase=0, queue=None, capture=None):
    return run_history(seed, DEV, ctl.method, ctl.fee, ctl.carry, ctl.quota, frames, ctl, store,
                       from_cycle=phase, delayed=queue, capture=capture)


def examine(request):
    seed, cfg = request
    frames = fixture_forms(seed, DEV)
    roots = {}

    def capture(phase, ctl, store, queue):
        if phase in FORKS and 0 < ctl.quota - ctl.spent < 2 * (20 - phase):
            assert phase * 25 not in queue
            roots[phase] = clone(ctl), deepcopy(store), deepcopy(queue)

    factual = execute(seed, frames, start_controller(cfg, DEV), capture=capture)
    trials = []
    for phase, (old, store, queue) in roots.items():
        opening = clone(old)
        opening.begin(phase, frames[phase]["slots"], store.read_atoms(), store.written)
        legal = lawful_rows(opening.controller)
        observed = factual["cycles"][phase]["ticks"][0].get("proof")
        preferred = None if observed is None else observed[0]
        ordinary = factual["cycles"][phase:]
        options = []
        for role in (None, 0, 1, 2):
            branch = clone(old)
            branch.controller.intervention = phase, 0, role
            alt = execute(seed, frames, branch, deepcopy(store), phase, deepcopy(queue))
            assert alt["scores"]["certificates"] + old.spent == branch.quota
            if preferred == role:
                current = deepcopy(alt["cycles"][0])
                reason = ordinary[0]["ticks"][0]["decision"]
                current["ticks"][0]["decision"] = reason
                current["counts"][reason] += current["counts"].pop("development-intervention")
                assert [current, *alt["cycles"][1:]] == ordinary
            scores = alt["scores"]
            summary = {k: scores[k] for k in ("first", "qualified", "old", "paid", "primitives", "ordinary_writes")}
            summary["immediate"] = {k: alt["cycles"][0]["counts"][k] for k in ("first", "qualified")}
            options.append({"role": role, "scores": summary, "trace": alt})
        trials.append({"cycle": phase, "spent": old.spent, "preferred": preferred,
                       "features": legal.tolist(), "alternatives": options})
    return {"seed": seed, "factual": factual, "trials": trials}


def pairs(trials):
    xs, ys = [], []
    for run in trials:
        for row in run["trials"]:
            _, *options = row["alternatives"]
            base = row["alternatives"][0]["scores"]
            xs.extend(row["features"])
            ys.extend([option["scores"][key] - base[key] for key in ("first", "qualified")]
                      for option in options)
    return np.asarray(xs), np.asarray(ys)


def regress(rows, penalty):
    x, y = pairs(rows)
    regular = np.diag([0.] + [penalty] * (x.shape[1] - 1))
    return np.linalg.solve(x.T @ x + regular, x.T @ y)


def counterfactual_folds(output):
    result=[]
    for penalty in L2:
        folds = []
        for index, document in enumerate(output):
            coef = regress([row for i, row in enumerate(output) if i != index], penalty)
            n = np.zeros((4, 2), dtype=int)
            nought = 0
            for trial in document["trials"]:
                model = np.asarray(trial["features"]) @ coef
                preference = np.argmax(np.r_[0., model[:, 0] + 6. * model[:, 1]])
                choices = trial["alternatives"]
                measured = np.asarray([[item["scores"][k] for k in ("first", "qualified")] for item in choices])
                true = np.argmax(measured[:, 0] + 6 * measured[:, 1])
                default = next(i for i,x in enumerate(choices) if x["role"] == trial["preferred"])
                gain = np.argmax(np.r_[0., np.asarray(trial["features"])[:, 4] - 4.])
                n += measured[[default, gain, preference, true]] - measured[0]
                nought += int(preference == 0)
            folds.append({"sums": n.tolist(), "skip": nought, "count": len(document["trials"])})
        result.append({"penalty": penalty, "folds": folds})
    return result


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("seeds", "teacher", "paced", "prior", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    teacher, pacing, prior = map(read, (a.teacher, a.paced, a.prior))
    assert pacing["teacher_sha"] == digest(a.teacher) and pacing["prior_sha"] == digest(a.prior)
    recipe = {**pacing, "gate": prior["chosen"]["gate"], "coefficients": teacher["coefficients"],
              "opening_reuse": teacher["opening_reuse"]}
    seeds = list(map(int, a.seeds.read_text().split()))
    assert len(set(seeds)) == len(seeds) == 12
    assert set(seeds).isdisjoint((*teacher["seeds"], *prior["seeds"]))
    library(DEV)
    cases = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(examine, [(seed, recipe) for seed in seeds]):
            cases.append(row)
            print(row["seed"], len(row["trials"]), row["factual"]["scores"]["first"], flush=True)
    folds = counterfactual_folds(cases)
    def rank(obj):
        model = np.asarray([q["sums"][2] for q in obj["folds"]]).sum(axis=0)
        return float(model[0] + 6 * model[1]), -obj["penalty"]
    penalty = max(folds, key=rank)["penalty"]
    for group in folds:
        sums = np.asarray([q["sums"] for q in group["folds"]]).sum(axis=0)
        print(group["penalty"], sums.tolist(), flush=True)
    save_json(a.output, {"seed_sha": digest(a.seeds), "seeds": seeds, "features": FEATURE_NAMES,
                        "recipe": recipe, "penalty": penalty, "model": regress(cases, penalty).tolist(),
                        "folds": folds, "source": {k: digest(getattr(a,k)) for k in ("teacher", "paced", "prior")},
                        "case": cases})


if __name__ == "__main__":
    main()
