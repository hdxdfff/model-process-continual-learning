"""Test adaptive legal receipt placement with one fixed budget across the history."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_affine_receipt_graph import likelihood
from scripts.fit_autonomy_affine_receipt_value import features, predict
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_affine_retention_value import make_controller
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.study_autonomy_affine_chronological_receipts import ChronologicalReceiptPolicy
from scripts.study_autonomy_affine_trajectory_receipts import start_controller
from scripts.study_autonomy_affine_value_pacing import PacedValue
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import start_p

OPTIONS = {
    "early-low": ((0, 7), 0., .65),
    "early-high": ((0, 7), 0., 1.6),
    "elastic-low": ((0, 7, 14), 0., .65),
    "elastic-high": ((0, 7, 14), 0., 1.6),
    "guarded-low": ((0, 7, 14), .55, .65),
    "guarded-high": ((0, 7, 14), .55, 1.6),
}
PHASES = 20
BUDGET = 16


def shadow_posterior(opening, packet, phase, active):
    reset = start_p(active, opening)
    if phase >= 10:
        reset = .70 * reset + .30 / len(reset)
    observed = likelihood(packet, 0, 1.).reshape(-1)
    mass = reset * observed
    return mass / mass.sum()


def evidence_cost(phase, spent, fee, offset, windows, tick):
    target = min(BUDGET, 3 + round((phase - 2) * 13 / 17))
    remaining = (PHASES - 1 - phase) * len(windows) + len(windows) - windows.index(tick) - 1
    return target, remaining, max(.05, fee + offset + .7 * (spent - target))


class WindowAllocation(ChronologicalReceiptPolicy):
    def __init__(self, controller, recipe, learned, option):
        super().__init__(controller, True, True)
        self.option = option
        self.learned_score = np.asarray(recipe["coefficients"]) if learned else None
        self.fee_anchor = recipe["price"]
        self.opening_parameters = {}
        self.purchases = Counter()
        self.guard_events = 0

    def begin(self, phase, ports, retained, written):
        self.opening_parameters = retained.copy()
        super().begin(phase, ports, retained, written)

    def select(self, tick):
        core = self.controller
        if core.cycle < 3 or core.spent >= core.quota:
            response = core.select(tick)
        else:
            response = self.allocate(core, tick)
        if response[0] is not None:
            self.purchases[tick] += 1
        return response

    def allocate(self, core, tick):
        windows, guard, offset = self.option
        if tick not in windows:
            return None, "window-closed"
        target, remaining, price = evidence_cost(core.cycle, core.spent, self.fee_anchor, offset, windows, tick)
        forced = core.quota - core.spent > remaining
        if not forced and core.spent >= target + 2:
            return None, "window-reserve"
        legal = tuple(r for r in range(3) if r not in core.certified)
        p = core.p
        if guard and core.cycle >= 10 and tick >= 7:
            alternative = shadow_posterior(self.opening_parameters, bytes(self.archive.packet),
                                           core.cycle, core.active)
            disagreement = np.abs(p - alternative).sum() / 2
            weight = guard * disagreement
            p = (1 - weight) * p + weight * alternative
            self.guard_events += int(weight >= .05)
        data = features(p, core.forms, core.active, core.stored, core.exposure, core.cycle, tick, legal)
        opportunity = data[:, 4] + 5 * data[:, 5]
        if self.learned_score is not None:
            opportunity = .55 * opportunity + .45 * predict(data, self.learned_score)
        rank = int(np.argmax(np.round(opportunity, 9)))
        if forced:
            return legal[rank], "window-settle"
        if opportunity[rank] >= price:
            return legal[rank], "window-buy"
        return None, "window-wait"


def controllers(recipe, forms, sources, learned):
    if learned:
        return start_controller(recipe, forms, PacedValue).controller
    return make_controller("screened-panel:16", sources, forms, sources["adjacent"]["table"])


def one_run(seed, forms, scenes, recipe, sources, learned, option):
    core = controllers(recipe, forms, sources, learned)
    if option is None:
        actor = ChronologicalReceiptPolicy(core, True, True)
    else:
        actor = WindowAllocation(core, recipe, learned, option)
    trace = run_history(seed, forms, core.method, core.fee, core.carry, core.quota, scenes, actor)
    assert trace["scores"]["paid"] == 32 and trace["scores"]["primitives"] == 64
    trace["guard_events"] = getattr(actor, "guard_events", 0)
    trace["archive_bytes"] = actor.saved
    trace["purchase_ticks"] = {} if option is None else dict(actor.purchases)
    trace["post_restart_first"] = sum(row["counts"]["first"] for row in trace["cycles"][10:])
    return trace


def work(task):
    seed, sources, recipe = task
    scenes = fixture_forms(seed, DEV)
    return {
        f"{'learned' if learned else 'rule'}:{name}": one_run(seed, DEV, scenes, recipe, sources, learned, option)
        for learned in (True, False)
        for name, option in (("frozen", None), *OPTIONS.items())
    }


def finish(totals):
    baseline = totals["learned:frozen"]
    strongest_rule = max(v["first"] for k,v in totals.items() if k.startswith("rule:"))
    eligible = []
    for name in OPTIONS:
        entry = totals["learned:" + name]
        if entry["first"] >= baseline["first"] + 35 and entry["qualified"] >= baseline["qualified"] and (
                entry["first"] > strongest_rule):
            eligible.append((entry["first"], entry["qualified"], name))
    return max(eligible)[2] if eligible else None


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("seeds", "inputs", "excluded", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    inputs = {k: read(a.inputs / f"{k}.json") for k in INPUTS}
    hashes = {k: digest(a.inputs / f"{k}.json") for k in (*INPUTS,"paced")}
    seeds = list(map(int,a.seeds.read_text().split()))
    assert len(set(seeds)) == len(seeds) == 16 and set(seeds).isdisjoint(
        s for doc in (*inputs.values(), read(a.excluded)) for s in doc["seeds"])
    recipe = read(a.inputs/"paced.json") | {
        "gate":inputs["prior"]["chosen"]["gate"], "coefficients":inputs["teacher"]["coefficients"],
        "opening_reuse":inputs["teacher"]["opening_reuse"],
    }
    library(DEV)
    paths, totals = [], {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        requests = [(seed,inputs,recipe) for seed in seeds]
        for seed,observation in zip(seeds,pool.map(work,requests),strict=True):
            paths.append(observation)
            for name,result in observation.items():
                t = totals.setdefault(name,Counter())
                t.update(result["scores"])
                t.update(post_restart_first=result["post_restart_first"],guards=result["guard_events"],
                         late=result["purchase_ticks"].get(14,0),
                         attained=result["scores"]["qualified"] >= 18)
                t["archive_bytes"] = max(t["archive_bytes"], result["archive_bytes"])
            print(seed,{k:(v["scores"]["first"],v["scores"]["qualified"],v["purchase_ticks"].get(14,0))
                        for k,v in observation.items() if k.startswith("learned:")},flush=True)
    selected = finish(totals)
    save_json(a.output,{"seeds":seeds,"seed_sha":digest(a.seeds),"input_shas":hashes,
                        "excluded_sha":digest(a.excluded),"totals":totals,"selected":selected,"runs":paths})
    print({k:(v["first"],v["qualified"],v["late"],v["guards"]) for k,v in totals.items()},selected,flush=True)

if __name__ == "__main__":
    main()
