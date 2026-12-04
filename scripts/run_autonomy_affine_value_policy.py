"""Put a development-only receipt value predictor in charge of a fixed global quota."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.fit_autonomy_affine_receipt_value import features, predict
from scripts.run_autonomy_affine_belief_cache import RecentBelief
from scripts.run_autonomy_affine_contiguous_belief import Contiguous
from scripts.run_autonomy_affine_panel_policy import PanelOutput, library
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD
from scripts.run_autonomy_affine_retention_value import SOURCES, make_controller
from scripts.run_autonomy_protected_affine_control import MAX_PHASES, fixture_forms, run_history
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

INPUTS = (*SOURCES, "adjacent", "cache", "teacher")
PRICES = (2.5, 4., 5.5, 7.)
PRIMARY = "value-launch:16"
BASELINE = ("bridge-launch:16", "bridge-screened:16", "cache-screened:16", "learned-launch:16",
            "screened-panel:16", "panel-plan:16", "fixed-ordinary:16", "random:16",
            "fixed:20", "guard-risk:20")


class ValueController(PanelOutput):
    def __init__(self, price, forms, gate, coefficients):
        super().__init__("joint-value", 16, price, 0., forms, gate)
        self.coefficients = coefficients

    def select(self, tick):
        if self.cycle < 3 or self.spent >= self.quota:
            return super().select(tick)
        if tick == 14:
            return None, "preserve"
        available = tuple(j for j in range(3) if j not in self.certified)
        uses_after = 2 * (MAX_PHASES - 1 - self.cycle) + (tick == 0)
        needed = self.quota - self.spent
        matrix = features(self.p, self.forms, self.active, self.stored, self.exposure,
                          self.cycle, tick, available)
        score = predict(matrix, self.coefficients)
        best = int(np.argmax(np.round(score, 9)))
        if needed > uses_after:
            return available[best], "settle-global"
        threshold = max(0., self.fee + 5 * (.4 - needed / (uses_after + 1)))
        if score[best] >= threshold:
            return available[best], "learned-value"
        return None, "preserve"


def worker(args):
    seed, inputs, chosen, launch = args
    forms = DEV if chosen is None else HELD
    frames = fixture_forms(seed, forms)
    fit = inputs["teacher"]
    mix = fit["opening_reuse"]
    gates = inputs["prior"]["chosen"]
    weights = np.asarray(fit["coefficients"])
    options = [(f"value:{p}", p) for p in PRICES] if chosen is None else [
        (PRIMARY, chosen), *[(k, None) for k in BASELINE]]
    results = {}
    for tag, price in options:
        if price is not None:
            controller = Contiguous(ValueController(price, forms, gates["gate"], weights), *mix)
        else:
            key = tag if not tag.startswith(("bridge-", "cache-")) else (
                "learned-launch:16" if tag == "bridge-launch:16" else "screened-panel:16")
            controller = make_controller(key, inputs, forms, launch)
            if tag.startswith("bridge-"):
                controller = Contiguous(controller, *mix)
            elif tag.startswith("cache-"):
                controller = RecentBelief(controller, *mix, *inputs["cache"]["chosen"])
        result = run_history(seed, forms, controller.method, controller.fee, controller.carry,
                             controller.quota, frames, controller)
        result["bridge_reuses"] = controller.reuses if isinstance(controller, Contiguous) else 0
        result["recent_reuses"] = controller.delayed_reuses if isinstance(controller, RecentBelief) else 0
        results[tag] = result
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "test"))
    p.add_argument("seeds", type=Path)
    p.add_argument("out", type=Path)
    for key in (*INPUTS, "fit"):
        p.add_argument("--" + key, type=Path, required=key in INPUTS)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    source = {key: read(getattr(a, key)) for key in INPUTS}
    ids = {key + "_sha": digest(getattr(a, key)) for key in INPUTS}
    assert source["teacher"]["inputs_sha"] == ids["adjacent_sha"]
    assert source["teacher"]["opening_reuse"] == source["adjacent"]["chosen"]
    assert source["cache"]["adjacent_sha"] == ids["adjacent_sha"]
    fitting = a.stage == "fit"
    fixed = None if fitting else read(a.fit)
    if fixed is not None:
        assert all(fixed[k] == v for k, v in ids.items())
    chosen = fixed["chosen"] if fixed else None
    seeds = list(map(int, a.seeds.read_text().split()))
    excluded = {item for group in source.values() for item in group["seeds"]}
    if fixed is not None:
        excluded.update(fixed["seeds"])
    assert len(set(seeds)) == len(seeds) == (12 if fitting else 24) and not excluded.intersection(seeds)
    launch = source["adjacent"]["table"]
    library(DEV if fitting else HELD)
    totals, runs = {}, []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        requests = [(s, source, chosen, launch) for s in seeds]
        for i, out in enumerate(pool.map(worker, requests)):
            runs.append(out)
            for tag, trial in out.items():
                t = totals.setdefault(tag, Counter())
                t.update(trial["scores"])
                t.update(bridge_reuses=trial["bridge_reuses"], recent_reuses=trial["recent_reuses"],
                         qualifying_histories=trial["scores"]["qualified"] >= 18)
            print(i, {key: (row["scores"]["first"], row["scores"]["qualified"])
                      for key, row in out.items()}, flush=True)
    if chosen is None:
        def rank(tag):
            t = totals[tag]
            return t["qualified"] >= 216, t["first"], t["qualified"], -float(tag.split(":")[1])
        chosen = -rank(max(totals, key=rank))[-1]
    save_json(a.out, {"chosen": chosen, "table": launch, "seeds": seeds, "seed_sha": digest(a.seeds),
                      "fit_sha": None if fitting else digest(a.fit), "totals": totals, "runs": runs, **ids})


if __name__ == "__main__":
    main()
