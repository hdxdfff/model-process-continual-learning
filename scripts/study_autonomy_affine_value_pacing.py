"""Intervene on receipt pacing while keeping the fitted role scores and evidence fixed."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.fit_autonomy_affine_receipt_value import features, predict
from scripts.run_autonomy_affine_contiguous_belief import Contiguous
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_affine_value_policy import ValueController
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

OPTIONS = ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1))


class PacedValue(ValueController):
    def __init__(self, price, forms, gate, coefficients, margin, lead):
        super().__init__(price, forms, gate, coefficients)
        self.margin = margin
        self.lead = lead

    def select(self, tick):
        if self.cycle < 3 or self.spent >= self.quota or tick == 14:
            return super().select(tick)
        target = min(self.quota, 3 + round((self.cycle - 2) * (self.quota - 3) / 17) + self.lead)
        remaining = 2 * (19 - self.cycle) + (tick == 0)
        global_floor = self.quota - remaining
        local_floor = max(global_floor, target - self.margin)
        if self.spent < local_floor:
            available = tuple(j for j in range(3) if j not in self.certified)
            matrix = features(self.p, self.forms, self.active, self.stored, self.exposure,
                              self.cycle, tick, available)
            values = predict(matrix, self.coefficients)
            best = int(np.argmax(np.round(values, 9)))
            return available[best], "pace-floor"
        if self.spent >= target + self.margin:
            return None, "pace-ceiling"
        return super().select(tick)


def replay(args):
    seed, fee, teacher, gate = args
    stream = fixture_forms(seed, DEV)
    rows = {}
    fitted = np.asarray(teacher["coefficients"])
    modes = [("value", ValueController(fee, DEV, gate, fitted))]
    modes.extend((f"pace:{margin}:{lead}", PacedValue(fee, DEV, gate, fitted, margin, lead))
                 for margin, lead in OPTIONS)
    for label, actor in modes:
        control = Contiguous(actor, *teacher["opening_reuse"])
        rec = run_history(seed, DEV, actor.method, actor.fee, actor.carry, actor.quota, stream, control)
        first_half = rec["cycles"][:10]
        rec["first_half"] = {m: sum(row["counts"].get(m, 0) for row in first_half)
                             for m in ("first", "qualified", "certificates")}
        rows[label] = rec
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("seeds", "teacher", "price", "ordinary", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    teacher, fit, gated = map(read, (a.teacher, a.price, a.ordinary))
    assert fit["teacher_sha"] == digest(a.teacher) and fit["prior_sha"] == digest(a.ordinary)
    seeds = [int(q) for q in a.seeds.read_text().split()]
    assert len(seeds) == len(set(seeds)) == 12
    assert not set(seeds).intersection([*teacher["seeds"], *fit["seeds"], *gated["seeds"]])
    library(DEV)
    runs = []
    totals, early = {}, {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        requests = [(s, fit["chosen"], teacher, gated["chosen"]["gate"]) for s in seeds]
        for index, output in enumerate(pool.map(replay, requests)):
            runs.append(output)
            for label, row in output.items():
                totals.setdefault(label, Counter()).update(row["scores"])
                early.setdefault(label, Counter()).update(row["first_half"])
            print(index, {label: (row["scores"]["first"], row["scores"]["qualified"],
                                   row["first_half"]["certificates"]) for label, row in output.items()}, flush=True)
    save_json(a.output, {"seeds": seeds, "sources": {k: digest(getattr(a, k)) for k in (
        "seeds", "teacher", "price", "ordinary")}, "totals": totals, "first_half": early, "runs": runs})


if __name__ == "__main__":
    main()
