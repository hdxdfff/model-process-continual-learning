"""Compare transient evidence retained for out-of-order component revisits."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_association_policy import AssociationPolicy
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV, STATES
from scripts.run_autonomy_affine_retention_value import make_controller
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import SIZE, fixture_forms, run_history
from scripts.study_autonomy_affine_trajectory_receipts import start_controller
from scripts.study_autonomy_affine_value_pacing import PacedValue
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

HORIZON = 7
DECAY = .72
# All treatments have the same persistent writes, proof budget and transient capacity.
# Pair factors reserve 4,800 bytes. The twelve public identities can each use
# one float32 array of 20 outcomes in the remaining 960 bytes.
MODES = ("association", "last", "accumulated")
CONTROLLERS = ("learned", "screened")


class GapMemory(AssociationPolicy):
    def __init__(self, core, mix, cutoff, horizon, minimum, mode):
        super().__init__(core, mix, cutoff, horizon, minimum)
        self.mode = mode
        self.evidence = {}
        self.opening = None
        self.gap_uses = []

    @staticmethod
    def marginals(p):
        return [np.bincount(role, weights=p, minlength=SIZE) for role in STATES.T]

    def remember(self, epoch):
        self.evidence = {part: row for part, row in self.evidence.items()
                         if epoch - row[0] <= HORIZON}
        for part, start, post in zip(self.controller.active, self.opening,
                                     self.marginals(self.controller.p), strict=True):
            if np.abs(post - start).sum() < .025:
                continue
            # Conditional likelihood increment compared with the actual opening
            # avoids replaying a prior supplied by this memory as a new receipt.
            valid = start >= 1e-6
            ratio = np.divide(post, start, out=np.ones(SIZE), where=valid)
            update = np.log(np.clip(ratio, .03, 30))
            if self.mode == "accumulated" and part in self.evidence:
                last, retained = self.evidence[part]
                update += DECAY ** (epoch - 1 - last) * retained
            self.evidence[part] = (epoch - 1, np.clip(update, -4, 4).astype(np.float32))
        assert sum(row.nbytes for _, row in self.evidence.values()) <= 960

    def begin(self, epoch, ports, retained, written):
        if epoch in (0, 10):
            self.evidence.clear()
        elif self.mode != "association":
            self.remember(epoch)
        super().begin(epoch, ports, retained, written)
        if self.mode != "association":
            # Adjacent reuse and parameter readouts take precedence. Only
            # public identities missing both sources use an older increment.
            for role, part in enumerate(ports):
                if part in retained or part not in self.evidence:
                    continue
                last, update = self.evidence[part]
                if epoch - last < 2:
                    continue
                ratios = np.exp(DECAY ** (epoch - last - 1) * update.astype(np.float64))
                self.controller.p *= ratios[STATES[:, role]]
                self.gap_uses.append((epoch, part, last))
            self.controller.p /= self.controller.p.sum()
        self.opening = self.marginals(self.controller.p)


def worker(job):
    seed, source, recipe, fit = job
    frames = fixture_forms(seed, DEV)
    results = {}
    for label in CONTROLLERS:
        for mode in MODES:
            if label == "learned":
                core = start_controller(recipe, DEV, PacedValue).controller
            else:
                core = make_controller("screened-panel:16", source, DEV, source["adjacent"]["table"])
            actor = GapMemory(core, *recipe["opening_reuse"], *fit["chosen"], mode)
            row = run_history(seed, DEV, actor.method, actor.fee, actor.carry, actor.quota, frames, actor)
            assert row["scores"]["paid"] == 32 and row["scores"]["primitives"] == 64
            assert all(epoch > last + 1 and (last < 10) == (epoch < 10)
                       for epoch, _, last in actor.gap_uses)
            results[f"{label}:{mode}"] = {"scores": row["scores"], "uses": actor.gap_uses,
                                          "cycles": row["cycles"]}
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("seeds", "inputs", "fit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    source = {key: read(args.inputs / f"{key}.json") for key in INPUTS}
    parent = read(args.inputs / "paced.json")
    fit = read(args.fit)
    seeds = list(map(int, args.seeds.read_text().split()))
    assert len(set(seeds)) == len(seeds) == 12
    assert not set(seeds).intersection(seed for row in (*source.values(), fit) for seed in row["seeds"])
    files = {key: digest(args.inputs / f"{key}.json") for key in (*INPUTS, "paced")}
    assert all(fit["source"][key] == value for key, value in files.items())
    recipe = {**parent, "gate": source["prior"]["chosen"]["gate"],
              "coefficients": source["teacher"]["coefficients"],
              "opening_reuse": source["teacher"]["opening_reuse"]}
    library(DEV)
    totals = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for seed, result in zip(seeds, pool.map(worker, [(s, source, recipe, fit) for s in seeds]), strict=True):
            rows.append(result)
            for name, record in result.items():
                totals.setdefault(name, Counter()).update(record["scores"])
                totals[name]["gap_uses"] += len(record["uses"])
            print(seed, {k: (v["scores"]["first"], v["scores"]["qualified"], len(v["uses"]))
                         for k, v in result.items()}, flush=True)
    save_json(args.output, {"source": files, "fit_sha": digest(args.fit),
                            "seed_sha": digest(args.seeds), "seeds": seeds, "runs": rows,
                            "totals": totals, "evidence_float32_bytes": 960, "state_reset": 10})


if __name__ == "__main__":
    main()
