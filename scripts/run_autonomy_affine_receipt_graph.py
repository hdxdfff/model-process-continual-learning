"""Compare compressed lawful receipt likelihoods in the full fixed-budget loop."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.autonomy_affine_receipt_graph import Receipts, opening
from scripts.run_autonomy_affine_contiguous_belief import Contiguous
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import HELD
from scripts.run_autonomy_affine_retention_value import make_controller
from scripts.run_autonomy_affine_value_policy import INPUTS, worker as legacy
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.study_autonomy_affine_gap_cold_persistence import RecoveredGapMemory
from scripts.study_autonomy_affine_gap_memory import GapMemory
from scripts.study_autonomy_affine_receipt_graph import VARIANTS
from scripts.study_autonomy_affine_trajectory_receipts import start_controller
from scripts.study_autonomy_affine_value_pacing import PacedValue
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

CANDIDATE = "receipt-paced:16"
RULE = "receipt-screened:16"
MEMORY_CONTROLS = {
    "gap-paced:16": ("learned", None),
    "gap-screened:16": ("screened", None),
    "evidence-paced:16": ("learned", "evidence"),
    "evidence-screened:16": ("screened", "evidence"),
    "pairs-paced:16": ("learned", "evidence-and-pairs"),
    "pairs-screened:16": ("screened", "evidence-and-pairs"),
}


class ReceiptPolicy(Contiguous):
    def __init__(self, core, survival, joint):
        super().__init__(core, 0., 1.)
        self.archive = Receipts()
        self.survival = survival
        self.joint = joint
        self.uses = []

    def begin(self, phase, ports, retained, written):
        self.archive.reopen(phase, ports)
        self.controller.begin(phase, ports, retained, written)
        self.p, edge, count = opening(self.p, self.archive.phases, phase, ports, retained,
                                      self.survival, self.joint)
        self.uses.append([phase, edge, count])

    def observe(self, arrivals):
        self.controller.observe(arrivals)
        for stamp, old, form, x, value in arrivals:
            if stamp == self.controller.cycle and not old:
                self.archive.ordinary(form, x, value)

    def learn(self, role, slope, combined):
        atom = self.controller.learn(role, slope, combined)
        self.archive.certificate(role, atom)
        return atom


def freeze(development):
    counts = development["totals"]
    choices = []
    for name, (_, join) in VARIANTS.items():
        outcome = [counts[f"{label}:{name}"] for label in ("learned", "screened")]
        base = [counts[f"{label}:factual"] for label in ("learned", "screened")]
        if all(x["first"] > y["first"] and x["early"] > y["early"] and x["qualified"] >= y["qualified"]
               for x, y in zip(outcome, base, strict=True)):
            choices.append((sum(x["first"] for x in outcome), sum(x["qualified"] for x in outcome),
                            not join, name))
    return max(choices)[-1]


def worker(request):
    seed, sources, recipe, association, chosen = request
    frames = fixture_forms(seed, HELD)
    output = legacy((seed, sources, recipe["price"], sources["adjacent"]["table"]))
    for name, selector in ((CANDIDATE, "learned"), (RULE, "screened"),
                           *((k, v[0]) for k, v in MEMORY_CONTROLS.items())):
        core = (start_controller(recipe, HELD, PacedValue).controller if selector == "learned"
                else make_controller("screened-panel:16", sources, HELD, sources["adjacent"]["table"]))
        if name in (CANDIDATE, RULE):
            model = ReceiptPolicy(core, *VARIANTS[chosen])
        else:
            recovery = MEMORY_CONTROLS[name][1]
            params = (*recipe["opening_reuse"], *association["chosen"])
            model = (GapMemory(core, *params, "accumulated") if recovery is None
                     else RecoveredGapMemory(core, *params, recovery))
        run = run_history(seed, HELD, core.method, core.fee, core.carry, core.quota, frames, model)
        assert run["scores"]["paid"] == 32 and run["scores"]["primitives"] == 64
        if isinstance(model, ReceiptPolicy):
            run.update(uses=model.uses, memory_peak=model.archive.peak)
        output[name] = run
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("seeds", "inputs", "association", "development", "freeze", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    sources = {k: read(args.inputs / f"{k}.json") for k in INPUTS}
    a, dev, decision = map(read, (args.association, args.development, args.freeze))
    files = {k: digest(args.inputs / f"{k}.json") for k in (*INPUTS, "paced")}
    assert files == dev["sources"] and dev["association_sha"] == digest(args.association)
    assert all(a["source"][k] == value for k, value in files.items())
    chosen = decision["setting"]
    assert chosen == freeze(dev) and decision["development_sha"] == digest(args.development)
    seeds = list(map(int, args.seeds.read_text().split()))
    assert len(set(seeds)) == len(seeds) == 24
    assert set(seeds).isdisjoint(seed for doc in (*sources.values(), a, dev) for seed in doc["seeds"])
    recipe = read(args.inputs / "paced.json") | {
        "gate": sources["prior"]["chosen"]["gate"],
        "coefficients": sources["teacher"]["coefficients"],
        "opening_reuse": sources["teacher"]["opening_reuse"],
    }
    library(HELD)
    runs, totals = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(seed, sources, recipe, a, chosen) for seed in seeds]
        for seed, result in zip(seeds, pool.map(worker, jobs), strict=True):
            runs.append(result)
            for key, row in result.items():
                sums = totals.setdefault(key, Counter())
                sums.update(row["scores"])
                sums["qualifying_histories"] += row["scores"]["qualified"] >= 18
                sums["memory_peak"] = max(sums["memory_peak"], row.get("memory_peak", 0))
            print(seed, {key: (z["scores"]["first"], z["scores"]["qualified"])
                         for key,z in result.items() if key in (CANDIDATE, RULE, "gap-paced:16", "pairs-screened:16")},
                  flush=True)
    matched = tuple(k for k,v in totals.items() if k != CANDIDATE and v["paid"] == len(seeds) * 32)
    measured = [{name: {"total": trace["scores"]} for name,trace in row.items()} for row in runs]
    outcomes = {
        "strongest": max(matched, key=lambda k: totals[k]["first"]),
        "first": paired(measured, CANDIDATE, matched, "first", .2),
        "same_receipt_memory": paired(measured, CANDIDATE, (RULE,), "first", .2),
        "same_selector": paired(measured, CANDIDATE, ("gap-paced:16",), "first", .2),
        "qualification": paired(measured, CANDIDATE, matched, "qualified", 5.),
    }
    save_json(args.output, {"seeds": seeds, "seed_sha": digest(args.seeds), "input_shas": files,
                            "frozen_sha": digest(args.freeze), "fit_sha": digest(args.association),
                            "matched": matched, "totals": totals, "outcomes": outcomes, "runs": runs})
    print(outcomes, flush=True)


if __name__ == "__main__":
    main()
