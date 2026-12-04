"""Intervene on the opening prior while keeping the realized feedback and writes fixed."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.autonomy_affine_receipt_graph import Receipts, opening
from scripts.diagnose_autonomy_affine_opening_exchange import play
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_affine_retention_value import make_controller
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.study_autonomy_affine_gap_memory import GapMemory
from scripts.study_autonomy_affine_trajectory_receipts import start_controller
from scripts.study_autonomy_affine_value_pacing import PacedValue
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_gap_memory import GapReplay
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import start_p

VARIANTS = {"separate-86": (.86, False), "join-86": (.86, True),
            "separate-94": (.94, False), "join-94": (.94, True)}


def record_finished(tape, events, phase):
    pending = None
    for tick in events:
        for stamp, old, form, x, value in tick["arrivals"]:
            if stamp == phase and not old:
                tape.ordinary(form, x, value)
        if "proof" not in tick:
            continue
        role, kind, value = tick["proof"]
        if kind == "slope":
            assert pending is None
            pending = role, value
        else:
            assert pending is not None and pending[0] == role and kind == "sum"
            slope = pending[1]
            tape.certificate(role, (slope, 3 * (value - slope) % 5))
            pending = None
    assert pending is None


def exchange(seed, scenes, case, recipe, chosen):
    retained = {}
    tape = Receipts()
    conventional = GapReplay(recipe["opening_reuse"], chosen, True)
    conventional.initial(scenes[0]["slots"])
    previous = None
    phases = []
    for phase, (scene, trial) in enumerate(zip(scenes, case["cycles"], strict=True)):
        keys = tuple(scene["slots"])
        tape.reopen(phase, keys)
        stored = start_p(keys, retained)
        prior = stored.copy()
        if previous is not None:
            prior, _ = conventional(*previous, keys, prior, retained, phase)
        baseline, post = play(seed, phase, scene, retained, trial, False, beliefs=prior,
                              return_beliefs=True, forms=DEV)
        previous = keys, post
        assert all(baseline[k] == trial["counts"].get(k, 0) for k in ("first", "old", "qualified"))
        models = {"factual": baseline}
        touches = {}
        for tag, (survival, join) in VARIANTS.items():
            altered, edge, factors = opening(stored, tape.phases, phase, keys, retained, survival, join)
            models[tag] = play(seed, phase, scene, retained, trial, False, beliefs=altered,
                               forms=DEV)
            assert models[tag]["paid"] == baseline["paid"] and models[tag]["old"] == baseline["old"]
            touches[tag] = {"joint": edge, "factors": factors}
        phases.append({"metrics": models, "uses": touches, "past_bytes": sum(map(len, tape.phases))})
        retained = {key: tuple(atom) for key, atom, _ in trial["stored"]}
        record_finished(tape, trial["ticks"], phase)
    return {"phases": phases, "source": case, "peak_bytes": tape.peak}


def work(item):
    seed, inputs, recipe, fit = item
    scenes = fixture_forms(seed, DEV)
    records = {}
    for which in ("learned", "screened"):
        core = (start_controller(recipe, DEV, PacedValue).controller if which == "learned"
                else make_controller("screened-panel:16", inputs, DEV, inputs["adjacent"]["table"]))
        model = GapMemory(core, *recipe["opening_reuse"], *fit["chosen"], "accumulated")
        trial = run_history(seed, DEV, core.method, core.fee, core.carry, core.quota, scenes, model)
        records[which] = exchange(seed, scenes, trial, recipe, fit["chosen"])
    return records


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("seeds", "inputs", "association", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    seeds = list(map(int, args.seeds.read_text().split()))
    inputs = {k: read(args.inputs / f"{k}.json") for k in INPUTS}
    hashes = {k: digest(args.inputs / f"{k}.json") for k in (*INPUTS, "paced")}
    fit = read(args.association)
    assert all(fit["source"][k] == value for k, value in hashes.items())
    assert len(set(seeds)) == len(seeds) == 16
    assert set(seeds).isdisjoint(seed for row in (*inputs.values(), fit) for seed in row["seeds"])
    recipe = read(args.inputs / "paced.json") | {
        "gate": inputs["prior"]["chosen"]["gate"], "coefficients": inputs["teacher"]["coefficients"],
        "opening_reuse": inputs["teacher"]["opening_reuse"],
    }
    library(DEV)
    jobs = [(seed, inputs, recipe, fit) for seed in seeds]
    totals = {}
    history = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for seed, rows in zip(seeds, workers.map(work, jobs), strict=True):
            history.append(rows)
            for selector, path in rows.items():
                for phase in path["phases"]:
                    for name, score in phase["metrics"].items():
                        c = totals.setdefault(f"{selector}:{name}", Counter())
                        c.update(score)
                        c["joint_uses"] += int(phase["uses"].get(name, {}).get("joint") is not None)
                        c["max_bytes"] = max(c["max_bytes"], path["peak_bytes"])
            print(seed, {arm: tuple(sum(phase["metrics"][arm][k] for phase in rows["learned"]["phases"])
                                   for k in ("first", "early", "qualified"))
                         for arm in ("factual", *VARIANTS)}, flush=True)
    save_json(args.output, {"seeds": seeds, "seed_sha": digest(args.seeds), "sources": hashes,
                            "association_sha": digest(args.association), "totals": totals, "runs": history})
    print(totals, flush=True)


if __name__ == "__main__":
    main()
