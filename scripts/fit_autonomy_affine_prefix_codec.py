"""Calibrate receipt code lengths on previously verified complete paid proofs."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.study_autonomy_affine_prefix_budget import full_code
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_prefix_budget import verification
from scripts.verify_autonomy_packed_verdict import digest, read

GRID = tuple(product((1., .70, 1.45, 2.05), (0., .18, .36, .55), (.85,.98)))
ORIGINAL = (1.,0.,.85)


def change(posterior, latest, phase, params):
    temperature, mix, decay = params
    p = np.asarray(posterior,dtype=float) ** temperature
    p /= p.sum()
    if latest is not None and mix:
        atom, time = latest
        mass = mix * decay ** (phase - time)
        p *= 1. - mass
        p[ATOMS.index(tuple(atom))] += mass
    return p


def collect(job):
    seed, trace, rates = job
    released = []
    verification(seed,fixture_forms(seed,DEV),trace,"prefix-32",rates,released)
    assert len(released)==13
    return released


def scores(history, settings):
    vectors = []
    for temp,mix,decay in settings:
        lengths = []
        for row in history:
            dist = change(row["posterior"],row["memory"],row["phase"],(temp,mix,decay))
            code,_ = full_code(dist,3,"short")
            lengths.append(len(code[row["proved"]]))
        vectors.append((sum(lengths),sum(value==3 for value in lengths)))
    return np.array(vectors,dtype=int)


def fit(data):
    table = np.stack([scores(history,GRID) for history in data])
    total = table.sum(axis=0)
    weights = np.array([4,1])
    costs = total @ weights
    best = int(costs.argmin())
    baseline = GRID.index(ORIGINAL)
    held = np.zeros(2,dtype=int)
    winners = []
    for split in range(4):
        validation = table[split::4].sum(axis=0)
        training = total - validation
        winner = int((training @ weights).argmin())
        winners.append(GRID[winner])
        held += validation[winner]
    return {"chosen":GRID[best],"baseline":total[baseline].tolist(),
            "selected_training":total[best].tolist(),"blocked_history_cv":held.tolist(),
            "folds":winners,"grid":[[key,*row.tolist()] for key,row in zip(GRID,total,strict=True)]}


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("previous","independent","calibration","training","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    proof, audit, cal = map(read,(a.previous,a.independent,a.calibration))
    assert audit["results_sha"] == digest(a.previous)
    assert proof["calibration"] == digest(a.calibration)
    tasks = [(seed,row["prefix-32"],cal["forecasts"]["calibrated-split"])
             for seed,row in zip(proof["seeds"],proof["runs"],strict=True)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        outcomes = list(pool.map(collect,tasks))
    save_json(a.training,{"seeds":proof["seeds"],"source":digest(a.previous),"samples":outcomes})
    fitted = fit(outcomes) | {"learned_from":digest(a.training),"seeds":proof["seeds"]}
    save_json(a.output,fitted)
    print({k:v for k,v in fitted.items() if k not in ("seeds","grid")},flush=True)


if __name__ == "__main__":
    main()
