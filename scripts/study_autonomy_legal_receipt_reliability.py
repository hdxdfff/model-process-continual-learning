"""Forecast the next real certificate and ordinary receipt on sealed development tapes."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from math import log
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, independent_answer
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_hard_count_direction import from_table
from scripts.autonomy_legal_receipt_reliability import (
    PROFILES, REFERENCE, adjusted_prediction, conditioned, pattern, public_error,
)
from scripts.autonomy_shared_axis_products import atom_bank
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_opening_reissue_prior import binding
from scripts.run_autonomy_shared_axis_products import GRAPH, KEEP, REPLY_MIX, artifact, label_matrix
from scripts.verify_autonomy_verified_value_replay import read, sha


EPS = 1.e-8
FIELDS = ("fields", "ids", "codes")
SCORES = ("count", "top", "brier_sum", "cross_entropy_sum", "zero", "fallback")


def valuation(value, label, fallback=False):
    p = float(value[label])
    return [1, int(value.round(11).argmax() == label), float(value @ value) + 1. - 2.*p,
            -log(max(EPS, min(1., p))), int(p == 0.), int(fallback)]


def binary(p, label, fallback=False):
    p = p if label else 1. - p
    return [1, int(p > .5 or p == .5 and label), (1. - p) ** 2,
            -log(max(EPS, min(1., p))), int(p == 0.), int(fallback)]


def winners(points, tasks):
    parsed = [from_table(card["table"]) for card in tasks]
    return label_matrix(points, *(np.stack([getattr(atom, f) for atom in parsed]) for f in FIELDS))


def capture(raw, world):
    """Forecast using fixed actions and their visible releases. This function receives no grader."""
    rows = raw["rows"]
    votes = {row["clock"]: row for row in raw["basis_votes"]}
    counts = []
    known, errors = 0, 0
    for t, row in enumerate(rows):
        k = t - DELAY
        if k >= 0 and world["tasks"][k]["date"] < 0:
            known += 1
            errors += public_error(world["tasks"][k], rows[k][1], row[3])
        counts.append((known, errors))
    forecasts = []
    for case in raw["basis_cases"]:
        t0 = case["clock"]
        era = t0 // PERIOD
        points = np.concatenate([atom_bank(case["axes"][k]) for k in case["selected"]])
        prior = np.asarray(case["prior"][GRAPH])
        normal = {i: card for i, card in enumerate(world["tasks"][t0:t0+PERIOD], t0) if card["date"] == era}
        bought = {t0+i: world["offer"][str(t0+i)][rows[t0+i][4]] for i in CLOCK}
        winners_rows = dict(zip(normal, np.moveaxis(winners(points, list(normal.values())), -1, 0), strict=True))
        winners_bought = dict(zip(bought, np.moveaxis(winners(points, list(bought.values())), -1, 0), strict=True))
        allowed = np.ones(points.shape[:-1], dtype=bool)
        mismatch = np.zeros_like(allowed,dtype=np.int64)
        n = 0
        phase = 0
        for t in range(t0, t0+PERIOD):
            k = t-DELAY
            if k in normal:
                mismatch += (winners_rows[k] == rows[k][1]) != rows[t][3]
                n += 1
            known, errors = counts[t]
            if t in bought:
                offers = []
                for profile in PROFILES:
                    mass, _ = conditioned(allowed,mismatch,n,prior,profile,known,errors)
                    values = np.bincount(winners_bought[t].ravel(),weights=mass.ravel(),minlength=6)
                    offers.append(values)
                forecasts.append((t, phase, "cert", offers))
                allowed &= (winners_bought[t] == rows[t][5])
                phase += 1
            if t not in normal:
                continue
            former = np.asarray(votes[t]["former"])
            estimates = []
            for profile in PROFILES:
                mass, flip = conditioned(allowed,mismatch,n,prior,profile,known,errors)
                fallback = not bool(mass.any())
                error_stats = (known,errors) if profile[-1] else (0,0)
                prior_flip = pattern(0,*error_stats)[1][0]
                mix = REPLY_MIX[int(phase >= 2)]
                clean, receipt = adjusted_prediction(former,winners_rows[t],mass,flip,rows[t][1],mix,prior_flip)
                if profile == REFERENCE:
                    observed = votes[t]["alternate"]
                    assert fallback == (observed is None)
                    if observed is not None:
                        np.testing.assert_allclose(clean,(1.-mix)*former+mix*np.asarray(observed),atol=2.e-12,rtol=0.)
                estimates.append((clean,receipt,fallback))
            forecasts.append((t,phase,"ordinary",estimates))
    return forecasts, counts[-1]


def judge(forecasts, rows, world, truth):
    ordinary = np.zeros((len(PROFILES),3,len(SCORES)))
    receipts = np.zeros_like(ordinary)
    certificates = np.zeros((len(PROFILES),2,len(SCORES)))
    for t, phase, kind, values in forecasts:
        if kind == "cert":
            card = world["offer"][str(t)][rows[t][4]]
            label = independent_answer(card,truth)
            assert label == rows[t][5]
            for p, value in enumerate(values):
                fallback = not bool(value.any())
                certificates[p,phase] += valuation(np.full(6,1./6) if fallback else value,label,fallback)
        else:
            label = independent_answer(world["tasks"][t],truth)
            assert label == rows[t][2]
            future = rows[t+DELAY][3]
            assert type(future) is bool
            for p,(clean, receipt, fallback) in enumerate(values):
                ordinary[p,phase] += valuation(clean,label,fallback)
                receipts[p,phase] += binary(receipt,future,fallback)
    return {name: data.round(10).tolist() for name,data in
            (("ordinary",ordinary),("receipts",receipts),("certificate",certificates))}


def work(root, draw, item):
    seed = item["seed"]
    path = artifact(root,seed)
    assert sha(path) == item["file"]
    raw = load_gzip(path)[KEEP]
    world, truth, _ = binding(draw,seed)
    forecasts, evidence = capture(raw,world)
    result = judge(forecasts,raw["rows"],world,truth)
    return {"seed":seed,"public_receipts":list(evidence),**result}


def analyze(root, jobs):
    locked = read(root/"verified-fit.json")
    assert locked == {k:sha(root/(k+".json")) for k in ("input","capture","fit")}
    stage = read(root/"method.json")
    assert stage["stage"] == "development"
    capture = read(root/"capture.json")
    draw = read(root/"draw.json")
    items = capture["histories"]
    assert len(items) == len(draw["seeds"]) == 12
    assert [x["seed"] for x in items] == draw["seeds"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        result = list(pool.map(work,[root]*len(items),[draw]*len(items),items))
    names = ("ordinary","receipts","certificate")
    totals = {n:np.asarray([h[n] for h in result]).sum(axis=0).round(8).tolist() for n in names}
    return {"input":locked,"profiles":[list(x) for x in PROFILES],"columns":SCORES,
            "reference":PROFILES.index(REFERENCE),"histories":result,"totals":totals}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("development",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    args = cli.parse_args()
    durable(args.out,analyze(args.development,args.jobs))
