"""Freeze matched certificate interventions, then run fresh long development streams."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_acquisition import (
    ARMS, CAP, CHOICES, CLOCK, EPOCHS, HEAD_CAP, PERIOD, PROFILE, STEPS,
    Stream, canonical, features, independent_panels, one_history, stamp,
)
from scripts.autonomy_composed_rank import FILES as LEGACY_FILES
from scripts.autonomy_composed_rank import make_world
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha

TRAIN = tuple(range(8241718,8241727))
VALID = tuple(range(8242011,8242017))
DRAW = (3_620_000_000,3_660_000_000)
N = 18
TRAIN_PARENT = ("warm-rule","random")
DESIGNS = ((0.,0.),(.24,0.),(.24,.015),(.48,.025),(.48,.055),(.72,.085))
THRESHOLDS = (.38,.48,.58,.68,.78,.99)
REGULARIZATION = 3.
FILES = (*LEGACY_FILES,"scripts/autonomy_composed_acquisition.py",
         "scripts/run_autonomy_composed_acquisition.py","scripts/verify_autonomy_composed_acquisition.py",
         "docs/autonomy-composed-acquisition.md")


def serialize(root,data,list_name):
    temp = root / (list_name + ".tmp")
    store(temp,data)
    temp.replace(root / list_name)


def scenarios(seeds,namespace):
    for i,seed in enumerate(seeds):
        world, hidden = make_world(seed,namespace,16*(i%3))
        yield seed,world,hidden,independent_panels(world,hidden)


def value(branch, option, era):
    correct, calibration, seen, steps = 0, 0, 0, 0
    end = (era+1)*PERIOD
    while branch.t < end:
        if steps:
            branch.begin()
        first,panel,current = branch.move(option if steps==0 else None)
        if current:
            correct += first
            seen += 1
        calibration += panel
        steps += 1
    target = branch.milestones[era]
    # Separate actual current first answers and how promptly independent probes reach the target.
    fit_value = correct/max(1,seen) + .25*calibration/(steps*24)
    timely = (PERIOD+3-target[1])/(PERIOD+3) if target is not None else 0.
    return [round(fit_value,10),round(timely,10),correct,seen,target,branch.actor.stats["paid"]]


def label_prefixes():
    rows = []
    for seed, world, hidden, panels in scenarios(TRAIN,"composed-acquisition-development-fit"):
        for parent in TRAIN_PARENT:
            pilot = Stream(seed,parent,world,hidden,panels=panels)
            for t in range(STEPS):
                pilot.begin()
                if t%PERIOD in CLOCK:
                    snapshot = pilot.snapshot()
                    x = features(pilot.actor,pilot.offers[t],t)
                    outcomes = [value(pilot.fork(snapshot),i,t//PERIOD) for i in CHOICES]
                    rows.append({"history":seed,"parent":parent,"step":t,"prefix":stamp(snapshot),
                                 "matrix":x.tolist(),"outcomes":outcomes})
                pilot.move()
            pilot.finish()
        print("Labeled prospective certificate choices",seed,flush=True)
    assert len(rows) == len(TRAIN)*len(TRAIN_PARENT)*len(CLOCK)*EPOCHS
    return rows


def solve_coefficients(rows):
    x = np.concatenate([r["matrix"][1:] for r in rows],axis=0)
    observed = np.concatenate([np.asarray(r["outcomes"],dtype=object)[1:,:2].astype(float)
                               - np.asarray(r["outcomes"][0][:2]) for r in rows],axis=0)
    scale = np.maximum(np.sqrt(np.mean(x*x,axis=0)),.075)
    normalized = x / scale
    penalty = np.eye(normalized.shape[1])*REGULARIZATION
    penalty[0,0] = .25
    coefficients = np.linalg.solve(normalized.T @ normalized+penalty, normalized.T @ observed)
    return {"scale":np.round(scale,10).tolist(),"coefficients":np.round(coefficients,10).tolist()}


def utility(run):
    paid = run["cost"].get("paid",0)
    reached = [h for h in run["attainment"] if h is not None]
    cost = sum(v[1] for v in reached)
    first = run["scores"]["first"]
    # Score the same observed outcomes and costs for both kinds of skippers.
    score = 100*first + 25*len(reached) - 4*cost - 8*paid
    return [score,first,len(reached),cost,paid]


def select_on_new_development(coefficients):
    experiments = [(style,j) for style,grid in (("learned",DESIGNS),("threshold",THRESHOLDS))
                   for j in range(len(grid))]
    sums = {style:[[0]*5 for _ in grid] for style,grid in (("learned",DESIGNS),("threshold",THRESHOLDS))}
    for seed, world, hidden, panels in scenarios(VALID,"composed-acquisition-development-selection"):
        for arm,j in experiments:
            tradeoff = DESIGNS[j] if arm=="learned" else DESIGNS[0]
            threshold = THRESHOLDS[j] if arm=="threshold" else THRESHOLDS[-1]
            controller = {**coefficients,"tradeoff":list(tradeoff),"threshold":threshold}
            run = one_history(seed,world,hidden,arm,controller,panels=panels)
            totals = utility(run)
            sums[arm][j] = [x+y for x,y in zip(sums[arm][j],totals,strict=True)]
        print("Finished distinct development selection history",seed,flush=True)
    design = max(range(len(DESIGNS)),key=lambda j:tuple(sums["learned"][j]))
    index = max(range(len(THRESHOLDS)),key=lambda j:tuple(sums["threshold"][j]))
    return {**coefficients,"tradeoff":list(DESIGNS[design]),"threshold":THRESHOLDS[index],
            "scores":sums,"choice":[design,index]}


def prepare(root):
    scope = check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    assert not scope, "commit frozen source before publishing labels and seeds"
    root.mkdir()
    started = monotonic()
    rows = label_prefixes()
    store(root/"development.json",rows)
    controller = select_on_new_development(solve_coefficients(rows))
    store(root/"controller.json",controller)
    print("Controller fixed",controller["choice"],round(monotonic()-started,3),flush=True)
    # No new development collection is drawn until both the policy and baselines are fixed.
    seeds = SystemRandom().sample(range(*DRAW),N)
    secret = token_hex(20)
    method = {"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "files":{f:sha(Path(f)) for f in FILES},
              "protocol":"composed-acquisition-v1","seeds":seeds,
              "errors":{str(s):16*(i%3) for i,s in enumerate(seeds)},
              "train":list(TRAIN),"selection":list(VALID),"arms":list(ARMS),
              "slots_bytes":HEAD_CAP,"private_bytes":CAP,"clock":list(CLOCK),
              "profile":PROFILE,"cycles":EPOCHS,"tasks":STEPS,"bootstrap":78579139}
    store(root/"method.json",method)
    store(root/"draw.json",{"nonce":secret})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{f:sha(root/f) for f in ("method.json","draw.json","controller.json","development.json")})


def frozen(root):
    for f, fingerprint in read(root/"input.json").items():
        assert sha(root/f)==fingerprint
    method = read(root/"method.json")
    for f, fingerprint in method["files"].items():
        assert sha(Path(f))==fingerprint
    return method,read(root/"controller.json"),read(root/"draw.json")["nonce"]


def execute(root):
    method,policy,secret = frozen(root)
    folder = root/"runs"
    folder.mkdir(exist_ok=True)
    started = monotonic()
    for seed in method["seeds"]:
        path = folder/f"{seed}.json"
        if path.is_file():
            continue
        world, hidden = make_world(seed,secret,method["errors"][str(seed)])
        panels = independent_panels(world,hidden)
        results = {}
        for arm in ARMS:
            results[arm] = one_history(seed,world,hidden,arm,policy,True,panels)
        receipt = {"seed":seed,"autodiff":"torch-cpu","arms":results,
                   "methods":stamp({k:method[k] for k in ("source","profile","arms","slots_bytes")})}
        serialize(folder,receipt,f"{seed}.json")
        print("Committed acquisition history",seed,
              [results[a]["scores"]["first"] for a in ("original","retained","warm-rule","learned-paid","learned")],
              flush=True)
    print("Acquisition CPU autodiff complete",round(monotonic()-started,3),flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","execute"))
    p.add_argument("root",type=Path)
    args = p.parse_args()
    (prepare if args.mode=="prepare" else execute)(args.root)
