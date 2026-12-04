#!/usr/bin/env python3
"""Plan lawful support using posterior predictions and independent public workload analogues."""
from __future__ import annotations

import argparse
from functools import partial
from itertools import product
from pathlib import Path
import subprocess

import numpy as np

from scripts.run_autonomy_delayed_skill_return import CODE,H,OPS,SIGN,composition,run,world
from scripts.train_h1_audit_histories import save_json

FIT=tuple(range(102041,102047))
VALID=tuple(range(102061,102073))
GRID=tuple(product((.25,.55,.95),(.05,.13,.23)))
ARMS=("phase-rule","short","balanced","learned")
FILES=("docs/autonomy-predictive-budget-planning.md","scripts/run_autonomy_predictive_budget.py",
       "scripts/run_autonomy_delayed_skill_return.py")
IDENTITY=np.eye(CODE,dtype=np.float64)


def future_guidance():
    weights={
        0:[.21,.21,.21,.21,.04,.04,.04,.04],
        1:[.2,.04,.2,.04,.2,.04,.24,.04],
        2:[.04,.21,.04,.21,.04,.21,.04,.21],
        3:[.125]*8,
    }
    rng=np.random.default_rng(102040)
    current={}
    future={}
    for phase,items in weights.items():
        samples=np.stack([composition(rng,np.asarray(items),phase==0) for _ in range(8)])
        coded=(samples[:,:,None]+np.arange(CODE)[None,None,:])%CODE
        current[phase]=IDENTITY[coded].transpose(1,2,0,3).reshape(H*CODE,-1)
        tasks=np.stack([composition(rng,np.asarray(weights[(phase+1)%4]),False) for _ in range(8)])
        future[phase]=IDENTITY[tasks].transpose(1,0,2).reshape(H,-1)
    return current,future


MASKS=[(np.arange(CODE)[None,None,:]==np.arange(CODE)[:,None,None])]
for i in range(OPS):
    MASKS.append((SIGN[:,i][None,:,None]==np.array([-1,1])[:,None,None]))
CUTS=np.cumsum([0,*[len(i) for i in MASKS]])


def after_learning(ranking,hazard):
    possible=ranking.reshape(len(ranking),*[2]*OPS)
    for i in range(OPS):
        possible=(1-hazard)*possible+hazard*np.flip(possible,axis=i+1)
    return possible.reshape(len(ranking),-1)


def plan(current,future,setting,mode,clock,parameters,bought,context):
    category=clock//25%4
    action_effects=[]
    for mask in MASKS:
        likelihood=np.where(mask,.999,.001)
        action_effects.append(parameters[None,:,:]*likelihood)
    projected=np.concatenate(action_effects,axis=0)
    conditional_now=projected.reshape(-1,H*CODE)@current[category]
    returns=conditional_now.reshape(len(projected),-1,CODE).max(axis=2).mean(axis=1)
    aggregated=[returns[start:end].sum() for start,end in zip(CUTS[:-1],CUTS[1:],strict=True)]
    immediate=np.asarray(aggregated)
    future_mass=after_learning(projected.sum(axis=2),.34 if category==3 else .055)
    conditional_future=future_mass@future[category]
    returns=conditional_future.reshape(len(projected),-1,CODE).max(axis=2).mean(axis=1)
    reusable=np.asarray([returns[start:end].sum() for start,end in zip(CUTS[:-1],CUTS[1:],strict=True)])
    base_prediction=(parameters.reshape(1,-1)@current[category]).reshape(-1,CODE).max(axis=1).mean()
    base_later=(after_learning(parameters[None,:,:].sum(axis=2),.34 if category==3 else .055)@future[category]).reshape(-1,CODE).max(axis=1).mean()
    alpha,threshold=setting
    if mode=="short":
        alpha,threshold=0.,.06
    if mode=="balanced":
        alpha,threshold=.6,.12
    delay=context[1]
    result=(immediate-base_prediction)*max(1,delay-clock%25)/7+alpha*(reusable-base_later)
    pick=int(result.argmax())
    pacing=max(0.,bought/5-clock%100/100)
    return pick if result[pick]>=threshold+.16*pacing else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if subprocess.check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("commit comparable computational and verifier budgets")
    current,future=future_guidance()
    development={seed:world(seed,8) for seed in FIT}
    fit=[]
    for profile in GRID:
        controller=partial(plan,current,future,profile,"learned")
        sample=[run(t,"phase-rule",(.35,.25,.17),policy=controller) for t in development.values()]
        fit.append(sum(a["correct"]-.15*a["paid"] for a in sample))
    selected=GRID[int(np.argmax(fit))]
    out={}
    for s in VALID:
        fixture=world(s,20)
        cases={"phase-rule":run(fixture,"phase-rule",(.35,.25,.17))}
        for arm in ARMS[1:]:
            controller=partial(plan,current,future,selected,arm)
            cases[arm]=run(fixture,"phase-rule",(.35,.25,.17),policy=controller)
        out[str(s)]=cases
    totals={arm:{key:sum(r[arm][key] for r in out.values()) for key in ("correct","old","paid")} for arm in ARMS}
    save_json(args.output,{"grid":GRID,"fit":fit,"chosen":selected,"summary":totals,"runs":out})
    print(selected,totals)


if __name__=="__main__":
    main()
