"""Calibrate latent coefficient survival from repeated authorized certificates."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.study_autonomy_affine_gap_cold_persistence import RecoveredGapMemory
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_receipt_reserve import method
from scripts.study_autonomy_affine_temporal_messages import MessageReserve, P, calibrate_check
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

BOUNDARY=10
RATES=np.arange(1,61)/200.
PRIMARY="calibrated-split"


def survival(past,current,part=None,*,before,after):
    late=max(0,current-max(past,BOUNDARY-1))
    return (1-before)**(current-past-late)*(1-after)**late


def proof_pairs(frames,trajectory):
    last={}
    items=[]
    for phase,(scene,record) in enumerate(zip(frames,trajectory["cycles"],strict=True)):
        slope={}
        for event in record["ticks"]:
            if "proof" not in event:
                continue
            role,kind,value=event["proof"]
            if kind=="slope":
                slope[role]=value
            else:
                gain=slope.pop(role)
                atom=(gain,(3*(value-gain))%5)
                part=scene["slots"][role]
                if part in last:
                    prior,old=last[part]
                    items.append([part,prior,phase,old==atom])
                last[part]=phase,atom
        assert not slope
    return items


def probabilities(data,before,after):
    clock=np.asarray(data)[:,1:3]
    earlier,current=clock.T
    late=np.maximum(0,current-np.maximum(earlier,BOUNDARY-1))
    stay=(1-before)**(current-earlier-late)*(1-after)**late
    return stay+(1-stay)/P


def loss(data,before,after):
    unchanged=np.asarray(data)[:,-1].astype(bool)
    p=probabilities(data,before,after)
    return float(-np.log(np.where(unchanged,p,1-p)).sum())


def estimate(data,shared):
    settings=((q,q) for q in RATES) if shared else ((a,b) for a in RATES for b in RATES)
    return min(settings,key=lambda t:round(loss(data,*t)+.5*sum((q/.10)**2 for q in t),10))


def invoke(seed,scenes,agent):
    core=agent.controller
    line=run_history(seed,DEV,core.method,core.fee,core.carry,core.quota,scenes,agent)
    assert line["scores"]["paid"]==32 and line["scores"]["primitives"]==64
    return line


def collect(job):
    seed,sources,recipe,initial=job
    scenes=fixture_forms(seed,DEV)
    actor=method(recipe,DEV,sources,True,12.,initial)
    out=invoke(seed,scenes,actor)
    return {"seed":seed,"pairs":proof_pairs(scenes,out),"run":out}


def work(job):
    seed,sources,recipe,initial,association,forecasts=job
    scenes=fixture_forms(seed,DEV)
    models={"reserve":method(recipe,DEV,sources,True,12.,initial),
            "chronological":method(recipe,DEV,sources,True,None,None)}
    core=controllers(recipe,DEV,sources,True)
    models["pairs"]=RecoveredGapMemory(core,*recipe["opening_reuse"],*association["chosen"],"evidence-and-pairs")
    for label,rates in forecasts.items():
        core=controllers(recipe,DEV,sources,True)
        actor=MessageReserve(core,initial,(6,True,label!="no-slot"))
        actor.edge_stay=partial(survival,before=rates[0],after=rates[1])
        models[label]=actor
    runs={}
    for label,actor in models.items():
        line=invoke(seed,scenes,actor)
        runs[label]=line|{"message_stats":getattr(actor,"messages",[])}
    return {"seed":seed,"simulation":runs,"repeat":proof_pairs(scenes,runs["reserve"])}


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("training","seeds","exclusions","inputs","association","fit","freeze","collection","result"):
        p.add_argument(k,type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    calibrate_check()
    train,test,banned=(list(map(int,k.read_text().split())) for k in (args.training,args.seeds,args.exclusions))
    assert len(train)==48 and len(test)==24 and len(set(train+test))==72 and set(train+test).isdisjoint(banned)
    fit,freeze,association=map(read,(args.fit,args.freeze,args.association))
    assert freeze["fit_sha"]==digest(args.fit) and freeze["selected"]=="learned:12.0"
    sources={k:read(args.inputs/f"{k}.json") for k in INPUTS}
    shas={k:digest(args.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    assert shas==fit["input_shas"] and all(association["source"][k]==v for k,v in shas.items())
    assert set(train+test).isdisjoint(fit["trained_seeds"])
    assert set(train+test).isdisjoint(z for entry in sources.values() for z in entry["seeds"])
    recipe=read(args.inputs/"paced.json") | {
        "gate":sources["prior"]["chosen"]["gate"],"coefficients":sources["teacher"]["coefficients"],
        "opening_reuse":sources["teacher"]["opening_reuse"]}
    initial=([np.asarray(k) for k in fit["coefficients"]],np.asarray(fit["continuation"]["learned:12.0"]))
    library(DEV)
    totals,records={},[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        observed=list(pool.map(collect,[(s,sources,recipe,initial) for s in train]))
        data=[z for item in observed for z in item["pairs"]]
        split=estimate(data,False)
        forecasts={"fixed":(.06,.06),"calibrated-global":estimate(data,True),
                   PRIMARY:split,"no-slot":split}
        print("training",len(data),sum(not obs[-1] for obs in data),forecasts,flush=True)
        save_json(args.collection,{"input_shas":shas,"frozen_sha":digest(args.freeze),"seeds":train,
                                   "forecasts":forecasts,"runs":observed})
        jobs=[(s,sources,recipe,initial,association,forecasts) for s in test]
        for record in pool.map(work,jobs):
            records.append(record)
            for label,trajectory in record["simulation"].items():
                count=totals.setdefault(label,Counter())
                scores=trajectory["scores"]
                count.update(scores)
                count["attained"]+=scores["qualified"]>=18
            print(record["seed"],{k:v["scores"]["first"] for k,v in record["simulation"].items()},flush=True)
    scores=[{k:{"total":v["scores"]} for k,v in r["simulation"].items()} for r in records]
    result=paired(scores,PRIMARY,tuple(k for k in totals if k!=PRIMARY),"first",.2)
    selected=(result["delta_pp"]>=1. and result["ci95_pp"][0]>0. and
              all(totals[PRIMARY][k]>=totals["reserve"][k] for k in ("qualified","attained")))
    actual=[z for h in records for z in h["repeat"]]
    calibration={k:loss(actual,*rate)/len(actual) for k,rate in forecasts.items()}
    save_json(args.result,{"collection":digest(args.collection),"seeds":test,"totals":totals,
                          "loss":calibration,"observed_repeats":len(actual),"comparison":result,
                          "selected":selected,"runs":records})
    print({k:(v["first"],v["qualified"],v["attained"]) for k,v in totals.items()},flush=True)
    print(result,calibration,selected,flush=True)


if __name__=="__main__":
    main()
