"""Optimize a legally observable panel success probability under a fixed cost."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_consolidation import ConsolidatingController
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD, LOOKUP, STATES
from scripts.run_autonomy_affine_screened_consolidation import SCREENED, ScreenedController
from scripts.run_autonomy_protected_affine_control import MAX_PHASES, fixture_forms, run_history
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

PRIMARY="panel-plan:16"
THRESHOLDS=(.70,.88,.96)
MIX=(.35,.65)
WIDTH=16


class Panels:
    def __init__(self,forms):
        states=np.stack([LOOKUP[form,x] for form in forms for x in range(5)],axis=1)
        self.groups,self.labels=np.unique(states,axis=0,return_inverse=True)
        self.pass_curve=np.asarray([
            sum(comb(count,k)*comb(30-count,24-k) for k in range(18,25))/comb(30,24)
            for count in range(31)
        ])
        self.support={j:tuple(np.flatnonzero(STATES[:,j]==a) for a in range(20)) for j in range(3)}

    def project(self,p,sites=None):
        if sites is None:
            weight=np.bincount(self.labels,weights=p,minlength=len(self.groups))
        else:
            weight=np.bincount(self.labels[sites],weights=p[sites],minlength=len(self.groups))
        possible=np.flatnonzero(weight)
        groups=self.groups[possible]
        mass=weight[possible]
        marginal=np.stack([np.bincount(column,weights=mass,minlength=5) for column in groups.T])
        independent=np.argmax(np.round(marginal,11),axis=1)
        rank=np.lexsort((possible,-np.round(mass,12)))[:WIDTH]
        proposals=np.vstack((independent,groups[rank]))
        matches=(proposals[:,None,:]==groups[None,:,:]).sum(axis=2)
        values=self.pass_curve[matches]@mass
        selected=int(np.argmax(np.round(values,12)))
        return proposals[selected].tolist(),float(values[selected]),selected!=0

    def conditional(self,p,port):
        value=0.
        for branch in self.support[port]:
            if np.any(p[branch]):
                value+=self.project(p,branch)[1]
        return value


@lru_cache(maxsize=2)
def library(forms):
    return Panels(forms)


class PanelOutput(ScreenedController):
    def panel(self):
        return library(self.forms).project(self.p)[0]


class FullPanel(ConsolidatingController):
    def panel(self):
        return library(self.forms).project(self.p)[0]


class PanelController(PanelOutput):
    def select(self,tick):
        if self.cycle<3 or self.spent>=self.quota:
            return super().select(tick)
        if tick:
            return None,"fixed-clock"
        possible=(0,1,2)
        direct=self.value(possible)
        forecast=library(self.forms)
        opening=forecast.project(self.p)[1]
        if self.method=="panel-stop":
            scored=direct
            threshold_increase=.08
        else:
            risk={j:forecast.conditional(self.p,j) for j in possible}
            scored={j:self.carry*direct[j]+(1-self.carry)*(risk[j]-opening) for j in possible}
            threshold_increase=.12
        role=min(possible,key=lambda j:(-round(scored[j],5),self.active[j] in self.stored,
                                        -self.exposure[self.active[j]],j))
        if self.quota-self.spent==MAX_PHASES-self.cycle:
            return role,"horizon-settle"
        limit=3+round((self.cycle-2)*(self.quota-3)/17)+1
        if self.spent>=limit:
            return None,"reserve"
        increase=forecast.conditional(self.p,role)-opening if self.method=="panel-stop" else risk[role]-opening
        if opening>=self.fee and increase<threshold_increase and direct[role]<.08:
            return None,"panel-stop"
        return role,"best-gain"


class PanelAcquisition(PanelController):
    def panel(self):
        # This ablation retains the identical purchase controller and uses
        # independent per-question decisions for the submitted panel.
        return ConsolidatingController.panel(self)


def specifications(stage,baseline,ordinary,chosen):
    gate=ordinary["gate"]
    if stage=="fit":
        for threshold in THRESHOLDS:
            yield f"stop:{threshold}:1.0",PanelController,"panel-stop",16,threshold,1.,gate
            for mix in MIX:
                yield f"plan:{threshold}:{mix}",PanelController,"panel-plan",16,threshold,mix,gate
    else:
        cutoff=ordinary["threshold"]
        yield "screened-ordinary:16",ScreenedController,SCREENED,16,cutoff,0.,gate
        yield "screened-panel:16",PanelOutput,SCREENED,16,cutoff,0.,gate
        yield "fixed-ordinary:16",ConsolidatingController,"gain-fixed",16,0.,0.,gate
        yield "random:16",ConsolidatingController,"random",16,0.,0.,"none"
        yield "fixed:20",FullPanel,"gain-fixed",20,0.,0.,"none"
        yield "guard-risk:20",FullPanel,"guard-risk",20,*baseline["guard-risk"],"none"
        for kind in ("stop","plan"):
            fee,weight=chosen[kind]
            label="panel-"+kind
            yield f"{label}:16",PanelController,label,16,fee,weight,gate
        fee,weight=chosen["plan"]
        yield "panel-acquisition:16",PanelAcquisition,"panel-plan",16,fee,weight,gate


def develop(params):
    seed,stage,baseline,ordinary,chosen=params
    forms=DEV if stage=="fit" else HELD
    data=fixture_forms(seed,forms)
    result={}
    for label,kind,method,quota,fee,weight,gate in specifications(stage,baseline,ordinary,chosen):
        ctl=kind(method,quota,fee,weight,forms,gate)
        trial=run_history(seed,forms,method,fee,weight,quota,data,ctl)
        assert trial["scores"]["certificates"]+ctl.ordinary_writes<=20
        result[label]=trial
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","test"))
    p.add_argument("seeds",type=Path)
    p.add_argument("out",type=Path)
    for name in ("prior","control","fit"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    control,prior=read(a.control),read(a.prior)
    seeds=list(map(int,a.seeds.read_text().split()))
    assert len(seeds)==len(set(seeds))==(12 if a.stage=="fit" else 24)
    assert not set(seeds)&set(control["seeds"]+prior["seeds"])
    frozen=None if a.stage=="fit" else read(a.fit)
    if frozen:
        assert not set(seeds)&set(frozen["seeds"])
        assert frozen["prior_sha"]==digest(a.prior) and frozen["control_sha"]==digest(a.control)
    chosen=frozen["chosen"] if frozen else None
    totals={}
    runs=[]
    library(DEV if a.stage=="fit" else HELD)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[(s,a.stage,control["parameters"],prior["chosen"],chosen) for s in seeds]
        for i,row in enumerate(pool.map(develop,jobs)):
            for tag,trial in row.items():
                sums=totals.setdefault(tag,Counter())
                sums.update(trial["scores"])
                sums["qualifying_histories"]+=trial["scores"]["qualified"]>=18
            runs.append(row)
            print(i,{k:(v["scores"]["first"],v["scores"]["qualified"]) for k,v in row.items()},flush=True)
    if chosen is None:
        chosen={}
        for family in ("stop","plan"):
            def criterion(k):
                value=totals[k]
                _,fee,weight=k.split(":")
                return value["qualifying_histories"],value["qualified"],value["first"],float(fee),float(weight)
            chosen[family]=list(map(float,max((k for k in totals if k.startswith(family+":")),key=criterion).split(":")[1:]))
    result={"seeds":seeds,"seed_sha":digest(a.seeds),"prior_sha":digest(a.prior),
            "control_sha":digest(a.control),"chosen":chosen,"totals":totals,"runs":runs}
    if frozen:
        result["fit_sha"]=digest(a.fit)
    save_json(a.out,result)


if __name__=="__main__":
    main()
