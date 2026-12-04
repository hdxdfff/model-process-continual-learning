"""Develop consolidation of ordinary observations under an aggregate write cap."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, HELD, LOOKUP, STATES
from scripts.run_autonomy_protected_affine_control import (
    CLEAN, LEGACY, MAX_PHASES, NOISY, SIZE, Controller, fixture_forms, run_history,
)
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

PRICES=(.035,.075,.12)
GATES=("confidence","robust")
POLICY="adaptive-gain"
CANDIDATE="adaptive-ordinary:16"
EXTRA=4


class ConsolidatingController(Controller):
    def __init__(self,method,quota,fee,carry,forms,gate="none"):
        super().__init__(method,quota,fee,carry,forms)
        self.gate=gate
        self.ordinary_writes=0

    def begin(self,cycle,active,stored,written):
        super().begin(cycle,active,stored,written)
        self.released=[]

    def observe(self,arrivals):
        super().observe(arrivals)
        if self.gate!="none":
            self.released.extend((form,x,symbol) for past,old,form,x,symbol in arrivals
                                 if past==self.cycle and not old)

    def select(self,tick):
        if self.method!=POLICY or self.cycle<3 or self.spent>=self.quota:
            return super().select(tick)
        if tick:
            return None,"fixed-clock"
        choices=self.value((0,1,2))
        lead=min(choices,key=lambda k:(-round(choices[k],7),k))
        if MAX_PHASES-self.cycle==self.quota-self.spent:
            return lead,"horizon-settle"
        if choices[lead]<self.fee:
            return None,"confidence-stop"
        return lead,"best-gain"

    def consolidate(self):
        if self.gate=="none" or self.ordinary_writes>=EXTRA or not self.released or self.cycle<3:
            return None
        masses=[np.bincount(STATES[:,i],weights=self.p,minlength=SIZE) for i in range(3)]
        noise=CLEAN if self.cycle<10 else NOISY
        odds=noise/(4*(1-noise))
        dropped=[]
        for form,x,symbol in self.released:
            p=self.p*np.where(LOOKUP[form,x]==symbol,1.,1./odds)
            dropped.append(p/p.sum())
        eligible=[]
        for role,part in enumerate(self.active):
            if role in self.certified or part in LEGACY:
                continue
            map_idx=int(np.argmax(np.round(masses[role],11)))
            atom=ATOMS[map_idx]
            mass=float(masses[role][map_idx])
            if mass<.90 or self.stored.get(part)==atom:
                continue
            relevant=STATES[:,role]==map_idx
            stability=min(float(p[relevant].sum()) for p in dropped)
            if self.gate=="robust" and stability<.80:
                continue
            eligible.append({"role":role,"atom":list(atom),"mass":mass,"omitted":stability,
                             "packets":len(self.released)})
        if not eligible:
            return None
        choice=max(eligible,key=lambda o:(round(o["mass"],11),round(o["omitted"],11),-o["role"]))
        self.ordinary_writes+=1
        return choice


def settings(stage,locked_fit,chosen=None):
    if stage=="fit":
        for fee in PRICES:
            for gate in (*GATES,"none"):
                yield f"adaptive:{fee}:{gate}",POLICY,16,fee,0.,gate
    else:
        lookups=locked_fit
        for method in ("cycle","random","recency","gain-fixed","guard-risk","guard-retain"):
            for quota in (16,20):
                fee,carry=lookups.get(method,(0.,0.))
                yield f"{method}:{quota}",method,quota,fee,carry,"none"
        yield "adaptive-gain:16",POLICY,16,chosen["matched_fee"],0.,"none"
        yield CANDIDATE,POLICY,16,chosen["candidate_fee"],0.,chosen["gate"]
        for method in ("gain-fixed","recency"):
            yield f"{method}-ordinary:16",method,16,0.,0.,chosen["gate"]


def history(args):
    seed,stage,locked,chosen=args
    forms=DEV if stage=="fit" else HELD
    frames=fixture_forms(seed,forms)
    out={}
    for tag,method,quota,fee,weight,gate in settings(stage,locked,chosen):
        ctl=ConsolidatingController(method,quota,fee,weight,forms,gate)
        out[tag]=run_history(seed,forms,method,fee,weight,quota,frames,ctl)
        assert out[tag]["scores"].get("ordinary_writes",0)==ctl.ordinary_writes
        assert out[tag]["scores"]["certificates"]+ctl.ordinary_writes<=20
    return out


def mark(scores,fee,gate):
    return (
        scores["qualifying_histories"],scores["qualified"],scores["first"],
        gate=="robust",-fee,
    )


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","test"))
    for field in ("seeds","output","control-fit"):
        p.add_argument(field if field!="control-fit" else "--"+field,type=Path)
    p.add_argument("--fit",type=Path)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    locked=read(a.control_fit)
    assert locked["reserved"]
    demand=12 if a.stage=="fit" else 24
    seeds=list(map(int,a.seeds.read_text().split()))
    assert len(set(seeds))==len(seeds)==demand and not set(seeds)&set(locked["seeds"])
    qualified_fit=None if a.stage=="fit" else read(a.fit)
    chosen=None if qualified_fit is None else qualified_fit["chosen"]
    if qualified_fit:
        assert qualified_fit["control_sha"]==digest(a.control_fit)
        assert not set(qualified_fit["seeds"])&set(seeds)
    totals={label:Counter() for label,*_ in settings(a.stage,locked["parameters"],chosen)}
    results=[]
    jobs=[(s,a.stage,locked["parameters"],chosen) for s in seeds]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for index,row in enumerate(pool.map(history,jobs)):
            for tag,trial in row.items():
                scores=trial["scores"]
                totals[tag].update(scores)
                totals[tag]["qualifying_histories"]+=scores["qualified"]>=18
            results.append(row)
            print(index,{k:(v["scores"]["first"],v["scores"]["qualified"]) for k,v in row.items()},flush=True)
    if chosen is None:
        best=max(((f,g) for f in PRICES for g in GATES),
                 key=lambda o:mark(totals[f"adaptive:{o[0]}:{o[1]}"],*o))
        matched=max(PRICES,key=lambda f:mark(totals[f"adaptive:{f}:none"],f,"none"))
        chosen={"candidate_fee":best[0],"gate":best[1],"matched_fee":matched}
    output={"chosen":chosen,"seeds":seeds,"seed_sha":digest(a.seeds),
            "control_sha":digest(a.control_fit),"totals":totals,"runs":results}
    if a.stage=="test":
        output["fit_sha"]=digest(a.fit)
    save_json(a.output,output)


if __name__=="__main__":
    main()
