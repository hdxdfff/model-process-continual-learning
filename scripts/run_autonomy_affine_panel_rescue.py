"""Reserve complete certificates for openings that remain unresolved after ordinary feedback."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_panel_policy import PanelOutput, library, specifications
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD, OLD, STATES
from scripts.run_autonomy_protected_affine_control import OPEN, fixture_forms, run_history
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

OPTIONS=(.70,.88)
INCREASES=(.12,.24)
PRIMARY="rescue:16"


class RescueController(PanelOutput):
    def wait_open(self,certainty):
        uncertain=sum(float(np.bincount(STATES[:,j],weights=self.p,minlength=20).max())<.85
                      for j in range(3))
        return uncertain<2

    def select(self,tick):
        if self.cycle<3 or self.spent==self.quota:
            return super().select(tick)
        if tick not in OPEN or len(self.certified)>=2:
            return None,"local-cap"
        future=19-self.cycle
        forced=self.quota-self.spent>2*future
        target=3+round((self.cycle-2)*(self.quota-3)/17)
        if not forced and self.spent>=target+1:
            return None,"reserve"
        domain=library(self.forms)
        certainty=domain.project(self.p)[1]
        if not forced and tick==0 and self.wait_open(certainty):
            return None,"wait-ordinary"
        if not forced and certainty>=self.fee:
            return None,"qualified-projection"
        if not forced and tick==14 and self.spent>=target-1:
            return None,"hold-end"
        available=tuple(j for j in range(3) if j not in self.certified)
        instant=self.value(available)
        consequence={j:domain.conditional(self.p,j)-certainty for j in available}
        remaining=sum(t not in OLD for t in range(tick+2,25))/19
        def rank(i):
            worth=.45*instant[i]*remaining+.55*consequence[i]
            return -round(worth,5),self.active[i] in self.stored,-self.exposure[self.active[i]],i
        choice=min(available,key=rank)
        if forced:
            return choice,"settle"
        if self.certified and consequence[choice]<self.carry:
            return None,"small-rescue"
        return choice,"rescue" if self.certified else "best-gain"


def configurations(stage,prior,control,panel,chosen):
    if stage=="fit":
        for threshold in OPTIONS:
            for required in INCREASES:
                yield f"rescue:{threshold}:{required}",RescueController,"rescue",16,threshold,required,prior["gate"]
    else:
        yield from specifications("test",control,prior,panel)
        yield PRIMARY,RescueController,"rescue",16,*chosen,prior["gate"]


def worker(job):
    seed,stage,prior,control,panel,chosen=job
    forms=DEV if stage=="fit" else HELD
    frames=fixture_forms(seed,forms)
    rows={}
    for label,ctor,mode,quota,fee,weight,gate in configurations(stage,prior,control,panel,chosen):
        author=ctor(mode,quota,fee,weight,forms,gate)
        piece=run_history(seed,forms,mode,fee,weight,quota,frames,author)
        assert piece["scores"]["certificates"]+author.ordinary_writes<=20
        rows[label]=piece
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","test"))
    p.add_argument("seeds",type=Path)
    p.add_argument("output",type=Path)
    for field in ("prior","control","panel","fit"):
        p.add_argument("--"+field,type=Path)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    prior,control,panel_data=map(read,(a.prior,a.control,a.panel))
    signatures={f+"_sha":digest(getattr(a,f)) for f in ("prior","control","panel")}
    assert {k:panel_data[k] for k in ("prior_sha","control_sha")}=={k:signatures[k] for k in ("prior_sha","control_sha")}
    seeds=list(map(int,a.seeds.read_text().split()))
    assert len(set(seeds))==len(seeds)==(12 if a.stage=="fit" else 24)
    assert not set(seeds)&set(set(prior["seeds"])|set(control["seeds"])|set(panel_data["seeds"]))
    fixed=read(a.fit) if a.stage=="test" else None
    if fixed:
        assert {k:fixed[k] for k in signatures}==signatures
        assert not set(seeds)&set(fixed["seeds"])
    chosen=fixed["chosen"] if fixed else None
    totals={}
    traces=[]
    library(DEV if a.stage=="fit" else HELD)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        req=[(s,a.stage,prior["chosen"],control["parameters"],panel_data["chosen"],chosen) for s in seeds]
        for i,report in enumerate(pool.map(worker,req)):
            for k,arm in report.items():
                summary=totals.setdefault(k,Counter())
                summary.update(arm["scores"])
                summary["qualifying_histories"]+=arm["scores"]["qualified"]>=18
            traces.append(report)
            print(i,{k:v["scores"]["qualified"] for k,v in report.items()},flush=True)
    if not fixed:
        def order(label):
            value=totals[label]
            _,threshold,gain=label.split(":")
            return (value["qualifying_histories"],value["qualified"],value["first"],
                    float(threshold),float(gain))
        chosen=list(map(float,max(totals,key=order).split(":")[1:]))
    result={"chosen":chosen,"seeds":seeds,"seed_sha":digest(a.seeds),"totals":totals,
            "runs":traces,**signatures}
    if fixed:
        result["fit_sha"]=digest(a.fit)
    save_json(a.output,result)


if __name__=="__main__":
    main()
