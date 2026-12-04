"""Test chronological learning and rule controls with the same bounded pair store."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from scripts.autonomy_affine_associations import CAPACITY, WIDTH, best_association, ingest
from scripts.run_autonomy_affine_contiguous_belief import Contiguous
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD
from scripts.run_autonomy_affine_retention_value import make_controller
from scripts.run_autonomy_affine_value_policy import INPUTS, worker as controls
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.study_autonomy_affine_trajectory_receipts import start_controller
from scripts.study_autonomy_affine_value_pacing import PacedValue
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

PRIMARY,RULE,PACE="association-paced:16","association-screened:16","paced-value:16"
OPTIONS=tuple(product((4,7),(.002,.025)))
COUNTS=("pair_applied","anchored","cross_gap")


class AssociationPolicy(Contiguous):
    def __init__(self,core,mix,cutoff,horizon,minimum):
        super().__init__(core,mix,cutoff)
        self.horizon=horizon
        self.minimum=minimum
        self.factors={}
        self.metrics=Counter()
        self.peak=0

    def begin(self,phase,ports,retained,written):
        ctl=self.controller
        if phase not in (0,10):
            seen=ctl.exposure.copy()
            seen.update(ports)
            self.factors=ingest(self.factors,(ctl.active,ctl.p),phase,self.mix,self.horizon,self.minimum,seen)
        else:
            self.factors={}
        self.peak=max(self.peak,sum(r[2].nbytes for r in self.factors.values()))
        assert self.peak<=4*CAPACITY*WIDTH**2
        super().begin(phase,ports,retained,written)
        ctl.p,chosen=best_association(ctl.p,ports,retained,self.factors,phase,.45)
        if chosen is not None:
            self.metrics.update(pair_applied=1,anchored=chosen["anchored"],cross_gap=chosen["age"]>1)


def worker(request):
    seed,held,sources,recipe,params=request
    forms=HELD if held else DEV
    frames=fixture_forms(seed,forms)
    old=controls((seed,sources,recipe["price"],sources["adjacent"]["table"])) if held else {}
    variants=[(PRIMARY,params),(RULE,params)] if held else [(f"{h}:{x}",(h,x)) for h,x in OPTIONS]
    for label,params in ((PACE,None),*variants):
        base=start_controller(recipe,forms,PacedValue)
        if label==RULE:
            core=make_controller("screened-panel:16",sources,forms,sources["adjacent"]["table"])
        else:
            core=base.controller
        actor=base if params is None else AssociationPolicy(core,*recipe["opening_reuse"],*params)
        result=run_history(seed,forms,actor.method,actor.fee,actor.carry,actor.quota,frames,actor)
        result.update(bridge_reuses=actor.reuses,recent_reuses=0)
        if params is not None:
            result.update({key:actor.metrics[key] for key in COUNTS},peak_pair_bytes=actor.peak)
        old[label]=result
    return old


def run(a):
    source={k:read(getattr(a,k)) for k in INPUTS}
    hashes={k:digest(getattr(a,k)) for k in (*INPUTS,"paced","diagnosis")}
    parent=read(a.paced)
    diagnosis=read(a.diagnosis)
    assert diagnosis["fixed_opening_and_receipts"] and diagnosis["pair_bytes"]==4800
    assert all(parent[k+"_sha"]==hashes[k] for k in INPUTS)
    recipe={**parent,"gate":source["prior"]["chosen"]["gate"],"coefficients":source["teacher"]["coefficients"],
            "opening_reuse":source["teacher"]["opening_reuse"]}
    held=a.stage=="test"
    seeds=list(map(int,a.seeds.read_text().split()))
    used={n for obj in source.values() for n in obj["seeds"]}
    params=None
    if held:
        fit=read(a.fit)
        assert fit["source"]==hashes
        used.update(fit["seeds"])
        params=fit["chosen"]
    assert len(set(seeds))==len(seeds)==(24 if held else 12) and used.isdisjoint(seeds)
    library(HELD if held else DEV)
    totals,paths={},[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,runs in enumerate(pool.map(worker,[(s,held,source,recipe,params) for s in seeds])):
            paths.append(runs)
            for tag,result in runs.items():
                t=totals.setdefault(tag,Counter())
                t.update(result["scores"])
                t.update({k:result.get(k,0) for k in (*COUNTS,"bridge_reuses","recent_reuses")})
                t["peak_pair_bytes"]=max(t["peak_pair_bytes"],result.get("peak_pair_bytes",0))
                t["qualifying_histories"]+=result["scores"]["qualified"]>=18
            print(i,{k:(v["scores"]["first"],v["scores"]["qualified"],v.get("pair_applied",0))
                     for k,v in runs.items()},flush=True)
    if not held:
        def key(tag):
            s=totals[tag]
            return s["qualified"]>=216,s["first"],s["qualified"],tag
        h,q=max((k for k in totals if k!=PACE),key=key).split(":")
        params=[int(h),float(q)]
    return {"source":hashes,"seeds":seeds,"chosen":params,"seed_sha":digest(a.seeds),
            "fit_sha":digest(a.fit) if held else None,"totals":totals,"runs":paths}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","test"))
    p.add_argument("seeds",type=Path)
    p.add_argument("output",type=Path)
    for k in (*INPUTS,"paced","diagnosis","fit"):
        p.add_argument("--"+k,type=Path,required=k!="fit")
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    save_json(a.output,run(a))


if __name__=="__main__":
    main()
