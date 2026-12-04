"""Separate weak immediate query gain from confidence that the task is solved."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.run_autonomy_affine_consolidation import ConsolidatingController, GATES, settings
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD, VIEW
from scripts.run_autonomy_protected_affine_control import MAX_PHASES, fixture_forms, run_history
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

SCREENED="screened-gain"
PRIMARY="screened-ordinary:16"
THRESHOLDS=(.65,.80)


class ScreenedController(ConsolidatingController):
    def select(self,tick):
        if self.cycle<3 or self.spent==self.quota:
            return super().select(tick)
        if tick:
            return None,"fixed-clock"
        value=self.value((0,1,2))
        top=min(value,key=lambda i:(-round(value[i],5),self.active[i] in self.stored,
                                    -self.exposure[self.active[i]],i))
        if self.quota-self.spent==MAX_PHASES-self.cycle:
            return top,"horizon-settle"
        limit=3+round((self.cycle-2)*(self.quota-3)/17)+1
        if self.spent>=limit:
            return None,"reserve"
        confidence=float((self.p.astype("float32")@VIEW[self.forms]).reshape(-1,5).max(axis=1).mean())
        if confidence>=self.fee and value[top]<.10:
            return None,"qualified-stop"
        return top,"best-gain"


def plan(stage,prior,first,chosen):
    if stage=="fit":
        for f in THRESHOLDS:
            for gate in (*GATES,"none"):
                yield f"screened:{f}:{gate}",SCREENED,16,f,0.,gate
    else:
        yield from settings("test",prior,first)
        yield PRIMARY,SCREENED,16,chosen["threshold"],0.,chosen["gate"]
        yield "screened-gain:16",SCREENED,16,chosen["matched_threshold"],0.,"none"


def run(parameters):
    seed,stage,prior,first,chosen=parameters
    forms=DEV if stage=="fit" else HELD
    frames=fixture_forms(seed,forms)
    history={}
    for label,method,quota,rate,carry,gate in plan(stage,prior,first,chosen):
        kind=ScreenedController if method==SCREENED else ConsolidatingController
        ctl=kind(method,quota,rate,carry,forms,gate)
        history[label]=run_history(seed,forms,method,rate,carry,quota,frames,ctl)
    return history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","test"))
    p.add_argument("seed",type=Path)
    p.add_argument("output",type=Path)
    for k in ("control","ordinary","fit"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    control,ordinary=read(a.control),read(a.ordinary)
    assert ordinary["control_sha"]==digest(a.control)
    seeds=list(map(int,a.seed.read_text().split()))
    assert len(set(seeds))==len(seeds)==(12 if a.stage=="fit" else 24)
    assert set(seeds).isdisjoint(control["seeds"]+ordinary["seeds"])
    past=read(a.fit) if a.stage=="test" else None
    if past:
        assert past["control_sha"]==digest(a.control) and past["ordinary_sha"]==digest(a.ordinary)
        assert set(seeds).isdisjoint(past["seeds"])
    chosen=past["chosen"] if past else None
    totals={k:Counter() for k,*_ in plan(a.stage,control["parameters"],ordinary["chosen"],chosen)}
    runs=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for idx,record in enumerate(pool.map(run,[(s,a.stage,control["parameters"],ordinary["chosen"],chosen) for s in seeds])):
            for tag,arm in record.items():
                v=arm["scores"]
                totals[tag].update(v)
                totals[tag]["qualifying_histories"]+=v["qualified"]>=18
            runs.append(record)
            print(idx,{k:v["scores"]["first"] for k,v in record.items()},flush=True)
    if chosen is None:
        def rank(key):
            score=totals[key]
            _,threshold,gate=key.split(":")
            return (score["qualifying_histories"],score["qualified"],score["first"],
                    gate=="robust",float(threshold))
        pick=max((k for k in totals if not k.endswith(":none")),key=rank)
        baseline=max((k for k in totals if k.endswith(":none")),key=rank)
        _,threshold,gate=pick.split(":")
        chosen={"threshold":float(threshold),"gate":gate,"matched_threshold":float(baseline.split(":")[1])}
    result={"chosen":chosen,"totals":totals,"runs":runs,"seeds":seeds,"seed_sha":digest(a.seed),
            "ordinary_sha":digest(a.ordinary),"control_sha":digest(a.control)}
    if past:
        result["fit_sha"]=digest(a.fit)
    save_json(a.output,result)


if __name__=="__main__":
    main()
