"""Learn to start earlier from the later purchase behavior of development histories."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_panel_policy import library, specifications
from scripts.run_autonomy_affine_panel_rescue import RescueController
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD, STATES
from scripts.run_autonomy_protected_affine_control import Controller, fixture_forms, run_history
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

PRIMARY="learned-launch:16"
BOUNDARIES=(.15,.55,.88)


def bucket(p,certainty,cycle):
    unknown=sum(np.bincount(STATES[:,j],weights=p,minlength=20).max()<.85 for j in range(3))
    quantile=sum(certainty>=t for t in BOUNDARIES)
    return f"{unknown}|{quantile}",f"{unknown}|{quantile}|{int(cycle>=10)}"


def development_table(fit):
    assert "fit_sha" not in fit
    fee,weight=fit["chosen"]
    label=f"rescue:{fee}:{weight}"
    count=Counter()
    take=Counter()
    for seed,record in zip(fit["seeds"],fit["runs"],strict=True):
        data=fixture_forms(seed,DEV)
        stored={}
        watch=Controller("gain-fixed",16,0.,0.,DEV)
        for t,(scene,phase) in enumerate(zip(data,record[label]["cycles"],strict=True)):
            if phase["ticks"][0].get("decision")=="wait-ordinary":
                watch.begin(t,scene["slots"],stored,{})
                p=library(DEV).project(watch.p)[1]
                for group in bucket(watch.p,p,t):
                    count[group]+=1
                    take[group]+=any("proof" in row for row in phase["ticks"][1:])
            stored={k:tuple(a) for k,a,_ in phase["stored"]}
    return {k:[count[k],take[k]] for k in sorted(count)}


class LearnedLaunch(RescueController):
    def __init__(self,method,quota,fee,carry,forms,gate,table):
        super().__init__(method,quota,fee,carry,forms,gate)
        self.table=table

    def wait_open(self,certainty):
        if not super().wait_open(certainty):
            return False
        coarse,refined=bucket(self.p,certainty,self.cycle)
        fine=self.table.get(refined,(0,0))
        n,wins=fine if fine[0]>=6 else self.table.get(coarse,(0,0))
        return n<6 or (wins+2)/(n+4)<.62


def worker(args):
    seed,prior,fixed,panel,rescue,table=args
    frames=fixture_forms(seed,HELD)
    out={}
    gate=prior["gate"]
    for tag,kind,m,q,f,g,u in specifications("test",fixed,prior,panel):
        if tag not in ("screened-panel:16","panel-plan:16","guard-risk:20"):
            continue
        out[tag]=run_history(seed,HELD,m,f,g,q,frames,kind(m,q,f,g,HELD,u))
    fee,weight=rescue
    for tag,controller in (
        ("rescue:16",RescueController("rescue",16,fee,weight,HELD,gate)),
        (PRIMARY,LearnedLaunch("rescue",16,fee,weight,HELD,gate,table)),
    ):
        out[tag]=run_history(seed,HELD,"rescue",fee,weight,16,frames,controller)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("seeds","output","prior","control","panel","rescue"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    prior,control,panel,rescue=map(read,(a.prior,a.control,a.panel,a.rescue))
    signatures={k+"_sha":digest(getattr(a,k)) for k in ("prior","control","panel","rescue")}
    assert {n:rescue[n] for n in ("prior_sha","control_sha","panel_sha")}=={
        n:signatures[n] for n in ("prior_sha","control_sha","panel_sha")}
    seeds=list(map(int,a.seeds.read_text().split()))
    assert len(seeds)==len(set(seeds))==24
    assert not set(seeds)&{s for d in (prior,control,panel,rescue) for s in d["seeds"]}
    table=development_table(rescue)
    print("learned bins",table,flush=True)
    sums={}
    trials=[]
    library(HELD)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[(s,prior["chosen"],control["parameters"],panel["chosen"],rescue["chosen"],table) for s in seeds]
        for i,item in enumerate(pool.map(worker,jobs)):
            trials.append(item)
            for name,trial in item.items():
                sums.setdefault(name,Counter()).update(trial["scores"])
            print(i,{k:v["scores"]["first"] for k,v in item.items()},flush=True)
    save_json(a.output,{"totals":sums,"table":table,"seeds":seeds,"seed_sha":digest(a.seeds),
                        "runs":trials,**signatures})


if __name__=="__main__":
    main()
