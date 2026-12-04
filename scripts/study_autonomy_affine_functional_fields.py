"""Measure two-primitive relational receipts on exactly matched opening states."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import permutations, product
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, STATES
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_physical_affine_capacity import certify, evaluate
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.study_autonomy_affine_complementary_fields import ACTIONS as SCALARS
from scripts.study_autonomy_affine_complementary_fields import REMAINING, TIMES, mask
from scripts.study_autonomy_affine_fresh_write import invoke
from scripts.study_autonomy_affine_lookahead import Menu
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_temporal_messages import MessageReserve
from scripts.study_autonomy_affine_temporal_survival import survival
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_physical_affine_capacity import task_scope
from scripts.verify_autonomy_protected_affine_control import (
    apply_notice, condition, old_response, qualified, response,
)

RELATIONS=tuple((a,b,x) for (a,b),x in product(permutations(range(3),2),range(2)))
TICKETS=tuple(("scalar",role,kind) for role,kind in SCALARS)+tuple(("compose",*v) for v in RELATIONS)
ARMS=("packed","scalar-adaptive","all-greedy","all-static","all-adaptive")
RENDER=np.asarray(ATOMS)[STATES]


@lru_cache(maxsize=len(TICKETS))
def projection(key):
    if key<6:
        return mask(key)
    a,b,x=RELATIONS[key-6]
    temporary=(RENDER[:,a,0]*x+RENDER[:,a,1])%5
    return (RENDER[:,b,0]*temporary+RENDER[:,b,1])%5


def delivery(scene,key):
    if key<6:
        role,kind=SCALARS[key]
        return certify(scene["current"],role,kind)
    a,b,x=RELATIONS[key-6]
    return evaluate(scene["current"],str(a)+str(b),x)


def complete(a,b):
    return a<6 and b==(a^1)


class Planner:
    def __init__(self,p,known,ports):
        self.menu=Menu(DEV,p)
        self.values=np.stack([projection(k)[self.menu.support] for k in range(len(TICKETS))])
        self.slots=known
        self.ports=ports

    def split(self,weight,k):
        tags=self.values[k]
        return tuple(weight*(tags==value) for value in np.unique(tags[weight>0.]))

    def early(self,w,k):
        return sum(self.menu.reward(q) for q in self.split(w,k))

    def choices(self,label,first=None):
        n=6 if label in ("packed","scalar-adaptive") else len(TICKETS)
        if label=="packed" and first is not None:
            return [first^1]
        return [i for i in range(n) if i!=first]

    def final(self,p,a,b):
        score=sum((REMAINING-1)*self.menu.reward(w)+self.menu.reward(w,8.) for w in self.split(p,b))
        if complete(a,b) and self.ports[a//2] not in self.slots:
            score+=.65*float(p.sum())
        return score

    def launch(self,label):
        w=self.menu.weight
        pool=self.choices(label)
        if label=="packed":
            pool=pool[::2]
        if label=="all-greedy":
            return max(pool,key=lambda k:round(self.early(w,k),9)),None
        if label=="all-static":
            evals=[]
            for first in pool:
                groups=self.split(w,first)
                quick=self.early(w,first)
                for next_ in self.choices(label,first):
                    value=quick+sum(self.final(m,first,next_) for m in groups)
                    evals.append((first,next_,value))
            a,b,v=max(evals,key=lambda row:round(row[2],9))
            return a,b
        def dynamic(first):
            return self.early(w,first)+sum(max(self.final(m,first,b) for b in self.choices(label,first))
                                           for m in self.split(w,first))
        return max(pool,key=lambda k:round(dynamic(k),9)),None

    def second(self,label,first):
        options=self.choices(label,first)
        if label=="all-greedy":
            value=lambda k:self.early(self.menu.weight,k)
        else:
            value=lambda k:self.final(self.menu.weight,first,k)
        return max(options,key=lambda k:round(value(k),9))


def attend(seed,period,scene,p,stored,cycle,first,second,label):
    dist=p.copy()
    bank=dict(stored)
    chosen=[first,second]
    reading=[]
    payload=[]
    score=Counter()
    for t,(row,approved) in enumerate(zip(scene["tasks"],cycle["ticks"],strict=True)):
        apply_notice(dist,period,approved["arrivals"])
        form,x=task_scope(row["task"],scene["aliases"])
        guess=old_response(bank,form,x) if row["old"] else response(dist,form,x)
        hit=int(guess==row["gold"])
        score.update(first=hit,early=hit*int(t<7 and not row["old"]),old=hit*int(row["old"]))
        payload.append(guess)
        if t>=2:
            continue
        if chosen[t] is None:
            chosen[t]=Planner(dist,stored,scene["slots"]).second(label,first)
        ticket=chosen[t]
        receipt=delivery(scene,ticket)
        reading.append(receipt)
        condition(dist,projection(ticket)==receipt,0.)
        if t==1 and complete(first,ticket):
            fields={SCALARS[c][1]:v for c,v in zip(chosen,reading,strict=True)}
            gain=fields["slope"]
            bank[scene["slots"][ticket//2]]=gain,3*(fields["sum"]-gain)%5
    shown=library(DEV).project(dist)[0]
    mark=qualified(seed,period,DEV,shown,scene["current"])
    score.update(paid=2,primitives=4,qualified=int(mark>=18),panel=mark,
                 composed=sum(x>=6 for x in chosen),completed=int(complete(*chosen)))
    return {"chosen":chosen,"replies":reading,"scores":score,"answers":payload,"panel":shown}


def work(job):
    seed,sources,recipe,prior,rates=job
    worlds=fixture_forms(seed,DEV)
    actor=MessageReserve(controllers(recipe,DEV,sources,True),prior,(6,True,True))
    actor.edge_stay=partial(survival,before=rates[0],after=rates[1])
    begin=actor.begin
    openings={}
    def capture(phase,keys,stored,writes):
        begin(phase,keys,stored,writes)
        if phase in TIMES:
            openings[phase]=actor.p.copy(),dict(stored)
    actor.begin=capture
    factual=invoke(seed,worlds,actor)
    evidence=[]
    for phase in TIMES:
        scene=worlds[phase]
        p,stored=openings[phase]
        source=factual["cycles"][phase]
        planner=Planner(p,stored,scene["slots"])
        arms={}
        for label in ARMS:
            first,second=planner.launch(label)
            arms[label]=attend(seed,phase,scene,p,stored,source,first,second,label)
        paths=[]
        for a,b in permutations(range(len(TICKETS)),2):
            report=attend(seed,phase,scene,p,stored,source,a,b,"fixed")["scores"]
            paths.append([a,b,report["first"],report["qualified"]])
        envelope=[max(v for a,b,v,_ in paths if max(a,b)<limit) for limit in (6,len(TICKETS))]
        evidence.append({"phase":phase,"arms":arms,"upper":envelope,"fixed":paths})
    return {"seed":seed,"factual":factual,"evidence":evidence}


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("seeds","exclusions","inputs","fit","frozen","calibration","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    seeds,old=(list(map(int,v.read_text().split())) for v in (a.seeds,a.exclusions))
    assert len(seeds)==len(set(seeds))==12 and set(seeds).isdisjoint(old)
    source={k:read(a.inputs/f"{k}.json") for k in INPUTS}
    shas={k:digest(a.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    fit,freeze,calibration=map(read,(a.fit,a.frozen,a.calibration))
    assert shas==fit["input_shas"]==calibration["input_shas"]
    assert freeze["fit_sha"]==digest(a.fit) and calibration["frozen_sha"]==digest(a.frozen)
    assert set(seeds).isdisjoint(fit["trained_seeds"]+calibration["seeds"])
    assert set(seeds).isdisjoint(s for v in source.values() for s in v["seeds"])
    prior=([np.asarray(p) for p in fit["coefficients"]],np.asarray(fit["continuation"]["learned:12.0"]))
    common=read(a.inputs/"paced.json")|{"gate":"none","coefficients":source["teacher"]["coefficients"],
                                             "opening_reuse":source["teacher"]["opening_reuse"]}
    rates=calibration["forecasts"]["calibrated-split"]
    library(DEV)
    totals,run={},[]
    cap=[0,0]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(work,[(s,source,common,prior,rates) for s in seeds]):
            run.append(row)
            for point in row["evidence"]:
                for index,value in enumerate(point["upper"]):
                    cap[index]+=value
                for k,result in point["arms"].items():
                    totals.setdefault(k,Counter()).update(result["scores"])
            print(row["seed"],{k:sum(p["arms"][k]["scores"]["first"] for p in row["evidence"]) for k in ARMS},
                  flush=True)
    save_json(a.output,{"seeds":seeds,"basis":shas,"calibration":digest(a.calibration),
                        "menu":TICKETS,"totals":totals,"upper":cap,"runs":run})
    print(totals,cap,flush=True)


if __name__=="__main__":
    main()
