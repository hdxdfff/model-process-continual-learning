"""Compare complementary legal scalar certificates on matched opening states."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import permutations
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV, OLD
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_physical_affine_capacity import certify
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.study_autonomy_affine_fresh_write import invoke
from scripts.study_autonomy_affine_lookahead import Menu
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_temporal_messages import MessageReserve
from scripts.study_autonomy_affine_temporal_survival import survival
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_partial_proofs import REPLIES
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_physical_affine_capacity import task_scope
from scripts.verify_autonomy_protected_affine_control import (
    apply_notice, condition, old_response, qualified, response,
)

TIMES=(4,7,10,13,17)
ACTIONS=tuple((role,key) for role in range(3) for key in ("slope","sum"))
MODELS=("paired-now","paired-best-order","greedy","static-complementary",
        "adaptive-complementary","adaptive-paired")
WEIGHT=8.
REMAINING=sum(t not in OLD for t in range(2,25))


def mask(code):
    port,kind=ACTIONS[code]
    return REPLIES[kind][:,port]


def close_gain(first,second,retained,active):
    port,kind=ACTIONS[first]
    other,other_kind=ACTIONS[second]
    return .65*float(port==other and kind!=other_kind and active[port] not in retained)


class Scalars:
    def __init__(self, p, stored, active):
        self.menu=Menu(DEV,p)
        self.codes=np.asarray([mask(id)[self.menu.support] for id in range(len(ACTIONS))])
        self.stored=stored
        self.active=active

    def split(self,w,action):
        tags=self.codes[action]
        active=w>0.
        for symbol in np.unique(tags[active]):
            yield w*(tags==symbol)

    def terminal(self,w,first,second):
        total=0.
        for row in self.split(w,second):
            total+=(REMAINING-1)*self.menu.reward(row)+self.menu.reward(row,WEIGHT)
        return total+close_gain(first,second,self.stored,self.active)*w.sum()

    def option_list(self,first,paired=False):
        if paired:
            return [first^1]
        return [a for a in range(len(ACTIONS)) if a!=first]

    def upfront(self,first):
        return sum(self.menu.reward(w) for w in self.split(self.menu.weight,first))

    def launch(self,name):
        p=self.menu.weight
        if name=="greedy":
            lead=max(range(len(ACTIONS)),key=lambda a:round(self.upfront(a),9))
            return lead,None
        if name in ("adaptive-complementary","adaptive-paired"):
            def value(first):
                allowed=self.option_list(first,name=="adaptive-paired")
                return self.upfront(first)+sum(max(self.terminal(row,first,b) for b in allowed)
                                               for row in self.split(p,first))
            return max(range(len(ACTIONS)),key=lambda a:round(value(a),9)),None
        options=list(permutations(range(len(ACTIONS)),2))
        if name in ("paired-now","paired-best-order"):
            options=[(a,a^1) for a in range(len(ACTIONS)) if name=="paired-best-order" or a%2==0]
        def value(pair):
            first,second=pair
            if name=="paired-now":
                return sum(self.menu.reward(z) for row in self.split(p,first) for z in self.split(row,second))
            return self.upfront(first)+sum(self.terminal(row,first,second) for row in self.split(p,first))
        return max(options,key=lambda a:round(value(a),9))

    def settle(self,name,first):
        p=self.menu.weight
        if name=="greedy":
            return max(self.option_list(first),key=lambda b:round(self.upfront(b),9))
        return max(self.option_list(first,name=="adaptive-paired"),
                   key=lambda b:round(self.terminal(p,first,b),9))


def play(seed,phase,scene,p,retained,source,first,second,name):
    state=retained.copy()
    posterior=p.copy()
    actions=[first,second]
    replies=[]
    recorded=[]
    tally=Counter()
    for tick,(sample,event) in enumerate(zip(scene["tasks"],source["ticks"],strict=True)):
        apply_notice(posterior,phase,event["arrivals"])
        form,x=task_scope(sample["task"],scene["aliases"])
        prediction=old_response(state,form,x) if sample["old"] else response(posterior,form,x)
        recorded.append(prediction)
        correct=int(prediction==sample["gold"])
        tally.update(first=correct,old=correct*int(sample["old"]),before_ordinary=correct*int(tick<7 and not sample["old"]))
        if tick>1:
            continue
        if actions[tick] is None:
            actions[tick]=Scalars(posterior,state,scene["slots"]).settle(name,first)
        code=actions[tick]
        port,kind=ACTIONS[code]
        observed=certify(scene["current"],port,kind)
        replies.append([port,kind,observed])
        condition(posterior,mask(code)==observed,0.)
        if tick==1 and code==(first^1):
            rules={k:v for r,k,v in replies}
            gain=rules["slope"]
            identity=scene["slots"][port]
            state[identity]=gain, (3*(rules["sum"]-gain))%5
    shown=library(DEV).project(posterior)[0]
    points=qualified(seed,phase,DEV,shown,scene["current"])
    tally.update(qualified=int(points>=18),panel=points,paid=2,primitives=4,
                 full=int(actions[1]==(actions[0]^1)),
                 new_full=int(actions[1]==(actions[0]^1) and scene["slots"][ACTIONS[actions[0]][0]] not in retained))
    return {"decisions":actions,"receipts":replies,"score":tally,"answers":recorded,"panel":shown}


def worker(job):
    seed,inputs,template,params,rates=job
    scenes=fixture_forms(seed,DEV)
    core=controllers(template,DEV,inputs,True)
    actor=MessageReserve(core,params,(6,True,True))
    actor.edge_stay=partial(survival,before=rates[0],after=rates[1])
    starting={}
    original=actor.begin

    def begin(phase,active,retained,written):
        original(phase,active,retained,written)
        if phase in TIMES:
            starting[phase]=actor.p.copy(),dict(retained),dict(written)

    actor.begin=begin
    trace=invoke(seed,scenes,actor)
    results=[]
    for phase in TIMES:
        scene=scenes[phase]
        p,stored,stamps=starting[phase]
        source=trace["cycles"][phase]
        intro=Scalars(p,stored,scene["slots"])
        states={}
        for label in MODELS:
            first,second=intro.launch(label)
            states[label]=play(seed,phase,scene,p,stored,source,first,second,label)
        pairs=[]
        for first,second in permutations(range(len(ACTIONS)),2):
            row=play(seed,phase,scene,p,stored,source,first,second,"fixed")
            pairs.append([first,second,row["score"]["first"],row["score"]["qualified"]])
        assert all(row["score"]["paid"]==2 for row in states.values())
        assert len({row["answers"][0] for row in states.values()})==1
        results.append({"phase":phase,"arms":states,"pairs":pairs,
                        "best_complete":max(q for a,b,q,_ in pairs if b==(a^1)),
                        "best_all":max(q for _,_,q,_ in pairs)})
    return {"seed":seed,"opening":trace,"treatments":results}


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("seeds","exclusions","inputs","fit","frozen","calibration","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    seeds,excluded=(list(map(int,f.read_text().split())) for f in (a.seeds,a.exclusions))
    assert len(seeds)==len(set(seeds))==16 and set(seeds).isdisjoint(excluded)
    inputs={k:read(a.inputs/f"{k}.json") for k in INPUTS}
    shas={k:digest(a.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    fit,frozen,calibration=map(read,(a.fit,a.frozen,a.calibration))
    assert shas==fit["input_shas"]==calibration["input_shas"]
    assert frozen["fit_sha"]==digest(a.fit) and calibration["frozen_sha"]==digest(a.frozen)
    assert set(seeds).isdisjoint(fit["trained_seeds"]+calibration["seeds"])
    assert set(seeds).isdisjoint(s for source in inputs.values() for s in source["seeds"])
    recipe=read(a.inputs/"paced.json")|{"gate":"none","coefficients":inputs["teacher"]["coefficients"],
                                             "opening_reuse":inputs["teacher"]["opening_reuse"]}
    params=([np.asarray(x) for x in fit["coefficients"]],np.asarray(fit["continuation"]["learned:12.0"]))
    rates=calibration["forecasts"]["calibrated-split"]
    library(DEV)
    records,totals=[],{}
    envelope=Counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[(s,inputs,recipe,params,rates) for s in seeds]
        for row in pool.map(worker,jobs):
            records.append(row)
            for case in row["treatments"]:
                complete,best=case["best_complete"],case["best_all"]
                envelope.update(best_complete=complete,best_all=best,changed=int(best>complete))
                for label,arm in case["arms"].items():
                    totals.setdefault(label,Counter()).update(arm["score"])
            print(row["seed"],{k:sum(c["arms"][k]["score"]["first"] for c in row["treatments"]) for k in MODELS},
                  flush=True)
    save_json(a.output,{"seeds":seeds,"input_shas":shas,"calibration":digest(a.calibration),"times":TIMES,
                        "totals":totals,"envelope":envelope,"runs":records})
    print(totals,envelope,flush=True)


if __name__=="__main__":
    main()
