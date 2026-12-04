"""Audit locked policies and held public suffixes without executing new policy choices."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from math import copysign, fsum, log, sqrt
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK,DELAY,EPOCHS,PERIOD,STEPS
from scripts.autonomy_composed_rank import TARGET,independent_answer,make_world
from scripts.probe_autonomy_composed_frontier_suffix import sample_tasks
from scripts.run_autonomy_composed_feedback import ARCHIVES
from scripts.run_autonomy_composed_rank import store
from scripts.train_autonomy_composed_full_policy import (
    ARMS,ENTROPY,FIRST,FIXED,RANDOM,RANKER,REFERENCE,RIDGE,SECOND,
    assess,examples,learn,train_recipe,
)
from scripts.verify_autonomy_composed_feedback import causal_rows,cost_effect,samples_by_history
from scripts.verify_autonomy_composed_full_frontier import correct
from scripts.verify_autonomy_verified_value_replay import ci,read,sha


CONTROLS=REFERENCE,FIXED,RANDOM,ENTROPY


def scalar_pick(features,b,reg):
    shape=reg["model"]
    votes=[]
    for a in range(4):
        x=[q-r for q,r in zip(features[a+1],features[b+1],strict=True)]
        mid=[(q+r)*.5 for q,r in zip(features[a+1],features[b+1],strict=True)]
        raw=x+[copysign(sqrt(abs(v)),v) for v in x]+[v*m for v,m in zip(x,mid,strict=True)]
        v=fsum(c*min(7.,max(-7.,d/s)) for c,d,s in zip(shape["coef"],raw,shape["scale"],strict=True))
        votes.append(round(v,9))
    i=votes.index(max(votes))
    return i if votes[i]>reg["gate"] else b


def validate_controller(h,cfg,model,nonce):
    world,truth=make_world(h["seed"],nonce,h["error_count"])
    gold=[independent_answer(x,truth) for x in world["tasks"]]
    tickets={t:[independent_answer(x,truth) for x in cards] for t,cards in world["offer"].items()}
    faults=set(truth["flipped"])
    assert cfg["faults"][str(h["seed"])]==h["error_count"] and set(h["arms"])==set(ARMS)
    for arm,r in h["arms"].items():
        assert r["restart"] and len(r["passage"])==len(r["exact_forecasts"])==EPOCHS*2
        causal_rows(r,gold,faults,tickets)
        changed=Counter()
        variants=() if arm==REFERENCE else ("first",) if arm==FIRST else ("second",) if arm==SECOND else ("first","second")
        use=model["ridge" if arm==RIDGE else "rank"]["frozen"]
        for (t,b,f,_),forecast in zip(r["passage"],r["exact_forecasts"],strict=True):
            assert t==forecast[0] and 0<=b<4
            assert b==min(range(4),key=lambda a:f[a+1][-2])
            clock="first" if t%PERIOD==CLOCK[0] else "second"
            expected=b
            if arm==FIXED:
                expected=(t//2)%4
            elif arm==RANDOM:
                expected=Random(f"full-budget-first-second:{h['seed']}:{t}").randrange(4)
            elif arm==ENTROPY:
                entropy=[round(-fsum(p*log(max(p,1e-40)) for p in k),10) for k in forecast[3]]
                expected=entropy.index(max(entropy))
            elif clock in variants:
                expected=scalar_pick(f,b,use[clock])
                changed[clock]+=int(expected!=b)
            assert r["records"][t][4]==expected,(t,expected,arm)
        for stage in ("first","second"):
            assert r["cost"].get(stage+"_changed",0)==changed[stage]
            tracked=EPOCHS if stage in variants and arm in (FIRST,SECOND,RANKER,RIDGE) else 0
            assert r["cost"].get(stage+"_tested",0)==tracked


def verify_training(origin,models):
    groups={label:[read(p) for p in sorted(origin.glob(f"{label}-4*.json"))] for label in ARCHIVES}
    for family,spec in models.items():
        cached={}
        for m in spec["alternatives"]:
            q,g=m["weight"],m["gate"]
            if q not in cached:
                cached[q]={key:learn(examples([r for s in key for r in groups[s]],True),q,family)
                           for n in (1,2,3) for key in combinations(tuple(groups),n)}
            for group in groups:
                expected=train_recipe(groups,q,g,family,cached[q],group)
                actual=assess(groups[group],expected)
                assert actual==m["folds"][group]
        chosen=spec["chosen"]
        q,g=chosen["weight"],chosen["gate"]
        assert q in cached
        actual=train_recipe(groups,q,g,family,cached[q])
        assert actual==spec["frozen"]
    print("All nested development folds and both final fits recreated.",flush=True)


def summarize_policy(rows,seed,models):
    n=len(rows)
    index=samples_by_history(rows,seed)
    corrects={a:np.asarray([h["arms"][a]["scores"]["first"] for h in rows]) for a in ARMS}
    best=max(CONTROLS,key=lambda a:corrects[a].sum())
    on_draw=np.maximum.reduce([corrects[a][index].sum(axis=1) for a in CONTROLS])
    by={}
    for a,current in corrects.items():
        records=[h["arms"][a] for h in rows]
        first=100*(current[index].sum(axis=1)-on_draw)/(n*STEPS)
        point=100*(current.sum()-corrects[best].sum())/(n*STEPS)
        baseline=[h | {"arms":{"target":h["arms"][a],REFERENCE:h["arms"][best]}} for h in rows]
        cost=cost_effect(baseline,"target",False,True,index)
        all_fees=cost_effect(baseline,"target",False,False,index)
        retained=np.array([sum(s["final"]) for s in records])
        wiped=np.array([sum(s["erased"]) for s in records])
        old0=np.array([sum(s["uncompressed"][:-1]) for s in records])
        old1=np.array([sum(s["final"][:-1]) for s in records])
        worst=min((j-i,r["seed"],e+1) for r,rec in zip(rows,records,strict=True)
                  for e,(i,j) in enumerate(zip(rec["uncompressed"][:-1],rec["final"][:-1],strict=True)))
        family="ridge" if a==RIDGE else "rank"
        extra=0
        if a in (RANKER,RIDGE,FIRST,SECOND):
            recipe=models[family]["frozen"]
            extra=8*sum(1+len(part["model"]["coef"])+len(part["model"]["scale"])
                        for part in (recipe["first"],recipe["second"]))
        resident=max(s["physical_peak"] for s in records)+extra
        assert resident<=128*1024
        by[a]={"first":[int(current.sum()),n*STEPS],"effect":ci(first,point),
               "layout_feedback":cost,"all_feedback":all_fees,
               "switches":[sum(r["cost"].get(stage+"_changed",0) for r in records) for stage in ("first","second")],
               "old_mean_delta":round(100*(old1-old0).sum()/(n*(EPOCHS-1)*24),8),
               "old_worst":[worst[1],worst[2],round(100*worst[0]/24,8)],
               "no_retrieval":round(100*(retained-wiped).sum()/(n*EPOCHS*24),8),
               "purchased":sum(r["cost"]["paid"] for r in records),
               "private_state":resident,"extra_controller_numeric_bytes":extra,
               "physical_development":bool(a in (RANKER,RIDGE,FIRST,SECOND) and point>0. and
                                            cost["feedback"][0]<cost["feedback"][1] and
                                            all_fees["attained"][0]>=all_fees["attained"][1])}
    return {"comparator":best,"histories":n,"arms":by}


def policy(study,source,retrain):
    for f,h in read(study/"input.json").items():
        assert sha(study/f)==h
    cfg=read(study/"plan.json")
    assert sha(source/"frontier-audit.json")==cfg["frozen_parent"]
    for f,h in cfg["train_files"].items():
        assert sha(source/f)==h
    model=read(study/"models.json")
    if retrain:
        verify_training(source,model)
    nonce=read(study/"draw.json")["nonce"]
    rows=[]
    for seed in cfg["seeds"]:
        h=read(study/f"program-{seed}.json")
        assert h["seed"]==seed
        validate_controller(h,cfg,model,nonce)
        rows.append(h)
    return {"commitment":sha(study/"input.json"), **summarize_policy(rows,cfg["bootstrap"],model)}


def diagnosis(states,source,old_nonce,new_nonce):
    seed=states["seed"]
    assert seed==source["seed"] and states["error_count"]==source["error_count"]
    w,h=make_world(seed,old_nonce,states["error_count"])
    checks=0
    out={"all":Counter(),"reference-first":Counter()}
    for entry, old in zip(states["cases"],source["cases"],strict=True):
        t=entry["t"]
        start=t-CLOCK[1]
        assert t==old["clock"]-CLOCK[0]+CLOCK[1] and entry["first"]==old["rule_first"]
        options=[independent_answer(n,h) for n in w["offer"][str(t)]]
        e=t//PERIOD
        for index in range(2):
            unseen=sample_tasks(w,t,seed,new_nonce,index)
            gold={q:independent_answer(unseen[q],h) for q in range(start,t-CLOCK[1]+PERIOD)}
            for route,original in zip(entry["routes"],old["routes"],strict=True):
                assert route["initial"]==original["initial"] and route["prefix"]==original["prefix"]
                prefix={r[0]:r[1] for r in original["before_second"]}
                sub=route["suffix"][index]
                hits=[]
                default=original["rule_second"]
                before=[correct(b["records"]) for b in original["branches"][1:]]
                def prefer(k):
                    b=original["branches"][k+1]["attainment"]
                    return before[k],-(b[1] if b else 27),-k
                winner=max(range(4),key=prefer)
                for k,r in enumerate(sub):
                    assert r["choice"]==k and len(r["records"])==len(r["panels"])==PERIOD-CLOCK[1]
                    p0=source["rule"]["attainment"][e]
                    reached=p0 if p0 is not None and p0[0]<old["clock"] else None
                    if reached is None:
                        for offset,panel in enumerate(original["panels"],old["clock"]):
                            if panel>=TARGET:
                                reached=[offset,max(0,offset-max(start,DELAY)+1)+1]
                                break
                    replies=prefix.copy()
                    for pos,(time,guess,actual,bit,choice,answer) in enumerate(r["records"]):
                        assert time==t+pos and actual==gold[time]
                        previous=time-DELAY
                        assert bit==((replies[previous]==gold[previous])^(previous in h["flipped"]))
                        assert (choice,answer)==((k,options[k]) if pos==0 else (None,None))
                        replies[time]=guess
                        if reached is None and r["panels"][pos]>=TARGET:
                            reached=[time,max(0,time-max(start,DELAY)+1)+2]
                        checks+=1
                    assert r["attainment"]==reached
                    hits.append(correct(r["records"]))
                agrees=[]
                for a,b in combinations(range(4),2):
                    p,q=before[a]-before[b],hits[a]-hits[b]
                    if p and q:
                        agrees.append(int(p*q>0))
                x=Counter(states=1,original_improvement=before[winner]-before[default],
                          out_of_sample_improvement=hits[winner]-hits[default],
                          retrospective_improvement=max(hits)-hits[default],
                          agreements=sum(agrees),comparable=len(agrees),
                          unique_original_best=int(before.count(max(before))==1),
                          chosen_remains_best=int(hits[winner]==max(hits)))
                now,ref=sub[winner]["attainment"],sub[default]["attainment"]
                x.update(new_attained=int(now is not None),ref_attained=int(ref is not None))
                if now is not None and ref is not None:
                    x.update(joint=1,new_fee=now[1],ref_fee=ref[1])
                out["all"].update(x)
                if route["initial"]==old["rule_first"]:
                    out["reference-first"].update(x)
    return out,checks


def suffix(study,source):
    m=read(study/"plan.json")
    assert sha(source/"input.json")==m["parent"]
    for f,h in read(study/"input.json").items():
        assert sha(study/f)==h
    cfg=read(source/"plan.json")
    seed0=read(source/"draw.json")["nonce"]
    seed1=read(study/"draw.json")["nonce"]
    rows=[read(study/f"program-{s}.json") for s in cfg["seeds"]]
    bootstrap=samples_by_history(rows,m["bootstrap"])
    scores={key:[] for key in ("all","reference-first")}
    total=0
    for h in rows:
        key=f"program-{h['seed']}.json"
        assert sha(source/key)==m["rows"][key]
        result,count=diagnosis(h,read(source/key),seed0,seed1)
        total+=count
        for a,r in result.items():
            scores[a].append(r)
    aggregate={}
    for name,data in scores.items():
        acc=Counter()
        for r in data:
            acc.update(r)
        n=acc["states"]*(PERIOD-CLOCK[1])
        diff=np.asarray([r["out_of_sample_improvement"] for r in data])
        sims=np.asarray([r["states"]*(PERIOD-CLOCK[1]) for r in data])
        aggregate[name]=dict(acc)|{"transferred_effect":ci(100*diff[bootstrap].sum(axis=1)/sims[bootstrap].sum(axis=1),
                                                            100*diff.sum()/n)}
    return {"commitment":sha(study/"input.json"),"checked_future_responses":total,"suffixes":aggregate}


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("mode",choices=("policy","suffix"))
    a.add_argument("study",type=Path)
    a.add_argument("source",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--retrain",action="store_true")
    p=a.parse_args()
    r=policy(p.study,p.source,p.retrain) if p.mode=="policy" else suffix(p.study,p.source)
    store(p.out,r)
    print(r,flush=True)
