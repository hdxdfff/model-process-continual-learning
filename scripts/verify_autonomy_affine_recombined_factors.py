"""Independently score the recombined workflow programs and proof decisions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import (
    ARMS,ATOMS,DELAY,DEV,HAZARD,HELD,LINKS,NOISE,OLD,P,REGIMES,SIZE,STATES,TICKETS,WEAK,WEIGHTS,WIDTH,WINDOWS,generate,
)
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest,read


def affine(key, operators):
    gain, intercept=1,0
    for letter in reversed(operators):
        a,b=ATOMS[key[int(letter)]]
        intercept=(gain*b+intercept)%P
        gain=gain*a%P
    return gain,intercept


def output(key, word, initial):
    a,b=affine(key,word)
    return (a*initial+b)%P


def feedback(key, query):
    kind,part,x=query
    a,b=affine(key, str(part))
    if kind=="slope":
        return a
    if kind=="sum":
        return (a+2*b)%P
    return (a*x+b)%P


def read_public(task,aliases):
    rename={alias:str(i) for i,alias in enumerate(aliases)}
    order="".join(rename[c] for c in task["calls"])
    if task["domain"]=="tool":
        return order,task["input"]
    entries=[v for name,v in task["cells"] if name==task["choose"]]
    assert len(entries)==1
    return order,entries[0]


ROOT=np.repeat(1/len(STATES),len(STATES))
SCOPE={(p,x):np.array([output(k,p,x) for k in STATES],dtype=np.int8) for p,x in product(DEV+HELD,range(P))}
RECEIPTS=np.array([[feedback(k,q) for k in STATES] for q in TICKETS],dtype=np.int8)
FIELDS={(str(j),x):np.array([output(k,str(j),x) for k in STATES],dtype=np.int8)
        for j,x in product(range(3),range(P))}
FEATURES={f:np.column_stack([SCOPE[p,x]==j for p,x in product(f,range(P)) for j in range(P)]).astype(np.float32)
          for f in (DEV,HELD)}
FUTURE=np.column_stack([FIELDS[p,x]==b for p,x in FIELDS for b in range(P)]).astype(np.float32)


def checked_probabilities(posterior, labels, submitted):
    votes=np.bincount(labels,weights=posterior,minlength=P)
    guess=int(np.argmax(np.round(votes,11)))
    if guess!=submitted:
        assert votes.max()-votes[submitted]<=1.02e-11
        return 1
    return 0


def ranked(weights, options, forms, policy, bonus):
    index=np.flatnonzero(weights)
    columns=RECEIPTS[np.ix_(options,index)]
    leaf=(columns[:,None,:]==np.arange(P)[None,:,None])*weights[index]
    if policy=="tree-entropy":
        amounts=leaf.sum(axis=2)
        values=-(amounts*np.log(np.maximum(amounts,1e-180))).sum(axis=1)
    else:
        matrix=leaf.reshape(len(options)*P,-1).astype(np.float32)
        now=(matrix@FEATURES[forms][index]).reshape(len(options),P,-1,P)
        values=now.max(axis=-1).sum(axis=1).mean(axis=1)
        if policy=="candidate":
            future=(matrix@FUTURE[index]).reshape(len(options),P,-1,P)
            values=values+bonus*future.max(axis=-1).sum(axis=1).mean(axis=1)
    return dict(zip(options,(float(v) for v in values),strict=True))


class MarginalMemory:
    def __init__(self, policy):
        self.kind=policy
        self.memory={}
        self.single=defaultdict(lambda:np.repeat(1/SIZE,SIZE))
        self.edge={}

    def open(self,slots,registered=None):
        if self.kind in ("fixed","random","reset"):
            return ROOT.copy(),[]
        if self.kind=="snapshot":
            w=self.memory.get(slots,ROOT)
            return (1-HAZARD)*w+HAZARD*ROOT,[]
        local=np.asarray([(1-HAZARD)*self.single[k]+HAZARD/SIZE for k in slots])
        mix=local[0][STATES[:,0]]*local[1][STATES[:,1]]*local[2][STATES[:,2]]
        candidate=[]
        if self.kind!="product":
            for i,j in LINKS:
                lookup=(slots[i],slots[j])
                if lookup not in self.edge:
                    continue
                baseline=local[i][:,None]*local[j][None,:]
                target=.96*self.edge[lookup]+.04*baseline
                for _ in range(7):
                    target*=np.divide(local[i],target.sum(axis=1))[:,None]
                    target*=np.divide(local[j],target.sum(axis=0))[None,:]
                lift=target/baseline
                score=float(np.vdot(target,np.log(lift)))
                if score>1e-8:
                    candidate.append((-score,i,j,lift))
        ordered=sorted(candidate,key=lambda x:x[:3])[:2]
        selected=ordered
        if registered is not None and [[i,j] for _,i,j,_ in ordered]!=registered:
            choices={item[1:3]:item for item in candidate}
            assert len(registered)==len(ordered)
            selected=[choices[tuple(pair)] for pair in registered]
            assert all(abs(a[0]-b[0])<=1e-11 for a,b in zip(selected,ordered,strict=True)), (
                slots,registered,[(i,j,score) for score,i,j,_ in ordered]
            )
        for _,i,j,lift in selected:
            mix*=lift[STATES[:,i],STATES[:,j]]
        return mix/mix.sum(),[[i,j] for _,i,j,_ in selected]

    def save(self,slots,weights):
        if self.kind=="snapshot":
            self.memory[slots]=weights.copy()
        if self.kind in ("product","tree","tree-entropy","candidate"):
            for i,node in enumerate(slots):
                self.single[node]=np.bincount(STATES[:,i],weights=weights,minlength=SIZE)
            if self.kind!="product":
                for i,j in LINKS:
                    key=SIZE*STATES[:,i].astype(int)+STATES[:,j]
                    self.edge[slots[i],slots[j]]=np.bincount(key,weights=weights,minlength=SIZE**2).reshape(SIZE,SIZE)


def verify_case(seed,world,forms,kind,bonus,test):
    memory=MarginalMemory(kind)
    review=ROOT.copy()
    queue=defaultdict(list)
    rand=Random(seed^0x2D951C0)
    counts=Counter()
    past_points=set()
    past_groups=set()
    drift=0.
    best=Counter()
    last=Counter()
    for phase,(case,entry) in enumerate(zip(world,test["episodes"],strict=True)):
        slots=case["slots"]
        prior,pairs=memory.open(slots)
        if pairs!=entry["edges"]:
            prior,pairs=memory.open(slots,entry["edges"])
            counts["edge_ties"]+=1
        assert pairs==entry["edges"]
        fraction=.08+.86/(1+np.exp(-drift)) if kind not in ("fixed","random","reset") else 0.
        assert abs(fraction-entry["reuse"])<3e-10
        start=(1-fraction)*ROOT+fraction*prior
        evidence=np.ones(len(STATES))
        used=set()
        novel=slots not in past_groups
        compositional=novel and all(j in past_points for j in slots)
        assert novel!=case["combination_seen"]
        for tick,(question,action) in enumerate(zip(case["tasks"],entry["choices"],strict=True)):
            absolute=phase*WIDTH+tick
            assert action["arrivals"]==queue.pop(absolute,[])
            for generated,legacy,p,x,value in action["arrivals"]:
                mask=SCOPE[p,x]!=value
                if legacy:
                    review[mask]*=.001
                    review/=review.sum()
                elif generated==phase:
                    evidence[mask]*=NOISE/((1-NOISE)*(P-1)) if phase>=10 else .001
                else:
                    counts["expired"]+=1
            scope=read_public(question["task"],case["aliases"])
            legacy=tick in OLD
            true_key=case["legacy" if legacy else "active"]
            gold=output(true_key,*scope)
            assert gold==question["gold"]
            observed=action["answer"]
            posterior=start*evidence
            posterior/=posterior.sum()
            counts["readout_ties"]+=checked_probabilities(review if legacy else posterior,SCOPE[scope],observed)
            good=observed==gold
            counts.update(first=int(good),old=int(legacy and good),novel_first=int(not legacy and novel and good),
                          novel_total=int(not legacy and novel))
            counts["previous_components_total"]+=not legacy and compositional
            counts["previous_components_correct"]+=not legacy and compositional and good
            if tick in WEAK:
                response=question["ordinary"]
                assert response==gold or (phase>=10 and not legacy)
                counts["bad"]+=response!=gold
                queue[absolute+DELAY].append([phase,legacy,*scope,response])
            if tick in WINDOWS:
                k,y=action["proof"]
                options=[v for v in range(len(TICKETS)) if v not in used]
                assert k in options and y==feedback(case["active"],TICKETS[k])
                if kind=="fixed":
                    assert k==min(options,key=lambda j:(j-phase-tick)%len(TICKETS))
                elif kind=="random":
                    assert k==rand.choice(options)
                else:
                    profit=ranked(posterior,options,forms,kind,bonus)
                    expected=min(profit,key=lambda j:(-round(profit[j],7),j))
                    if k!=expected:
                        assert profit[expected]-profit[k]<=2.6e-7,(seed,phase,tick,kind,k,expected,profit)
                        counts["proof_ties"]+=1
                used.add(k)
                evidence[RECEIPTS[k]!=y]=0.
                counts.update(proofs=1,primitives=2)
            else:
                assert "proof" not in action
        held=start*evidence
        memory.save(slots,held/held.sum())
        drift=float(np.clip(.65*drift+np.log((prior@evidence)/(ROOT@evidence)),-12,12))
        for scope,y in zip(product(DEV,range(P)),entry["old_panel"],strict=True):
            counts["readout_ties"]+=checked_probabilities(review,SCOPE[scope],y)
            last[str(scope)]=int(y==output(case["legacy"],*scope))
            best[str(scope)]=max(best[str(scope)],last[str(scope)])
        past_points.update(slots)
        past_groups.add(slots)
    assert all(counts[x]==n for x,n in test["scores"].items())
    assert counts["primitives"]==80 and counts["proofs"]==40
    return counts,{t:[best[t],last[t]] for t in best}


def work(args):
    i,s,forms,bonus,branches,dev=args
    world=list(generate(s,REGIMES[i%3],forms))
    values={}
    keep={}
    for k,arm in branches.items():
        summary,earlier=verify_case(s,world,forms,"candidate" if dev else k,float(k) if dev else bonus,arm)
        values[k]=summary
        keep[k]=earlier
    return values,keep


def inspect(root,workers):
    fit,final=(read(root/f) for f in ("fit.json","results.json"))
    train,test=(list(map(int,(root/f).read_text().split())) for f in ("fit-seeds.txt","test-seeds.txt"))
    assert len(set(train))==9 and len(set(test))==18 and not set(train)&set(test)
    assert fit["seeds"]==train and final["seeds"]==test
    assert fit["seed_sha"]==digest(root/"fit-seeds.txt") and final["seed_sha"]==digest(root/"test-seeds.txt")
    assert final["fit_sha"]==digest(root/"fit.json")
    accrued=Counter()
    calibration_ties=Counter()
    totals={n:Counter() for n in ARMS}
    groups={r:{n:Counter() for n in ARMS} for r in REGIMES}
    retention={n:defaultdict(lambda:[0,0]) for n in ARMS}
    scores=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for dev,d,forms in ((True,fit,DEV),(False,final,HELD)):
            args=[(i,s,forms,fit["bonus"],arms,dev) for i,(s,arms) in enumerate(zip(d["seeds"],d["runs"],strict=True))]
            for i,(st,prior) in enumerate(pool.map(work,args)):
                if dev:
                    accrued.update({a:z["first"] for a,z in st.items()})
                    for counts in st.values():
                        calibration_ties.update({k:counts[k] for k in ("edge_ties","readout_ties","proof_ties")})
                else:
                    for a,z in st.items():
                        totals[a].update(z)
                        groups[REGIMES[i%3]][a].update(z)
                        for field,(b,f) in prior[a].items():
                            retention[a][field][0]+=b
                            retention[a][field][1]+=f
                    scores.append([st[a]["first"] for a in ARMS])
                print("independent fit" if dev else "independent holdout",i,flush=True)
    assert accrued==Counter({n:m["first"] for n,m in fit["totals"].items()})
    assert fit["bonus"]==final["bonus"]==max(WEIGHTS,key=lambda w:(accrued[str(w)],-w))
    assert all(totals[a][k]==v for a,z in final["totals"].items() for k,v in z.items())
    strongest=max(ARMS[:-1],key=lambda a:totals[a]["first"])
    sample=np.random.default_rng(198329167).integers(0,len(test),(30000,len(test)))
    pair=np.asarray(scores)[sample].sum(axis=1)
    intervals={}
    for title,delta in (("candidate",pair[:,-1]-pair[:,:-1].max(axis=1)),
                        ("tree_vs_snapshot",pair[:,ARMS.index("tree")]-pair[:,ARMS.index("snapshot")])):
        intervals[title]=np.quantile(100*delta/(len(test)*500),(.025,.975)).tolist()
    return {"groups":groups,"totals":totals,"strongest":strongest,"intervals_pp":intervals,
            "calibration_numeric_ties":calibration_ties,
            "retention":retention,"raw_sha":digest(root/"results.json")}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    out=inspect(a.folder,a.workers)
    save_json(a.out,out)
    print({k:v for k,v in out.items() if k not in ("groups","retention")},flush=True)


if __name__=="__main__":
    main()
