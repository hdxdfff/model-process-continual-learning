"""Audit stored association factors and conditioning on actual neural readouts."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, HELD, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_contiguous_belief import reuse
from scripts.verify_autonomy_affine_paced_confirmation import paced
from scripts.verify_autonomy_affine_panel_policy import decide, panel
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_affine_value_policy import FULL, INPUTS, MATCHED, replay, verify_learner
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay

PRIMARY,RULE,PACE="association-paced:16","association-screened:16","paced-value:16"
SAME=(RULE,PACE,"value-launch:16",*MATCHED)
NORMS={"4:0.002","7:0.002","4:0.025","7:0.025"}
FIELDS=("pair_applied","anchored","cross_gap")


class Mirror:
    def __init__(self,reuse_settings,horizon,cutoff):
        self.reuse_settings=reuse_settings
        self.horizon=horizon
        self.cutoff=cutoff
        self.cache={}
        self.requests=Counter()
        self.count=Counter()
        self.peak=0

    def initial(self,ports):
        self.requests.update(ports)

    def __call__(self,last_roles,last,current,opening,retained,epoch):
        self.requests.update(current)
        p,n=reuse(last_roles,last,current,opening,retained,epoch,self.reuse_settings)
        if epoch==10:
            self.cache={}
            return p,n
        new=self.collect(last_roles,last,epoch)
        def preference(item):
            pair,(time,dependence,_weight)=item
            frequency=min(self.requests[i] for i in pair)
            return dependence*.70**(epoch-time-1)*(1.+frequency/(epoch+2)),pair
        self.cache=dict(sorted(new.items(),key=preference,reverse=True)[:3])
        self.peak=max(self.peak,1600*len(self.cache))
        assert self.peak<=4800
        candidates=[]
        for (a,b),(when,quality,weights) in self.cache.items():
            ia=a in current
            ib=b in current
            if ia and ib and not (a in retained and b in retained):
                x,y=STATES[:,current.index(a)],STATES[:,current.index(b)]
            elif ia and not ib and a not in retained and b in retained:
                x,y=STATES[:,current.index(a)],ATOMS.index(retained[b])
            elif ib and not ia and b not in retained and a in retained:
                x,y=ATOMS.index(retained[a]),STATES[:,current.index(b)]
            else:
                continue
            amount=.45*.70**(epoch-when-1)
            shifted=p*((1-amount)+amount*weights[x,y].astype(np.float64))
            shifted/=shifted.sum()
            change=float(np.linalg.norm(shifted-p,ord=1))
            if change>1e-6:
                candidates.append((change,quality,a,b,when,shifted,not (ia and ib)))
        if not candidates:
            return p,n
        _,_,_,_,when,belief,anchor=max(candidates,key=lambda row:row[:5])
        self.count.update(pair_applied=1,anchored=int(anchor),cross_gap=int(when<epoch-1))
        return belief,n

    def collect(self,ports,post,epoch):
        new={k:q for k,q in self.cache.items() if epoch-q[0]<=self.horizon}
        mix=self.reuse_settings[0]
        for i,j in combinations(range(3),2):
            a,b=ports[i],ports[j]
            pair=(a,b)
            unweighted=np.zeros((20,20))
            np.add.at(unweighted,(STATES[:,i],STATES[:,j]),post)
            row,col=unweighted.sum(axis=1),unweighted.sum(axis=0)
            flat=(1-mix)/20
            independent=np.outer(mix*row+flat,mix*col+flat)
            coupled=independent+mix*mix*(unweighted-np.outer(row,col))
            ratio=coupled/independent
            d=float(np.sum(coupled*np.log(ratio)))
            last=new.get(pair)
            if d>=self.cutoff and (last is None or d>=last[1]*.70**(epoch-last[0]-1)):
                new[pair]=(epoch-1,d,ratio.astype(np.float32))
        return new


def reconstruct(request):
    seed,held,trials,source,meta,selected=request
    forms=HELD if held else DEV
    frames=fixture_forms(seed,forms)
    baselines={k:v for k,v in trials.items() if k in (*MATCHED,*FULL,"value-launch:16")}
    report=replay((seed,baselines,source,meta["price"],source["adjacent"]["table"])) if baselines else {}
    option=source["prior"]["chosen"]
    for tag in trials.keys()-baselines.keys():
        if tag==RULE:
            mode,fee,choose="screened-gain",option["threshold"],decide
        else:
            mode,fee="joint-value",meta["price"]
            choose=partial(paced,coefficients=np.asarray(meta["coefficients"]),pacing=meta["pacing"])
        compared=tag!=PACE
        if compared:
            h,c=tag.split(":") if not held else selected
            params=int(h),float(c)
            bridge=tuple(Mirror(meta["opening_reuse"],*params) for _ in range(3))
            for member in bridge:
                member.initial(frames[0]["slots"])
        else:
            bridge=partial(reuse,values=meta["opening_reuse"])
        trace=trials[tag]
        result=assay(seed,frames,forms,mode,fee,0.,16,trace,gate=option["gate"],projection=panel,
                     selector=choose,bridge=bridge)
        assert all(result["total"][k]==v for k,v in trace["scores"].items())
        assert result["total"]["bridge_reuses"]==trace["bridge_reuses"]
        if compared:
            assert all(bridge[0].count[k]==trace[k] for k in FIELDS)
            assert bridge[0].peak==trace["peak_pair_bytes"]
            result["total"].update(bridge[0].count,peak_pair_bytes=bridge[0].peak)
        report[tag]=result
    return report


def program(a):
    source={k:read(getattr(a,k)) for k in INPUTS}
    hashes={k:digest(getattr(a,k)) for k in (*INPUTS,"paced","diagnosis")}
    report=read(a.diagnosis)
    assert report["pair_bytes"]==4800 and report["fixed_opening_and_receipts"]
    pace=read(a.paced)
    assert all(pace[k+"_sha"]==hashes[k] for k in INPUTS)
    verify_learner(source["teacher"],source["adjacent"])
    recipe={**pace,"coefficients":source["teacher"]["coefficients"],
            "opening_reuse":source["teacher"]["opening_reuse"]}
    fit,test=map(read,(a.fit,a.results))
    assert fit["source"]==test["source"]==hashes and fit["chosen"]==test["chosen"]
    assert fit["fit_sha"] is None and test["fit_sha"]==digest(a.fit)
    used={s for refs in source.values() for s in refs["seeds"]}
    results={}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for tag,doc,path,count,arms in (
            ("fit",fit,a.fit_seeds,12,{PACE,*NORMS}),
            ("test",test,a.test_seeds,24,{PRIMARY,*SAME,*FULL}),
        ):
            seeds=list(map(int,path.read_text().split()))
            assert seeds==doc["seeds"] and digest(path)==doc["seed_sha"]
            assert len(set(seeds))==len(seeds)==count and used.isdisjoint(seeds)
            used.update(seeds)
            assert all(set(t)==arms for t in doc["runs"])
            rows,sums=[],{k:Counter() for k in arms}
            jobs=[(s,tag=="test",t,source,recipe,fit["chosen"]) for s,t in zip(seeds,doc["runs"],strict=True)]
            for i,checked in enumerate(pool.map(reconstruct,jobs)):
                rows.append(checked)
                for label,row in checked.items():
                    counts=row["total"].copy()
                    peak=counts.pop("peak_pair_bytes",0)
                    sums[label].update(counts)
                    sums[label]["peak_pair_bytes"]=max(sums[label]["peak_pair_bytes"],peak)
                    sums[label]["qualifying_histories"]+=row["total"]["qualified"]>=18
                print(tag,i,flush=True)
            assert all(sums[k][m]==v for k,path in doc["totals"].items() for m,v in path.items())
            results[tag]=sums,rows
    def best(k):
        v=results["fit"][0][k]
        return v["qualified"]>=216,v["first"],v["qualified"],k
    h,q=max(NORMS,key=best).split(":")
    assert [int(h),float(q)]==fit["chosen"]
    scores,rows=results["test"]
    return {"chosen":fit["chosen"],"totals":scores,"best":max(SAME,key=lambda k:scores[k]["first"]),
            "matched":paired(rows,PRIMARY,SAME,"first",.2),
            "same_controller":paired(rows,PRIMARY,(PACE,),"first",.2),
            "same_qualify":paired(rows,PRIMARY,(PACE,),"qualified",5.),
            "rule_pair":paired(rows,RULE,("bridge-screened:16",),"first",.2),
            "old_worst":{k:max(max(r[k]["losses"].values()) for r in rows) for k in scores},
            "histories":[{k:v[k]["total"] for k in scores} for v in rows],"raw_sha":digest(a.results)}


def main():
    p=ArgumentParser(description=__doc__)
    for key in (*INPUTS,"paced","diagnosis","fit","results","fit-seeds","test-seeds","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    save_json(a.output,program(a))


if __name__=="__main__":
    main()
