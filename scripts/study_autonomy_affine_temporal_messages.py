"""Propagate approved receipts across partially overlapping scopes and times."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_affine_receipt_graph import INDEX, likelihood
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, STATES
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.study_autonomy_affine_chronological_receipts import ChronologicalReceiptPolicy
from scripts.study_autonomy_affine_gap_cold_persistence import RecoveredGapMemory
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_receipt_reserve import ReserveValue, method
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

P = len(ATOMS)
SURVIVAL = .94
VARIANTS = {"one":(1,False,True),"marginal":(3,False,True),"joint":(3,True,True),
            "six":(6,True,True),"archive-only":(3,True,False)}


def normalized(values):
    return values/values.sum()


def transition(message, stable):
    return stable*message+(1.-stable)*message.mean()


def paths(factors):
    seen=defaultdict(list)
    before,after={},{}
    for index,(clock,ports,_) in enumerate(factors):
        for axis,part in enumerate(ports):
            peer=index,axis
            if seen[part]:
                previous,stamp=seen[part][-1]
                assert stamp<clock
                before[peer]=previous,clock-stamp
                after[previous]=peer,clock-stamp
            seen[part].append((peer,clock))
    return seen,before,after


def contract(factor, incoming, omitted):
    if factor.ndim==1:
        return factor
    coeff=("ijk,j,k->i","ijk,i,k->j","ijk,i,j->k")[omitted]
    return np.einsum(coeff,factor,*(v for j,v in enumerate(incoming) if j!=omitted))


def combine(factors, observed, phase, iterations, joint, size=P, survival=SURVIVAL, edge_stay=None):
    if edge_stay is None:
        edge_stay = lambda first,last,_part: survival**(last-first)
    uniform=np.full(size,1/size)
    latest,before,after=paths(factors)
    endpoints=tuple((i,a) for i,(_,v,_) in enumerate(factors) for a in range(len(v)))
    forward=dict.fromkeys(endpoints,uniform)
    backward=dict.fromkeys(endpoints,uniform)

    def arrivals(index, count):
        messages=[]
        stamp,scope,_=factors[index]
        for axis in range(count):
            node=index,axis
            left=transition(forward[before[node][0]],edge_stay(stamp-before[node][1],stamp,scope[axis])) if node in before else uniform
            right=transition(backward[after[node][0]],edge_stay(stamp,stamp+after[node][1],scope[axis])) if node in after else uniform
            messages.append((left,right))
        return messages

    for _ in range(iterations):
        new_forward,new_backward={},{}
        for i,(_,scope,values) in enumerate(factors):
            neighbors=arrivals(i,len(scope))
            input_product=[l*r for l,r in neighbors]
            for axis,(left,right) in enumerate(neighbors):
                key=i,axis
                prediction=contract(values,input_product,axis)
                new_forward[key]=normalized(prediction*left)
                new_backward[key]=normalized(prediction*right)
        forward,backward=new_forward,new_backward

    terminal=np.ones((size,)*len(observed))
    groups=defaultdict(list)
    for axis,part in enumerate(observed):
        if part in latest:
            endpoint,stamp=latest[part][-1]
            current=transition(forward[endpoint],edge_stay(stamp,phase,part))
            shape=[1]*len(observed)
            shape[axis]=size
            terminal*=current.reshape(shape)
            groups[endpoint[0]].append((axis,endpoint[1]))

    if joint:
        for factor,shared in groups.items():
            if len(shared)<2:
                continue
            stamp,scope,prior=factors[factor]
            incoming=arrivals(factor,len(scope))
            refined=prior.copy()
            for axis,(left,right) in enumerate(incoming):
                shape=[1]*len(scope)
                shape[axis]=size
                refined*=(left*right).reshape(shape)
            local=tuple(b for a,b in shared)
            erased=tuple(a for a in range(len(scope)) if a not in local)
            refined=refined.sum(axis=erased)
            refined=np.transpose(refined,tuple(sorted(local).index(axis) for axis in local))
            refined=normalized(refined)
            for axis,(observed_axis,_) in enumerate(shared):
                stable=edge_stay(stamp,phase,observed[observed_axis])
                refined=stable*refined+(1-stable)*refined.mean(axis=axis,keepdims=True)
            correction=refined.copy()
            for axis in range(refined.ndim):
                axes=tuple(j for j in range(refined.ndim) if j!=axis)
                correction/=refined.sum(axis=axes,keepdims=True)
            shape=[1]*len(observed)
            for a,b in shared:
                shape[a]=size
            terminal*=correction.reshape(shape)
    return normalized(terminal).ravel(),len(factors),sum(len(g)>1 for g in groups.values())


def calibrate_check():
    """Exact enumerations for distinct and shared recent supports."""
    from itertools import product

    first=np.arange(1.,28.).reshape(3,3,3)
    second=np.array([8.,2.,4.,1.,3.,1.,2.,7.,1.,4.,2.,2.,1.,7.,2.,1.,3.,9.,
                     2.,8.,1.,3.,2.,2.,4.,7.,5.]).reshape(3,3,3)
    evidence=[(0,(0,1,2),first),(1,(0,3,4),second)]
    for outcomes in ((0,3,4),(0,1,4),(1,0,4)):
        actual=combine(evidence,outcomes,2,4,True,size=3,survival=.7)[0].reshape(3,3,3)
        totals=np.zeros_like(actual)
        def prob(a,b,days):
            stay=.7**days
            return stay*(a==b)+(1.-stay)/3.
        for a,b,c,d,e,f in product(range(3),repeat=6):
            at_current={0:(d,1),1:(b,2),3:(e,1),4:(f,1)}
            importance=first[a,b,c]*second[d,e,f]*prob(a,d,1)
            for target in product(range(3),repeat=3):
                gain=importance
                for part,answer in zip(outcomes,target,strict=True):
                    saved,days=at_current[part]
                    gain*=prob(saved,answer,days)
                totals[target]+=gain
        # The full shared latest factor is exact. In separated latest factors,
        # the marginals and retained local relationship remain exact on this tree.
        totals=normalized(totals)
        if outcomes==(0,3,4):
            assert np.allclose(totals,actual,rtol=0,atol=1e-12)
        else:
            for axis in range(3):
                others=tuple(j for j in range(3) if j!=axis)
                assert np.allclose(totals.sum(axis=others),actual.sum(axis=others),rtol=0,atol=1e-12)


def factors(archive, retained, written, use_anchors):
    output=[(raw[0],tuple(raw[1:4]),likelihood(raw,0,SURVIVAL)) for raw in archive]
    accounted={(clock,p) for clock,scope,_ in output for p in scope}
    if use_anchors:
        for p,value in retained.items():
            stamp=written[p]
            if (stamp,p) in accounted:
                continue
            distribution=np.full(P,.10/P)
            distribution[INDEX[value]]+=.90
            output.append((stamp,(p,),distribution))
    return sorted(output,key=lambda item:(item[0],item[1]))


class MessageReserve(ReserveValue):
    def __init__(self,core,params,recipe):
        super().__init__(core,True,12.,*params)
        self.message_recipe=recipe
        self.messages=[]

    def begin(self,phase,ports,retained,written):
        # Reuse the original cold snapshot transport, replacing only projection.
        self.grouped=False
        ChronologicalReceiptPolicy.begin(self,phase,ports,retained,written)
        rounds,joint,anchored=self.message_recipe
        self.prepare_edges(self.archive.phases)
        source=factors(self.archive.phases,retained,written,anchored)
        self.p,n,scopes=combine(source,ports,phase,rounds,joint,edge_stay=getattr(self,"edge_stay",None))
        self.messages.append([phase,n,scopes])

    def prepare_edges(self, archive):
        pass


def run(job):
    seed,sources,recipe,initial,association=job
    scenes=fixture_forms(seed,DEV)
    output={}
    agents={"reserve":method(recipe,DEV,sources,True,12.,initial),
            "chronological":method(recipe,DEV,sources,True,None,None)}
    core=controllers(recipe,DEV,sources,True)
    agents["pairs"]=RecoveredGapMemory(core,*recipe["opening_reuse"],*association["chosen"],"evidence-and-pairs")
    for label,opt in VARIANTS.items():
        agents[label]=MessageReserve(controllers(recipe,DEV,sources,True),initial,opt)
    for label,agent in agents.items():
        c=agent.controller
        row=run_history(seed,DEV,c.method,c.fee,c.carry,c.quota,scenes,agent)
        assert row["scores"]["paid"]==32 and row["scores"]["primitives"]==64
        output[label]=row|{"messages":getattr(agent,"messages",[]),"bytes":getattr(agent,"saved",None)}
    return output


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("seeds","exclusions","inputs","association","fit","freeze","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    calibrate_check()
    seeds,banned=(list(map(int,x.read_text().split())) for x in (a.seeds,a.exclusions))
    assert len(seeds)==len(set(seeds))==24 and set(seeds).isdisjoint(banned)
    fit,freeze,association=map(read,(a.fit,a.freeze,a.association))
    assert freeze["fit_sha"]==digest(a.fit) and freeze["selected"]=="learned:12.0"
    source={k:read(a.inputs/f"{k}.json") for k in INPUTS}
    shas={k:digest(a.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    assert shas==fit["input_shas"] and all(association["source"][k]==v for k,v in shas.items())
    assert set(seeds).isdisjoint(fit["trained_seeds"])
    assert set(seeds).isdisjoint(s for d in source.values() for s in d["seeds"])
    recipe=read(a.inputs/"paced.json") | {
        "gate":source["prior"]["chosen"]["gate"],"coefficients":source["teacher"]["coefficients"],
        "opening_reuse":source["teacher"]["opening_reuse"]}
    values=([np.asarray(k) for k in fit["coefficients"]],np.asarray(fit["continuation"]["learned:12.0"]))
    library(DEV)
    totals,trace={},[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[(s,source,recipe,values,association) for s in seeds]
        for seed,arms in zip(seeds,pool.map(run,jobs),strict=True):
            trace.append(arms)
            for label,record in arms.items():
                c=totals.setdefault(label,Counter())
                score=record["scores"]
                c.update(score)
                c["attained"]+=score["qualified"]>=18
                c["joint_phases"]+=sum(k>0 for _,_,k in record["messages"])
            print(seed,{k:v["scores"]["first"] for k,v in arms.items()},flush=True)
    rows=[{k:{"total":v["scores"]} for k,v in arm.items()} for arm in trace]
    metric=paired(rows,"joint",tuple(k for k in totals if k!="joint"),"first",.2)
    passed=(metric["delta_pp"]>=1. and metric["ci95_pp"][0]>0. and
            all(totals["joint"][k]>=totals["reserve"][k] for k in ("qualified","attained")))
    save_json(a.output,{"input_shas":shas,"source":digest(a.freeze),"seeds":seeds,
                        "metric":metric,"totals":totals,"selected":passed,"runs":trace})
    print({k:(v["first"],v["qualified"],v["attained"],v["joint_phases"]) for k,v in totals.items()},flush=True)
    print(metric,passed,flush=True)


if __name__=="__main__":
    main()
