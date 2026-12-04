#!/usr/bin/env python3
"""Learn verification choices between disposable protocol state and reusable compositional skills."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import subprocess

import numpy as np

from scripts.train_h1_audit_histories import save_json

OPS=8
H=2**OPS
CODE=7
SIGN=np.asarray(tuple(product((-1,1),repeat=OPS)),dtype=np.int8)
POWERS=2**np.arange(OPS-1,-1,-1)
FIT=tuple(range(101601,101613))
TUNE=tuple(range(101621,101629))
VALID=tuple(range(101641,101661))
GRID=tuple(product((.35,.8,1.4),(0.,.25,.5),(.05,.17)))
ARMS=("code-only","skill-only","rotating","expected","phase-rule","learned")
FILES=("docs/autonomy-delayed-skill-return.md","scripts/run_autonomy_delayed_skill_return.py")


def composition(rng,usage,low=False):
    n=int(rng.integers(1,3)) if low else int(rng.integers(2,5))
    chosen=rng.choice(OPS,size=n,replace=False,p=usage)
    offset=int(rng.integers(CODE))
    k=rng.integers(1,4,n)
    return (offset+SIGN[:,chosen]@k)%CODE


def world(seed,cycles,compound=False):
    rng=np.random.default_rng(seed)
    latent=rng.integers(0,2,size=OPS)
    old=int(rng.integers(H))
    trace=[]
    evidence=[]
    scopes=[]
    supports={}
    verified={}
    guides=[]
    for phase in range(cycles):
        if phase%4==0 and phase:
            latent^=(rng.random(OPS)<.34)
        elif phase:
            latent^=(rng.random(OPS)<.055)
        weights={
            0:[.21,.21,.21,.21,.04,.04,.04,.04],
            1:[.2,.04,.2,.04,.2,.04,.24,.04],
            2:[.04,.21,.04,.21,.04,.21,.04,.21],
            3:[.125]*8,
        }
        workload=np.asarray(weights[phase%4])
        adjustment=int(rng.integers(CODE))
        scopes.append((workload,7 if phase%4 in (1,2) else 5))
        guides.append(np.stack([composition(rng,workload,phase%4==0) for _ in range(10)]))
        for i in range(25):
            clock=25*phase+i
            old_query=i%5==4
            values=composition(rng,workload,phase%4==0)
            answer=int(values[old]) if old_query else int((values[latent@POWERS]+adjustment)%CODE)
            trace.append((old_query,values))
            evidence.append(answer)
            if i in (0,3,8):
                supports[clock]=[("code",None),*[("skill",k) for k in range(OPS)]]
                verified[clock]=[adjustment,*latent.tolist()]
                if compound:
                    teacher=np.random.default_rng(seed*1000+clock)
                    for _ in range(8):
                        result=composition(teacher,workload,False)
                        supports[clock].append(("program",result))
                        verified[clock].append(int(result[latent@POWERS]))
    return trace,evidence,scopes,supports,verified,guides


def propagated(probabilities,width):
    marginal=probabilities.sum(axis=1)
    shape=marginal.reshape([2]*OPS)
    for i in range(OPS):
        shape=(1-width)*shape+width*np.flip(shape,axis=i)
    return np.broadcast_to(shape.reshape(-1,1)/CODE,(H,CODE)).copy()


def distribution(params,raw):
    canon=np.zeros(CODE)
    for value in range(CODE):
        canon+=np.roll(params[raw==value].sum(axis=0),value)
    return canon


def entropy(values):
    return -np.sum(values*np.log(np.maximum(values,1e-12)))


def choose(clock,model,used,mode,guide,profile):
    code=model.sum(axis=0)
    factors=model.sum(axis=1)
    usage,_=guide
    known=-np.sum(np.log(np.maximum(code,1e-12))*code)
    latent=(((SIGN+1)/2).T@factors)
    significance=-latent*np.log(np.maximum(latent,1e-12))-(1-latent)*np.log(np.maximum(1-latent,1e-12))
    next_phase=clock//25%4
    if mode=="code-only":
        return 0
    if mode=="skill-only":
        return int((significance*usage).argmax())+1
    if mode=="rotating":
        return 0 if used%2==0 else (int((significance*usage).argmax())+1)
    balance,horizon,threshold=profile if mode=="learned" else (.8,.0,.13)
    if mode=="phase-rule":
        horizon=.4 if next_phase in (0,1) else .1
    effective=usage*(1-horizon)+horizon/OPS
    choice=int((significance*effective).argmax())
    current=known/np.log(CODE)
    reusable=balance*significance[choice]/np.log(2)*effective[choice]*OPS
    if mode in ("phase-rule","learned") and max(current,reusable)<threshold:
        return None
    if mode in ("phase-rule","expected") and clock%25!=0 and clock%100<75:
        return None
    return 0 if current>=reusable else choice+1


def run(tape,mode,settings,preset=None,policy=None,observe=None,menu_policy=None,receipt_delays=None,notice=None,verdict_observer=None,global_budget=None,answer_policy=None,oracle=None,checkpoint=None,stop_at=None,receipt_channel=None,transition_model=None,receipt_schedule=None,receipt_error=.005):
    trace,truth,load,offers,verified,refs=tape
    origin=np.full((H,CODE),1/(H*CODE))
    old=np.full(H,1/H)
    active={}
    factor={}
    lag={}
    bought={}
    scores=[]
    receipts=[]
    maximum_delay=7 if receipt_delays is None else max(receipt_delays)
    start=0
    pausing=checkpoint is not None or stop_at is not None
    if pausing and (receipt_channel is not None or receipt_schedule is not None):
        raise ValueError("custom receipt state requires checkpoint serialization")
    if pausing and transition_model is not None:
        if not all(callable(getattr(transition_model, name, None)) for name in ("export", "restore")):
            raise ValueError("custom transition state requires checkpoint serialization")
    if not 0 < receipt_error < .5 or (receipt_channel is not None and receipt_error != .005):
        raise ValueError("configure one valid current-task receipt likelihood")

    def transfer(stage,previous):
        width=.34 if stage%4==0 else .055
        if transition_model is None:
            return propagated(previous,width)
        return transition_model.prior(stage,previous,width)
    if checkpoint is not None:
        if oracle is None or not 0 <= checkpoint["next"] < len(trace):
            raise ValueError("a metered session with a valid clock is required for resume")
        start=checkpoint["next"]
        active={int(k):np.asarray(v) for k,v in checkpoint["active"].items()}
        factor={int(k):np.asarray(v) for k,v in checkpoint["factor"].items()}
        lag={int(k):v for k,v in checkpoint["lag"].items()}
        bought={int(k):v for k,v in checkpoint["bought"].items()}
        scores=checkpoint["scores"].copy()
        receipts=checkpoint["receipts"].copy()
        old=np.asarray(checkpoint["protected"])
        if len(scores)!=start or len(receipts)!=sum(bought.values()):
            raise ValueError("resume ledger differs from saved first and purchase counts")
        if ("transition" in checkpoint)!=(transition_model is not None):
            raise ValueError("checkpoint transition policy differs")
        if transition_model is not None:
            transition_model.restore(checkpoint["transition"])
        if checkpoint.get("receipt_error",.005)!=receipt_error:
            raise ValueError("checkpoint receipt likelihood differs")
    if stop_at is not None and (oracle is None or not start < stop_at < len(trace)):
        raise ValueError("a checkpoint requires a distinct metered in-stream clock")
    for clock in range(start,len(trace)+maximum_delay):
        if clock==stop_at:
            saved={"next":clock,"active":{k:v.tolist() for k,v in active.items()},
                   "factor":{k:v.tolist() for k,v in factor.items()},"lag":lag,
                   "bought":bought,"scores":scores,"receipts":receipts,"protected":old.tolist()}
            if transition_model is not None:
                saved["transition"]=transition_model.export()
            if receipt_error!=.005:
                saved["receipt_error"]=receipt_error
            return {"checkpoint":saved}
        period=clock//25
        for step in lag.pop(clock,[]):
            if notice is not None:
                notice(clock,step)
            old_case,raw=trace[step]
            submitted=scores[step]
            result=submitted==truth[step] if oracle is None else oracle("verdict",clock=clock,step=step)
            if verdict_observer is not None:
                verdict_observer(clock,step,result,old_case)
            if old_case:
                compatible=(raw==submitted)==result
                old*=np.where(compatible,.995,.005)
                old/=old.sum()
                continue
            ancestor=step//25
            byte=(raw[:,None]+np.arange(CODE)[None,:])%CODE
            compatible=(byte==submitted)==result
            if receipt_channel is None:
                likelihood=np.where(compatible,1.-receipt_error,receipt_error)
            else:
                likelihood=receipt_channel.observe(ancestor,compatible)
            factor[ancestor]*=likelihood
            for stage in range(ancestor,period+1):
                if stage in active:
                    predecessor=active.get(stage-1)
                    belief=origin if predecessor is None else transfer(stage,predecessor)
                    current=belief*factor[stage]
                    active[stage]=current/current.sum()
            if transition_model is not None and step%25==23 and ancestor>0:
                transition_model.settle(ancestor,active[ancestor-1],factor[ancestor])
        if clock>=len(trace):
            continue
        if period not in active:
            parent=active.get(period-1)
            active[period]=origin.copy() if parent is None else transfer(period,parent)
            factor[period]=np.ones_like(origin)
            if period>2:
                del factor[period-3],active[period-3]
        if global_budget is None:
            used,limit=bought.get(clock//100,0),5
        else:
            used,limit=sum(bought.values()),global_budget
        if clock in offers and used<limit:
            if preset is not None:
                option=preset.get(clock)
            elif menu_policy is not None:
                option=menu_policy(clock,active[period],used,load[period],offers[clock],trace[clock][1])
            elif policy is not None:
                option=policy(clock,active[period],used,load[period])
            else:
                option=choose(clock,active[period],used,mode,load[period],settings)
            if observe is not None:
                observe(clock,active[period],used,load[period],option)
            if option is not None:
                subtype,k=offers[clock][option]
                actual=verified[clock][option] if oracle is None else oracle("support",clock=clock,choice=option)
                if subtype=="code":
                    matches=(np.arange(CODE)==actual)[None,:]
                elif subtype=="skill":
                    matches=(((SIGN[:,k]+1)//2)==actual)[:,None]
                else:
                    matches=(k==actual)[:,None]
                updated=np.where(matches,.999,.001)
                active[period]*=updated
                active[period]/=active[period].sum()
                factor[period]*=updated
                bought[clock//100]=bought.get(clock//100,0)+1
                receipts.append([clock,option])
        protected,raw=trace[clock]
        if protected:
            prediction=np.bincount(raw,weights=old,minlength=CODE)
        else:
            prediction=distribution(active[period],raw)
        delay=load[period][1] if receipt_delays is None else receipt_delays[clock]
        answer=int(prediction.argmax())
        if answer_policy is not None and not protected:
            answer=answer_policy(clock,active[period],raw,prediction,delay)
            if not 0<=answer<CODE:
                raise ValueError("invalid first answer")
        scores.append(answer)
        if oracle is not None:
            oracle("submit",clock=clock,answer=answer)
        if receipt_schedule is not None:
            delay=receipt_schedule(clock,protected,active[period],raw,prediction,answer,delay)
            if not 1<=delay<=maximum_delay:
                raise ValueError("verifier release delay must remain bounded and causal")
        tick=clock+delay
        lag.setdefault(tick,[]).append(clock)
    ledger={"first":scores,"purchases":receipts,"paid":len(receipts)}
    if oracle is not None:
        return ledger
    ok=[a==b for a,b in zip(scores,truth,strict=True)]
    return {**ledger,"correct":sum(ok),
            "old":sum(a and b[0] for a,b in zip(ok,trace,strict=True))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if subprocess.check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("commit long-term and temporary evidence contracts before simulation")
    dataset={s:world(s,8) for s in FIT}
    comparison={s:world(s,8) for s in TUNE}
    scores=[]
    for profile in GRID:
        evaluations=[run(case,"learned",profile) for case in dataset.values()]
        scores.append(sum(y["correct"]-.15*y["paid"] for y in evaluations))
    top=np.argsort(scores)[-4:]
    verification=[]
    for pick in top:
        results=[run(case,"learned",GRID[pick]) for case in comparison.values()]
        verification.append(sum(y["correct"]-.15*y["paid"] for y in results))
    frozen=GRID[top[int(np.argmax(verification))]]
    results={}
    for seed in VALID:
        tape=world(seed,20)
        results[str(seed)]={arm:run(tape,arm,frozen) for arm in ARMS}
    summary={arm:{key:sum(r[arm][key] for r in results.values()) for key in ("correct","old","paid")} for arm in ARMS}
    save_json(args.output,{"grid":GRID,"fitting":scores,"transfer":verification,"policy":frozen,"summary":summary,"runs":results})
    print(frozen,summary)


if __name__=="__main__":
    main()
