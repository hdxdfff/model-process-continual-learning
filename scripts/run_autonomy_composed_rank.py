"""Frozen complete 500-item development streams for factorized table skills."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic
import json

import numpy as np

from scripts.autonomy_composed_rank import (
    ARMS, CAP, CLOCK, DELAY, EPOCHS, FILES, GRID, PERIOD, TARGET, Learner, canonical,
    example, independent_answer, make_world, soft, stamp, verifier,
)
from scripts.verify_autonomy_verified_value_replay import read, sha

DEV=tuple(range(32275801,32275810))
DRAW=(3_279_000_000,3_323_000_000)
HISTORIES=18


class Judge:
    def __init__(self,world,truth):
        self.visible=world
        self._private=truth

    def correct(self,q):
        return verifier(q,self._private)

    def decode_reply(self,t,answers,correct):
        flip=t in self._private["flipped"]
        return [(a==correct)^flip for a in answers]


def target_panel(world,judge):
    out=[]
    for epoch,probes in enumerate(world["panel"]):
        cards=[example(t) for t in probes]
        x=np.stack([t[3] for t in cards])
        tie=np.stack([t[-1] for t in cards])
        codes=np.stack([t[4] for t in cards])
        map_values=np.eye(6)[codes]
        y=np.array([judge.correct(q) for q in probes])
        out.append((cards[0],x,tie,map_values,y))
    return out


def result_on(learner,bank,erase=False,only_slow=False):
    first,features,tie,probs,labels=bank
    theta=learner.weight(first,erase,only_slow)
    p=soft(features@theta-tie)
    actions=np.round(np.sum(probs*p[:,:,None],axis=1),11).argmax(axis=1)
    return int((actions==labels).sum())


def publish_boundary(actor,panel,retained):
    before=result_on(actor,panel)
    actor.publish()
    after=result_on(actor,panel)
    assert abs(before-after)<=1
    retained.append(after)


def trial(seed,world,truth,arms,profiles,dual=False,extended=True,checkpoint_stop=250):
    judge=Judge(world,truth)
    policies={a:Learner(a,seed,profiles[a],dual) for a in arms}
    tables=[example(q) if q["date"]>=0 else None for q in world["tasks"]]
    options={int(t):[example(q) for q in cards] for t,cards in world["offer"].items()}
    pending={}
    hit={a:[None]*20 for a in arms}
    old={a:[] for a in arms}
    score={a:Counter() for a in arms}
    ledger=[]
    paid_count=0
    clock_cost=0
    panels=target_panel(world,judge) if extended else None
    checkpoint={}
    for t,item in enumerate(tables):
        era,offset=divmod(t,PERIOD)
        delivered=pending.pop(t,None)
        if delivered is not None:
            for a,z in zip(arms,delivered,strict=True):
                policies[a].observe(t-DELAY,z)
        if offset==0:
            clock_cost=int(delivered is not None)
            for policy in policies.values():
                policy.open(era,world["tasks"][t]["selectors"])
        elif delivered is not None:
            clock_cost+=1
        receipts=[]
        if t in options:
            for a,policy in policies.items():
                index=policy.buy(options[t],t)
                q=world["offer"][str(t)][index]
                code=judge.correct(q)
                policy.certify(options[t][index],code)
                receipts.append([index,code])
            paid_count+=1
            clock_cost+=1
        predicted=[]
        for a,policy in policies.items():
            if extended and hit[a][era] is None and result_on(policy,panels[era])>=TARGET:
                hit[a][era]=[t,clock_cost]
            q=world["tasks"][t]
            if item is None:
                # The public deterministic interpreter is shared by every arm.
                answer=independent_answer(q,None)
            else:
                answer=policy.predict(item)
            predicted.append(answer)
        correct=judge.correct(world["tasks"][t])
        pending[t+DELAY]=judge.decode_reply(t,predicted,correct)
        for a,decision in zip(arms,predicted,strict=True):
            policies[a].store(t,item,decision)
            counts=score[a]
            ok=decision==correct
            counts["first"]+=ok
            if item is None:
                family="dsl"
            elif item[0]==era:
                family="repeat" if truth["repeat"][era] else "novel"
            else:
                family="old-1-4" if era-item[0]<=4 else "old-5-12"
            counts[family+":n"]+=1
            counts[family+":ok"]+=ok
        if extended:
            ledger.append([t,correct,predicted,delivered,receipts])
        if offset==PERIOD-1:
            for a,policy in policies.items():
                if extended:
                    publish_boundary(policy,panels[era],old[a])
                else:
                    policy.publish()
        if t+1==checkpoint_stop:
            # Canonical bytes sever links to the live optimizer and all arrays.
            retained={a:p.save() for a,p in policies.items()}
            raw=canonical(retained)
            back=json.loads(raw)
            policies={a:Learner(a,seed,profiles[a],dual) for a in arms}
            for a,p in policies.items():
                p.restore(back[a])
            assert canonical({a:p.save() for a,p in policies.items()})==raw
            checkpoint={"clock":t+1,"sha":stamp(retained),"pending":len(pending)}
    for t,zs in sorted(pending.items()):
        for a,z in zip(arms,zs,strict=True):
            policies[a].observe(t-DELAY,z)
    assert paid_count==40
    for p in policies.values():
        assert p.stats["paid"]==40 and p.stats["ordinary"]==500 and len(p.decisions)==20
        assert len(p.pending)==0 and p.bytes<=CAP
    data={"seed":seed,"score":{a:dict(v) for a,v in score.items()}}
    if extended:
        report={}
        for a,p in policies.items():
            end=[result_on(p,x) for x in panels]
            report[a]={"end":end,"at_commit":old[a],"state":p.save(),"milestones":hit[a],
                       "slow_only":[result_on(p,x,only_slow=True) for x in panels]}
        data|={"checkpoint":checkpoint,"physical_autodiff":dual,"ledger":ledger,"versions":report,
               "erased":[result_on(policies[arms[0]],x,True) for x in panels]}
    return data


def dev_cases():
    return [(s,*make_world(s,"compose-rank-development-v1",16*(k%3))) for k,s in enumerate(DEV)]


def fit(dev=None):
    # Learn the selector and tune competing update rates on exactly the same development cases.
    bank=dev_cases() if dev is None else dev
    transparent=("local","reuse","additive","interaction","factor-online","factor-fixed","factor-random","factor-rule","candidate")
    totals={a:[0]*len(GRID) for a in transparent}
    for seed,w,h in bank:
        for j,p in enumerate(GRID):
            current=trial(seed,w,h,transparent,dict.fromkeys(transparent,p),extended=False)["score"]
            for k,z in current.items():
                totals[k][j]+=z["first"]
    selected={"frozen":0}|{a:max(range(len(GRID)),key=pts.__getitem__) for a,pts in totals.items()}
    return {"cases":list(DEV),"points":totals,"selected":selected}


def store(where,data):
    with where.open("xb") as f:
        f.write(canonical(data))


def prepare(root):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    root.mkdir()
    result=fit()
    store(root/"fit.json",result)
    print("Pre-draw developmental fits",result["selected"],flush=True)
    ids=SystemRandom().sample(range(*DRAW),HISTORIES)
    nonce=token_hex(20)
    fault={str(seed):16*(i%3) for i,seed in enumerate(ids)}
    method={"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "files":{f:sha(Path(f)) for f in FILES},"seed":ids,"arms":list(ARMS),"faults":fault,
            "cycles":EPOCHS,"tasks":EPOCHS*PERIOD,"bootstrap":15343931,"cap":CAP,
            "clock":list(CLOCK),"qualify":TARGET,"protocol":"composed-rank-v1"}
    store(root/"method.json",method)
    store(root/"draw.json",{"nonce":nonce,"private":True})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{f:sha(root/f) for f in ("method.json","fit.json","draw.json")})


def validate_inputs(root):
    for name,digest in read(root/"input.json").items():
        assert sha(root/name)==digest
    method=read(root/"method.json")
    for name,digest in method["files"].items():
        assert sha(Path(name))==digest
    return method


def execute(root):
    m=validate_inputs(root)
    fit_result=read(root/"fit.json")
    profiles={a:GRID[j] for a,j in fit_result["selected"].items()}
    nonce=read(root/"draw.json")["nonce"]
    start=monotonic()
    reports=root/"runs"
    reports.mkdir(exist_ok=True)
    for seed in m["seed"]:
        out=reports/f"{seed}.json"
        if out.exists():
            continue
        w,h=make_world(seed,nonce,m["faults"][str(seed)])
        observed=trial(seed,w,h,ARMS,profiles,dual=True)
        lock=out.with_suffix(".tmp")
        store(lock,observed)
        lock.replace(out)
        print("Committed composed 500-task history",seed,flush=True)
    print("Composed rank development completed",round(monotonic()-start,3),flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","execute"))
    p.add_argument("root",type=Path)
    a=p.parse_args()
    if a.mode=="prepare":
        prepare(a.root)
    else:
        execute(a.root)


if __name__=="__main__":
    main()
