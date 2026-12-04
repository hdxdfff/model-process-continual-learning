"""Learn when to override a fixed legal two-certificate rule."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random,SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK,EPOCHS,PERIOD,STEPS
from scripts.autonomy_composed_passage import PassageLearner
from scripts.run_autonomy_composed_feedback import ARCHIVES
from scripts.run_autonomy_composed_full_frontier import CODE,REFERENCE,evaluate,readings
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_composed_full_frontier import correct
from scripts.verify_autonomy_verified_value_replay import read,sha


RANKER="learned-pair"
RIDGE="learned-ridge"
FIRST="learned-first"
SECOND="learned-second"
FIXED="fixed-two"
RANDOM="seeded-two"
ENTROPY="entropy-two"
ARMS=(REFERENCE,FIXED,RANDOM,ENTROPY,RIDGE,RANKER,FIRST,SECOND)
FEE_WEIGHTS=(0.,.18,.45)
GATES={"rank":(.06,.25,.60),"ridge":(.03,.14,.35)}
PAIRS=np.asarray(tuple(combinations(range(4),2)))
MISS=27
SOURCES=(*CODE,"scripts/train_autonomy_composed_full_policy.py",
         "docs/autonomy-composed-full-policy.md","scripts/verify_autonomy_composed_full_frontier.py")


def basis(features,left,right):
    values=np.asarray(features,dtype=float)[1:]
    assert values.shape[0]==4
    dif=values[left]-values[right]
    centre=(values[left]+values[right])*.5
    return np.concatenate((dif,np.sign(dif)*np.sqrt(abs(dif)),dif*centre),axis=-1)


def pay(label):
    due=label["attainment"]
    return MISS if due is None else due[1]


def examples(rows, second, procedure=None):
    for row in rows:
        for case in row["cases"]:
            if second:
                for route in case["routes"]:
                    items=route["branches"][1:]
                    yield route["second_features"],[correct(r["records"]) for r in items],[pay(r) for r in items]
            else:
                values,fees=[],[]
                for route in case["routes"]:
                    choice=select(route["second_features"],route["rule_second"],procedure)
                    chosen=route["branches"][choice+1]
                    values.append(correct(route["before_second"])+correct(chosen["records"]))
                    fees.append(pay(chosen))
                yield case["first_features"],values,fees


def learn(rows,weight,family):
    x,y=[],[]
    left,right=PAIRS.T
    for attributes,total,fee in rows:
        x.append(basis(attributes,left,right))
        objective=np.asarray(total)-weight*np.asarray(fee)
        y.append(objective[left]-objective[right])
    a=np.concatenate(x)
    targets=np.concatenate(y)
    normal=np.maximum(np.sqrt((a*a).mean(axis=0)),1e-8)
    z=np.clip(a/normal,-7,7)
    prior=np.eye(z.shape[1])*.018*len(z)
    if family=="ridge":
        coef=np.linalg.solve(z.T@z+prior,z.T@np.clip(targets,-4,4))
    else:
        output=(1+np.sign(targets))*.5
        importance=np.clip(np.sqrt(abs(targets)),.25,2.5)
        coef=np.zeros(z.shape[1])
        for _ in range(14):
            p=1/(1+np.exp(-np.clip(z@coef,-18,18)))
            gradient=z.T@(importance*(p-output))+prior@coef
            hessian=z.T@(z*(importance*p*(1-p))[:,None])+prior
            coef-=np.linalg.solve(hessian,gradient)
    return {"scale":np.round(normal,11).tolist(),"coef":np.round(coef,11).tolist(),
            "comparisons":int(len(z))}


def select(features, default, decision):
    x=basis(features,np.arange(4),default)
    score=np.round(np.clip(x/np.asarray(decision["model"]["scale"]),-7.,7.)@
                   np.asarray(decision["model"]["coef"]),9)
    win=int(score.argmax())
    return win if score[win]>decision["gate"] else default


def decision(model,gate):
    return {"model":model,"gate":gate}


def train_recipe(groups, weight,gate,family,second_models, outer=None):
    allowed=[k for k in groups if k!=outer]
    physical=[r for k in allowed for r in groups[k]]
    first=[]
    for key in allowed:
        local=tuple(k for k in allowed if k!=key)
        first.extend(examples(groups[key],False,decision(second_models[local],gate)))
    current=tuple(allowed)
    learner=learn(first,weight,family)
    return {"first":decision(learner,gate),
            "second":decision(second_models[current],gate), "weight":weight, "gate":gate,
            "fit_family":family,"cohorts":list(current),"histories":len(physical)}


def assess(rows,model):
    table=Counter()
    for row in rows:
        for case in row["cases"]:
            b=case["rule_first"]
            first=select(case["first_features"],b,model["first"])
            head=case["routes"][first]
            next_one=select(head["second_features"],head["rule_second"],model["second"])
            path=head["branches"][next_one+1]
            ref=case["routes"][b]
            ref_suffix=ref["branches"][ref["rule_second"]+1]
            prior=ref_suffix["attainment"]
            effect=path["attainment"]
            table.update(first_gain=correct(head["before_second"])+correct(path["records"])-
                         correct(ref["before_second"])-correct(ref_suffix["records"]),
                         first_switch=int(first!=b),second_switch=int(next_one!=head["rule_second"]),
                         reference=int(prior is not None),candidate=int(effect is not None),
                         joint=int(prior is not None and effect is not None))
            if prior is not None and effect is not None:
                table.update(legal_feedback=effect[1],reference_feedback=prior[1])
                if case["clock"]//PERIOD in row["layout"]:
                    table.update(layout_feedback=effect[1],layout_reference_feedback=prior[1])
    return dict(table)


def fit(root,old):
    assert not check_output(["git","status","--porcelain","--",*SOURCES],text=True).strip()
    root.mkdir()
    data={k:[read(p) for p in sorted(old.glob(f"{k}-4*.json"))] for k in ARCHIVES}
    assert all(len(v)==6 for v in data.values())
    found={}
    for family,gates in GATES.items():
        design=[]
        models={}
        for weight in FEE_WEIGHTS:
            subsets=[key for length in (1,2,3) for key in combinations(tuple(data),length)]
            models[weight]={k:learn(examples([r for z in k for r in data[z]],True),weight,family)
                            for k in subsets}
            for gate in gates:
                checks={outer:assess(data[outer],train_recipe(data,weight,gate,family,models[weight],outer))
                        for outer in data}
                aggregate=Counter()
                for values in checks.values():
                    aggregate.update(values)
                adequate=(aggregate["first_gain"]>0 and aggregate["candidate"]>=aggregate["reference"]
                          and aggregate["layout_feedback"]<aggregate["layout_reference_feedback"])
                design.append({"weight":weight,"gate":gate,"adequate":adequate,
                               "cross_validation":dict(aggregate),"folds":checks})
        chosen=max(design,key=lambda z:(z["adequate"],z["cross_validation"]["first_gain"],
                   z["cross_validation"]["layout_reference_feedback"]-z["cross_validation"]["layout_feedback"],
                   z["gate"],-z["weight"]))
        reg=train_recipe(data,chosen["weight"],chosen["gate"],family,models[chosen["weight"]])
        found[family]={"chosen":chosen,"alternatives":design,"frozen":reg}
        print(family,"selected",chosen,flush=True)
    prep=read(old/"plan.json")
    seeds=SystemRandom().sample(range(4_287_000_000,4_288_000_000),12)
    assert set(seeds).isdisjoint(prep["seeds"])
    plan={"protocol":"cross-fitted-full-period-joint-controls-v1",
          "files":{k:sha(Path(k)) for k in SOURCES},
          "source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
          "method":prep["method"],"frozen_parent":sha(old/"frontier-audit.json"),
          "train_files":{p.name:sha(p) for k in ARCHIVES for p in sorted(old.glob(f"{k}-4*.json"))},
          "seeds":seeds,"faults":{str(s):16*(i%3) for i,s in enumerate(seeds)},"bootstrap":5945571}
    store(root/"models.json",found)
    store(root/"plan.json",plan)
    store(root/"draw.json",{"nonce":token_hex(20)})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{f:sha(root/f) for f in ("models.json","plan.json","draw.json")})
    print("Program confirmation development frozen",sha(root/"input.json"),flush=True)


class Controller(PassageLearner):
    def __init__(self,seed,method):
        super().__init__(seed,REFERENCE,method)
        self.control=method["control"]
        self.arm_name=method["arm_name"]

    def buy(self,cards,t):
        actual=super().buy(cards,t)
        # The inherited model creates the same public forecasts for every arm.
        if self.arm_name==FIXED:
            return (t//2)%len(cards)
        if self.arm_name==RANDOM:
            return Random(f"full-budget-first-second:{self.seed}:{t}").randrange(len(cards))
        if self.arm_name==ENTROPY:
            probabilities=self.last_forecast[2]
            values=-(probabilities*np.log(np.maximum(probabilities,1e-40))).sum(axis=1)
            return int(np.round(values,10).argmax())
        if self.control is None:
            return actual
        stage="first" if t%PERIOD==CLOCK[0] else "second"
        if (self.arm_name==FIRST and stage!="first") or (self.arm_name==SECOND and stage!="second"):
            return actual
        chosen=select(self.details[2],actual,self.control[stage])
        self.stats[stage+"_tested"]+=1
        self.stats[stage+"_changed"]+=int(chosen!=actual)
        return chosen


def method_for(method,record,arm):
    family="ridge" if arm==RIDGE else "rank"
    fitted=record[family]["frozen"] if arm in (RIDGE,RANKER,FIRST,SECOND) else None
    return method | {"control":fitted,"arm_name":arm}


def run(root,shard):
    for k,h in read(root/"input.json").items():
        assert sha(root/k)==h
    m=read(root/"plan.json")
    for k,h in m["files"].items():
        assert sha(Path(k))==h
    model=read(root/"models.json")
    salt=read(root/"draw.json")["nonce"]
    base=m["method"]
    for i,s in enumerate(m["seeds"]):
        if shard is not None and i%3!=shard:
            continue
        start=monotonic()
        error=m["faults"][str(s)]
        raw=readings(s,error,salt,None)
        arms={}
        for name in ARMS:
            method=method_for(base,model,name)
            row=evaluate(s,error,salt,method,raw,with_branches=False,learner=Controller)
            arms[name]=row["rule"]|{"restart":row["cold"]}
        store(root/f"program-{s}.json",{"seed":s,"cohort":"fresh-joint","error_count":error,
              "arms":arms,"layout":[e for e in range(EPOCHS) if e>0 and e%2==0]})
        print(s,{n:r["scores"]["first"] for n,r in arms.items()},round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("fit","run"))
    p.add_argument("root",type=Path)
    p.add_argument("--training",type=Path)
    p.add_argument("--shard",type=int,choices=range(3))
    a=p.parse_args()
    if a.mode=="fit":
        fit(a.root,a.training)
    else:
        run(a.root,a.shard)
