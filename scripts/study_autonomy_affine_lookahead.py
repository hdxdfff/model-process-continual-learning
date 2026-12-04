"""Measure the value of waiting for a scheduled ordinary receipt before spending."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, LOOKUP, OLD, STATES
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import CLEAN, NOISY, fixture_forms
from scripts.study_autonomy_affine_fresh_write import invoke
from scripts.study_autonomy_affine_gap_cold_persistence import RecoveredGapMemory
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_receipt_reserve import END, START, method
from scripts.study_autonomy_affine_temporal_messages import MessageReserve
from scripts.study_autonomy_affine_temporal_survival import survival
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

PRIMARY="forecast-durable"
ARMS={"forecast":(True,False,False),PRIMARY:(True,True,False),
      "blind":(False,False,False),"early":(True,False,True)}
PARTICLES=72
EARLY=sum(i not in OLD for i in range(2,7))
LATE=sum(i not in OLD for i in range(9,25))
GAINS=np.asarray(ATOMS)[:,0]


def sparsify(p):
    support=np.flatnonzero(p)
    if len(support)<=PARTICLES:
        return support,p[support]/p[support].sum()
    cuts=np.searchsorted(np.cumsum(p),(np.arange(PARTICLES)+.5)/PARTICLES)
    picked,number=np.unique(cuts,return_counts=True)
    return picked,number/PARTICLES


class Menu:
    def __init__(self, forms, group):
        self.support,self.weight=sparsify(group)
        self.keys=tuple((form,x) for form in forms for x in range(5))
        self.tags=np.stack([LOOKUP[key][self.support] for key in self.keys])
        self.indices=(np.arange(len(self.tags)).reshape(-1,1)*5+self.tags).ravel()
        self.proofs=STATES[self.support]
        self.curve=library(forms).pass_curve
        self.size=len(self.support)

    def reward(self, weight, qualification=0.):
        totals=np.bincount(self.indices,weights=np.tile(weight,len(self.tags)),
                           minlength=5*len(self.tags)).reshape(-1,5)
        mode=totals.argmax(axis=1)
        raw=totals[np.arange(len(mode)),mode].mean()
        if qualification:
            correct=(self.tags==mode[:,None]).sum(axis=0)
            raw+=qualification*float(self.curve[correct] @ weight)
        return float(raw)

    def outcomes(self, weight, port, diagnostic=False):
        codes=self.proofs[:,port]
        if not diagnostic:
            codes=GAINS[codes]
        lit=weight>0.
        for symbol in np.unique(codes[lit]):
            yield weight*(codes==symbol)

    def early_score(self, weight, port):
        return sum(self.reward(row) for row in self.outcomes(weight,port))

    def late_terms(self, weight, port, quota):
        base=self.reward(weight)
        if port is None:
            eligible=self.reward(weight,quota)
            return LATE*base+eligible
        after1=self.early_score(weight,port)
        result=sum((LATE-1)*self.reward(row)+self.reward(row,quota)
                   for row in self.outcomes(weight,port,True))
        return after1+result

    def notices(self, weight, period, active):
        if not active:
            return (weight,)
        odds=(CLEAN if period<10 else NOISY)
        marks=[(5*((period+2*j)%6)+(period+3*j)%5)%len(self.keys) for j in range(3)]
        scale=1./len(marks)
        return tuple(weight*np.where(self.tags[i]==symbol,1-odds,odds/4.)*scale
                     for i in marks for symbol in range(5))


class Lookahead(MessageReserve):
    def __init__(self,core,params,rates,variant):
        super().__init__(core,params,(6,True,True))
        self.edge_stay=partial(survival,before=rates[0],after=rates[1])
        self.forecast,self.durable,self.force_early=variant
        self.policy_log=[]

    def price(self,port):
        return 3.*self.controller.future(port) if self.durable else 0.

    def options(self,menu,weight,ports,remaining):
        phase=self.controller.cycle
        future=2*(END-phase-1)
        total=weight.sum()
        candidates={}
        if remaining<=future:
            candidates[None]=menu.late_terms(weight,None,self.q)+self.schedule[phase+1,remaining]*total
        if remaining and remaining-1<=future:
            value=self.schedule[phase+1,remaining-1]
            for port in ports:
                candidates[port]=menu.late_terms(weight,port,self.q)+(value+self.price(port))*total
        return candidates

    def first(self):
        c=self.controller
        period=c.cycle
        left=c.quota-c.spent
        menu=Menu(c.forms,c.p)
        candidates={}
        if left<=2*(END-period-1)+1:
            gap=menu.reward(menu.weight)*(1+EARLY)
            candidates[None]=gap+sum(menu.reward(state)+max(self.options(menu,state,range(3),left).values())
                                     for state in menu.notices(menu.weight,period,self.forecast))
        if left:
            for port in range(3):
                value=menu.early_score(menu.weight,port)+self.price(port)
                remained=tuple(i for i in range(3) if i!=port)
                for realization in menu.outcomes(menu.weight,port,True):
                    value+=EARLY*menu.reward(realization)
                    for state in menu.notices(realization,period,self.forecast):
                        value+=menu.reward(state)+max(self.options(menu,state,remained,left-1).values())
                candidates[port]=value
        if self.force_early and left:
            candidates.pop(None,None)
        chosen=max(candidates,key=lambda k:round(candidates[k],8))
        self.policy_log.append([period,0,left,chosen,[[k,round(v,8)] for k,v in candidates.items()]])
        return chosen

    def select(self,tick):
        c=self.controller
        if c.cycle<START:
            return super().select(tick)
        if tick==0:
            selected=self.first()
        elif tick==7:
            menu=Menu(c.forms,c.p)
            pool=tuple(i for i in range(3) if i not in c.certified)
            values=self.options(menu,menu.weight,pool,c.quota-c.spent)
            selected=max(values,key=lambda k:round(values[k],8))
            self.policy_log.append([c.cycle,tick,c.quota-c.spent,selected,
                                    [[k,round(v,8)] for k,v in values.items()]])
        else:
            return None,"lookahead-pass"
        return (selected,"lookahead-buy") if selected is not None else (None,"lookahead-wait")


def spot_check():
    prior=np.zeros(len(STATES))
    prior[[0,1,20,400]]=(.1,.2,.3,.4)
    case=Menu(DEV,prior)
    for step in (3,11):
        for source in (case.weight,*case.outcomes(case.weight,0,True)):
            outcomes=case.notices(source,step,True)
            assert np.allclose(np.sum(outcomes,axis=0),source)
            assert sum(case.reward(v) for v in outcomes)>=case.reward(source)-1e-12
    for port in range(3):
        assert sum(case.reward(row) for row in case.outcomes(case.weight,port,True))>=case.reward(case.weight)-1e-12
    # Repeated latent atoms must not change output probabilities.
    assert len(case.support)==4 and np.array_equal(prior[case.support],case.weight)


def work(job):
    seed,inputs,recipe,prior,rates,association=job
    scenes=fixture_forms(seed,DEV)
    common=recipe|{"gate":"none"}
    models={"reserve":method(recipe,DEV,inputs,True,12.,prior)}
    core=controllers(recipe,DEV,inputs,True)
    models["pairs"]=RecoveredGapMemory(core,*recipe["opening_reuse"],*association["chosen"],"evidence-and-pairs")
    for label,template in (("graph",recipe),("graph-no-write",common)):
        agent=MessageReserve(controllers(template,DEV,inputs,True),prior,(6,True,True))
        agent.edge_stay=partial(survival,before=rates[0],after=rates[1])
        models[label]=agent
    for label,variant in ARMS.items():
        models[label]=Lookahead(controllers(common,DEV,inputs,True),prior,rates,variant)
    return {label:invoke(seed,scenes,a)|{"forecast":getattr(a,"policy_log",[])}
            for label,a in models.items()}


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("seeds","exclusions","sources","association","initial","frozen","calibration","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    spot_check()
    chosen,previous=(list(map(int,f.read_text().split())) for f in (a.seeds,a.exclusions))
    assert len(chosen)==len(set(chosen))==24 and set(chosen).isdisjoint(previous)
    fit,frozen,calibration,association=map(read,(a.initial,a.frozen,a.calibration,a.association))
    assert frozen["fit_sha"]==digest(a.initial) and calibration["frozen_sha"]==digest(a.frozen)
    inputs={name:read(a.sources/f"{name}.json") for name in INPUTS}
    shas={name:digest(a.sources/f"{name}.json") for name in (*INPUTS,"paced")}
    assert shas==fit["input_shas"]==calibration["input_shas"]
    assert all(association["source"][k]==v for k,v in shas.items())
    assert set(chosen).isdisjoint(fit["trained_seeds"]+calibration["seeds"])
    assert set(chosen).isdisjoint(s for i in inputs.values() for s in i["seeds"])
    recipe=read(a.sources/"paced.json") | {"gate":inputs["prior"]["chosen"]["gate"],
              "coefficients":inputs["teacher"]["coefficients"],"opening_reuse":inputs["teacher"]["opening_reuse"]}
    prior=([np.asarray(k) for k in fit["coefficients"]],np.asarray(fit["continuation"]["learned:12.0"]))
    rates=calibration["forecasts"]["calibrated-split"]
    library(DEV)
    results,totals=[],{}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[(s,inputs,recipe,prior,rates,association) for s in chosen]
        for seed,arms in zip(chosen,pool.map(work,jobs),strict=True):
            results.append(arms)
            for label,trace in arms.items():
                c=totals.setdefault(label,Counter())
                s=trace["scores"]
                c.update(s)
                c["attained"]+=s["qualified"]>=18
                c["mid_buy"]+=sum(t==7 and choice is not None for _,t,_,choice,_ in trace["forecast"])
            print(seed,{tag:v["scores"]["first"] for tag,v in arms.items()},flush=True)
    eligible=[{k:{"total":v["scores"]} for k,v in ss.items()} for ss in results]
    paired_result=paired(eligible,PRIMARY,tuple(k for k in totals if k!=PRIMARY),"first",.2)
    ok=(paired_result["delta_pp"]>=1. and paired_result["ci95_pp"][0]>0. and
        all(totals[PRIMARY][k]>=totals["graph"][k] for k in ("attained","qualified")))
    save_json(a.output,{"seeds":chosen,"inputs":shas,"calibration":digest(a.calibration),
                        "totals":totals,"contrast":paired_result,"selected":ok,"runs":results})
    print({k:(v["first"],v["qualified"],v["attained"],v["mid_buy"]) for k,v in totals.items()},flush=True)
    print(paired_result,ok,flush=True)


if __name__=="__main__":
    main()
