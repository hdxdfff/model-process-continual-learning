"""Separate newly supported promotions from confidence carried in the opening prior."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_affine_receipt_graph import INDEX
from scripts.diagnose_autonomy_affine_reserve_retention import copy_policy
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, LOOKUP, STATES
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import (
    CLEAN, NOISY, ProgramStore, fixture_forms, omission, run_history,
)
from scripts.study_autonomy_affine_gap_cold_persistence import RecoveredGapMemory
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_receipt_reserve import method
from scripts.study_autonomy_affine_temporal_messages import MessageReserve
from scripts.study_autonomy_affine_temporal_survival import survival
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

PRIMARY="learned"
RULES=("accept","fresh","frequency","random","disabled",PRIMARY)
NAMES=("clock","remaining","retained","age","opening","posterior","omitted",
       "fresh","fresh-omitted","certified","target-frequency","victim-frequency",
       "past-scope-count","fresh-minus-opening")


def evidence_mass(port,atom,proofs,receipts,phase):
    base=np.ones(len(STATES))
    for role,value in proofs.items():
        base[STATES[:,role]!=INDEX[value]]=0.
    candidate=STATES[:,port]==INDEX[atom]
    odds=(CLEAN if phase<10 else NOISY)
    odds/=4*(1-odds)
    packets=[np.where(LOOKUP[form,x]==bit,1.,odds) for form,x,bit in receipts]
    earned=base*np.prod(packets,axis=0)
    total=float(earned.sum())
    full=float(earned[candidate].sum())/total
    leave=[]
    for packet in packets:
        reduced=earned/packet
        leave.append(float(reduced[candidate].sum()/reduced.sum()))
    return full,min(leave,default=full)


class Promotion(MessageReserve):
    def __init__(self,core,initial,rates,label,seed,learned=None):
        super().__init__(core,initial,(6,True,True))
        self.edge_stay=partial(survival,before=rates[0],after=rates[1])
        self.label=label
        self.seed=seed
        self.learned=learned
        self.selected=[]
        self.forced=None

    def begin(self,phase,ports,retained,written):
        super().begin(phase,ports,retained,written)
        self.opening=self.p.copy()
        self.proofs={}

    def learn(self,role,slope,combined):
        atom=super().learn(role,slope,combined)
        self.proofs[role]=tuple(atom)
        return atom

    def public_features(self,proposal,remaining):
        core=self.controller
        phase=core.cycle
        port=proposal["role"]
        part=core.active[port]
        atom=tuple(proposal["atom"])
        has=part in core.stored
        victim=omission(core.written,core.active) if not has and len(core.written)==8 else None
        use=(core.exposure[part]+1)/(phase+4)
        displaced=(core.exposure[victim]+1)/(phase+4) if victim is not None else 0.
        visible=STATES[:,port]==INDEX[atom]
        opener=float(self.opening[visible].sum())
        fresh,stable=evidence_mass(port,atom,self.proofs,core.released,phase)
        past=sum(part in packet[1:4] for packet in self.archive.phases)
        age=(phase-core.written[part])/20. if has else 1.
        return np.array([phase/20.,remaining/4.,float(has),age,opener,proposal["mass"],proposal["omitted"],
                         fresh,stable,len(self.proofs)/3.,use,displaced,past/7.,fresh-opener])

    def consolidate(self):
        core=self.controller
        left=4-core.ordinary_writes
        trial=core.consolidate()
        if trial is None:
            return None
        features=self.public_features(trial,left)
        phase=core.cycle
        if self.forced is not None and self.forced[0]==phase:
            approve=self.forced[1]
        elif self.label=="learned":
            mean,scale,coefficient=self.learned
            estimate=float(np.r_[1.,(features-mean)/scale] @ coefficient)
            approve=round(estimate,8)>0.
        elif self.label=="fresh":
            approve=features[7]>=.90 and features[8]>=.80
        elif self.label=="frequency":
            approve=features[10]>features[11]
        elif self.label=="random":
            approve=Random(self.seed^0x57936^((phase+3)*875923)).random()<.68
        elif self.label=="collect":
            approve=not self.seed%2 or (phase+self.seed)%3!=0
        else:
            approve=self.label!="disabled"
        self.selected.append({"phase":phase,"part":int(core.active[trial["role"]]),
                              "x":features.tolist(),"approve":bool(approve),"proposal":dict(trial)})
        if not approve:
            core.ordinary_writes-=1
            return None
        return trial


def invoke(seed,scenes,actor,bank=None,phase=0,queue=None,capture=None):
    c=actor.controller
    start=c.spent
    prefix=c.ordinary_writes
    record=run_history(seed,DEV,c.method,c.fee,c.carry,c.quota,scenes,actor,bank,
                       from_cycle=phase,delayed=queue,capture=capture)
    counts=record["scores"]
    assert counts["paid"]+2*start==32 and counts["primitives"]+4*start==64
    assert counts["ordinary_writes"]+prefix<=4
    return record


def explore(job):
    seed,sources,recipe,initial,rates=job
    scenes=fixture_forms(seed,DEV)
    agent=Promotion(controllers(recipe,DEV,sources,True),initial,rates,"collect",seed)
    anchors={}

    def capture(phase,actor,bank,queue):
        if 3<=phase<19 and actor.controller.ordinary_writes<4:
            anchors[phase]=copy_policy(actor),deepcopy(bank),deepcopy(queue)

    factual=invoke(seed,scenes,agent,capture=capture)
    branches=[]
    for event in agent.selected:
        phase=event["phase"]
        if phase not in anchors:
            continue
        actor,bank,queue=anchors[phase]
        answers=[]
        for approved in (False,True):
            clone=copy_policy(actor)
            clone.forced=phase,approved
            out=invoke(seed,scenes,clone,deepcopy(bank),phase,queue)
            at_branch = next(x for x in clone.selected if x["phase"]>=phase)
            assert at_branch["phase"]==phase and at_branch["approve"]==approved
            assert bool(out["cycles"][0]["ordinary_write"])==approved
            for key in ("ticks","start_panel","end_panel","qualification"):
                assert out["cycles"][0][key]==factual["cycles"][phase][key]
            if approved==event["approve"]:
                assert factual["cycles"][phase:]==out["cycles"]
            answers.append(out)
        branches.append(event|{"prefix_paid":actor.controller.spent*2,
                               "prefix_writes":actor.controller.ordinary_writes,
                               "parts":list(scenes[phase]["slots"]),"branches":answers})
    return {"seed":seed,"factual":factual,"forks":branches}


def fit(histories):
    x,y=[],[]
    for record in histories:
        for row in record["forks"]:
            skipped,written=(p["scores"] for p in row["branches"])
            x.append(row["x"])
            y.append(written["first"]-skipped["first"]+8*(written["qualified"]-skipped["qualified"]))
    x=np.array(x)
    mean=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.10)
    design=np.column_stack((np.ones(len(x)),(x-mean)/scale))
    penalty=np.diag([0.]+[16.]*len(NAMES))
    return mean,scale,np.linalg.solve(design.T @ design+penalty,design.T @ y)


def score(job):
    seed,sources,recipe,initial,rates,assoc,fit=job
    scenes=fixture_forms(seed,DEV)
    cases={label:Promotion(controllers(recipe | {"gate":"robust"},DEV,sources,True),initial,rates,label,seed,fit)
           for label in RULES}
    reference=MessageReserve(controllers(recipe,DEV,sources,True),initial,(6,True,True))
    reference.edge_stay=partial(survival,before=rates[0],after=rates[1])
    cases["calibrated-reference"]=reference
    cases["reserve"]=method(recipe,DEV,sources,True,12.,initial)
    c=controllers(recipe,DEV,sources,True)
    cases["pairs"]=RecoveredGapMemory(c,*recipe["opening_reuse"],*assoc["chosen"],"evidence-and-pairs")
    return {label:invoke(seed,scenes,agent)|{"candidates":getattr(agent,"selected",[])}
            for label,agent in cases.items()}


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("train","test","exclusions","inputs","association","previous","frozen","calibration","collection","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    learn,test,banned=(list(map(int,k.read_text().split())) for k in (a.train,a.test,a.exclusions))
    assert len(learn)==len(test)==24 and len(set(learn+test))==48 and set(learn+test).isdisjoint(banned)
    prev,frozen,calibration,association=map(read,(a.previous,a.frozen,a.calibration,a.association))
    assert frozen["fit_sha"]==digest(a.previous) and calibration["frozen_sha"]==digest(a.frozen)
    inputs={k:read(a.inputs/f"{k}.json") for k in INPUTS}
    hashes={k:digest(a.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    assert hashes==calibration["input_shas"]==prev["input_shas"]
    assert all(association["source"][k]==v for k,v in hashes.items())
    assert set(learn+test).isdisjoint(prev["trained_seeds"]+calibration["seeds"])
    assert set(learn+test).isdisjoint(s for entry in inputs.values() for s in entry["seeds"])
    recipe=read(a.inputs/"paced.json") | {
        "gate":inputs["prior"]["chosen"]["gate"],"coefficients":inputs["teacher"]["coefficients"],
        "opening_reuse":inputs["teacher"]["opening_reuse"]}
    prior=([np.asarray(x) for x in prev["coefficients"]],np.asarray(prev["continuation"]["learned:12.0"]))
    rates=calibration["forecasts"]["calibrated-split"]
    library(DEV)
    totals,traces={},[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        training=list(pool.map(explore,[(seed,inputs,recipe | {"gate":"robust"},prior,rates) for seed in learn]))
        beta=fit(training)
        save_json(a.collection,{"seeds":learn,"input_shas":hashes,"calibration":digest(a.calibration),
                                "features":NAMES,"parameters":[b.tolist() for b in beta],"runs":training})
        print("training",len(training),sum(len(r["forks"]) for r in training),flush=True)
        jobs=[(s,inputs,recipe,prior,rates,association,beta) for s in test]
        for seed,by_arm in zip(test,pool.map(score,jobs),strict=True):
            traces.append(by_arm)
            for label,record in by_arm.items():
                c=totals.setdefault(label,Counter())
                counts=record["scores"]
                c.update(counts)
                c["offered"]+=len(record["candidates"])
                c["attained"]+=counts["qualified"]>=18
            print(seed,{k:(v["scores"]["first"],v["scores"].get("ordinary_writes",0)) for k,v in by_arm.items()},
                  flush=True)
    rows=[{k:{"total":v["scores"]} for k,v in r.items()} for r in traces]
    contrast=paired(rows,PRIMARY,tuple(k for k in totals if k!=PRIMARY),"first",.2)
    passed=(contrast["delta_pp"]>=1 and contrast["ci95_pp"][0]>0. and
            all(totals[PRIMARY][k]>=max(totals["accept"][k],totals["calibrated-reference"][k])
                for k in ("qualified","attained")))
    save_json(a.output,{"seeds":test,"input_shas":hashes,"fit_sha":digest(a.collection),
                        "totals":totals,"contrast":contrast,"selected":passed,"runs":traces})
    print({k:(v["first"],v["qualified"],v["attained"],v["ordinary_writes"],v["offered"])
           for k,v in totals.items()},flush=True)
    print(contrast,passed,flush=True)


if __name__=="__main__":
    main()
