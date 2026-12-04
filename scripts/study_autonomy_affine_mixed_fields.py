"""Use partial paid evidence as a lawful bounded cross-period observation."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts.autonomy_affine_receipt_graph import COLD, FACTOR_BYTES, FORMS, WINDOW
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_physical_affine_capacity import certify
from scripts.run_autonomy_protected_affine_control import (
    OPEN, WIDTH, ProgramStore, fixture_forms, scope, verify_panel,
)
from scripts.study_autonomy_affine_chronological_receipts import pack, unpack
from scripts.study_autonomy_affine_complementary_fields import ACTIONS, Scalars, mask
from scripts.study_autonomy_affine_fresh_write import invoke
from scripts.study_autonomy_affine_gap_cold_persistence import RecoveredGapMemory
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_receipt_reserve import method
from scripts.study_autonomy_affine_temporal_messages import MessageReserve, combine, factors
from scripts.study_autonomy_affine_temporal_survival import survival
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

FIELD=len(FORMS)+1
PRIMARY="split-persistent"
VARIANTS={"pack-paired":("paired",0.),"split-free":("flexible",0.),
          PRIMARY:("flexible",4.),"split-second":("second",4.)}


def field_factors(archive, retained, written):
    regular=[]
    scalar={}
    for packet in archive:
        chunks=bytearray(packet[:4])
        for cell in range(4,len(packet),3):
            key,port,value=packet[cell:cell+3]
            if key in (FIELD,FIELD+1):
                scalar.setdefault(packet[0],[]).append((2*port+key-FIELD,value))
            else:
                assert key<=len(FORMS)
                chunks.extend((key,port,value))
        regular.append(bytes(chunks))
    standard=factors(regular,retained,written,True)
    result=[]
    for clock,ports,values in standard:
        if len(ports)==3 and clock in scalar:
            softened=values.ravel().copy()
            for action,reading in scalar[clock]:
                softened[mask(action)!=reading]=0.
            assert softened.sum()>0
            values=(softened/softened.mean()).reshape(values.shape)
        result.append((clock,ports,values))
    return result


class SpendingPlan(Scalars):
    def __init__(self,actor):
        core=actor.controller
        super().__init__(core.p,core.stored,core.active)
        self.actor=actor
        self.choices=tuple(a for a in range(len(ACTIONS)) if a not in actor.issued)

    def option_list(self,first,paired=False):
        return tuple(a for a in self.choices if a!=first and (not paired or a==(first^1)))

    def terminal(self,w,first,second):
        core=self.actor.controller
        remaining=sum(t not in (4,9,14,19,24) for t in range(self.actor.window+2,25))
        outcome=sum((remaining-1)*self.menu.reward(row)+self.menu.reward(row,8.)
                    for row in self.split(w,second))
        closed=set(self.actor.issued)|{first,second}
        earned=0.
        for role in range(3):
            if {2*role,2*role+1}<=closed and role not in core.certified:
                earned+=max(.02,core.future(role))
        return outcome+self.actor.carry_credit*earned*w.sum()

    def lead(self,role):
        want=2*role
        if self.actor.mode=="second" and want in self.choices:
            return want
        def value(first):
            later=self.option_list(first)
            return self.upfront(first)+sum(max(self.terminal(row,first,b) for b in later)
                                           for row in self.split(self.menu.weight,first))
        return max(self.choices,key=lambda k:round(value(k),9))


class ScalarTransaction(MessageReserve):
    def __init__(self,core,prior,rates,mode,credit):
        super().__init__(core,prior,(6,True,True))
        self.edge_stay=partial(survival,before=rates[0],after=rates[1])
        self.mode=mode
        self.carry_credit=credit

    def begin(self,phase,ports,retained,written):
        snapshot=b""
        if phase==COLD:
            final=bytes(self.archive.packet)
            snapshots=[p for p in (*self.archive.phases,final)
                       if len(p)>4 and phase-p[0]<=WINDOW]
            snapshot=pack(snapshots)
            assert len(snapshot)<=FACTOR_BYTES
            self.saved=len(snapshot)
        self.archive.reopen(phase,ports)
        if snapshot:
            self.archive.phases=unpack(snapshot)
            assert pack(self.archive.phases)==snapshot
            self.archive.account()
        self.controller.begin(phase,ports,retained,written)
        source=field_factors(self.archive.phases,retained,written)
        self.p,n,shared=combine(source,ports,phase,6,True,edge_stay=self.edge_stay)
        self.messages.append([phase,n,shared])
        self.issued={}
        self.window=0

    def buy(self,tick,role):
        self.window=tick
        if self.mode=="paired" or self.controller.cycle<3:
            return 2*role
        return SpendingPlan(self).lead(role)

    def settle(self,first):
        if self.mode=="paired" or self.controller.cycle<3:
            return first^1
        policy=SpendingPlan(self)
        eligible=policy.option_list(first)
        assert eligible
        return max(eligible,key=lambda key:round(policy.terminal(policy.menu.weight,first,key),9))

    def receipt(self,code,value):
        assert code not in self.issued
        self.issued[code]=value
        self.p[mask(code)!=value]=0.
        self.p/=self.p.sum()
        if (code^1) in self.issued:
            position=code//2
            g=self.issued[2*position]
            offset=3*(self.issued[2*position+1]-g)%5
            self.controller.certified.add(position)
            return position,(g,offset)
        return None

    def keep(self,first,second):
        if second==(first^1):
            role=first//2
            g=self.issued[2*role]
            self.archive.certificate(role,(g,3*(self.issued[2*role+1]-g)%5))
        else:
            for k in (first,second):
                self.archive.packet.extend((FIELD+k%2,k//2,self.issued[k]))
            self.archive.account()


def scalar_history(seed,scenes,actor):
    store=ProgramStore()
    scheduled={}
    totals=Counter()
    periods=[]
    for epoch,phase in enumerate(scenes):
        active=phase["slots"]
        actor.begin(epoch,active,store.read_atoms(),store.written)
        before=actor.panel()
        tick_rows=[]
        count=Counter()
        due=None
        for t,task in enumerate(phase["tasks"]):
            clock=epoch*WIDTH+t
            arrivals=[scheduled.pop(clock)] if clock in scheduled else []
            actor.observe(arrivals)
            form,x=scope(task["task"],phase["aliases"])
            guess=actor.predict(form,x,task["old"])
            new={"answer":guess,"arrivals":arrivals}
            success=int(guess==task["gold"])
            count.update(first=success,old=success*int(task["old"]),released=len(arrivals),
                         bad=int(task["bad"]))
            if task["notice"] is not None:
                scheduled[clock+5]=[epoch,task["old"],form,x,task["notice"]]
            if due is not None:
                code=actor.settle(due)
                count.update(certificates=1,split=int(code!=(due^1)))
            elif t in OPEN:
                target,reason=actor.select(t)
                new["decision"]=reason
                count[reason]+=1
                code=actor.buy(t,target) if target is not None else None
            else:
                code=None
            if code is not None:
                role,kind=ACTIONS[code]
                value=certify(phase["current"],role,kind)
                outcome=actor.receipt(code,value)
                new["proof"]=[role,kind,value]
                count["paid"]+=1
                count["primitives"]+=2
                if outcome is not None:
                    resolved,atom=outcome
                    eviction=store.commit(active[resolved],epoch,atom,active)
                    new["write"]=[resolved,list(atom),eviction]
                    new["evicted"]=eviction
                    actor.stored=store.read_atoms()
                    count["completed"]+=1
                if due is not None:
                    actor.keep(due,code)
                    actor.controller.spent+=1
                    due=None
                else:
                    due=code
            tick_rows.append(new)
        assert due is None
        after=actor.panel()
        point=verify_panel(seed,epoch,DEV,after,phase["current"])
        count.update(qualified=int(point>=18),panel_correct=point)
        totals.update(count)
        periods.append({"ticks":tick_rows,"start_panel":before,"end_panel":after,
                        "qualification":point,"ordinary_write":None,"counts":count,
                        "stored":[[k,list(store.values[k]),store.written[k]] for k in sorted(store.values)]})
    assert (totals["paid"],totals["primitives"],totals["certificates"],actor.spent)==(32,64,16,16)
    return {"cycles":periods,"scores":totals,"archive_bytes":actor.saved,
            "peak_archive":actor.archive.peak,"queued":list(scheduled.values())}


def work(job):
    seed,data,recipe,params,rates,association=job
    worlds=fixture_forms(seed,DEV)
    common=recipe | {"gate":"none"}
    outcomes={"reserve":invoke(seed,worlds,method(recipe,DEV,data,True,12.,params))}
    c=controllers(recipe,DEV,data,True)
    strong=RecoveredGapMemory(c,*recipe["opening_reuse"],*association["chosen"],"evidence-and-pairs")
    outcomes["pairs"]=invoke(seed,worlds,strong)
    for label,settings in (("graph-no-write",common),("graph",recipe)):
        agent=MessageReserve(controllers(settings,DEV,data,True),params,(6,True,True))
        agent.edge_stay=partial(survival,before=rates[0],after=rates[1])
        outcomes[label]=invoke(seed,worlds,agent)
    for arm,(kind,credit) in VARIANTS.items():
        model=ScalarTransaction(controllers(common,DEV,data,True),params,rates,kind,credit)
        outcomes[arm]=scalar_history(seed,worlds,model)
    reference=outcomes["graph-no-write"]
    adapted=outcomes["pack-paired"]
    for wanted,actual in zip(reference["cycles"],adapted["cycles"],strict=True):
        assert all(wanted[k]==actual[k] for k in ("start_panel","end_panel","stored","qualification"))
        assert wanted["ticks"]==[{k:v for k,v in t.items() if k!="write"} for t in actual["ticks"]]
    return outcomes


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("seeds","exclusions","inputs","association","fitted","frozen","calibration","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    seeds,old=(list(map(int,f.read_text().split())) for f in (a.seeds,a.exclusions))
    assert len(seeds)==len(set(seeds))==24 and set(seeds).isdisjoint(old)
    fit,lock,calibration,association=map(read,(a.fitted,a.frozen,a.calibration,a.association))
    assert lock["fit_sha"]==digest(a.fitted) and calibration["frozen_sha"]==digest(a.frozen)
    data={k:read(a.inputs/f"{k}.json") for k in INPUTS}
    shas={k:digest(a.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    assert shas==fit["input_shas"]==calibration["input_shas"] and all(association["source"][k]==v for k,v in shas.items())
    assert set(seeds).isdisjoint(fit["trained_seeds"]+calibration["seeds"])
    assert set(seeds).isdisjoint(s for obj in data.values() for s in obj["seeds"])
    recipe=read(a.inputs/"paced.json") | {"gate":data["prior"]["chosen"]["gate"],
               "coefficients":data["teacher"]["coefficients"],"opening_reuse":data["teacher"]["opening_reuse"]}
    params=([np.asarray(v) for v in fit["coefficients"]],np.asarray(fit["continuation"]["learned:12.0"]))
    library(DEV)
    records,totals={},{}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[(s,data,recipe,params,calibration["forecasts"]["calibrated-split"],association) for s in seeds]
        for seed,arms in zip(seeds,pool.map(work,jobs),strict=True):
            records[seed]=arms
            for label,record in arms.items():
                c=totals.setdefault(label,Counter())
                score=record["scores"]
                c.update(score)
                c["attained"]+=score["qualified"]>=18
            print(seed,{k:(v["scores"]["first"],v["scores"].get("split",0)) for k,v in arms.items()},flush=True)
    paths=[records[k] for k in seeds]
    rows=[{k:{"total":v["scores"]} for k,v in row.items()} for row in paths]
    stats=paired(rows,PRIMARY,tuple(k for k in totals if k!=PRIMARY),"first",.2)
    passed=(stats["delta_pp"]>=1. and stats["ci95_pp"][0]>0. and
            all(totals[PRIMARY][k]>=totals["graph"][k] for k in ("attained","qualified")))
    save_json(a.output,{"seeds":seeds,"input_shas":shas,"calibration":digest(a.calibration),
                        "totals":totals,"contrast":stats,"selected":passed,"runs":paths})
    print({k:(v["first"],v["qualified"],v["attained"],v["split"],v["completed"]) for k,v in totals.items()},flush=True)
    print(stats,passed,flush=True)


if __name__=="__main__":
    main()
