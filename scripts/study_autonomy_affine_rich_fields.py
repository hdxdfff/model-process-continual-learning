"""Run bounded scalar and relational evidence in a complete paid-feedback loop."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_affine_receipt_graph import COLD, FACTOR_BYTES, WINDOW
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, OLD, STATES
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import OPEN, ProgramStore, fixture_forms, scope, verify_panel
from scripts.study_autonomy_affine_chronological_receipts import pack, unpack
from scripts.study_autonomy_affine_functional_fields import Planner, TICKETS, delivery, projection
from scripts.study_autonomy_affine_gap_cold_persistence import RecoveredGapMemory
from scripts.study_autonomy_affine_fresh_write import invoke
from scripts.study_autonomy_affine_mixed_fields import FIELD, ScalarTransaction, field_factors, scalar_history
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_receipt_reserve import method
from scripts.study_autonomy_affine_temporal_messages import combine
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

RELATION=FIELD+2
PRIMARY="relation-durable"
METHODS={"relation-myopic":"all-greedy","relation-static":"all-static",PRIMARY:"all-adaptive"}


def all_factors(archive,retained,writes):
    visible=[]
    extra={}
    for packet in archive:
        content=bytearray(packet[:4])
        for k in range(4,len(packet),3):
            tag,place,value=packet[k:k+3]
            if tag>=RELATION:
                assert tag-RELATION+6<len(TICKETS) and place==0
                extra.setdefault(packet[0],[]).append((tag-RELATION+6,value))
            else:
                content.extend((tag,place,value))
        visible.append(bytes(content))
    out=[]
    for epoch,roles,original in field_factors(visible,retained,writes):
        if len(roles)==3 and epoch in extra:
            w=original.ravel().copy()
            for relation,result in extra[epoch]:
                w[projection(relation)!=result]=0.
            assert w.sum()>0.
            original=(w/w.mean()).reshape(original.shape)
        out.append((epoch,roles,original))
    return out


class CurrentPlan(Planner):
    def __init__(self,actor):
        core=actor.controller
        super().__init__(core.p,core.stored,core.active)
        self.actor=actor

    def choices(self,label,first=None):
        return [k for k in range(len(TICKETS)) if k!=first and k not in self.actor.issued]

    def final(self,w,a,b):
        remaining=sum(t not in OLD for t in range(self.actor.window+2,25))
        quality=sum((remaining-1)*self.menu.reward(q)+self.menu.reward(q,8.) for q in self.split(w,b))
        if self.actor.mode=="all-adaptive":
            signed=set(self.actor.issued)|{a,b}
            core=self.actor.controller
            quality+=5.*w.sum()*sum(max(.02,core.future(r)) for r in range(3)
                                    if {2*r,2*r+1}<=signed and r not in core.certified)
        return quality


class Rich(ScalarTransaction):
    def __init__(self,core,params,rates,plan):
        super().__init__(core,params,rates,plan,0.)
        self.follow=None

    def begin(self,phase,parts,known,written):
        snapshot=b""
        if phase==COLD:
            stored=(*self.archive.phases,bytes(self.archive.packet))
            snapshot=pack([w for w in stored if len(w)>4 and phase-w[0]<=WINDOW])
            assert len(snapshot)<=FACTOR_BYTES
            self.saved=len(snapshot)
        self.archive.reopen(phase,parts)
        if snapshot:
            self.archive.phases=unpack(snapshot)
            assert pack(self.archive.phases)==snapshot
            self.archive.account()
        self.controller.begin(phase,parts,known,written)
        evidence=all_factors(self.archive.phases,known,written)
        self.p,n,overlap=combine(evidence,parts,phase,6,True,edge_stay=self.edge_stay)
        self.messages.append([phase,n,overlap])
        self.issued={}
        self.exact=np.ones(len(STATES),dtype=bool)
        self.window=0

    def buy(self,tick,role):
        self.window=tick
        if self.cycle<3:
            return 2*role
        first,self.follow=CurrentPlan(self).launch(self.mode)
        return first

    def settle(self,first):
        if self.cycle<3:
            return first^1
        if self.follow is not None:
            return self.follow
        return CurrentPlan(self).second(self.mode,first)

    def assimilate(self,action,value):
        assert action not in self.issued
        self.issued[action]=value
        stencil=projection(action)==value
        self.exact &= stencil
        self.p[~stencil]=0.
        self.p/=self.p.sum()
        surviving=STATES[self.exact]
        assert len(surviving)>0
        fixed=[]
        for role in set(range(3))-self.controller.certified:
            identity=np.unique(surviving[:,role])
            if len(identity)==1:
                self.controller.certified.add(role)
                fixed.append((role,ATOMS[int(identity[0])]))
        return fixed

    def keep(self,first,second):
        if first<6 and second==(first^1):
            code=(first//2)*2
            gain=self.issued[code]
            self.archive.certificate(code//2,(gain,3*(self.issued[code+1]-gain)%5))
            return
        for key in (first,second):
            value=self.issued[key]
            if key<6:
                self.archive.packet.extend((FIELD+key%2,key//2,value))
            else:
                self.archive.packet.extend((RELATION+key-6,0,value))
        self.archive.account()


def history(seed,world,actor):
    slots=ProgramStore()
    queue={}
    output=[]
    costs=Counter()
    for phase,scene in enumerate(world):
        keys=scene["slots"]
        actor.begin(phase,keys,slots.read_atoms(),slots.written)
        start=actor.panel()
        pending=None
        log=[]
        count=Counter()
        for tick,task in enumerate(scene["tasks"]):
            clock=25*phase+tick
            live=[queue.pop(clock)] if clock in queue else []
            actor.observe(live)
            form,x=scope(task["task"],scene["aliases"])
            label=actor.predict(form,x,task["old"])
            record={"answer":label,"arrivals":live}
            won=int(label==task["gold"])
            count.update(first=won,old=won*int(task["old"]),released=len(live),bad=int(task["bad"]))
            if task["notice"] is not None:
                queue[clock+5]=[phase,task["old"],form,x,task["notice"]]
            if pending is not None:
                selected=actor.settle(pending)
            elif tick in OPEN:
                candidate,why=actor.select(tick)
                record["decision"]=why
                count[why]+=1
                selected=actor.buy(tick,candidate) if candidate is not None else None
            else:
                selected=None
            if selected is not None:
                value=delivery(scene,selected)
                certified=actor.assimilate(selected,value)
                record["receipt"]=[selected,value]
                changes=[]
                for role,atom in certified:
                    r=slots.commit(keys[role],phase,atom,keys)
                    changes.append([role,list(atom),r])
                record["writes"]=changes
                actor.stored=slots.read_atoms()
                count.update(paid=1,primitives=2,relation=int(selected>=6),completed=len(changes))
                if pending is None:
                    pending=selected
                else:
                    actor.keep(pending,selected)
                    actor.controller.spent+=1
                    count["certificates"]+=1
                    pending=None
            log.append(record)
        assert pending is None
        after=actor.panel()
        points=verify_panel(seed,phase,DEV,after,scene["current"])
        count.update(qualified=int(points>=18),panel_correct=points)
        costs.update(count)
        output.append({"ticks":log,"start_panel":start,"end_panel":after,"qualification":points,
                       "stored":[[k,list(slots.values[k]),slots.written[k]] for k in sorted(slots.values)],
                       "ordinary_write":None,"counts":count})
    assert actor.controller.spent==16 and costs["paid"]==32 and costs["primitives"]==64
    return {"scores":costs,"cycles":output,"archive_bytes":actor.saved,"peak_archive":actor.archive.peak,
            "queue":list(queue.values())}


def work(job):
    seed,source,recipe,params,rates,association=job
    world=fixture_forms(seed,DEV)
    common=recipe|{"gate":"none"}
    output={"reserve":invoke(seed,world,method(recipe,DEV,source,True,12.,params)),
            "graph":invoke(seed,world,relationless(controllers(recipe,DEV,source,True),params,rates))}
    core=controllers(recipe,DEV,source,True)
    actor=RecoveredGapMemory(core,*recipe["opening_reuse"],*association["chosen"],"evidence-and-pairs")
    output["pairs"]=invoke(seed,world,actor)
    for label,mode,credit in (("packed","paired",0.),("scalar-durable","flexible",4.)):
        c=controllers(common,DEV,source,True)
        output[label]=scalar_history(seed,world,ScalarTransaction(c,params,rates,mode,credit))
    for label,reward in METHODS.items():
        c=controllers(common,DEV,source,True)
        output[label]=history(seed,world,Rich(c,params,rates,reward))
    return output


def relationless(core,params,rates):
    from functools import partial
    from scripts.study_autonomy_affine_temporal_messages import MessageReserve
    from scripts.study_autonomy_affine_temporal_survival import survival

    agent=MessageReserve(core,params,(6,True,True))
    agent.edge_stay=partial(survival,before=rates[0],after=rates[1])
    return agent


def main():
    p=ArgumentParser(description=__doc__)
    for key in ("seeds","exclusions","inputs","association","previous","frozen","calibration","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    seeds,history_=(list(map(int,rec.read_text().split())) for rec in (a.seeds,a.exclusions))
    assert len(seeds)==len(set(seeds))==24 and set(seeds).isdisjoint(history_)
    fit,freeze,calibration,association=map(read,(a.previous,a.frozen,a.calibration,a.association))
    assert freeze["fit_sha"]==digest(a.previous) and calibration["frozen_sha"]==digest(a.frozen)
    source={k:read(a.inputs/f"{k}.json") for k in INPUTS}
    shas={k:digest(a.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    assert shas==fit["input_shas"]==calibration["input_shas"] and all(association["source"][k]==v for k,v in shas.items())
    assert set(seeds).isdisjoint(fit["trained_seeds"]+calibration["seeds"])
    assert set(seeds).isdisjoint(s for row in source.values() for s in row["seeds"])
    recipe=read(a.inputs/"paced.json") | {
        "gate":source["prior"]["chosen"]["gate"],"coefficients":source["teacher"]["coefficients"],
        "opening_reuse":source["teacher"]["opening_reuse"]}
    prior=([np.asarray(k) for k in fit["coefficients"]],np.asarray(fit["continuation"]["learned:12.0"]))
    rates=calibration["forecasts"]["calibrated-split"]
    library(DEV)
    totals,rows={},[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[(s,source,recipe,prior,rates,association) for s in seeds]
        for seed,by_arm in zip(seeds,pool.map(work,jobs),strict=True):
            rows.append(by_arm)
            for label,run in by_arm.items():
                totals.setdefault(label,Counter()).update(run["scores"])
                totals[label]["attained"]+=run["scores"]["qualified"]>=18
            print(seed,{tag:(line["scores"]["first"],line["scores"].get("relation",0))
                        for tag,line in by_arm.items()},flush=True)
    signals=[{k:{"total":v["scores"]} for k,v in row.items()} for row in rows]
    contrast=paired(signals,PRIMARY,tuple(k for k in totals if k!=PRIMARY),"first",.2)
    passed=(contrast["delta_pp"]>=1. and contrast["ci95_pp"][0]>0. and
            all(totals[PRIMARY][k]>=totals["graph"][k] for k in ("qualified","attained")))
    save_json(a.output,{"seeds":seeds,"basis":shas,"calibration":digest(a.calibration),
                        "contrast":contrast,"selected":passed,"totals":totals,"runs":rows})
    print({k:(v["first"],v["qualified"],v["attained"],v["relation"],v["completed"]) for k,v in totals.items()},
          flush=True)
    print(contrast,passed,flush=True)


if __name__=="__main__":
    main()
