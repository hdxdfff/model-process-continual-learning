"""Develop closed-loop affine support and learned retention scheduling."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from random import Random

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, HELD, LOOKUP, OLD, STATES, VIEW, modal, visible
from scripts.run_autonomy_physical_affine_capacity import LEGACY, WIDTH, certify, evaluate, fixture
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

OPEN=(0,7,14)
FIXED=("cycle","random","recency","gain-fixed")
FIT=("risk","retain")
RESERVED=("guard-risk","guard-retain","gain-retain")
FIXED_CLOCK=(*FIXED,"gain-retain")
RATES=(.015,.06,.12)
WEIGHTS=(.12,.36)
BUDGET=20
REDUCED=16
THRESHOLD=18
PANELS=24
MAX_PHASES=20
HAZARD=.10
SIZE=len(ATOMS)
CLEAN=.002
NOISY=.18
ATOM_INDEX={a:i for i,a in enumerate(ATOMS)}
ALPHABET=np.eye(SIZE,dtype=np.float32)
PORTS=np.asarray([ALPHABET[STATES[:,j]].T for j in range(3)])


def fixture_forms(seed,forms):
    source=fixture(seed)
    rng=Random(seed ^ 0x67A12C5B)
    for frame in source:
        for row in frame["tasks"]:
            p=rng.choice(forms)
            task=row["task"]
            x=task["value"] if task["domain"]=="tool" else dict(task["rows"])[task["target_row"]]
            task["program"]="".join(frame["aliases"][int(j)] for j in p)
            actual=evaluate(frame["legacy"] if row["old"] else frame["current"],p,x)
            # Preserve the frozen ordinary-release clock and corruption indicator.
            shift=(row["notice"]-row["gold"])%5 if row["notice"] is not None else 0
            row["gold"]=actual
            if row["notice"] is not None:
                row["notice"]=(actual+shift)%5
    return source


def scope(task,aliases):
    native={"calls":task["program"],"domain":task["domain"]}
    if task["domain"]=="tool":
        native["input"]=task["value"]
    else:
        native.update(cells=task["rows"],choose=task["target_row"])
    return visible(native,aliases)


def omission(written,active):
    return min((part for part in written if part not in LEGACY),
               key=lambda part:(part in active,written[part],part))


class ProgramStore:
    def __init__(self, choose=omission):
        self.choose=choose
        self.values={}
        self.written={}

    def read_atoms(self):
        return self.values.copy()

    def commit(self,part,cycle,value,active):
        removed=None
        if part not in self.values and len(self.values)==8:
            removed=self.choose(self.written,active)
            del self.values[removed],self.written[removed]
        self.written[part]=cycle
        self.values[part]=value
        return removed


class Controller:
    def __init__(self,method,quota,fee,carry,forms):
        self.method=method
        self.quota=quota
        self.fee=fee
        self.carry=carry
        self.forms=forms
        self.spent=0
        self.exposure=Counter()

    def begin(self,cycle,active,stored,written):
        self.cycle=cycle
        self.active=tuple(active)
        self.stored=stored
        self.written=written
        self.certified=set()
        marginals=np.full((3,SIZE),1/SIZE)
        for i,part in enumerate(active):
            if part in stored:
                marginals[i]*=HAZARD
                marginals[i,ATOM_INDEX[stored[part]]]+=1-HAZARD
            self.exposure[part]+=1
        self.p=np.prod(marginals[np.arange(3)[:,None],STATES.T],axis=0)
        self.p/=self.p.sum()

    def observe(self,arrivals):
        for past,legacy,form,x,symbol in arrivals:
            if past==self.cycle and not legacy:
                noise=CLEAN if self.cycle<10 else NOISY
                self.p[LOOKUP[form,x]!=symbol]*=noise/(4*(1-noise))
                self.p/=self.p.sum()

    def predict(self,form,x,old):
        if old:
            return evaluate([self.stored.get(i,(1,0)) for i in LEGACY],form,x)
        return modal(self.p,LOOKUP[form,x])

    def panel(self):
        return [self.predict(form,x,False) for form in self.forms for x in range(5)]

    def value(self,offered):
        mass=self.p.astype(np.float32)
        direct=(mass@VIEW[self.forms]).reshape(-1,5).max(axis=1).mean()
        keep=np.flatnonzero(self.p)
        payoffs=(PORTS[list(offered)][:,:,keep]*mass[keep])@VIEW[self.forms][keep]
        improved=payoffs.reshape(len(offered),SIZE,-1,5).max(axis=3).sum(axis=1).mean(axis=1)
        return {i:float(v-direct) for i,v in zip(offered,improved,strict=True)}

    def future(self,i):
        part=self.active[i]
        known=self.stored.get(part)
        evidence=.05 if known is None else float(self.p[STATES[:,i]==ATOM_INDEX[known]].sum())
        demand=lambda key:(self.exposure[key]+1)/(self.cycle+4)
        gain=(1-evidence)*demand(part)
        if known is None and len(self.written)==8:
            lost=omission(self.written,self.active)
            gain-=.35*demand(lost)
        return gain

    def select(self,tick):
        if tick not in OPEN or self.spent>=self.quota:
            return None,"closed"
        offset=OPEN.index(tick)
        if self.cycle<3:
            return (self.cycle,"commission") if offset==0 else (None,"commission-done")
        if self.method in FIXED_CLOCK and self.quota==REDUCED and self.cycle in (4,8,12,16):
            return None,"schedule-skip"
        if self.method in FIXED_CLOCK and offset:
            return None,"fixed-clock"
        offered=tuple(i for i in range(3) if i not in self.certified)
        left=self.quota-self.spent
        opportunity=(MAX_PHASES-self.cycle)*len(OPEN)-offset
        if self.method=="cycle":
            return self.cycle%3,"rotation"
        if self.method=="random":
            lottery=Random((self.cycle+87)*103943+sum((i+1)*k for i,k in enumerate(self.active)))
            return lottery.choice(offered),"random"
        if self.method=="recency":
            return min(offered,key=lambda i:(self.written.get(self.active[i],-1),i)),"recency"
        direct=self.value(offered)
        skew=self.carry if self.method in ("retain","guard-retain","gain-retain") else 0
        utilities={i:direct[i]+skew*self.future(i) for i in offered}
        role=min(offered,key=lambda i:(-round(utilities[i],7),i))
        if self.method in ("gain-fixed","gain-retain"):
            return role,"best-gain"
        if left>=opportunity:
            return role,"settle"
        price=max(.006,self.fee+.24*(1/3-left/opportunity))
        worth=utilities[role]
        if self.method in ("guard-risk","guard-retain"):
            target=3+round((self.cycle-2)*(self.quota-3)/17)
            floor=self.quota if self.cycle==MAX_PHASES-1 else target-1
            ceiling=min(self.quota,target+1)
            if self.spent>=ceiling:
                return None,"reserve"
            if floor-self.spent>=len(OPEN)-offset:
                return role,"pace"
            choices_left=sum(j not in OLD for j in range(tick+2,WIDTH))
            worth=direct[role]*choices_left/19+skew*self.future(role)
        return (role,"buy") if worth>=price else (None,"defer")

    def learn(self,role,slope,combined):
        atom=(slope,(3*(combined-slope))%5)
        self.p[STATES[:,role]!=ATOM_INDEX[atom]]=0.
        self.p/=self.p.sum()
        self.certified.add(role)
        self.spent+=1
        return atom


def panel_scope(forms):
    return [(p,x) for p in forms for x in range(5)]


def verify_panel(seed,cycle,forms,predictions,target):
    indices=Random((seed ^ 0x176311)+cycle).sample(range(30),PANELS)
    all_tasks=panel_scope(forms)
    return sum(predictions[i]==evaluate(target,*all_tasks[i]) for i in indices)


def run_history(seed,forms,method,fee,carry,quota,frames=None,controller=None,store=None,*,
                from_cycle=0,delayed=None,capture=None):
    ctl=controller if controller is not None else Controller(method,quota,fee,carry,forms)
    if store is None:
        store=ProgramStore()
    queue=dict(delayed) if delayed is not None else {}
    initial_spend=ctl.spent
    results=[]
    totals=Counter()
    frames=fixture_forms(seed,forms) if frames is None else frames
    for cycle,scene in enumerate(islice(frames,from_cycle,None),from_cycle):
        if capture is not None:
            capture(cycle,ctl,store,queue)
        active=scene["slots"]
        aliases=scene["aliases"]
        ctl.begin(cycle,active,store.read_atoms(),store.written)
        start=ctl.panel()
        ticks=[]
        stats=Counter()
        pending=None
        for t,row in enumerate(scene["tasks"]):
            clock=cycle*WIDTH+t
            arrivals=[queue.pop(clock)] if clock in queue else []
            ctl.observe(arrivals)
            form,x=scope(row["task"],aliases)
            guess=ctl.predict(form,x,row["old"])
            item={"answer":guess,"arrivals":arrivals}
            won=guess==row["gold"]
            stats.update(first=int(won),old=int(row["old"] and won),released=len(arrivals),
                         bad=int(row["bad"]))
            if row["notice"] is not None:
                queue[clock+5]=[cycle,row["old"],form,x,row["notice"]]
            if pending is not None:
                role,slope=pending
                response=certify(scene["current"],role,"sum")
                atom=ctl.learn(role,slope,response)
                part=active[role]
                evicted=store.commit(part,cycle,atom,active)
                ctl.stored=store.read_atoms()
                item.update(proof=[role,"sum",response],evicted=evicted)
                stats["certificates"]+=1
                pending=None
            elif t in OPEN:
                role,decision=ctl.select(t)
                item["decision"]=decision
                stats[decision]+=1
                if role is not None:
                    reply=certify(scene["current"],role,"slope")
                    # The first legitimate receipt is available to the very next answer.
                    ctl.p[np.asarray(ATOMS)[STATES[:,role],0]!=reply]=0.
                    ctl.p/=ctl.p.sum()
                    pending=role,reply
                    item["proof"]=[role,"slope",reply]
            ticks.append(item)
        assert pending is None
        end=ctl.panel()
        score=verify_panel(seed,cycle,forms,end,scene["current"])
        stats.update(qualified=int(score>=THRESHOLD),panel_correct=score)
        action={}
        if controller is not None:
            proposal=controller.consolidate()
            action["ordinary_write"]=proposal
            if proposal is not None:
                part=active[proposal["role"]]
                proposal["evicted"]=store.commit(part,cycle,tuple(proposal["atom"]),active)
                stats["ordinary_writes"]+=1
        totals.update(stats)
        results.append({"ticks":ticks,"start_panel":start,"end_panel":end,"qualification":score,
                        "stored":[[k,list(store.values[k]),store.written[k]] for k in sorted(store.values)],
                        "counts":stats,**action})
    executed=totals["certificates"]
    assert executed+initial_spend==ctl.spent==quota
    totals.update(paid=2*executed,primitives=4*executed)
    return {"cycles":results,"scores":totals}


def configurations(mode,parameters,reserved=False):
    adaptive=FIT+RESERVED if reserved else FIT
    if mode=="fit":
        for m in adaptive:
            fees=(0.,) if m=="gain-retain" else RATES
            weights=(0.,) if m in ("risk","guard-risk") else WEIGHTS
            for f in fees:
                for v in weights:
                    yield f"{m}:{f}:{v}",m,f,v,BUDGET
    else:
        for m in (*FIXED,*adaptive):
            f,v=parameters.get(m,(0.,0.))
            for b in (BUDGET,REDUCED):
                yield f"{m}:{b}",m,f,v,b


def work(args):
    seed,mode,parameters,reserved=args
    forms=DEV if mode=="fit" else HELD
    scenes=fixture_forms(seed,forms)
    return {name:run_history(seed,forms,method,fee,carry,quota,scenes)
            for name,method,fee,carry,quota in configurations(mode,parameters,reserved)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","test"))
    p.add_argument("seeds",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--fit",type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--reserved",action="store_true")
    a=p.parse_args()
    seeds=list(map(int,a.seeds.read_text().split()))
    fitting=a.mode=="fit"
    assert len(seeds)==len(set(seeds))==(12 if fitting else 24)
    fixed={} if fitting else read(a.fit)
    assert not set(seeds).intersection(fixed.get("seeds",()))
    if not fitting:
        assert a.reserved==fixed.get("reserved",False)
    parameters=fixed.get("parameters",{})
    totals={k:Counter() for k,*_ in configurations(a.mode,parameters,a.reserved)}
    traces=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,row in enumerate(pool.map(work,[(s,a.mode,parameters,a.reserved) for s in seeds])):
            traces.append(row)
            for label,out in row.items():
                totals[label].update(out["scores"])
            print(i,{k:v["scores"]["first"] for k,v in row.items()},flush=True)
    if fitting:
        for m in (FIT+RESERVED if a.reserved else FIT):
            _,f,v=max(((totals[n]["first"],f,v) for n,kind,f,v,_ in configurations("fit",{},a.reserved) if kind==m),
                      key=lambda row:(row[0],-row[1],-row[2]))
            parameters[m]=[f,v]
    result={"parameters":parameters,"seeds":seeds,"seed_sha":digest(a.seeds),"totals":totals,"runs":traces}
    if a.reserved:
        result["reserved"]=True
    if not fitting:
        result["fit_sha"]=digest(a.fit)
    save_json(a.output,result)


if __name__=="__main__":
    main()
