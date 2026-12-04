"""Compare equally costly proofs when old operators form new executable contracts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random

import numpy as np

from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

P = 5
ATOMS = tuple(product(range(1, P), range(P)))
STATES = np.array(list(product(range(len(ATOMS)), repeat=3)), dtype=np.int8)
COEFF = np.asarray(ATOMS)[STATES]
DEV = tuple("".join(x) for x in permutations("012"))
HELD = ("0102", "1210", "2021", "0221", "1102", "2011")
CYCLES, WIDTH = 20, 25
WINDOWS = (0, 1)
OLD = (4, 9, 14, 19, 24)
WEAK = (2, 4, 7, 9, 12, 14, 17, 19, 22, 24)
DELAY = 5
REGIMES = ("stable", "replaced", "independent")
ARMS = ("fixed", "random", "snapshot", "reset", "product", "tree", "tree-entropy", "candidate")
WEIGHTS = (.18, .54, 1.1)
HAZARD = .04
NOISE = .18
NODES = 9
SIZE = len(ATOMS)
ROOT = np.full(len(STATES), 1 / len(STATES))
LINKS = tuple(combinations(range(3), 2))
PAIR_KEYS = tuple((i, j) for i, j in combinations(range(NODES),2) if i//3!=j//3)
TICKETS = (
    *(("slope", j, 0) for j in range(3)),
    *(("sum", j, 0) for j in range(3)),
    *(("chain", "".join(a), x) for a in permutations("012",2) for x in (0, 1)),
)


def tool(k, calls, x):
    for op in calls:
        a, b = ATOMS[k[int(op)]]
        x=(a*x+b)%P
    return x


def table(k, calls, table, row):
    cells=dict(table)
    for op in calls:
        a,b=ATOMS[k[int(op)]]
        cells={name:(a*x+b)%P for name,x in cells.items()}
    return cells[row]


def oracle(k, offer):
    kind, field, x = offer
    if kind=="chain":
        return tool(k,field,x)
    a=tool(k,str(field),0)
    b=tool(k,str(field),1)
    return (b-a if kind=="slope" else a+b)%P


def result(forms):
    data={}
    for word,x0 in product(forms,range(P)):
        x=np.full(len(STATES),x0)
        for op in word:
            a,b=COEFF[:,int(op),:].T
            x=(a*x+b)%P
        data[word,x0]=x.astype(np.int8)
    return data


LOOKUP=result(DEV+HELD)
ALPHABET=np.eye(P,dtype=np.float32)
VIEW={forms:np.concatenate([ALPHABET[LOOKUP[p,x]] for p,x in product(forms,range(P))],axis=1)
      for forms in (DEV,HELD)}
CHECKS=np.asarray([[oracle(k,offer) for k in STATES] for offer in TICKETS],dtype=np.int8)
MASK=CHECKS[:,None,:]==np.arange(P)[None,:,None]
FIELD_VIEW=np.concatenate([
    ALPHABET[(COEFF[:,j,0]*x+COEFF[:,j,1])%P] for j,x in product(range(3),range(P))
],axis=1)


def generate(seed,regime,forms):
    hidden=Random(seed)
    public=Random(seed ^ 0x786EE91)
    bank=hidden.choices(range(SIZE),k=NODES)
    legacy=tuple(hidden.choices(range(SIZE),k=3))
    known=set()
    for epoch in range(CYCLES):
        slots=tuple(3*op+public.randrange(3) for op in range(3))
        if regime=="replaced" and epoch in (7,14):
            slot=hidden.choice(slots)
            bank[slot]=hidden.choice([a for a in range(SIZE) if a!=bank[slot]])
        active=tuple(hidden.choices(range(SIZE),k=3)) if regime=="independent" else tuple(bank[j] for j in slots)
        aliases=list("012")
        public.shuffle(aliases)
        items=[]
        for tick in range(WIDTH):
            old=tick in OLD
            k=legacy if old else active
            order=public.choice(DEV if old else forms)
            wire="".join(aliases[int(op)] for op in order)
            x=public.randrange(P)
            if (tick+epoch)%2:
                task={"domain":"tool","calls":wire,"input":x}
                gold=tool(k,order,x)
            else:
                other=public.randrange(P)
                rows=(("main",x),("aux",other))
                if public.randrange(2):
                    rows=tuple(reversed(rows))
                task={"domain":"table","calls":wire,"cells":rows,"choose":"main"}
                gold=table(k,order,rows,"main")
            noise=hidden.randrange(1,P) if (
                not old and tick in WEAK and epoch>=10 and hidden.random()<NOISE
            ) else 0
            items.append({"task":task,"gold":gold,"ordinary":(gold+noise)%P if tick in WEAK else None})
        yield {"slots":slots,"aliases":aliases,"active":active,"legacy":legacy,"tasks":items,
               "combination_seen":slots in known}
        known.add(slots)


def visible(task,aliases):
    x=task["input"] if task["domain"]=="tool" else dict(task["cells"])[task["choose"]]
    return "".join(str(aliases.index(a)) for a in task["calls"]),x


def normalize(x):
    return x/x.sum()


def coupling(matrix,row,col):
    corrected=.96*matrix+.04*np.outer(row,col)
    for _ in range(7):
        corrected*= (row/corrected.sum(axis=1))[:,None]
        corrected*= (col/corrected.sum(axis=0))[None,:]
    return corrected


def marginals(posterior):
    axes=posterior.reshape((SIZE,)*3)
    alone=[axes.sum(axis=tuple(j for j in range(3) if j!=i)) for i in range(3)]
    paired=[axes.sum(axis=3-i-j) for i,j in LINKS]
    return alone,paired


class History:
    def __init__(self,mode):
        self.mode=mode
        self.solo=np.full((NODES,SIZE),1/SIZE)
        self.links=np.full((len(PAIR_KEYS),SIZE,SIZE),1/SIZE**2)
        self.link_seen=set()
        # Cache has 27 exact fixed slots, with a shared upper budget in every arm.
        self.cache={}

    def open(self,where):
        self.where=where
        if self.mode in ("fixed","random","reset"):
            return ROOT.copy(),[]
        if self.mode=="snapshot":
            return normalize((1-HAZARD)*self.cache.get(where,ROOT)+HAZARD*ROOT),[]
        solo=(1-HAZARD)*self.solo[list(where)]+HAZARD/SIZE
        joint=np.prod(solo[np.arange(3)[:,None],STATES.T],axis=0)
        if self.mode=="product":
            return normalize(joint),[]
        strength=[]
        for i,j in LINKS:
            known=(where[i],where[j])
            if known not in self.link_seen:
                continue
            position=PAIR_KEYS.index(known)
            independent=np.outer(solo[i],solo[j])
            edge=coupling(self.links[position],solo[i],solo[j])
            dependence=float((edge*np.log(edge/independent)).sum())
            if dependence>1e-8:
                strength.append((i,j,edge/independent,dependence))
        selected=sorted(strength,key=lambda e:(-e[3],e[0],e[1]))[:2]
        for i,j,value,_ in selected:
            joint *= value[STATES[:,i],STATES[:,j]]
        return normalize(joint),[[i,j] for i,j,_,_ in selected]

    def store(self,posterior):
        if self.mode=="snapshot":
            self.cache[self.where]=posterior.copy()
        elif self.mode not in ("fixed","random","reset"):
            solo,paired=marginals(posterior)
            self.solo[list(self.where)]=solo
            if self.mode!="product":
                for (i,j),pair in zip(LINKS,paired,strict=True):
                    key=(self.where[i],self.where[j])
                    self.links[PAIR_KEYS.index(key)]=pair
                    self.link_seen.add(key)


def modal(posterior,labels):
    v=np.bincount(labels,weights=posterior,minlength=P)
    return int(np.argmax(np.round(v,11)))


def choose(posterior,remaining,forms,arm,bonus):
    if arm=="tree-entropy":
        masses=MASK[remaining] @ posterior
        values=-(masses*np.log(np.maximum(masses,1e-180))).sum(axis=1)
    else:
        live=np.flatnonzero(posterior)
        weighted=(MASK[remaining][:,:,live]*posterior[live]).reshape(len(remaining)*P,-1).astype(np.float32)
        task=(weighted @ VIEW[forms][live]).reshape(len(remaining),P,-1,P)
        values=task.max(axis=3).sum(axis=1).mean(axis=1)
        if arm=="candidate":
            later=(weighted @ FIELD_VIEW[live]).reshape(len(remaining),P,-1,P)
            values=values+bonus*later.max(axis=3).sum(axis=1).mean(axis=1)
    return min(zip(remaining,values,strict=True),key=lambda p:(-round(float(p[1]),7),p[0]))[0]


def play(seed,regime,forms,arm,bonus):
    hist=History(arm)
    old=ROOT.copy()
    pending=defaultdict(list)
    counts=Counter()
    rng=Random(seed^0x2D951C0)
    episodes=[]
    trust=0.
    for epoch,frame in enumerate(generate(seed,regime,forms)):
        where=frame["slots"]
        prior,edges=hist.open(where)
        reuse=.08+.86/(1+np.exp(-trust)) if arm not in ("fixed","random","reset") else 0.
        active=reuse*prior+(1-reuse)*ROOT
        factor=np.ones(len(STATES))
        issued=set()
        events=[]
        for tick,row in enumerate(frame["tasks"]):
            clock=WIDTH*epoch+tick
            arrivals=pending.pop(clock,[])
            for generation,earlier,p,x,result in arrivals:
                compatible=LOOKUP[p,x]==result
                if earlier:
                    old=normalize(old*np.where(compatible,1.,.001))
                elif generation==epoch:
                    rate=NOISE/((1-NOISE)*(P-1)) if epoch>=10 else .001
                    local=np.where(compatible,1.,rate)
                    factor*=local
                    active=normalize(active*local)
                else:
                    counts["expired"]+=1
            task=row["task"]
            earlier=tick in OLD
            p,x=visible(task,frame["aliases"])
            answer=modal(old if earlier else active,LOOKUP[p,x])
            ok=answer==row["gold"]
            counts.update(first=int(ok),old=int(earlier and ok),
                          novel_first=int(not earlier and not frame["combination_seen"] and ok),
                          novel_total=int(not earlier and not frame["combination_seen"]))
            point={"answer":answer,"arrivals":arrivals}
            if tick in WEAK:
                reply=row["ordinary"]
                pending[clock+DELAY].append([epoch,earlier,p,x,reply])
                counts["bad"]+=reply!=row["gold"]
            if tick in WINDOWS:
                affordable=[j for j in range(len(TICKETS)) if j not in issued]
                if arm=="fixed":
                    j=min(affordable,key=lambda j:(j-epoch-tick)%len(TICKETS))
                elif arm=="random":
                    j=rng.choice(affordable)
                else:
                    j=choose(active,affordable,forms,arm,bonus)
                receipt=oracle(frame["active"],TICKETS[j])
                verified=CHECKS[j]==receipt
                factor*=verified
                active=normalize(active*verified)
                issued.add(j)
                counts.update(proofs=1, primitives=2)
                point["proof"]=[j,receipt]
            events.append(point)
        hist.store(active)
        trust=float(np.clip(.65*trust+np.log((prior@factor)/(ROOT@factor)),-12,12))
        episodes.append({"choices":events,"edges":edges,"reuse":float(reuse),
                         "old_panel":[modal(old,LOOKUP[p,x]) for p,x in product(DEV,range(P))]})
    assert (counts["proofs"],counts["primitives"])==(40,80)
    return {"scores":counts,"episodes":episodes}


def job(args):
    seed,mode,forms,bonus=args
    arms=tuple(str(x) for x in WEIGHTS) if mode=="fit" else ARMS
    return {k:play(seed,forms[0],forms[1],"candidate" if mode=="fit" else k,float(k) if mode=="fit" else bonus)
            for k in arms}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","test"))
    p.add_argument("seeds",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--fit",type=Path)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    seeds=[int(s) for s in a.seeds.read_text().split()]
    development=a.mode=="fit"
    assert len(set(seeds))==len(seeds)==(9 if development else 18)
    if not development:
        frozen=read(a.fit)
        assert set(seeds).isdisjoint(frozen["seeds"])
    forms=DEV if development else HELD
    tasks=[(seed,a.mode,(REGIMES[i%3],forms),0 if development else frozen["bonus"]) for i,seed in enumerate(seeds)]
    runs=[]
    totals=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,row in enumerate(pool.map(job,tasks)):
            runs.append(row)
            for k,v in row.items():
                totals[k].update(v["scores"])
            print(i,REGIMES[i%3],{k:v["scores"]["first"] for k,v in row.items()},flush=True)
    bonus=max(WEIGHTS,key=lambda v:(totals[str(v)]["first"],-v)) if development else frozen["bonus"]
    result={"bonus":bonus,"seeds":seeds,"seed_sha":digest(a.seeds),"totals":totals,"runs":runs}
    if not development:
        result["fit_sha"]=digest(a.fit)
    save_json(a.output,result)
    print(bonus,totals,flush=True)


if __name__=="__main__":
    main()
