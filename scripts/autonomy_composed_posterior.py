"""Legal-evidence posterior learning and prospective acquisition for table rules."""

from collections import Counter
from random import Random
import json

import numpy as np

from scripts.autonomy_composed_acquisition import (
    CAP, CHOICES, CLOCK, DELAY, HEAD_CAP, PERIOD, STEPS, Stream,
)
from scripts.autonomy_composed_rank import (
    DIM, EPOCHS, TARGET, canonical, example, independent_answer, soft, stamp, verifier,
)
from scripts.autonomy_hidden_table_live import table

POST = ("independent","return","fixed","random","entropy","early-random","value-paid","value","no-certificate")
ARMS = ("warm-random", *POST)
PARTICLES = 192
REPRESENTATIVES = 8
BASE_WIDTH = 6.9
FLOOR = .075
TEMPERATURE = .45
AIR = .10
PUBLIC_PROBES = 24


def prior_observations(count, seed):
    public = Random(seed)
    cards = [example({"date":0,"selectors":["A","K"],"table":table(public,i%2)})
             for i in range(count)]
    return np.stack([x[3] for x in cards]), np.stack([x[-1] for x in cards]), np.stack([x[4] for x in cards])


PROXIES = prior_observations(PUBLIC_PROBES, "public-table-query-design-v1")
UNLEARNED = np.round(np.random.default_rng(71368317).normal(0.,BASE_WIDTH,(PARTICLES,DIM)),8)


def stable_prob(logits):
    return soft(np.asarray(logits,dtype=np.float64))


def choices(weights, fields, tie):
    return (fields @ weights.T - tie[...,None]).argmax(axis=-2)


def posterior_numbers(particles, fields, tie, eligible, exact):
    """Soft event likelihood with fixed symmetric contamination for weak receipts."""
    logits = (fields @ particles.T-tie[...,None])/TEMPERATURE
    transposed = logits.transpose(0,2,1)
    prob = stable_prob(transposed)
    mass = np.sum(prob * eligible[:,None,:],axis=-1)
    likelihood = np.where(exact[:,None],FLOOR+(1-FLOOR)*mass,AIR+(1-2*AIR)*mass)
    return np.log(likelihood).sum(axis=0)


def sample_indices(weights):
    targets = (np.arange(weights.size)+.5)/weights.size
    return np.minimum(np.searchsorted(np.cumsum(weights),targets,side="left"),len(weights)-1)


def matrix_support(code, mass):
    return np.stack([((code==c)*mass).sum(axis=-1) for c in range(6)],axis=-1)


def score_set(particles, mass, fields, tie, codes):
    handles = choices(particles,fields,tie)
    mapped = np.take_along_axis(codes,handles,axis=-1)
    return np.round(matrix_support(mapped,mass),11).argmax(axis=-1)


def information(probes, menu, particles, mass):
    """Expected answer utility over a fixed public proxy distribution."""
    x,tie,codes = probes
    mapped = np.take_along_axis(codes,choices(particles,x,tie),axis=1)
    outcome = np.eye(6)[mapped].reshape(-1,particles.shape[0],6)
    immediate = np.max((outcome*mass[None,:,None]).sum(axis=1),axis=-1).mean()
    ticket_fields = np.stack([item[3] for item in menu])
    ticket_tie = np.stack([item[-1] for item in menu])
    winner = choices(particles,ticket_fields,ticket_tie)
    reward, ambiguity = [], []
    for positions in winner:
        possibility = np.eye(6)[positions].T * mass
        joint = np.einsum("ik,qkj->iqj",possibility,outcome)
        reward.append(max(0.,float(joint.max(axis=-1).sum(axis=0).mean()-immediate)))
        observed = possibility.sum(axis=1)
        ambiguity.append(float(-observed @ np.log(np.maximum(observed,1e-40))))
    return np.round(reward,10),np.round(ambiguity,10),round(float(immediate),10)


def encode(item):
    return [*item[:3],*(v.tolist() for v in item[3:])]


def decode(item):
    return (*item[:3],*(np.asarray(v) for v in item[3:]))


class PosteriorLearner:
    def __init__(self, arm, seed, price):
        assert arm in POST
        self.arm = arm
        self.seed = seed
        self.price = price
        self.epoch = -1
        self.scope = []
        self.prior_mean = np.zeros(DIM)
        self.chol = BASE_WIDTH*np.eye(DIM)
        self.shared = BASE_WIDTH**2*np.eye(DIM)
        self.bank = {}
        self.samples = []
        self.points = UNLEARNED.copy()
        self.log_weight = np.zeros(PARTICLES)
        self.likelihood = np.zeros(PARTICLES)
        self.pending = {}
        self.stats = Counter()
        self.decisions = []
        self.bytes = 0
        self.head_bytes = 0
        self.closed = False
        self.refreshes = 0

    def weights(self):
        return stable_prob(self.log_weight)

    def distribution(self, era, erase=False):
        if erase:
            return UNLEARNED,np.full(len(UNLEARNED),1/len(UNLEARNED))
        if era in self.bank:
            _,q,scale,mass = self.bank[era]
            return q.astype(float)*scale, mass.astype(float)/15.
        assert era==self.epoch
        return self.points,self.weights()

    def cost(self):
        # Each stored head has 56 coordinate bytes, four packed weight bytes,
        # a float32 scale, and four bytes for address and flags.
        persistent = sum(q.nbytes+12 for _,q,_,_ in self.bank.values())
        assert persistent<=HEAD_CAP
        numeric = sum(v.nbytes for v in (self.points,self.log_weight,self.likelihood,self.shared,self.prior_mean,self.chol))
        for item,eligible,_ in self.samples:
            numeric += sum(v.nbytes for v in item[3:])+len(eligible)+24
        for item,_ in self.pending.values():
            numeric += 24
            if item is not None:
                numeric += sum(v.nbytes for v in item[3:])
        assert persistent+numeric<=CAP
        self.head_bytes = max(self.head_bytes,persistent)
        self.bytes = max(self.bytes,persistent+numeric)

    def rng(self, operation):
        return np.random.default_rng([self.seed,self.epoch,len(self.samples),operation])

    def open(self, era, selectors):
        assert era==self.epoch+1
        self.epoch,self.scope = era,list(selectors)
        self.closed=False
        self.refreshes=0
        recurring = next(((p,s,m) for key,p,s,m in reversed(list(self.bank.values())) if key==self.scope),None)
        shape = self.shared if self.arm not in ("independent","return") else BASE_WIDTH**2*np.eye(DIM)
        if recurring is None or self.arm=="independent":
            self.prior_mean=np.zeros(DIM)
            self.chol=np.linalg.cholesky(shape)
        else:
            points,scale,mass=recurring
            self.prior_mean=np.round((mass.astype(float)/15. @ points)*scale*.88,8)
            self.chol=np.linalg.cholesky(shape*.30+np.eye(DIM)*1.8)
            self.stats["restart_prior"]+=1
        self.samples = []
        self.points = np.round(self.prior_mean+self.rng(0).normal(size=(PARTICLES,DIM))@self.chol.T,8)
        self.log_weight = np.zeros(PARTICLES)
        self.likelihood = np.zeros(PARTICLES)
        self.cost()

    def result(self, era, fields, tie, codes, erase=False):
        return score_set(*self.distribution(era,erase),fields,tie,codes)

    def predict(self, item):
        return int(self.result(item[0],item[3],item[-1],item[4]))

    def buy(self, cards, t):
        tag = self.arm
        if tag=="no-certificate":
            return -1
        if tag=="early-random" and t%PERIOD!=CLOCK[0]:
            return -1
        if tag in ("independent","return","random","early-random"):
            return Random(f"posterior-table-random:{self.seed}:{t}").randrange(len(cards))
        if tag=="fixed":
            return (t//2)%len(cards)
        reward,entropy,_ = information(PROXIES,cards,self.points,self.weights())
        self.stats["decisions"]+=1
        if tag=="entropy":
            return int(entropy.argmax())
        idx=int(reward.argmax())
        limit=self.price[CLOCK.index(t%PERIOD)]
        return -1 if tag=="value" and reward[idx]<=limit else idx

    def store(self, clock, item, answer):
        self.pending[clock]=(item,answer)
        self.cost()

    def observe(self, clock, bit):
        item,answer=self.pending.pop(clock)
        self.stats["ordinary"]+=1
        if item is None:
            return
        if item[0]!=self.epoch or self.closed:
            self.stats["held_old"]+=1
            return
        self.learn(item,(item[4]==answer)==bit,False)

    def certify(self, item, answer):
        self.stats["paid"]+=1
        assert item[0]==self.epoch and not self.closed
        mask=item[4]==answer
        assert sum(mask)==1
        self.learn(item,mask,True)

    def history_arrays(self):
        return (np.stack([x[0][3] for x in self.samples]),np.stack([x[0][-1] for x in self.samples]),
                np.stack([x[1] for x in self.samples]),np.asarray([x[2] for x in self.samples]))

    def learn(self,item,eligible,exact):
        if not any(eligible) or all(eligible):
            self.stats["uninformative"]+=1
            assert not exact
            return
        likelihood=posterior_numbers(self.points,item[3][None,:,:],item[-1][None,:],
                                      eligible[None,:],np.asarray([exact]))
        self.samples.append((item,eligible,exact))
        self.log_weight += likelihood
        self.likelihood += likelihood
        probability=self.weights()
        effective=1/float(probability@probability)
        if effective < (.70 if exact else .48) * PARTICLES:
            selected=sample_indices(probability)
            self.points=self.points[selected]
            self.likelihood=self.likelihood[selected]
            self.log_weight=np.zeros(PARTICLES)
            operations=2 if exact else 1
            legal=self.history_arrays()
            for j in range(operations):
                rng=self.rng(j+1)
                shrink=.42
                proposal=(self.prior_mean+(self.points-self.prior_mean)*np.sqrt(1-shrink**2)
                          +shrink*rng.normal(size=(PARTICLES,DIM))@self.chol.T)
                proposal=np.round(proposal,8)
                score=posterior_numbers(proposal,*legal)
                previous=self.likelihood
                switches=np.log(rng.random(PARTICLES)) < np.minimum(0.,score-previous)
                self.points[switches]=proposal[switches]
                self.likelihood=np.where(switches,score,previous)
                self.stats["transition_proposals"]+=PARTICLES
                self.stats["accepted_transitions"]+=int(switches.sum())
            self.stats["resampled"]+=1
            self.refreshes+=1
        self.stats["updates"]+=1
        self.cost()

    def publish(self):
        p=self.weights()
        cdf=np.cumsum(p)
        picks=np.minimum(np.searchsorted(cdf,(np.arange(REPRESENTATIVES)+.5)/REPRESENTATIVES),len(p)-1)
        centers=self.points[picks]
        support=np.zeros(REPRESENTATIVES)
        norm=(self.points*self.points).sum(axis=1,keepdims=True)
        for _ in range(4):
            delta=np.maximum(0.,norm + (centers*centers).sum(axis=1)-2*self.points@centers.T)
            group=np.round(delta,10).argmin(axis=1)
            for k in range(REPRESENTATIVES):
                weight=p*(group==k)
                support[k]=weight.sum()
                if support[k]>.00001:
                    centers[k]=(weight @ self.points)/support[k]
        scale=max(float(np.max(np.abs(centers)))/127.,1e-5)
        raw=np.round(15.*support,10)
        whole=np.floor(raw).astype(np.uint8)
        rest=15-int(whole.sum())
        assert 0<=rest<=REPRESENTATIVES
        whole[np.argsort(whole-raw,kind="stable")[:rest]]+=1
        assert whole.sum()==15
        self.bank[self.epoch]=(self.scope.copy(),np.round(centers/scale).astype(np.int8),
                               float(np.float32(scale)),whole)
        avg=p@self.points
        # Aggregate a low-rank tendency from legally learned posterior means.
        certs=[(q,m) for q,m,exact in self.samples if exact]
        relative=1. / float(p@p)
        normal=np.linalg.solve(self.chol,avg-self.prior_mean)
        if len(certs)>=1 and np.linalg.norm(normal)>=.34 and (
                relative < .98*PARTICLES or self.refreshes>0):
            goal=.68*np.outer(avg,avg)+.32*(BASE_WIDTH**2)*np.eye(DIM)
            conversion=BASE_WIDTH**2*DIM/max(np.trace(goal),1e-5)
            self.shared=np.round(.86*self.shared+.14*(goal*conversion),8)
            self.decisions.append("consolidate")
        else:
            self.decisions.append("retain")
        self.closed=True
        self.cost()

    def save(self):
        return {"epoch":self.epoch,"scope":self.scope,"prior":self.prior_mean.tolist(),"chol":self.chol.tolist(),
                "shared":self.shared.tolist(),
                "bank":[[e,key,v.tolist(),s,bytes(int(x)|(int(y)<<4)
                         for x,y in zip(m[::2],m[1::2],strict=True)).hex()]
                        for e,(key,v,s,m) in self.bank.items()],
                "points":self.points.tolist(),"log":self.log_weight.tolist(),"likelihood":self.likelihood.tolist(),
                "samples":[[encode(item),loc.tolist(),use] for item,loc,use in self.samples],
                "pending":[[t,None if item is None else encode(item),a] for t,(item,a) in self.pending.items()],
                "actions":self.decisions.copy(),"counts":dict(self.stats),"bytes":self.bytes,
                "head_bytes":self.head_bytes,"closed":self.closed,"refreshes":self.refreshes}

    def restore(self, state):
        self.epoch,self.scope=state["epoch"],state["scope"].copy()
        self.prior_mean=np.asarray(state["prior"])
        self.chol=np.asarray(state["chol"])
        self.shared=np.asarray(state["shared"])
        self.points=np.asarray(state["points"])
        self.log_weight=np.asarray(state["log"])
        self.likelihood=np.asarray(state["likelihood"])
        self.bank={e:(key.copy(),np.asarray(v,dtype=np.int8),s,
                      np.asarray([(packed>>b)&15 for packed in bytes.fromhex(m) for b in (0,4)],dtype=np.uint8))
                   for e,key,v,s,m in state["bank"]}
        assert all(m.sum()==15 for _,_,_,m in self.bank.values())
        self.samples=[(decode(x),np.asarray(m),b) for x,m,b in state["samples"]]
        self.pending={t:(None if x is None else decode(x),a) for t,x,a in state["pending"]}
        self.stats=Counter(state["counts"])
        self.decisions=state["actions"].copy()
        self.bytes,self.head_bytes,self.closed=state["bytes"],state["head_bytes"],state["closed"]
        self.refreshes=state["refreshes"]


class PosteriorStream(Stream):
    def __init__(self, seed, arm, world, hidden, price, panels=None):
        super().__init__(seed,"warm-rule",world,hidden,panels=panels)
        self.actor=PosteriorLearner(arm,seed,price)
        self.prepublication=[]

    def panel(self, era, erase=False):
        _,fields,tie,codes,gold=self.panels[era]
        labels=codes.argmax(axis=-1)
        return int((self.actor.result(era,fields,tie,labels,erase)==gold).sum())

    def move(self, option=None):
        assert self.ready
        t = self.t
        era, offset = divmod(t,PERIOD)
        ticket=None
        cards=self.offers.get(t)
        if cards is not None:
            option=self.actor.buy(cards,t) if option is None else option
            assert option in CHOICES
            if option>=0:
                ticket=verifier(self.world["offer"][str(t)][option],self.hidden)
                self.actor.certify(cards[option],ticket)
                self.cost+=1
            else:
                self.actor.stats["passes"]+=1
        else:
            assert option is None
        value=self.panel(era)
        if self.milestones[era] is None and value>=TARGET:
            self.milestones[era]=[t,self.cost]
        task,item=self.world["tasks"][t],self.samples[t]
        expected=verifier(task,self.hidden)
        answer=independent_answer(task,None) if item is None else self.actor.predict(item)
        self.actor.store(t,item,answer)
        self.replies[t+DELAY]=(answer==expected)^(t in self.faults)
        date=task["date"]
        category=("dsl" if date<0 else "repeat" if date==era and self.hidden["repeat"][era] else
                  "novel" if date==era else "old-1-4" if era-date<=4 else "old-5-12")
        self.scores.update({"first":int(answer==expected),category+":n":1,category+":ok":int(answer==expected)})
        self.records.append([t,answer,expected,self.recorded_receipt,option,ticket])
        if offset==PERIOD-1:
            self.prepublication.append(value)
            self.actor.publish()
            self.released.append(self.panel(era))
        self.ready=False
        self.t+=1
        return int(answer==expected),value,date==era

    def snapshot(self):
        return super().snapshot()|{"uncompressed":self.prepublication.copy()}

    def restore(self,state):
        super().restore(state)
        self.prepublication=state["uncompressed"].copy()

    def fork(self,snapshot):
        branch=object.__new__(type(self))
        branch.__dict__.update(self.__dict__)
        branch.actor=PosteriorLearner(self.actor.arm,self.seed,self.actor.price)
        branch.records=[]
        branch.restore(snapshot)
        return branch

    def finish(self):
        assert self.t==STEPS and not self.ready
        for t,bit in sorted(self.replies.items()):
            self.actor.observe(t-DELAY,bit)
        self.replies.clear()
        stats=self.actor.stats
        assert stats["ordinary"]==STEPS and stats["paid"]+stats["passes"]==len(self.offers)
        return {"scores":dict(self.scores),"records":self.records,"published":self.released,
                "uncompressed":self.prepublication,"final":[self.panel(e) for e in range(EPOCHS)],
                "erased":[self.panel(e,True) for e in range(EPOCHS)],"cost":dict(stats),
                "attainment":self.milestones,"weights":self.actor.save()}


def run_history(seed, world, hidden, arm, price, panels=None):
    if arm=="warm-random":
        actor=Stream(seed,"random",world,hidden,panels=panels)
    else:
        actor=PosteriorStream(seed,arm,world,hidden,price,panels)
    for t in range(STEPS):
        actor.begin()
        actor.move()
        if t+1==250:
            saved=actor.snapshot()
            rows=actor.records.copy()
            raw=canonical(saved)
            actor=actor.fork(json.loads(raw))
            assert canonical(actor.snapshot())==raw
            boundary={"clock":t+1,"sha":stamp(saved),"due":len(saved["replies"])}
            actor.records=rows
    return actor.finish()|{"checkpoint":boundary}
