"""A public table context with hidden reusable rank-three interaction rules."""

from collections import Counter
from random import Random
from hashlib import sha256
import json

import numpy as np

from scripts.autonomy_hidden_table_live import basis, table
from scripts.autonomy_verified_value_workload import old_registers, verified
from scripts.verify_autonomy_hidden_table_live import solve

EPOCHS=20
PERIOD=25
DIM=7
SIDES=5
RANK=3
DELAY=4
CAP=128*1024
SLOTS=10
TARGET=18
CLOCK=(2,8)
FAMILY=("dsl","old-1-4","old-5-12")
ARMS=("frozen","local","reuse","additive","interaction","factor-online","factor-fixed",
      "factor-random","factor-rule","candidate")
GRID=(
    {"shared":.35,"temperature":.70,"perspective":0.,"tolerance":.04},
    {"shared":.65,"temperature":.70,"perspective":.45,"tolerance":.08},
    {"shared":1.15,"temperature":.70,"perspective":.70,"tolerance":.12},
    {"shared":.80,"temperature":.50,"perspective":1.00,"tolerance":.10},
)
FILES=(
    "docs/autonomy-composed-rank.md","scripts/autonomy_composed_rank.py",
    "scripts/run_autonomy_composed_rank.py","scripts/verify_autonomy_composed_rank.py",
    "scripts/autonomy_hidden_table_live.py","scripts/autonomy_verified_value_workload.py",
    "scripts/verify_autonomy_hidden_table_live.py","scripts/verify_autonomy_verified_value_replay.py",
)


def canonical(data):
    return (json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode("ascii")


def stamp(data):
    return sha256(canonical(data)).hexdigest()


def public_contract(i,j):
    return [chr(65+i),chr(75+j)]


def decode(pair):
    return ord(pair[0])-65,ord(pair[1])-75


def make_world(seed,nonce,errors):
    view=Random(f"compose-rank-public-v1:{seed}")
    secret=Random(f"compose-rank-hidden-v1:{seed}:{nonce}")

    def nonzero():
        return secret.choice((-2,-1,1,2))

    left=[[nonzero() for _ in range(RANK)] for _ in range(SIDES)]
    right=[[nonzero() for _ in range(RANK)] for _ in range(SIDES)]
    latent=[[nonzero() for _ in range(DIM)] for _ in range(RANK)]
    order=list(range(SIDES))
    view.shuffle(order)
    rotation=list(range(SIDES))
    view.shuffle(rotation)
    seen={}
    docs=[]
    probes=[]
    deals={}
    laws=[]
    repeats=[]
    revisions=[]
    for era in range(EPOCHS):
        if era<15:
            i=order[era%SIDES]
            j=rotation[(era%SIDES+era//SIDES)%SIDES]
        else:
            i,j=view.choice(list(seen))
        fresh=(i,j) not in seen
        pulse=secret.random()<.50
        prior=seen.get((i,j))
        w=[sum(left[i][hour]*right[j][hour]*latent[hour][k] for hour in range(RANK)) for k in range(DIM)]
        if prior is not None:
            w=list(prior)
        if pulse:
            pulse_axis=secret.randrange(DIM)
            w[pulse_axis]+=secret.choice((-6,6))
        if not any(w):
            w[0]=1
        seen[(i,j)]=w
        laws.append(w)
        repeats.append(not fresh)
        revisions.append(pulse)
        layout=(era//2)%2
        pair=public_contract(i,j)

        def current(t):
            return table(view,layout if t%2==0 else 1-layout)

        def pub(era,pair,task):
            return {"date":era,"selectors":pair,"table":task}

        for clock in range(PERIOD):
            if clock in (9,19) or era==0 and clock%5==4:
                f="old-copy" if clock in (4,9,14) else "old-set"
                task=old_registers(view,f,str(view.randrange(4)))
                docs.append(pub(-1,[],task))
            elif clock in (4,14,24):
                age=era-view.randint(1,min(era,12))
                earlier=probes[age][0]["selectors"]
                docs.append(pub(age,earlier,table(view,1-layout)))
            else:
                docs.append(pub(era,pair,current(clock)))
        probes.append([pub(era,pair,current(q)) for q in range(24)])
        for offset in CLOCK:
            deals[str(era*PERIOD+offset)]=[pub(era,pair,table(view,layout,True)) for _ in range(4)]
    flips=set(secret.sample(range(EPOCHS*PERIOD),errors))
    # Hidden fields are used by the judge only.
    truth={"weights":laws,"flipped":sorted(flips),"repeat":repeats,"revised":revisions}
    return {"tasks":docs,"panel":probes,"offer":deals},truth


def rank_values(task,theta):
    scores=basis(task)@np.asarray(theta,dtype=np.int64)
    return scores*10-np.asarray([int(i) for i in task["ids"]])


def verifier(card,truth):
    t=card["table"]
    if card["date"]<0:
        return int(verified(t))
    best=int(rank_values(t,truth["weights"][card["date"]]).argmax())
    return t["rows"][best][-1]


def independent_answer(card,truth):
    if card["date"]<0:
        return int(solve(card["table"],0))
    weights=truth["weights"][card["date"]]
    def key(t):
        label,(a,b,c,d,_)=t
        terms=(10*a,10*b,10*c,10*d,a*b,b*c,(2*d-9)**2)
        return (sum(q*k for q,k in zip(terms,weights,strict=True)),-int(label))
    t=card["table"]
    return max(zip(t["ids"],t["rows"],strict=True),key=key)[1][-1]


def example(card):
    t=card["table"]
    return (card["date"],*decode(card["selectors"]),
            (basis(t)/np.array([90,90,90,90,81,81,81])).astype(np.float64),
            np.asarray([r[-1] for r in t["rows"]],dtype=np.int64),
            np.asarray([int(k) for k in t["ids"]],dtype=np.int64)*1e-5)


def soft(logits):
    q=np.exp(logits-logits.max(axis=-1,keepdims=True))
    return q/q.sum(axis=-1,keepdims=True)


def posterior(term,x,tie):
    return soft(x@term-tie)


def shifted_sum(values):
    z=np.max(values)
    return float(z+np.log(np.exp(values-z).sum()))


def loss_grad(theta,sample,mask,cert):
    *_,x,_,tie=sample
    logits=x@theta-tie
    p=soft(logits)
    if cert:
        b=np.zeros_like(p)
        b[mask]=soft(logits[mask])
        return shifted_sum(logits)-shifted_sum(logits[mask]),(p-b)@x
    mass=float(p[mask].sum())
    likelihood=.1+.8*mass
    delta=(.8/likelihood)*(mass*p-p*mask)
    return float(-np.log(likelihood)),delta@x


def torch_loss(logits,mask,cert):
    import torch

    passed=torch.from_numpy(mask)
    if cert:
        return logits.logsumexp(0)-logits[passed].logsumexp(0)
    return -(.1+.8*logits.softmax(0)[passed].sum()).log()


def torch_fast_grad(w,item,mask,cert):
    import torch

    _,_,_,fields,_,tie=item
    theta=torch.tensor(w,dtype=torch.float64,requires_grad=True)
    logits=torch.from_numpy(fields)@theta-torch.from_numpy(tie)
    loss=torch_loss(logits,mask,cert)
    loss.backward()
    return float(loss.detach()),theta.grad.detach().numpy()


def stage_score(prob,codes):
    return int(np.round(np.bincount(codes,weights=prob,minlength=6),11).argmax())


def own_shape(rng):
    # Tensor factors have nonzero independent initial directions while
    # their initial readout is small. The seed carries no hidden law.
    z=np.zeros((SIDES,DIM),dtype=np.float64)
    return {"A":z.copy(),"B":z.copy(),"D":np.zeros((SIDES,SIDES,DIM)),
            "U":rng.normal(0,.45,(SIDES,RANK)),"V":rng.normal(0,.45,(SIDES,RANK)),
            "G":rng.normal(0,.12,(RANK,DIM))}


def slow_value(model,i,j,mode):
    if mode=="empty":
        return np.zeros(DIM)
    val=model["A"][i]+model["B"][j]
    if mode=="dense":
        val=val+model["D"][i,j]
    if mode=="factor":
        val=val+(model["U"][i]*model["V"][j])@model["G"]
    return val


def clone(model):
    return {k:v.copy() for k,v in model.items()}


def shared_update(params,i,j,role,dw,take):
    take["A"][i]+=dw/2
    take["B"][j]+=dw/2
    if role=="dense":
        take["D"][i,j]+=dw
    if role=="factor":
        u,v=params["U"][i],params["V"][j]
        hidden=params["G"]@dw
        take["U"][i]+=hidden*v
        take["V"][j]+=hidden*u
        take["G"]+=np.outer(u*v,dw)


def review_gradient(model,samples,role,autodiff=False):
    out={k:np.zeros_like(v) for k,v in model.items()}
    for sample,mask,cert in samples:
        _,i,j,*_=sample
        w=slow_value(model,i,j,role)
        _,dw=loss_grad(w,sample,mask,cert)
        shared_update(model,i,j,role,dw,out)
    expected={k:v/len(samples) for k,v in out.items()}
    if autodiff:
        physical=shared_autodiff(model,samples,role)
        assert all(np.max(np.abs(expected[k]-physical[k]))<2e-11 for k in model)
        return physical
    return expected


def shared_autodiff(model,samples,role):
    import torch

    x={k:torch.tensor(v,dtype=torch.float64,requires_grad=True) for k,v in model.items()}
    result=[]
    for sample,mask,cert in samples:
        _,i,j,fields,_,tie=sample
        w=x["A"][i]+x["B"][j]
        if role=="dense":
            w=w+x["D"][i,j]
        if role=="factor":
            w=w+(x["U"][i]*x["V"][j])@x["G"]
        logits=torch.from_numpy(fields)@w-torch.from_numpy(tie)
        result.append(torch_loss(logits,mask,cert))
    torch.stack(result).mean().backward()
    return {k:np.zeros_like(model[k]) if v.grad is None else v.grad.detach().numpy()/
            (2 if k in ("A","B") else 1) for k,v in x.items()}


def pack_sample(sample):
    return [*sample[:3],*(x.tolist() for x in sample[3:])]


def unpack_sample(track):
    return (*track[:3],*(np.asarray(x) for x in track[3:]))


def role(arm):
    return {"frozen":"empty","local":"empty","reuse":"empty","additive":"add",
            "interaction":"dense"}.get(arm,"factor")


class Learner:
    def __init__(self,arm,seed,profile,autodiff=False):
        self.arm=arm
        self.seed=seed
        self.role=role(arm)
        self.profile=profile
        self.autodiff=autodiff
        self.theta=own_shape(np.random.default_rng(141031))
        self.live={}
        self.bank={}
        self.current=[]
        self.pending={}
        self.epoch=-1
        self.stats=Counter()
        self.bytes=0
        self.decisions=[]

    def weight(self,sample,erase=False,only_slow=False):
        e,i,j,*_=sample
        if self.arm=="frozen" or erase:
            return np.zeros(DIM)
        w=slow_value(self.theta,i,j,self.role)
        if not only_slow and e in self.live:
            w=w+self.live[e]["fast"]
        return w

    def open(self,era,visible):
        assert era==self.epoch+1
        self.epoch=era
        self.current=[]
        warm=np.zeros(DIM)
        if self.arm=="reuse":
            hits=[]
            for old in self.live.values():
                a,b=old["scope"]
                priority=int(a==visible[0])+int(b==visible[1])
                if priority:
                    hits.append((priority,old["fast"]))
            if hits:
                grade=max(x[0] for x in hits)
                warm=np.round(np.mean([w for k,w in hits if k==grade],axis=0)*.80,10)
        self.live[era]={"scope":list(visible),"fast":warm,"grad":np.full(DIM,.25)}
        if len(self.live)>SLOTS:
            gone=min(self.live)
            del self.live[gone]
            self.bank.pop(gone,None)
            self.stats["eviction"]+=1
        self.measure()

    def measure(self):
        def size(item):
            return 48+sum(x.nbytes for x in item[3:])
        value=sum(x.nbytes for x in self.theta.values())
        value+=sum(v["fast"].nbytes+v["grad"].nbytes+24 for v in self.live.values())
        value+=sum(size(sample)+len(mask) for sample,mask,_ in self.current)
        value+=sum(size(sample)+len(mask) for stage in self.bank.values() for sample,mask in stage)
        value+=sum(24+(size(p[0]) if p[0] is not None else 0) for p in self.pending.values())
        assert value<=CAP
        self.bytes=max(self.bytes,value)

    def predict(self,sample):
        return stage_score(posterior(self.weight(sample),sample[3],sample[-1]),sample[4])

    def store(self,clock,task,answer):
        self.pending[clock]=(task,answer)
        self.measure()

    def observe(self,clock,truth):
        item,answer=self.pending.pop(clock)
        self.stats["ordinary"]+=1
        if item is not None and self.arm!="frozen":
            eligible=(item[4]==answer)==truth
            self.learn(item,eligible,False)
        self.measure()

    def buy(self,cards,clock):
        if self.arm=="factor-fixed":
            return (clock//2)%4
        if self.arm=="factor-random":
            return Random(f"public-tensor-menu:{self.seed}:{clock}").randrange(4)
        beta=self.profile["perspective"] if self.arm in ("candidate","factor-rule") else 0.
        interests=[]
        for sample in cards:
            _,i,j,x,_,tie=sample
            p=posterior(self.weight(sample),x,tie)
            entropy=float(-p@np.log(np.maximum(p,1e-40)))
            drift=float(np.trace((x-p@x).T@((x-p@x)*p[:,None])))
            if self.arm=="frozen":
                entropy=0.
            sparsity=1.+np.linalg.norm(self.theta["U"][i]*self.theta["V"][j])
            interests.append(entropy+beta*drift*sparsity)
        return int(np.round(interests,10).argmax())

    def certify(self,item,answer):
        self.stats["paid"]+=1
        mask=item[4]==answer
        assert mask.sum()==1
        if self.arm!="frozen":
            self.learn(item,mask,True)
            self.bank.setdefault(self.epoch,[]).append((item,mask))
        self.measure()

    def learn(self,item,mask,cert):
        e,i,j,*_=item
        if e not in self.live:
            self.stats["dropped"]+=1
            return
        w=self.weight(item)
        loss,dw=loss_grad(w,item,mask,cert)
        if not cert and self.arm=="candidate" and np.exp(-loss)<.115:
            self.stats["skipped"]+=1
            return
        if self.autodiff:
            value,direction=torch_fast_grad(w,item,mask,cert)
            assert abs(value-loss)<2e-11 and np.max(np.abs(dw-direction))<2e-11
            dw=direction
        state=self.live[e]
        state["grad"]=np.round(state["grad"]+dw**2,10)
        rate=(1.2 if cert else .26)*self.profile['temperature']/.70
        state["fast"]=np.round(np.clip(state["fast"]-rate*dw/np.sqrt(state["grad"]),-8,8),10)
        self.stats["gradient"]+=1
        if cert and e==self.epoch and self.arm=="factor-online":
            change=review_gradient(self.theta,[(item,mask,True)],self.role,self.autodiff)
            self.stats["slow_material"]+=1
            self.transport(change,self.profile["shared"])
            self.stats["online_commits"]+=1
        if e==self.epoch:
            # Two certs always, up to six most recent ordinary events.
            self.current.append((item,mask,cert))
            excess=[index for index,a in enumerate(self.current) if not a[2]]
            if len(excess)>6:
                self.current.pop(excess[0])

    def propose(self,change,eta):
        size=np.sqrt(sum(float((v*v).sum()) for v in change.values()))
        reach=eta/max(1.,size)
        return {k:np.round(np.clip(v-reach*change[k],-8,8),10)
                for k,v in self.theta.items()}

    def transport(self,change,eta):
        self.replace_shared(self.propose(change,eta))

    def replace_shared(self,after):
        before=self.theta
        self.theta=after
        for item in self.live.values():
            i,j=decode(item["scope"])
            old=slow_value(before,i,j,self.role)
            shifted=slow_value(after,i,j,self.role)
            expected=old+item["fast"]
            item["fast"]=np.round(item["fast"]+old-shifted,10)
            error=np.max(np.abs(expected-(shifted+item["fast"])))
            assert error<2e-9

    def publish(self):
        if self.role=="empty" or self.arm=="factor-online":
            self.decisions.append("local-retain")
            return
        pool=[*self.current]
        old=[(q,m,True) for era in sorted(self.bank) if era!=self.epoch for q,m in self.bank[era]]
        replay=old[-6:]
        pool.extend(replay)
        self.stats["slow_material"]+=len(pool)
        if not pool:
            self.decisions.append("no-data")
            return
        change=review_gradient(self.theta,pool,self.role,self.autodiff)
        eta=self.profile["shared"]
        before=self.theta
        after=self.propose(change,eta)

        def risk(params,selected):
            loss=[loss_grad(slow_value(params,q[1],q[2],self.role),q,m,b)[0] for q,m,b in selected]
            return sum(loss)/len(loss) if loss else 0.

        current=[x for x in self.current if x[2]]
        lawful=risk(after,current)<=risk(before,current)+.004
        protected=risk(after,replay)<=risk(before,replay)+self.profile["tolerance"]
        accept=(lawful and protected) or self.arm in ("interaction","additive")
        self.stats["slow_proposals"]+=1
        if not accept:
            self.decisions.append("retain")
            return
        self.replace_shared(after)
        self.decisions.append("commit")

    def save(self):
        return {"theta":{k:v.tolist() for k,v in self.theta.items()},
                "live":[[e,v["scope"],v["fast"].tolist(),v["grad"].tolist()]
                        for e,v in self.live.items()],
                "bank":[[e,[[pack_sample(q),m.tolist()] for q,m in xs]] for e,xs in self.bank.items()],
                "current":[[pack_sample(q),m.tolist(),b] for q,m,b in self.current],
                "pending":[[t,pack_sample(q) if q is not None else None,a] for t,(q,a) in self.pending.items()],
                "epoch":self.epoch,"stats":dict(self.stats),"bytes":self.bytes,"decisions":self.decisions.copy()}

    def restore(self,snap):
        self.theta={k:np.asarray(v) for k,v in snap["theta"].items()}
        self.live={e:{"scope":ids,"fast":np.asarray(w),"grad":np.asarray(g)} for e,ids,w,g in snap["live"]}
        self.bank={e:[(unpack_sample(q),np.asarray(m)) for q,m in rows] for e,rows in snap["bank"]}
        self.current=[(unpack_sample(q),np.asarray(m),b) for q,m,b in snap["current"]]
        self.pending={t:(unpack_sample(q) if q is not None else None,a) for t,q,a in snap["pending"]}
        self.epoch=snap["epoch"]
        self.stats=Counter(snap["stats"])
        self.bytes=snap["bytes"]
        self.decisions=snap["decisions"].copy()
