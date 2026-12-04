"""Condition older shared structure on the currently authenticated comparisons."""

from itertools import product

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_joint_prior import WIDTH as STRUCTURES, STEPS as FIT_STEPS, fit, pack_history
from scripts.autonomy_composed_joint_prior import summary_source, unpack_history, weight_cost
from scripts.autonomy_composed_posterior import BASE_WIDTH, choices, stable_prob
from scripts.autonomy_composed_rank import CAP, DIM, PERIOD, RANK, SIDES, decode, stamp
from scripts.autonomy_composed_receipt_model import count_loglaw
from scripts.autonomy_composed_refresh_schedule import WIDTH


REFERENCE="uniform-reference"
PRIMARY="conditioned-signs"
ROUTES=("broad-refit","single-sign",PRIMARY)
ARMS=(REFERENCE,*ROUTES)
STARTS=(5,7,9,11,13,15,17,19)
POOL=3072
REFITS=(8,17)


def components(history):
    labels=list(range(2*SIDES))
    for scope,*_ in history.values():
        a,b=decode(scope)
        left,right=labels[a],labels[SIDES+b]
        if left!=right:
            labels=[left if p==right else p for p in labels]
    return labels


def hypotheses(fitted,scope,disconnected):
    u,v,basis,error,_=fitted
    i,j=decode(scope)
    signed=np.asarray(list(product((-1.,1.),repeat=RANK))) if disconnected else np.ones((1,RANK))
    normalized=stable_prob(-9.*error)
    coefficient=u[:,i]*v[:,j]
    orbit=np.einsum("tr,sr,trd->tsd",coefficient,signed,basis).reshape(-1,DIM)*BASE_WIDTH
    weight=np.repeat(normalized/len(signed),len(signed))
    assert orbit.shape==(len(weight),DIM) and abs(float(weight.sum())-1.)<2e-12
    return np.round(orbit,8),weight


def choose_points(points,mass,n):
    quantile=(np.arange(n)+.5)/n
    slots=np.searchsorted(np.cumsum(mass),quantile,side="left")
    assert len(mass)==len(points) and slots.max()<len(points)
    return points[slots]


def legal_update(actor,points):
    hard=[(q,m) for q,m,e in actor.samples if e]
    weak=[(q,m) for q,m,e in actor.samples if not e]
    assert len(hard)==2 and all(m.sum()==1 for _,m in hard)
    supported=np.ones(len(points),dtype=bool)
    for task,mask in hard:
        supported&=mask[choices(points,task[3],task[-1])]
    strong=points[supported]
    if not len(strong):
        return None,0,[0,0]
    misses=np.zeros(len(strong),dtype=int)
    for task,mask in weak:
        misses+=~mask[choices(strong,task[3],task[-1])]
    ll,_=count_loglaw(len(weak),actor.rates,actor.prior)
    likelihood=ll[misses]
    pivot=float(likelihood.max())
    raw=np.exp(likelihood-pivot)
    law=raw/raw.sum()
    evidence=pivot+float(np.log(raw.sum()/len(points)))
    effective=1./float(law@law)
    return (strong,law,evidence,effective),len(strong),[len(points)*len(hard),len(strong)*len(weak)]


def transfer_fit(actor,clock,published,fitted):
    if fitted is None:
        return {},None
    i,j=decode(actor.scope)
    assert all(era<actor.epoch for era in published)
    scopes=[decode(r[0]) for r in published.values()]
    if not any(a==i for a,b in scopes) or not any(b==j for a,b in scopes):
        return {},None
    label=components(published)
    separated=label[i]!=label[SIDES+j]
    rng=np.random.default_rng([actor.seed,clock,29467626])
    noise=rng.normal(size=(POOL,DIM))
    broad=np.empty_like(noise)
    n=POOL//2 if actor.enabled else POOL
    broad[:n]=actor.prior_mean+noise[:n]@actor.chol.T
    if n!=POOL:
        broad[n:]=actor.extra_mean+noise[n:]@actor.extra_chol.T
    cloud=[]
    weights=[]
    for disjoint in (False,separated):
        centers,mass=hypotheses(fitted,actor.scope,disjoint)
        point=choose_points(centers,mass,POOL)+.60*(noise@actor.chol.T)
        cloud.append(np.round(point,8))
        weights.append(len(centers))
    batches=[legal_update(actor,np.round(broad,8)),*(legal_update(actor,p) for p in cloud)]
    baseline=batches[0][0]
    prior_floor=-28. if baseline is None else baseline[2]
    output={}
    selected=[]
    evidence=[]
    for route,(data,legal,work) in zip(ROUTES,batches,strict=True):
        if data is None:
            selected.append([legal,0.,0.])
            evidence.append(None)
            continue
        pts,prob,updated,ess=data
        if route==ROUTES[0]:
            strength=.50*min(1.,float(np.sqrt(ess/32.)))
        else:
            log_ratio=float(np.clip(updated-prior_floor,-18.,18.))
            strength=.75/(1.+np.exp(-log_ratio))*min(1.,float(np.sqrt(ess/32.)))
        aggregate=np.concatenate((actor.points,pts))
        mass=np.r_[(1.-strength)*actor.weights(),strength*prob]
        output[route]=reduced_support(aggregate,mass,WIDTH)
        selected.append([legal,round(ess,7),round(float(strength),10)])
        evidence.append(round(updated,10))
    calculated=np.asarray([x[2] for x in batches]).sum(axis=0).tolist()
    return output,{"disconnected":bool(separated),"components":[weights[0],weights[1]],"source_count":len(published),
                   "summary":selected,"log_evidence":evidence,"fields":calculated,"weak_seen":sum(not e for _,_,e in actor.samples)}


class EvidenceHistory:
    def __init__(self,seed):
        self.seed=seed
        self.history={}
        self.factors=None
        self.fit_rows=0
        self.peak_bytes=0
        self.commits=[]

    def add(self,actor):
        era=actor.epoch
        assert era==len(self.history) and sum(e for _,_,e in actor.samples)==2
        record=summary_source(actor.scope,actor.samples)
        self.history[era]=record
        rows=0
        if len(self.history) in STARTS:
            self.factors=fit(self.history,self.seed)
            rows=STRUCTURES*FIT_STEPS*sum(len(v[1]) for v in self.history.values())
            self.fit_rows+=rows
        use=actor.bytes+weight_cost(self.history)
        if self.factors is not None:
            use+=sum(a.nbytes for a in self.factors)
        self.peak_bytes=max(self.peak_bytes,use)
        assert self.peak_bytes<=CAP
        self.commits.append([era,stamp(pack_history({era:record})),rows,self.peak_bytes])

    def save(self):
        return {"history":pack_history(self.history),"fit":None if self.factors is None else [v.tolist() for v in self.factors],
                "fit_rows":self.fit_rows,"peak_bytes":self.peak_bytes,"commits":self.commits.copy()}

    def restore(self,state):
        self.history=unpack_history(state["history"])
        self.factors=None if state["fit"] is None else tuple(np.asarray(v) for v in state["fit"])
        self.fit_rows=state["fit_rows"]
        self.peak_bytes=state["peak_bytes"]
        self.commits=state["commits"].copy()


class TransferFit:
    def init_transfer(self,mode):
        assert mode in ARMS
        self.transfer_mode=mode
        self.evidence_history=EvidenceHistory(self.seed)

    def train(self,clock,evidence,points,**details):
        if clock%PERIOD in REFITS:
            work=self.evidence_history
            alternate,trace=transfer_fit(self.learner,clock,work.history,work.factors)
            details|={"transfer":trace,"selected_transfer":self.transfer_mode in alternate}
            points=alternate.get(self.transfer_mode,points)
        super().train(clock,evidence,points,**details)

    def release(self,clock,panel):
        self.evidence_history.add(self.learner)
        super().release(clock,panel)

    def checkpoint(self):
        return super().checkpoint()|{"transfer_mode":self.transfer_mode,"history":self.evidence_history.save()}

    def restore(self,state):
        assert state["transfer_mode"]==self.transfer_mode
        self.evidence_history.restore(state["history"])
        super().restore(state)
