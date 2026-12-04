"""Construct transfer priors only from private parameters already published."""

import numpy as np

from scripts.autonomy_composed_acquisition import CAP, CLOCK, PERIOD
from scripts.autonomy_composed_calibrated import ReadoutStream, row_law, value_tables
from scripts.autonomy_composed_posterior import (
    BASE_WIDTH, DIM, FLOOR, PARTICLES, PosteriorLearner, posterior_numbers, sample_indices,
)
from scripts.autonomy_composed_rank import SIDES, decode


RANK = 3
TRIALS = 5
ITERATIONS = 13
REGULARIZATION = .31
BASE = BASE_WIDTH**2


def archived_means(bank):
    latest={}
    for scope,points,scale,mass in bank.values():
        weights=mass.astype(float)/15
        latest[tuple(decode(scope))]=weights @ points.astype(float)*scale
    return latest


def trace_match(matrix,value):
    return matrix * (value/max(float(np.trace(matrix)),1e-9))


def normalized_outer(rows):
    return trace_match(rows.T @ rows,BASE*DIM)


def solve_row(other,basis,values):
    parts=(other[:,:,None]*basis[None,:,:]).transpose(0,2,1).reshape(-1,RANK)
    return np.linalg.solve(parts.T @ parts+REGULARIZATION*np.eye(RANK),
                           parts.T @ values.reshape(-1))


def factorized(rows,indices,target):
    ys=rows/BASE_WIDTH
    left,right=indices.T
    rng=np.random.default_rng(147113)
    _,_,axes=np.linalg.svd(ys,full_matrices=False)
    axes=axes[:RANK]
    predicted,costs=[],[]
    for _ in range(TRIALS):
        a=rng.normal(0,.65,(SIDES,RANK))
        b=rng.normal(0,.65,(SIDES,RANK))
        c=axes.copy()
        for _ in range(ITERATIONS):
            for j in range(SIDES):
                z=left==j
                if z.any():
                    a[j]=solve_row(b[right[z]],c,ys[z])
            for j in range(SIDES):
                z=right==j
                if z.any():
                    b[j]=solve_row(a[left[z]],c,ys[z])
            w=a[left]*b[right]
            c=np.linalg.solve(w.T@w+REGULARIZATION*np.eye(RANK),w.T@ys)
        w=a[left]*b[right]
        residual=float(((w@c-ys)**2).mean())
        target_value=(a[target[0]]*b[target[1]])@c * BASE_WIDTH
        predicted.append(target_value)
        costs.append(residual)
    error=np.asarray(costs)
    probs=np.exp(-9*(error-error.min()))
    probs/=probs.sum()
    pts=np.stack(predicted)
    center=probs@pts
    width=np.sqrt(probs @ np.sum((pts-center)**2,axis=1))/BASE_WIDTH
    shrink=.64/(1+.46*width)
    return np.round(np.clip(center*shrink,-10.,10.),8),round(float(width),9)


def proposal(bank, scope, shared, estimate_mean=True):
    """Return None without a fresh scope and enough lawful related evidence."""
    known=archived_means(bank)
    target=tuple(decode(scope))
    if target in known or len(known)<5:
        return None
    i,j=target
    near=np.asarray([v for (a,b),v in known.items() if a==i or b==j],dtype=float)
    if len(near)<2:
        return None
    # Half the variance still comes from the prior shared covariance.
    neighbor=.50*shared+.35*normalized_outer(near)+.15*BASE*np.eye(DIM)
    score=0.
    ready=False
    guess=np.zeros(DIM)
    if estimate_mean:
        ix=np.asarray(list(known),dtype=int)
        if len(known)>=8 and (ix[:,0]==i).sum()>=1 and (ix[:,1]==j).sum()>=1:
            guess,score=factorized(np.stack(list(known.values())),ix,target)
            ready=True
    return np.round(guess,8),np.round(neighbor,8),ready,score


def particle_cloud(seed,era,mean,shape):
    z=np.random.default_rng([seed,era,0,0]).normal(size=(PARTICLES,DIM))
    return np.round(mean+z@np.linalg.cholesky(shape).T,8)



MODES={
    "old-fixed":("old","fixed"), "old-entropy":("old","entropy"),
    "scope-fixed":("scope","fixed"), "rank-fixed":("rank","fixed"),
    "mix-fixed":("mix","fixed"), "mix-random":("mix","random"), "mix-entropy":("mix","entropy"),
    "mix-pending":("mix","pending"), "mix-active-paid":("mix","active-paid"), "mix-active":("mix","active"),
}
CANDIDATE="mix-active"


class TransferLearner(PosteriorLearner):
    """Within-component reversible updates preserve the two different priors."""

    def __init__(self,seed,width,planner,price,bonus):
        super().__init__(planner if planner in ("fixed","random","entropy") else "value",seed,price)
        self.width=width
        self.planner=planner
        self.bonus=bonus
        self.group=np.zeros(PARTICLES,dtype=np.int8)
        self.extra_mean=np.zeros(DIM)
        self.extra_chol=np.eye(DIM)
        self.enabled=False
        self.open_log=[]

    def cost(self):
        super().cost()
        # Count the added durable parameters and the per-phase accountable traces.
        extra=self.group.nbytes+self.extra_mean.nbytes+self.extra_chol.nbytes
        assert self.bytes+extra+32*len(self.open_log)<=CAP

    def open(self,era,selectors):
        super().open(era,selectors)
        self.group.fill(0)
        self.enabled=False
        proposal_shape=proposal(self.bank,selectors,self.shared,estimate_mean=self.width!="scope") if self.width!="old" else None
        if proposal_shape is None:
            self.open_log.append([era,"base",False,0.,0.])
            return
        shift,scatter,fitted,spread=proposal_shape
        self.extra_mean=shift
        self.extra_chol=np.linalg.cholesky(scatter)
        self.stats["transferred"]+=1
        self.stats["factor_fits"]+=int(fitted)
        if self.width=="mix":
            n=PARTICLES//2
            self.group[n:]=1
            self.points[n:]=particle_cloud(self.seed,era,self.extra_mean,scatter)[n:]
            self.enabled=True
        else:
            self.prior_mean=self.extra_mean.copy()
            self.chol=self.extra_chol.copy()
            self.points=particle_cloud(self.seed,era,self.prior_mean,scatter)
        self.open_log.append([era,self.width,bool(fitted),spread,round(float(np.linalg.norm(shift)),9)])

    def learn(self,item,eligible,exact):
        if not self.enabled:
            super().learn(item,eligible,exact)
            return
        if not eligible.any() or eligible.all():
            self.stats["uninformative"]+=1
            assert not exact
            return
        delta=posterior_numbers(self.points,item[3][None,:,:],item[-1][None,:],
                                eligible[None,:],np.asarray([exact]))
        self.samples.append((item,eligible,exact))
        self.log_weight+=delta
        self.likelihood+=delta
        probability=self.weights()
        effective=1/float(probability@probability)
        if effective<(.70 if exact else .48)*PARTICLES:
            indirect=sample_indices(probability)
            self.group=self.group[indirect]
            self.points=self.points[indirect]
            self.likelihood=self.likelihood[indirect]
            self.log_weight=np.zeros(PARTICLES)
            center=np.where(self.group[:,None]>0,self.extra_mean[None,:],self.prior_mean[None,:])
            legal=self.history_arrays()
            for j in range(2 if exact else 1):
                rng=self.rng(j+1)
                noise=rng.normal(size=(PARTICLES,DIM))
                step=np.where(self.group[:,None]>0,noise@self.extra_chol.T,noise@self.chol.T)
                move=np.round(center+(self.points-center)*np.sqrt(1-.42**2)+.42*step,8)
                score=posterior_numbers(move,*legal)
                accepted=np.log(rng.random(PARTICLES))<np.minimum(0.,score-self.likelihood)
                self.points[accepted]=move[accepted]
                self.likelihood=np.where(accepted,score,self.likelihood)
                self.stats["transition_proposals"]+=PARTICLES
                self.stats["accepted_transitions"]+=int(accepted.sum())
            self.stats["resampled"]+=1
            self.refreshes+=1
        self.stats["updates"]+=1
        self.cost()

    def modes_information(self,menu):
        mass=self.weights()
        mixture=float(mass[self.group==1].sum())
        if not 1e-8<mixture<1-1e-8:
            return np.zeros(len(menu))
        groups=np.stack((mass*(self.group==0),mass*(self.group==1)))
        prior=groups.sum(axis=1)
        result=[]
        for item in menu:
            like=(FLOOR+(1-FLOOR)*row_law(item,self.points))/(1+5*FLOOR)
            joint=groups@like
            nominal=prior[:,None]*joint.sum(axis=0)
            result.append(float((joint*np.log(joint/nominal)).sum()))
        return np.round(np.maximum(0.,result),10)

    def buy(self,cards,t):
        if self.planner in ("fixed","random","entropy"):
            return super().buy(cards,t)
        before,late,_=value_tables(self,cards,t)
        offset=CLOCK.index(t%PERIOD)
        extra=self.modes_information(cards) if self.enabled else np.zeros(len(cards))
        values=np.round(late+(.5**offset)*self.bonus*extra,10)
        index=int(values.argmax())
        self.stats["decisions"]+=1
        if self.planner=="active" and index!=int(late.argmax()):
            self.stats["mode_guided"]+=1
        return -1 if self.planner!="active-paid" and late[index]<=self.price[offset] else index

    def publish(self):
        self.open_log[-1].append(round(float(self.weights()[self.group>0].sum()),9))
        super().publish()

    def save(self):
        return super().save()|{"variant":self.width,"group":self.group.tolist(),
            "alternative_mean":self.extra_mean.tolist(),"alternative_chol":self.extra_chol.tolist(),
            "alternative_enabled":self.enabled,"open_log":[row.copy() for row in self.open_log]}

    def restore(self,state):
        super().restore(state)
        assert state["variant"]==self.width
        self.group=np.asarray(state["group"],dtype=np.int8)
        self.extra_mean=np.asarray(state["alternative_mean"])
        self.extra_chol=np.asarray(state["alternative_chol"])
        self.enabled=state["alternative_enabled"]
        self.open_log=[row.copy() for row in state["open_log"]]


class TransferStream(ReadoutStream):
    def __init__(self,seed,name,world,truth,price,bonus,readouts):
        width,planner=MODES[name]
        super().__init__(seed,"calibrated-"+planner if planner in ("fixed","random","entropy") else
                         "calibrated-value",world,truth,price,readouts)
        self.actor=TransferLearner(seed,width,planner,price,bonus)
        self.name=name

    def cost_state(self):
        super().cost_state()
        self.max_bytes=max(self.max_bytes,self.actor.bytes+self.actor.group.nbytes+
                           self.actor.extra_mean.nbytes+self.actor.extra_chol.nbytes+32*len(self.actor.open_log)+96)
        assert self.max_bytes<=CAP
