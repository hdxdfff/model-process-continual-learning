"""Learn a bounded corruption law and sample exact weak-evidence geometry."""

from itertools import combinations

import numpy as np

from scripts.autonomy_composed_feasible import CERT_SWEEPS, MIN_SUPPORT, WEAK_SWEEPS, FeasibleLearner, inside
from scripts.autonomy_composed_posterior import DIM, PARTICLES, choices, stable_prob


FIXED="hard-fixed"
MIXED="hard-mixture"
CHORD="hard-conditional"
MODES=(FIXED,MIXED,CHORD)
LEVELS=np.array([.012,.036,.071,.11])
WEIGHT=np.array([.29,.34,.30,.07])
FIXED_LEVEL=np.array([.05])
PAIR=np.asarray(list(combinations(range(6),2)))
I,J=PAIR.T


def log_sum(x):
    maximum=x.max(axis=-1,keepdims=True)
    return maximum[...,0]+np.log(np.exp(x-maximum).sum(axis=-1))


def count_loglaw(total,rates,belief):
    misses=np.arange(total+1)[:,None]
    terms=np.log(belief)[None]+misses*np.log(rates)[None]+(total-misses)*np.log1p(-rates)[None]
    return log_sum(terms),stable_prob(terms)


def mismatch(points, legal):
    fields,tie,allowed,_=legal
    choice=choices(points,fields,tie)
    credited=np.take_along_axis(allowed,choice,axis=1)
    return np.count_nonzero(~credited,axis=0)


def draw_cell(rng,edges,likelihood):
    lengths=np.diff(edges,axis=1)
    cumulative=np.cumsum(lengths*np.exp(likelihood-likelihood.max(axis=1,keepdims=True)),axis=1)
    assert np.isfinite(cumulative).all() and (cumulative[:,-1]>0.).all()
    point=rng.random(len(edges))*cumulative[:,-1]
    position=np.sum(cumulative<=point[:,None],axis=1)
    take=np.arange(len(edges))
    return edges[take,position]+rng.random(len(edges))*lengths[take,position],position


def conditional_travel(origin,direction,low,high,legal,ll,rng):
    """Integrate exact weak-event likelihood over each segment of a Gaussian slice."""
    rows,tie,mask,_=legal
    first=np.einsum("cmd,nd->ncm",rows,origin)-tie
    drift=np.einsum("cmd,nd->ncm",rows,direction)
    denom=drift[:,:,I]-drift[:,:,J]
    roots=np.divide(first[:,:,J]-first[:,:,I],denom,out=np.zeros_like(denom),where=np.abs(denom)>1e-14)
    valid=(np.abs(denom)>1e-14)&(roots>low[:,None,None])&(roots<high[:,None,None])
    root=np.clip(roots,low[:,None,None],high[:,None,None])
    at=first[:,:,:,None]+drift[:,:,:,None]*root[:,:,None]
    top=first[:,:,I]+drift[:,:,I]*root
    exposed=top >= at.max(axis=2)-1e-10
    delta=mask[:,J].astype(np.int16)-mask[:,I].astype(np.int16)
    delta=np.where(denom>0.,delta,-delta)
    good=valid&exposed&(delta!=0)
    obs=rows.shape[0]
    n=len(origin)
    shape=(n,-1)
    times=np.where(good,root,high[:,None,None]).reshape(shape)
    hops=np.where(good,delta,0).reshape(shape)
    ordering=np.argsort(times,axis=1,kind="stable")
    grid=np.column_stack((low,np.take_along_axis(times,ordering,axis=1),high))
    after=np.take_along_axis(hops,ordering,axis=1)
    # Probe an open initial interval, preserving the known strict tie order.
    entry=low+.5*(grid[:,1]-low)
    items=(first+drift*entry[:,None,None]).argmax(axis=2)
    satisfied=np.take_along_axis(mask[None],items[:,:,None],axis=2)[...,0]
    left=np.count_nonzero(~satisfied,axis=1)
    counts=left[:,None]+np.column_stack((np.zeros(n,dtype=int),np.cumsum(after,axis=1)))
    draw,index=draw_cell(rng,grid,ll[np.clip(counts,0,obs)])
    exact=mismatch(origin+draw[:,None]*direction,legal)
    expected=counts[np.arange(n),index]
    anomalies=np.flatnonzero((exact!=expected)|np.any(
        ((counts<0)|(counts>obs))&(np.diff(grid,axis=1)>1e-13),axis=1))
    for j in anomalies:
        # On a degenerate envelope re-enumerate all pair intersections and
        # score every midpoint. There is no need to trust a crossing delta.
        edge=np.unique(np.r_[low[j],roots[j][valid[j]],high[j]])
        middle=(edge[1:]+edge[:-1])*.5
        best=(first[j][None]+drift[j][None]*middle[:,None,None]).argmax(axis=2)
        hits=np.take_along_axis(mask[None],best[:,:,None],axis=2)[...,0]
        score=ll[np.count_nonzero(~hits,axis=1)]
        value,_=draw_cell(rng,edge[None],score[None])
        draw[j]=value[0]
    return draw,int(good.sum()),len(anomalies)


def slice_line(learner,rng,normal,limit):
    n=len(learner.points)
    if learner.enabled:
        density=[]
        for center,chol in ((learner.prior_mean,learner.chol),(learner.extra_mean,learner.extra_chol)):
            shift=np.linalg.solve(chol,(learner.points-center).T).T
            density.append(-.5*(shift**2).sum(axis=1)-np.log(np.diag(chol)).sum())
        probability=stable_prob(np.stack(density,axis=1))
        learner.group=(rng.random(n)<probability[:,1]).astype(np.int8)
    centers,factor=learner.prior_for(learner.group)
    direction=rng.normal(size=learner.points.shape)
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    x=np.linalg.solve(factor,(learner.points-centers)[:,:,None])[:,:,0]
    projection=(direction*x).sum(axis=1)
    radius=np.sqrt(projection**2-2*np.log(rng.random(n)))
    travel=np.einsum("nij,nj->ni",factor,direction)
    slope=travel@normal.T
    slack=limit-learner.points@normal.T
    edge=np.divide(slack,slope,out=np.zeros_like(slope),where=slope!=0)
    low=np.maximum(-radius-projection,np.where(slope>0,edge,-np.inf).max(axis=-1,initial=-np.inf))
    high=np.minimum(radius-projection,np.where(slope<0,edge,np.inf).min(axis=-1,initial=np.inf))
    assert ((high-low)>0).all()
    return travel,low,high


class ReceiptLearner(FeasibleLearner):
    """Use only released bits to update the uncertainty about corruption rates."""

    def __init__(self,seed,price,mode):
        assert mode in MODES
        super().__init__(seed,"active-paid",price,0.)
        self.mode=mode
        self.rates=FIXED_LEVEL if mode==FIXED else LEVELS
        self.prior=np.array([1.]) if mode==FIXED else WEIGHT.copy()
        self.noise_trace=[]
        self.segments=0
        self.exact_steps=0
        self.fallbacks=0

    def weak_likelihood(self,points,legal):
        if legal is None:
            return np.zeros(len(points))
        misses=mismatch(points,legal)
        ll,_=count_loglaw(len(legal[0]),self.rates,self.prior)
        return ll[misses]

    def learn(self,item,mask,exact):
        if not mask.any() or mask.all():
            assert not exact
            self.stats["uninformative"]+=1
            return
        self.samples.append((item,mask,exact))
        legal=self.weak_history()
        feasible=self.constraints()
        normal,limit=feasible if feasible is not None else (np.empty((0,DIM)),np.empty(0))
        if exact:
            survive=inside(self.points,normal,limit)
            self.stats["incoming_support"]+=int(survive.sum())
            if survive.sum()<MIN_SUPPORT:
                sweeps=self.refill(normal,limit,legal)
            else:
                mass=self.weights()*survive
                self.resample(self.points,self.group,self.weak_likelihood(self.points,legal),mass/mass.sum())
                sweeps=CERT_SWEEPS
        else:
            update=self.weak_likelihood(self.points,legal)
            self.log_weight+=update-self.likelihood
            self.likelihood=update
            mass=self.weights()
            sweeps=0
            if 1./float(mass@mass)<.48*PARTICLES:
                self.resample(self.points,self.group,self.likelihood,mass)
                sweeps=WEAK_SWEEPS
        self.rejuvenate(sweeps,normal,limit,legal)
        assert inside(self.points,normal,limit).all()
        self.stats["updates"]+=1
        self.stats["certified_updates"]+=int(exact)
        self.cost()

    def rejuvenate(self,sweeps,normal,limit,legal):
        if self.mode!=CHORD or not sweeps or legal is None:
            return super().rejuvenate(sweeps,normal,limit,legal)
        # Match the number of transitions of the existing weak/certificate schedule.
        # Use the geometry-integrated conditional once and the original transitions
        # for the remaining moves.
        super().rejuvenate(sweeps-1,normal,limit,legal)
        rng=self.rng(26)
        path,low,high=slice_line(self,rng,normal,limit)
        ll,_=count_loglaw(len(legal[0]),self.rates,self.prior)
        z,count,fallbacks=conditional_travel(self.points,path,low,high,legal,ll,rng)
        updated=np.round(self.points+path*z[:,None],8)
        allowed=inside(updated,normal,limit)
        self.points[allowed]=updated[allowed]
        self.likelihood=self.weak_likelihood(self.points,legal)
        self.segments+=count
        self.fallbacks+=fallbacks+int((~allowed).sum())
        self.exact_steps+=len(z)

    def publish(self):
        legal=self.weak_history()
        if self.mode!=FIXED and legal is not None:
            k=mismatch(self.points,legal)
            _,over_rates=count_loglaw(len(legal[0]),self.rates,self.prior)
            distribution=self.weights()@over_rates[k]
            self.prior=np.round(.96*distribution+.04*WEIGHT,12)
            self.prior/=self.prior.sum()
        self.noise_trace.append(self.prior.tolist())
        super().publish()

    def save(self):
        return super().save()|{"receipt_model":{"mode":self.mode,"prior":self.prior.tolist(),"trace":self.noise_trace.copy(),
                                               "segments":self.segments,"masked_steps":self.exact_steps,
                                               "fallbacks":self.fallbacks}}

    def restore(self,state):
        super().restore(state)
        part=state["receipt_model"]
        assert part["mode"]==self.mode
        self.prior=np.asarray(part["prior"])
        self.noise_trace=part["trace"].copy()
        self.segments,self.exact_steps,self.fallbacks=(part[key] for key in ("segments","masked_steps","fallbacks"))
