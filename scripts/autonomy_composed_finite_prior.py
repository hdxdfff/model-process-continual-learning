"""A bounded discrete prior with sparse reissue drift and evidence-weighted fallback."""

from types import SimpleNamespace

import numpy as np

from scripts.autonomy_composed_feasible import FeasibleLearner
from scripts.autonomy_composed_posterior import PARTICLES, choices
from scripts.autonomy_composed_rank import CAP, DIM, EPOCHS, RANK, example


POOL=3072
ARCHIVE=80
MIXTURE=96
FLIP=.08
TEMPER=.72
MARGINAL=np.asarray([90,90,90,90,81,81,81],dtype=np.int32)
ALPHABET=np.asarray([-2,-1,1,2],dtype=np.int16)


def select(mass, count):
    required=(np.arange(count)+.5)/count
    return np.minimum(np.searchsorted(np.cumsum(mass),required),len(mass)-1)


def fresh(random, count):
    """Marginalize independent rank-three factor values of a new public scope."""
    product = random.choice(ALPHABET,(count,RANK))*random.choice(ALPHABET,(count,RANK))
    vectors=random.choice(ALPHABET,(count,RANK,DIM))
    return np.einsum("nr,nrd->nd",product,vectors).astype(np.int16)


def pulse(random, points):
    """The declared task schema permits a no-change or one-coordinate reissue."""
    n=len(points)
    offsets=random.choice(np.asarray([-6,0,0,6],dtype=np.int16),n)
    points[np.arange(n),random.integers(DIM,size=n)]+=offsets
    points[~points.any(axis=1),0]=1
    assert np.max(np.abs(points),initial=0)<127
    return points.astype(np.int8)


def exact_winners(points,item):
    fields=np.rint(item[3]*MARGINAL).astype(np.int32)
    tie=np.rint(item[-1]*100_000).astype(np.int32)
    value=(10*fields) @ points.T - tie[:,None]
    return value.argmax(axis=0)


def coordinates(points):
    # Preserve the exact row score order in the existing normalized feature basis.
    return points.astype(float)*(MARGINAL/90.)


class FiniteLearner(FeasibleLearner):
    def __init__(self, seed, price):
        super().__init__(seed,"active-paid",price,0.)
        self.pool=np.empty((0,DIM),dtype=np.int8)
        self.law=np.empty(0,dtype=bool)
        self.evidence=np.empty(0,dtype=float)
        self.archive={}
        self.gate=0.
        self.extra_bytes=0
        self.finite_stats={"reissued":0,"eliminated":0,"predictive_calls":0,"comparisons":0}

    def cost(self):
        super().cost()
        added=self.pool.nbytes+self.law.nbytes+self.evidence.nbytes
        added+=sum(row.nbytes+16 for _,row in self.archive.values())
        self.extra_bytes=max(self.extra_bytes,added)
        assert self.bytes+added+self.group.nbytes+self.extra_chol.nbytes+self.extra_mean.nbytes+32*len(self.open_log)<=CAP

    def open(self, era, selectors):
        super().open(era,selectors)
        rng=self.rng(440)
        prior=fresh(rng,POOL)
        previous=self.archive.get(tuple(selectors))
        if previous is not None:
            _,old=previous
            amount=3*POOL//4
            prior[:amount]=old[rng.integers(len(old),size=amount)]
            self.finite_stats["reissued"]+=1
        self.pool=pulse(rng,prior)
        self.law=np.ones(POOL,dtype=bool)
        self.evidence=np.zeros(POOL)
        self.gate=0.
        self.cost()

    def finite_weights(self):
        if not self.law.any():
            return None
        peak=self.evidence[self.law].max()
        probability=np.zeros(len(self.law))
        probability[self.law]=np.exp(self.evidence[self.law]-peak)
        return probability/probability.sum()

    def learn(self, item, mask, exact):
        if not self.closed and mask.any() and not mask.all():
            posterior=self.finite_weights()
            if posterior is not None:
                step=mask[exact_winners(self.pool,item)]
                general=choices(self.points,item[3],item[-1])
                use=mask[general]
                a=float(posterior@step)
                b=float(self.weights()@use)
                self.finite_stats["comparisons"]+=len(self.pool)
                if exact:
                    self.law &= step
                    if not self.law.any():
                        self.finite_stats["eliminated"]+=1
                else:
                    self.evidence+=np.where(step,np.log1p(-FLIP),np.log(FLIP))*TEMPER
                    a,b=(FLIP+(1.-2.*FLIP)*q for q in (a,b))
                self.gate=float(np.clip(self.gate+np.log(max(.015,a)/max(.015,b)),-4.,4.))
        super().learn(item,mask,exact)
        self.cost()

    def view(self):
        mass=self.finite_weights()
        if mass is None:
            return self,0.
        effective=1./float(mass@mass)
        mix=min(.82,1./(1.+np.exp(-self.gate)))*min(1.,float(np.sqrt(effective/96)))
        integer=coordinates(self.pool[select(mass,MIXTURE)])
        continuous=self.points[select(self.weights(),PARTICLES-MIXTURE)]
        weights=np.concatenate((np.full(MIXTURE,mix/MIXTURE),
                                np.full(PARTICLES-MIXTURE,(1.-mix)/(PARTICLES-MIXTURE))))
        current=SimpleNamespace(points=np.concatenate((integer,continuous)),weights=lambda:weights,
                                pending=self.pending,epoch=self.epoch)
        return current,round(mix,8)

    def prediction(self, item):
        if item[0]!=self.epoch:
            return self.predict(item)
        from scripts.autonomy_composed_posterior import score_set

        view,_=self.view()
        self.finite_stats["predictive_calls"]+=1
        return int(score_set(view.points,view.weights(),item[3],item[-1],item[4]))

    def publish(self):
        posterior=self.finite_weights()
        if posterior is not None:
            self.archive[tuple(self.scope)]=(self.epoch,self.pool[select(posterior,ARCHIVE)].copy())
        super().publish()

    def save(self):
        return super().save()|{"lattice":{"pool":self.pool.tolist(),"law":self.law.tolist(),
                                        "likelihood":self.evidence.tolist(),
                                        "archive":[[list(scope),v,row.tolist()] for scope,(v,row) in self.archive.items()],
                                        "gate":self.gate,"peak":self.extra_bytes,"stats":self.finite_stats.copy()}}

    def restore(self,state):
        super().restore(state)
        raw=state["lattice"]
        self.pool=np.asarray(raw["pool"],dtype=np.int8).reshape(-1,DIM)
        self.law=np.asarray(raw["law"],dtype=bool)
        self.evidence=np.asarray(raw["likelihood"],dtype=float)
        self.archive={tuple(s):(era,np.asarray(p,dtype=np.int8)) for s,era,p in raw["archive"]}
        assert len(self.archive)<=EPOCHS and len(self.pool)==len(self.law)==len(self.evidence)
        self.gate=raw["gate"]
        self.extra_bytes=raw["peak"]
        self.finite_stats=raw["stats"].copy()
