"""Fit positive predictive weights while keeping exactly the existing 24 support slots."""

from functools import lru_cache

import numpy as np

from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_prospective_planner import ballot_map
from scripts.autonomy_composed_refresh_schedule import WIDTH


PROBES=48
CONDITIONAL_PROBES=20
MIN_WEIGHT=.001
RIDGE=.04
STEPS=64
MODES=("marginal","pending")


@lru_cache(maxsize=1)
def public_design():
    return (prior_observations(PROBES,"weighted-projection-public-design-v1"),
            prior_observations(PROBES,"weighted-projection-unseen-probes-v1"))


def features(actor,conditional):
    basis,_=public_design()
    vote=ballot_map(actor.points,basis)
    if not conditional:
        return vote/np.sqrt(PROBES)
    reduced=vote[:,:6*CONDITIONAL_PROBES]
    components=[vote/np.sqrt(PROBES)]
    error=float(actor.rates@actor.prior)
    pending=[value for _,value in sorted(actor.pending.items())
             if value[0] is not None and value[0][0]==actor.epoch]
    factor=np.sqrt(2.*CONDITIONAL_PROBES*max(1,len(pending)))
    for item,answer in pending:
        correct=item[4][choices(actor.points,item[3],item[-1])]==answer
        p=np.where(correct,1.-error,error)[:,None]
        components.extend((p*reduced/factor,(1.-p)*reduced/factor))
    return np.column_stack(components)


def simplex(items):
    order=np.sort(items)[::-1]
    totals=np.cumsum(order)-1.
    slots=np.arange(1,len(items)+1)
    used=int(np.count_nonzero(order-totals/slots>0))
    assert used>0
    return np.maximum(items-totals[used-1]/used,0.)


def compact(actor,mode):
    assert mode in MODES
    representation=features(actor,mode=="pending")
    target=actor.weights()@representation
    squares=np.sum(representation*representation,axis=1)
    cumulative=np.zeros(len(target))
    selected=[]
    for k in range(WIDTH):
        gain=np.round(representation@((k+1)*target-cumulative)-.5*squares,10)
        gain[selected]=-np.inf
        pick=int(gain.argmax())
        selected.append(pick)
        cumulative+=representation[pick]

    atoms=representation[selected]
    excess=1.-WIDTH*MIN_WEIGHT
    center=target-MIN_WEIGHT*atoms.sum(axis=0)
    design=excess*atoms
    gram=design@design.T+RIDGE*np.eye(WIDTH)
    rhs=design@center+RIDGE/WIDTH
    step=1./float(np.abs(gram).sum(axis=1).max())
    q=np.full(WIDTH,1./WIDTH)
    for _ in range(STEPS):
        q=simplex(q-step*(gram@q-rhs))
    mass=np.round(MIN_WEIGHT+excess*q,12)
    mass[np.argmax(mass)]+=1.-mass.sum()
    assert (mass>0).all() and abs(float(mass.sum())-1.)<2e-14
    return np.round(actor.points[selected],6),mass
