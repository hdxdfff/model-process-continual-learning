"""Plan a future legal purchase using synthetic public menus and latent uncertainty."""

from functools import lru_cache
from math import comb
from random import Random

import numpy as np

from scripts.autonomy_composed_calibrated import waiting_laws
from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_rank import CLOCK, PERIOD, TARGET, example
from scripts.autonomy_hidden_table_live import table


PROXY_CASES = 27
FUTURE_MENUS = 3
ITEMS_PER_MENU = 4
ADAPTIVE = "adaptive"
SHORT = "one-stage"
METRICS = ("current", "immediate", "queued", "continuation", "current_hit",
           "immediate_hit", "queued_hit", "continuation_hit", "outcome_entropy")
HIT_GRID = np.linspace(0., 1., 2001)
BINOMIAL = sum(comb(24,k) * HIT_GRID**k * (1-HIT_GRID)**(24-k) for k in range(TARGET,25))


@lru_cache(maxsize=2)
def common_cases(layout):
    """The independent menu bank is fixed and does not use a live history seed."""
    probes = prior_observations(PROXY_CASES, f"composed-prospective-proxy-v1:{layout}")
    pub = Random(f"composed-prospective-second-public-v1:{layout}")
    hypothetical = tuple(tuple(example({"date":0,"selectors":["A","K"],"table":table(pub,layout,True)})
                               for i in range(ITEMS_PER_MENU)) for j in range(FUTURE_MENUS))
    return probes, hypothetical


def ballot_map(points, descriptors):
    rows,offsets,codes = descriptors
    predicted = choices(points,rows,offsets)
    labels = np.take_along_axis(codes,predicted,axis=1)
    return np.eye(6)[labels].transpose(1,0,2).reshape(len(points),-1)


def possible(points, menu):
    """For each public table, return the six legal possible row outcomes."""
    grid = np.stack([item[3] for item in menu])
    offsets = np.stack([item[-1] for item in menu])
    result = choices(points,grid,offsets)
    return result[:,None,:] == np.arange(6)[None,:,None]


def expected(branches, probes, metrics):
    """Return the joint-mass weighted success and target opportunity of each path."""
    shape = branches.shape[:-1]
    width = branches.shape[-1]
    paths = branches.reshape(-1,width)
    mass = paths.sum(axis=1)
    values = np.zeros((len(paths),2))
    live = mass>1e-13
    paid = paths[live]
    # The multiplication returns ballot probabilities before normalization.
    vote = (paid @ probes).reshape(len(paid),metrics,6)
    correct = vote.max(axis=2).mean(axis=1)
    hit = np.interp(correct/mass[live],HIT_GRID,BINOMIAL)
    values[live,0] = correct
    values[live,1] = hit*mass[live]
    return values.reshape(*shape,2)


def prospects(actor, menu, public, clock, *, second=True):
    """A policy may supply only the currently revealed menu and current public job."""
    assert clock%PERIOD in CLOCK and len(menu)==ITEMS_PER_MENU
    layout=public["table"]["schema"]
    proxy,hypothetical=common_cases(layout)
    points=actor.points
    mass=actor.weights()
    assert np.isfinite(points).all() and abs(float(mass.sum())-1)<1e-10
    shape=possible(points,menu)
    current=example(public)
    probe=ballot_map(points,proxy)
    exact=ballot_map(points,(current[3][None],current[-1][None],current[4][None]))
    laws,_=waiting_laws(actor,clock)
    outcomes=shape*mass
    before=outcomes[:,None] * laws[None,:,None,:]
    next_check=expected(outcomes,probe,PROXY_CASES).sum(axis=1)
    now=expected(outcomes,exact,1).sum(axis=1)
    waited=expected(before,probe,PROXY_CASES).sum(axis=(1,2))
    usage=[outcomes.shape[0]*outcomes.shape[1]*2+np.prod(before.shape[:-1]),0]
    if second and clock%PERIOD==CLOCK[0]:
        continuations=np.zeros_like(waited)
        for future in hypothetical:
            m=possible(points,future)
            joint=before[:,:,:,None,None,:]*m[None,None,None]
            through=expected(joint,probe,PROXY_CASES).sum(axis=-2)
            # Once the bought receipt and the pending bits are known, a
            # separate legal second decision is possible for each observed path.
            local=.78*through[...,0]+.22*through[...,1]
            best=local.argmax(axis=3)
            indices=np.indices(best.shape)
            continuations+=through[indices[0],indices[1],indices[2],best].sum(axis=(1,2))
            usage[1]+=int(np.prod(joint.shape[:-1]))
        continuations/=len(hypothetical)
    else:
        continuations=waited
    law=outcomes.sum(axis=-1)
    entropy=-np.sum(law*np.log(np.maximum(law,1e-50)),axis=1)
    score=np.stack((now[:,0],next_check[:,0],waited[:,0],continuations[:,0],
                    now[:,1],next_check[:,1],waited[:,1],continuations[:,1],entropy),axis=1)
    return np.round(score,9),[int(u) for u in usage]


def value(values, clock, mode):
    a=np.asarray(values)
    if clock%PERIOD==CLOCK[0]:
        weights=(.12,.28,.60) if mode==SHORT else (.10,.16,.74)
        long=a[:,2] if mode==SHORT else a[:,3]
        long_hit=a[:,6] if mode==SHORT else a[:,7]
    else:
        weights=(.12,.32,.56)
        long=a[:,2]
        long_hit=a[:,6]
    immediate=a[:,1]
    return np.round(weights[0]*a[:,0]+weights[1]*immediate+weights[2]*long
                    +.22*(.45*a[:,5]+.55*long_hit),9)
