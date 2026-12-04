"""Optimize an exact proof and the next delayed correctness experiment together."""

from functools import lru_cache
from math import comb

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_rank import TARGET
from scripts.autonomy_early_contest import row_labels


POINTS = 64
PROBES = 24
REPLY_REGRET = .10
PROOF_GRID = (None, .02, .08)
REPLY_GRID = (None, .015, .06)
REFRESH_GRID = (None, 5., 12.)
WRITE_SHARE = .35
WIDTH = 24
NEW_WIDTH = 8
CLIP = 1.e-9


@lru_cache(maxsize=1)
def board():
    return prior_observations(PROBES, "paired-receipt-first-passage-probes-v1")


def attainment_tail():
    p = np.arange(PROBES + 1, dtype=float) / PROBES
    return sum(comb(24,k)*p**k*(1.-p)**(24-k) for k in range(TARGET,25))


TAIL = attainment_tail()


def tree_inputs(points, mass, menu, present, queued, rate):
    active = reduced_support(np.asarray(points), np.asarray(mass), POINTS)
    fields, ties, labels = board()
    games = np.take_along_axis(labels, choices(active, fields, ties), axis=1).T
    return {
        "proofs": [row_labels(active,q).tolist() for q in menu],
        "present": row_labels(active,present).tolist(),
        "queued": [(row_labels(active,q)==a).tolist() for q,a in queued],
        "probe": games.tolist(), "rate": round(float(rate),12),
    }


def reward(vectors):
    result = np.asarray(vectors)
    # Expected first correctness, expected future probe correctness and
    # expected residual feedback to a common 18-of-24 target.
    return result[...,0] + .45*result[...,2] - .35*result[...,1]


def best_reply(vectors, current=None, cutoff=None):
    estimates = np.asarray(vectors)
    if not len(estimates) or not np.count_nonzero(estimates[:,0]):
        return current,0.
    p=estimates[:,0]
    clean=int(np.round(p,10).argmax())
    base=clean if current is None else current
    values=np.round(reward(estimates),10)
    lawful=(p>=p[clean]-REPLY_REGRET-1.e-11)&(p>CLIP)
    objective=np.where(lawful,values,-np.inf)
    best=int(objective.argmax())
    margin=round(float(values[best]-values[base]),10)
    adopted=base if cutoff is None or margin<=cutoff else best
    return adopted,margin


def forecast(public):
    anchor=np.asarray(public["proofs"],dtype=int)
    query=np.asarray(public["present"],dtype=int)
    waiting=np.asarray(public["queued"],dtype=bool)
    probe=np.asarray(public["probe"],dtype=int)
    error=float(public["rate"])
    count=anchor.shape[1]
    assert anchor.shape==(4,count) and query.shape==(count,)
    assert waiting.shape==(2,count) and probe.shape==(count,PROBES) and 0.<error<.5
    n=4*6
    ballots=np.eye(6)[probe].reshape(count,-1)
    weights=(anchor[:,None,:]==np.arange(6)[None,:,None]).reshape(n,count)/count
    normal=weights.sum(axis=1)
    alive=normal>0.
    norm=np.where(alive,normal,1.)
    immediate=weights@np.eye(6)[query]
    order=[]

    def evaluate(w, previous=None):
        votes=(w@ballots).reshape(-1,PROBES,6).round(12).argmax(axis=2)
        correct=(votes[:,None,:]==probe[None,:,:]).sum(axis=2)
        fresh=TAIL[correct]
        peak=fresh if previous is None else np.maximum(fresh,previous)
        return peak, correct

    def reduce(rows, value):
        return (rows*value).reshape(-1,n,count).sum(axis=(0,2))

    peak,_=evaluate(weights)
    order.append(reduce(weights,peak))
    for item in waiting:
        p=np.where(item,1.-error,error)
        weights=np.concatenate((weights*(1.-p),weights*p),axis=0)
        peak,_=evaluate(weights,np.concatenate((peak,peak),axis=0))
        order.append(reduce(weights,peak))

    outcomes=[]
    for reply in range(6):
        p=np.where(query==reply,1.-error,error)
        branch=np.concatenate((weights*(1.-p),weights*p))
        check=np.concatenate((peak,peak))
        final,right=evaluate(branch,check)
        reach=reduce(branch,final)
        mean=reduce(branch,right/PROBES)
        prefix=2*(normal-order[0])+(normal-order[1])+(normal-order[2])
        cost=prefix+4*(normal-reach)
        outcomes.append(np.column_stack((immediate[:,reply],cost,mean,*order,reach))/norm[:,None])
    all_values=np.stack(outcomes,axis=1).reshape(4,6,6,-1).round(10)
    expected=[]
    for j,deck in enumerate(all_values):
        total=[0.,0.]
        for k,moves in enumerate(deck):
            if not alive[6*j+k]:
                continue
            prob=normal[6*j+k]
            greedy=int(moves[:,0].argmax())
            step,_=best_reply(moves,cutoff=0.)
            v=reward(moves)
            total[0]+=prob*v[greedy]
            total[1]+=prob*v[step]
        expected.append(total)
    return {
        "weights":normal.reshape(4,6).round(10).tolist(),
        "values":all_values.tolist(),
        "choice":np.asarray(expected).round(10).tolist(),
        "prediction_nodes":n*(1+2+4+6*8),
    }


def proof_choice(plan, reference, cutoff, interactive):
    scores=np.asarray(plan["choice"])[:,int(interactive)]
    proposed=int(scores.round(10).argmax())
    margin=round(float(scores[proposed]-scores[reference]),10)
    return (reference if cutoff is None or margin<=cutoff else proposed),margin


def updated(points, mass, proof, receipts, rate):
    """Condition a pre-proof cloud on the purchased label and three released bits."""
    item, win = proof
    w=np.asarray(mass)* (row_labels(points,item)==win)
    for q,a,bit in receipts:
        agrees=(row_labels(points,q)==a)==bool(bit)
        w*=np.where(agrees,1.-rate,rate)
    total=float(w.sum())
    if total<=0.:
        return None,[0.,0.,0]
    w/=total
    ess=1./float(w@w)
    return w,[round(total,12),round(ess,8),int((w>0.).sum())]


def refresh_head(base, mass, cloud, law):
    old=reduced_support(base,mass,WIDTH-NEW_WIDTH)
    points=reduced_support(cloud[law>0.],law[law>0.],NEW_WIDTH)
    weights=np.r_[np.full(len(old),(1.-WRITE_SHARE)/len(old)),np.full(len(points),WRITE_SHARE/len(points))]
    return np.concatenate((old,points)),weights
