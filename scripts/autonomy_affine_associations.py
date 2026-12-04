"""Bounded association factors constructed from a legal component posterior."""
from itertools import combinations

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, STATES

CAPACITY=3
WIDTH=len(ATOMS)


def factors(previous,post,mix):
    """Collect only the association component of the smoothed historical posterior."""
    old_keys,old_mass=previous,post
    base=(1-mix)/WIDTH
    for left,right in combinations(range(3),2):
        index=STATES[:,left].astype(np.int32)*WIDTH+STATES[:,right]
        joint=np.bincount(index,weights=old_mass,minlength=WIDTH**2).reshape(WIDTH,WIDTH)
        m,n=joint.sum(axis=1),joint.sum(axis=0)
        row,col=mix*m+base,mix*n+base
        reference=np.outer(row,col)
        smoothed=reference+mix*mix*(joint-np.outer(m,n))
        factor=smoothed/reference
        score=float((smoothed*np.log(factor)).sum())
        yield (old_keys[left],old_keys[right]),(score,factor.astype(np.float32))


def ingest(cache,previous,epoch,mix,horizon,cutoff,seen):
    ports,p=previous
    records={k:r for k,r in cache.items() if epoch-r[0]<=horizon}
    for pair,(quality,matrix) in factors(ports,p,mix):
        if quality<cutoff:
            continue
        existing=records.get(pair)
        if existing is None or quality>=existing[1]*.70**(epoch-existing[0]-1):
            records[pair]=(epoch-1,quality,matrix)
    def score(pair):
        source,quality,_=records[pair]
        popularity=min(seen[pair[0]],seen[pair[1]])
        return quality*.70**(epoch-source-1)*(1.+popularity/(epoch+2)),pair
    return {pair:records[pair] for pair in sorted(records,key=score,reverse=True)[:CAPACITY]}


def best_association(p,parts,stored,cache,epoch,strength,anchor_only=False):
    options=[]
    for (a,b),(when,weight,joint) in cache.items():
        use=None
        if a in parts and b in parts and (a not in stored or b not in stored) and not anchor_only:
            use=joint[STATES[:,parts.index(a)],STATES[:,parts.index(b)]]
        elif a in parts and a not in stored and b in stored and b not in parts:
            use=joint[STATES[:,parts.index(a)],ATOMS.index(stored[b])]
        elif b in parts and b not in stored and a in stored and a not in parts:
            use=joint[ATOMS.index(stored[a]),STATES[:,parts.index(b)]]
        if use is None:
            continue
        gain=strength*.70**(epoch-when-1)
        posterior=p*(1-gain+gain*use.astype(np.float64))
        posterior/=posterior.sum()
        difference=float(np.sum(np.abs(posterior-p)))
        if difference>1e-6:
            options.append((difference,weight,a,b,when,posterior))
    if not options:
        return p,None
    _,confidence,a,b,last,head=max(options,key=lambda t:t[:5])
    return head,{"pair":[a,b],"age":epoch-last,"strength":confidence,
                 "anchored":int(a not in parts or b not in parts)}
