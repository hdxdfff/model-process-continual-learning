"""Build a bounded private hypothesis bank from already authenticated receipts."""

from ctypes import CDLL, c_int, c_uint64, c_void_p
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_finite_prior import MARGINAL, coordinates, exact_winners, select
from scripts.autonomy_composed_posterior import PARTICLES
from scripts.autonomy_composed_receipt_model import count_loglaw
from scripts.autonomy_composed_rank import DIM
from scripts.autonomy_composed_refresh_schedule import WIDTH
from scripts.audit_autonomy_scoped_readout_gap import reduced_support


BOUND = 32
ROUNDS = 2
ROUTES = ("rounding", "lattice", "mixed")


@lru_cache(maxsize=4)
def native(path):
    library = CDLL(str(Path(path).resolve()))
    walk = library.lattice_walk
    walk.argtypes = [c_void_p,c_int,c_void_p,c_void_p,c_void_p,c_int,c_int,c_void_p,
                     c_void_p,c_void_p,c_void_p,c_int,c_int,c_int,c_uint64,c_void_p]
    walk.restype = c_int
    return walk


def legal_parts(actor):
    hard = [(item,mask) for item,mask,exact in actor.samples if exact]
    weak = [(item,mask) for item,mask,exact in actor.samples if not exact]
    assert len(hard) == 2 and all(int(mask.sum()) == 1 for _,mask in hard)
    assert all(item[0] == actor.epoch for item,_ in hard+weak)
    return hard,weak


def lattice_bank(actor,clock,library):
    hard,weak = legal_parts(actor)
    unary = actor.points / (MARGINAL/90.)
    starts = np.clip(np.rint(np.concatenate((unary,1.5*unary,2.*unary))),-BOUND,BOUND).astype(np.int16)
    weight = np.tile(actor.weights(),3)
    good = starts.any(axis=1)
    for item,mask in hard:
        good &= mask[exact_winners(starts,item)]
    if not good.any():
        return None,None,[0,0,0,0,0]
    mass = weight[good]
    selected = starts[good][select(mass/mass.sum(),PARTICLES)]
    rounded = selected.copy()
    entries = hard+weak
    data = np.rint(np.stack([q[3] for q,_ in entries])*MARGINAL).astype(np.int32)*10
    ties = np.rint(np.stack([q[-1] for q,_ in entries])*100_000).astype(np.int32)
    masks = np.stack([mask for _,mask in entries]).astype(np.uint8)
    counts = np.zeros(4,dtype=np.int64)
    families = [(actor.prior_mean,actor.chol)]
    if actor.enabled:
        families.append((actor.extra_mean,actor.extra_chol))
    scale = MARGINAL/90.
    means = np.stack([center/scale for center,_ in families])
    precision = np.stack([np.linalg.inv((chol/scale[:,None]) @ (chol/scale[:,None]).T)
                          for _,chol in families])
    determinant = np.asarray([-np.log(np.diag(chol)/scale).sum() for _,chol in families])
    likelihood,_ = count_loglaw(len(weak),actor.rates,actor.prior)
    params = np.ascontiguousarray(likelihood)
    seed = (int(actor.seed) << 16) ^ (int(clock) << 4) ^ 0x831F74D3
    result = native(library)(selected.ctypes.data,len(selected),data.ctypes.data,ties.ctypes.data,
                             masks.ctypes.data,len(hard),len(weak),params.ctypes.data,means.ctypes.data,
                             precision.ctypes.data,determinant.ctypes.data,len(families),ROUNDS,BOUND,seed,
                             counts.ctypes.data)
    assert result == 0, ("illegal conditional lattice",actor.seed,clock,result)
    assert selected.shape == (PARTICLES,DIM) and np.abs(selected).max() <= BOUND
    for item,mask in hard:
        assert mask[exact_winners(selected,item)].all()
    return coordinates(rounded),coordinates(selected),[int(good.sum()),*counts.tolist()]


def alternatives(actor,clock,library):
    rounded,fitted,counts = lattice_bank(actor,clock,library)
    if fitted is None:
        return {},counts
    flat=np.full(PARTICLES,1./PARTICLES)
    mixed=np.concatenate((actor.points,fitted))
    balance=np.r_[.5*actor.weights(),.5*flat]
    return {"rounding":reduced_support(rounded,flat,WIDTH),"lattice":reduced_support(fitted,flat,WIDTH),
            "mixed":reduced_support(mixed,balance,WIDTH)},counts
