"""Product-conditioned inference with a measured legal ranking budget."""

from ctypes import CDLL, c_int, c_uint64, c_void_p
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_rank import DIM, RANK, SIDES
from scripts.autonomy_hard_count_direction import ALPHABET, POOL, design, discretize, ptr, support
from scripts.autonomy_prepulse_direction import MODEL_SIZE


STARTS = 6
ROUNDS = 3
PRODUCTS = 6
ATOM_PROPOSALS = 4
TABLES = STARTS * ROUNDS * RANK * ATOM_PROPOSALS
MODE = ("local", "joint")
HEAD_WIDTH = 24
TRANSFER_POSITIONS = 8
RATIO = .35
GATES = ("never", "positive", "competitive", "diverse", "available")


@dataclass(frozen=True)
class Context:
    state: np.ndarray
    polynomial: np.ndarray
    iid: np.ndarray
    observed: int


@lru_cache(maxsize=2)
def native(path):
    dll = CDLL(str(Path(path).resolve()))
    dll.search_coupled_factor.argtypes = [
        c_int, *([c_void_p]*6), c_int, c_int, c_void_p, c_int, c_int, c_uint64, c_int,
        c_void_p, c_void_p, c_void_p,
    ]
    dll.search_coupled_factor.restype = c_int
    dll.solve_rank_product.argtypes = [
        c_int, c_void_p, c_void_p, c_int, c_int, c_void_p, c_int, c_void_p, c_void_p, c_void_p,
    ]
    dll.solve_rank_product.restype = c_int
    return dll


def conditional_sides(path, edges, costs, key, initial, mode):
    edges, costs, initial = [np.ascontiguousarray(value,dtype=np.int32) for value in (edges,costs,initial)]
    choices = np.empty((PRODUCTS,2*SIDES),dtype=np.int32)
    objective = np.empty(PRODUCTS,dtype=np.int32)
    reads = np.empty(1,dtype=np.uint64)
    code = native(path).solve_rank_product(len(edges),ptr(edges),ptr(costs),*key,ptr(initial),
                                           int(mode=="joint"),ptr(choices),ptr(objective),ptr(reads))
    assert code == 0
    return choices,objective,int(reads[0])


def infer(path, keys, ledger, target, directions, modes):
    packed, groups = design(keys, ledger)
    start = [discretize(candidate,keys) for candidate in directions]
    rng = Random(f"product-conditioned-repair-v1:{len(keys)}:{target}")
    while len(start)<STARTS:
        start.append([rng.choice(ALPHABET) for _ in range(MODEL_SIZE)])
    assert len(start)==STARTS
    initial = np.ascontiguousarray(start,dtype=np.int8)
    tag = rng.randrange(1,1<<63)
    result = {}
    for mode in modes:
        output = np.empty((POOL,MODEL_SIZE),dtype=np.int8)
        minimum = np.empty(POOL,dtype=np.int32)
        cost = np.empty(5,dtype=np.uint64)
        count = native(path).search_coupled_factor(len(keys),*(ptr(x) for x in packed),*target,
                                                   ptr(initial),STARTS,ROUNDS,tag,int(mode=="joint"),
                                                   ptr(output),ptr(minimum),ptr(cost))
        assert 0<=count<=POOL and np.isin(output[:count],ALPHABET).all()
        probability,iid,n,lower = support(groups,keys,output[:count])
        assert np.array_equal(lower,minimum[:count])
        assert cost[0]==TABLES*PRODUCTS*len(keys) and cost[1]==TABLES*PRODUCTS*len(packed[2])
        result[mode] = Context(output[:count],probability,iid,n),minimum[:count].tolist(),cost.tolist()
    return result


def choose(gate, proof_margin, modes):
    if gate == "never" or not modes:
        return False
    margin = round(proof_margin,8) if proof_margin is not None else None
    if gate == "positive":
        return margin is not None and margin>=.05
    if gate == "competitive":
        return margin is not None and margin>=0.
    if gate == "diverse":
        return modes>=3 and margin is not None and margin>=-.08
    assert gate == "available"
    return True


def mixture(old, old_weight, points, weight):
    """Write a weighted two-source head with the original number of slots."""
    valid = weight>0.
    old = reduced_support(old,old_weight/old_weight.sum(),HEAD_WIDTH-TRANSFER_POSITIONS)
    candidate = reduced_support(points[valid],weight[valid]/weight[valid].sum(),TRANSFER_POSITIONS)
    result = np.concatenate([old,candidate])
    mass = np.r_[np.full(len(old),(1.-RATIO)/len(old)),np.full(len(candidate),RATIO/len(candidate))]
    assert result.shape==(HEAD_WIDTH,DIM) and abs(mass.sum()-1.)<1.e-14
    return result,mass
