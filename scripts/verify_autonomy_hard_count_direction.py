"""Audit exact ranking, the finite-history evidence law and paired outcomes."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from math import prod
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, DIM, EPOCHS, PERIOD, RANK, SIDES, canonical
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import TARGETED
from scripts.autonomy_hard_count_direction import COUNTS, HORIZON, IID, POOL, RESTARTS, SWEEPS
from scripts.autonomy_prepulse_direction import MIN_HISTORY, MODEL_SIZE
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE
from scripts.run_autonomy_hard_count_direction import (
    AUGMENTED, FIXED_MIX, GRID, IID_ARM, LAST_INTERVENTION, PRIMARY, SHADOW, SMOOTHER,
    arguments, artifact, binding, inputs, trace,
)
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.verify_autonomy_early_contest import grades
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_prepulse_direction import (
    check_direction, expected_graph, laws as soft_law, packed, public_key, transfer_weights,
)
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import grade_bank
from scripts.verify_autonomy_verified_value_replay import read, sha


DENOMINATORS = np.asarray([.5] + [1./(4 * DIM)]*(2*DIM))
PULSES = np.zeros((2*DIM + 1, DIM), dtype=np.int64)
for d in range(DIM):
    PULSES[1 + 2*d, d] = 6
    PULSES[2 + 2*d, d] = -6
ALPHABET = (-2,-1,1,2)
BOUND = max(COUNTS)
FORECASTS = ("count", "iid", "smooth")


@lru_cache(maxsize=None)
def pattern(n, d):
    # Follow one specific mismatch sequence without replacement.
    if not 0 <= d <= n <= HORIZON:
        return 0.
    weights = []
    for full in COUNTS:
        if d <= full and n - d <= HORIZON - full:
            bad = ((full - j)/(HORIZON - j) for j in range(d))
            good = ((HORIZON - full - j)/(HORIZON - d - j) for j in range(n-d))
            weights.append(prod(bad) * prod(good) / len(COUNTS))
    return sum(weights)


def cube(card):
    rows = card["table"]["rows"]
    return ([(10*a,10*b,10*c,10*d,a*b,b*c,(2*d-9)**2) for a,b,c,d,_ in rows],
            [int(s) for s in card["table"]["ids"]], [r[-1] for r in rows])


def rank_grid(states, i, j, raw=False):
    a = states[:, :SIDES*RANK].reshape(-1,SIDES,RANK)
    b = states[:, SIDES*RANK:2*SIDES*RANK].reshape(-1,SIDES,RANK)
    g = states[:, 2*SIDES*RANK:].reshape(-1,RANK,DIM)
    heads = ((a[:,i,:]*b[:,j,:])[:,:,None] * g).sum(axis=1)
    if raw:
        return heads
    points = heads[:,None,:] + PULSES
    zero = ~np.any(points, axis=-1)
    points[...,0] += zero
    return points


def contract_matrix(points, receipted):
    if not receipted:
        return np.ones(points.shape[:2], dtype=bool), np.zeros(points.shape[:2], dtype=int), 0
    fields, ids, codes = (np.asarray(v,dtype=np.int64) for v in zip(*(cube(q) for q, _, _ in receipted), strict=True))
    data = points @ fields.reshape(-1,DIM).T
    best = (data.reshape(*points.shape[:2],-1,6) * 10 - ids).argmax(axis=3)
    labels = codes[np.arange(len(codes)), best]
    expected = labels == np.asarray([label for _, label, _ in receipted])
    actual = np.asarray([reply for _, _, reply in receipted])
    cert = actual == 2
    return expected[:,:,cert].all(axis=2), (expected[:,:,~cert] != actual[~cert]).sum(axis=2), int((~cert).sum())


def candidate_base(states, history, actual):
    minimum = np.zeros(len(states), dtype=int)
    poly = np.zeros((len(states), BOUND + 1))
    poly[:,0] = 1.
    simple = np.ones(len(states))
    known = 0
    for version, (i, j) in enumerate(history):
        possible, errors, n = contract_matrix(rank_grid(states,i,j),actual[version])
        assert possible.any(axis=1).all()
        minimum += np.where(possible,errors,HORIZON+1).min(axis=1)
        known += n
        for k, (valid, counts) in enumerate(zip(possible,errors,strict=True)):
            weight = DENOMINATORS * valid
            coeff = np.bincount(counts, weights=weight, minlength=1)
            poly[k] = np.convolve(poly[k],coeff)[:BOUND+1]
            simple[k] *= sum(value * IID**u * (1.-IID)**(n-u)
                             for u,value in enumerate(coeff))
    return minimum, poly, simple, known


def posterior(table, points, observed, poly, base, known):
    exact, mismatch, count = contract_matrix(points, observed)
    p = np.zeros((BOUND+1,BOUND+1))
    for i in range(BOUND+1):
        for j in range(BOUND+1-i):
            p[i,j] = pattern(known+count,i+j)
    weights = [np.zeros(points.shape[:2]), np.zeros(points.shape[:2])]
    for item in range(len(points)):
        for h in range(points.shape[1]):
            d = mismatch[item,h]
            if exact[item,h]:
                c = DENOMINATORS[h]
                weights[0][item,h] = c * float(poly[item] @ p[:,d]) if d <= BOUND else 0.
                weights[1][item,h] = c * base[item] * IID**d * (1.-IID)**(count-d)
    features, ids, codes = cube(table)
    labels = np.asarray(codes)[(points @ np.asarray(features).T * 10 - ids).argmax(axis=2)]
    laws, alive = {}, {}
    for name, w in zip(FORECASTS,weights):
        total = float(w.sum())
        laws[name] = None if total <= 0 else [float(w[labels==code].sum())/total for code in range(6)]
        alive[name] = [int((w.sum(axis=1)>0.).sum()), int((w>0.).sum())]
    return laws, alive


def target_prior(draw, seed):
    rng = Random(f"compose-rank-hidden-v1:{seed}:{draw['nonce']}")
    return np.asarray([[rng.choice(ALPHABET) for _ in range(MODEL_SIZE)]],dtype=np.int64)


def ledger_audit(raw, world, draw, seed, arm, cfg):
    rows = raw["rows"]
    begins = {r["clock"]:r for r in raw["constraint_states"]}
    votes = {r["clock"]:r for r in raw["constraint_votes"]}
    keys, evidence, ledger = [], defaultdict(list), bytearray()
    opening, voting = set(), set()
    selected = None
    filled = np.zeros((2,8),dtype=int)
    outcome = np.zeros((2,3,len(GRID),3),dtype=int)
    calibration = np.zeros((2,3,3))
    orientation = np.zeros(7)
    actions = np.zeros((2,6),dtype=int)
    truth = target_prior(draw, seed) if arm == SHADOW else None
    for t, row in enumerate(rows):
        era, offset = divmod(t,PERIOD)
        card = world["tasks"][t]
        if t >= DELAY:
            original = world["tasks"][t-DELAY]
            if original["date"] >= 0:
                assert type(row[3]) is bool
                item = (original,rows[t-DELAY][1],int(row[3]))
                evidence[original["date"]].append(item)
                ledger.extend(packed(*item))
        if offset == 0:
            key = public_key(card)
            enabled, linked = expected_graph(keys,key)
            selected = None
            if enabled and key not in keys and era >= MIN_HISTORY:
                node=begins[t]
                opening.add(t)
                assert node["pair"]==list(key) and node["linked"] is linked
                assert sha256(ledger).hexdigest()==node["ledger"]
                states=np.asarray(node["solutions"],dtype=np.int64).reshape(-1,MODEL_SIZE)
                assert len(states)<=POOL and np.isin(states,ALPHABET).all()
                assert np.isin(np.asarray(node["warm"]),ALPHABET).all()
                assert len(np.unique(rank_grid(states,*key,raw=True),axis=0))==len(states)
                assert node["work"][3]==RESTARTS*SWEEPS*2*(4**RANK-1)
                sizes=[len(evidence[e]) for e in range(era)]
                blocks=node["work"][3]
                # Every scalar edit acts exactly on all episodes touching that node.
                scalar_events=RESTARTS*SWEEPS*3*(2*RANK+RANK*DIM)*era
                scalar_rows=RESTARTS*SWEEPS*3*(2*RANK+RANK*DIM)*sum(sizes)
                assert scalar_events+RESTARTS*era+blocks <= node["work"][0] <= scalar_events+RESTARTS*era+blocks*3
                assert scalar_rows+RESTARTS*sum(sizes) <= node["work"][1] <= scalar_rows+RESTARTS*sum(sizes)+blocks*sum(sorted(sizes)[-3:])
                minimum, poly, iid, known = candidate_base(states,keys,evidence)
                assert node["arrived"]==known and minimum.tolist()==node["minima"]
                passes=int((poly @ np.asarray([pattern(known,d) for d in range(BOUND+1)])>0.).sum())
                true_can=0
                if truth is not None:
                    oracle_min, oracle_pol, _, _ = candidate_base(truth,keys,evidence)
                    # The hidden factors may be tested only in the scorer and must have positive mass.
                    assert oracle_min[0] <= BOUND
                    assert (oracle_pol @ np.asarray([pattern(known,d) for d in range(BOUND+1)])[...,None])[0,0]>0.
                    true_can=int(oracle_min[0])
                filled[int(linked)]+=[1,int(bool(len(states))),int(bool(passes)),len(states),passes,
                                      sum(node["minima"]) if node["minima"] else 0,
                                      int(minimum.min()) if len(states) else 0,true_can]
                if linked and truth is not None:
                    oracle = rank_grid(truth,*key,raw=True)[0].astype(float)
                    if np.linalg.norm(oracle) > 1.e-10:
                        expected_count = poly @ np.asarray([pattern(known,d) for d in range(BOUND+1)])
                        vectors = rank_grid(states,*key,raw=True).astype(float)
                        cos = (vectors @ oracle) / (np.linalg.norm(oracle) * np.linalg.norm(vectors,axis=1).clip(min=1.e-10))
                        received, independent = expected_count > 0., iid>0.
                        orientation += [1,int(received.any()),int(independent.any()),
                                        float(cos[received].max()) if received.any() else 0.,
                                        float(cos[independent].max()) if independent.any() else 0.,
                                        float(cos @ expected_count / expected_count.sum()) if received.any() else 0.,
                                        float(cos @ iid / iid.sum()) if independent.any() else 0.]
                if linked:
                    selected=(rank_grid(states,*key),poly,iid,known,node["smooth"])
            keys.append(key)
        if offset in CLOCK:
            bought=world["offer"][str(t)][row[4]]
            item=(bought,row[5],2)
            evidence[era].append(item)
            ledger.extend(packed(*item))
        permitted=(selected is not None and offset<LAST_INTERVENTION and card["date"]==era)
        if not permitted:
            assert t not in votes
            continue
        voting.add(t)
        memo=votes[t]
        pts,poly,iid,known,smooth=selected
        after=len(evidence[era])
        law,mass=posterior(card,pts,evidence[era],poly,iid,known)
        assert mass==memo["alive"] and memo["current"]==after
        if arm==SHADOW:
            law["smooth"]=soft_law(smooth,evidence[era],card)
        assert set(law)==set(memo["laws"])
        for key, values in law.items():
            logged=memo["laws"][key]
            if values is None:
                assert logged is None
            else:
                np.testing.assert_allclose(logged,values,rtol=0.,atol=1.e-9)
        where=int(offset>=CLOCK[0])
        actual=row[2]
        if arm==SHADOW:
            expected=memo["base"]
            for mode,label in enumerate(FORECASTS):
                part=law[label]
                for j,mix in enumerate(GRID):
                    picked=transfer_weights(memo["reference"],part,mix,memo["base"])
                    outcome[where,mode,j]+=[int(picked==actual),int(picked!=memo["base"]),int(part is not None)]
                one=np.eye(6)[actual]
                baseline=np.asarray(memo["reference"])
                p=baseline if part is None else np.asarray(part)
                calibration[where,mode]+=[1.,float(np.square(baseline-one).sum()),float(np.square(p-one).sum())]
        else:
            label="iid" if arm==IID_ARM else "count"
            mix=cfg["hard_fit"]["mix"] if arm==PRIMARY else FIXED_MIX
            expected=transfer_weights(memo["reference"],law[label],mix[where],memo["base"])
        assert memo["choice"]==row[1]==expected
        actions[where]+=[1,int(law["count"] is not None),int(law["iid"] is not None),
                         int(row[1]!=memo["base"]),int(row[1]==row[2])-int(memo["base"]==row[2]),
                         int(law["count"] is not None and law["iid"] is not None and
                             max(range(6),key=lambda k: (round(law["count"][k],10),-k)) !=
                             max(range(6),key=lambda k: (round(law["iid"][k],10),-k)))]
    assert set(begins)==opening and set(votes)==voting
    end=raw["terminal"]
    assert end["hard_arm"]==arm and end["direction_ledger"]==ledger.hex()
    assert end["hard_archive"]<=2*MODEL_SIZE and end["hard_search_bound"]<=24*1024
    return {"support":filled.tolist(),"actions":actions.tolist(),
            "grid":outcome.tolist(),"calibration":calibration.round(8).tolist(),
            "orientation":orientation.round(8).tolist(),
            "work":[sum(z["work"][k] for z in begins.values()) for k in (0,1,3)],
            "extra_archive":end["hard_archive"],"extra_scratch":end["hard_search_bound"]}


def tune(scores):
    stack=[np.asarray(h["arms"][SHADOW]["constrained"]["grid"]) for h in scores]
    shape=np.asarray(stack).sum(axis=0)

    def picked(array,phase):
        return max(range(len(GRID)),key=lambda j:(array[phase,0,j,0],-array[phase,0,j,1],-j))

    trials=[]
    for fold in range(4):
        held=np.asarray(stack[fold*3:fold*3+3]).sum(axis=0)
        training=shape-held
        selection=[picked(training,i) for i in range(2)]
        trials.append({"weights":[GRID[j] for j in selection],
                       "cases":[held[i,0,j].tolist() for i,j in enumerate(selection)],
                       "reference":held[:,0,0].tolist()})
    return {"mix":[GRID[picked(shape,p)] for p in range(2)],"folds":trials,"grid":shape.tolist()}


def grade(root,cfg,draw,method,entry,replay):
    seed=entry["seed"]
    path=artifact(root,seed)
    assert sha(path)==entry["file"]
    world,truth,faults=binding(draw,seed)
    raw=load_gzip(path)
    assert set(raw)==set(method["arms"])
    result={}
    for arm,traj in raw.items():
        if replay:
            assert canonical(traj)==canonical(trace(cfg,draw,seed,arm)),arm
        if arm not in (*AUGMENTED,SHADOW,SMOOTHER):
            result[arm]=grades(traj,cfg,world,truth,faults,draw,seed,arm)
            continue
        totals,marks=tally(traj["rows"],world,truth,faults)
        assert marks==traj["milestones"] and totals["paid"]==EPOCHS*len(CLOCK)
        bank={}
        grade_bank(traj,world,PARENT,bank,(0,HORIZON))
        data=assess_bank(traj,bank,draw,seed,world,truth)
        assert data["writes"]==4*EPOCHS
        constrained=(check_direction(traj,world,cfg,arm) if arm==SMOOTHER
                      else ledger_audit(traj,world,draw,seed,arm,cfg))
        result[arm]=data | {"tally":totals,"milestone":marks,"constrained":constrained,
                            "late":sum(z[1]==z[2] for z in traj["rows"] if z[0]%PERIOD>=LAST_INTERVENTION)}
    stage=method["stage"]
    print("Verified strict evidence",stage,seed,flush=True)
    return {"cohort":stage,"error_count":len(faults),"seed":seed,"arms":result}


def detail(histories,result):
    a=result["arms"][PRIMARY]
    b=result["arms"][result["best"]]
    compared=a["strongest_fees"]
    first=result["first_joint"]
    passed=(first["effect_pp"]>=1. and first["interval_95_pp"][0]>0 and compared["common"] and
            compared["feedback"][0]<=compared["feedback"][1] and a["censored_fees"]<=b["censored_fees"] and
            a["erasure"]["effect_pp"]>0 and a["old_effect"]["effect_pp"]>=-3.)
    groups={}
    by_family=defaultdict(lambda:[0,0,0])
    for arm in AUGMENTED:
        values=[h["arms"][arm]["constrained"] for h in histories]
        groups[arm]={k:np.asarray([z[k] for z in values]).sum(axis=0).tolist() for k in ("support","actions","work")}
        groups[arm]|={k:max(z[k] for z in values) for k in ("extra_archive","extra_scratch")}
    for h in histories:
        base,higher=(h["arms"][k] for k in (TARGETED,PRIMARY))
        for key,x,y in zip(base["keys"][:-1],base["probes"][:-1],higher["probes"][:-1],strict=True):
            box=by_family[key.split(":")[0]]
            box[0]+=x
            box[1]+=y
            box[2]+=AUDIT_SIZE
    return {"input":result["input"],"cuda_entry":bool(passed),"families":dict(by_family),"policies":groups}


def audit(args):
    method,draw,cfg=inputs(args)
    root=args.root
    cap=read(root/"capture.json")
    tag=sha(root/"input.json")
    assert cap["input"]==tag and [h["seed"] for h in cap["histories"]]==draw["seeds"]
    n=len(cap["histories"])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        found=list(pool.map(grade,[root]*n,[cfg]*n,[draw]*n,[method]*n,cap["histories"],
                            [not args.recorded_only]*n))
    args.out.mkdir(parents=True,exist_ok=True)
    if method["stage"]=="development":
        estimated=tune(found)
        durable(args.out/"development.json",{"input":tag,"fit":estimated,"histories":found})
        durable(args.out/"fit.json",estimated)
        durable(args.out/"verified-fit.json",{"input":tag,"capture":sha(root/"capture.json"),"fit":sha(args.out/"fit.json")})
    else:
        out=args.out/"program.json"
        report(root,method,found,out,arms=method["arms"],primary=PRIMARY,reference=TARGETED)
        durable(args.out/"mechanism.json",detail(found,read(out)))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--recorded-only",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    audit(p.parse_args())
