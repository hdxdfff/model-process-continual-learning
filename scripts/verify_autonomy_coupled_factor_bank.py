"""Recompute the two write slots and every branch using only archived evidence."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts import verify_autonomy_hard_count_direction as old
from scripts.autonomy_composed_rank import CLOCK, DELAY, DIM, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer
from scripts.autonomy_coupled_factor_bank import GATES, MODE, PRODUCTS, RATIO, TABLES, TRANSFER_POSITIONS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import TARGETED
from scripts.autonomy_prepulse_direction import ENTRY_BYTES, MIN_HISTORY, MODEL_SIZE
from scripts.autonomy_receipt_temperature import POWERS
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_coupled_factor_bank import (
    HORIZON, JOINT, LOCAL, NEW, OLD_FIXED, PRIMARY, SHADOW, SMOOTHER, WRITES, arguments, artifact, binding, inputs, trace,
)
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.score_autonomy_hard_count_direction import with_empty_pool
from scripts.verify_autonomy_early_contest import grades
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_prepulse_direction import check_direction, expected_graph, packed, public_key
from scripts.verify_autonomy_receipt_temperature import assess_bank, recompute
from scripts.verify_autonomy_second_proof_readout import grade_bank
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


ALPHABET = (-2,-1,1,2)
LIMIT = old.BOUND
PULSE_ORDER = [0,*range(1,2*DIM,2),*range(2,2*DIM+1,2)]
HARD_WIDTH = 24


@lru_cache(maxsize=None)
def finite_matrix(n):
    values=np.asarray([old.pattern(n,i) for i in range(LIMIT+1)])
    indices=np.add.outer(np.arange(LIMIT+1),np.arange(LIMIT+1))
    return np.r_[values,np.zeros(LIMIT)][indices]


def reweight(model, history):
    points, polynomial, count = model
    valid, wrong, observed = with_empty_pool(points,history)
    law=polynomial@finite_matrix(count+observed)
    w=np.take_along_axis(law,wrong.clip(max=LIMIT),axis=1)
    return w*(wrong<=LIMIT)*valid*old.DENOMINATORS


def label_vector(table, points, weight):
    total=weight.sum()
    if total<=0.:
        return None
    x,ids,label=old.cube(table)
    won=np.asarray(label)[(points@np.asarray(x).T*10-ids).argmax(axis=-1)]
    return np.bincount(won.ravel(),weights=weight.ravel()/total,minlength=6).round(10).tolist()


def prior_probability(table, theta, mass, known):
    _, _, _, x, codes, tie = example(table)
    voters=(x@theta.T-tie[:,None]).argmax(axis=0)
    return float(mass[codes[voters]==known].sum())


def check_gate(gate, observation):
    size=observation["modes"]
    margin=observation["margin"]
    if size==0 or gate=="never":
        return False
    if gate=="available":
        return True
    if margin is None:
        return False
    margin=round(margin,8)
    if gate=="diverse":
        return size>=3 and margin>=-.08
    return margin >= (0. if gate=="competitive" else .05)


def slots(theta, p, n):
    total=p.sum()
    cumulative=np.cumsum(p)/total
    q=(np.arange(n)+.5)/n
    return np.round(theta[np.searchsorted(cumulative,q)],6)


def confirm_head(action, base, head, modes):
    if action is None:
        assert head==base
        return
    old_head, old_weight=map(np.asarray,base)
    points,p=modes[action]
    within=p.ravel()>0.
    k=TRANSFER_POSITIONS
    values=slots(points.reshape(-1,DIM)[within],p.ravel()[within],k)
    stock=slots(old_head,old_weight,HARD_WIDTH-k)
    weight=np.r_[np.full(len(stock),(1.-RATIO)/len(stock)),np.full(len(values),RATIO/len(values))]
    np.testing.assert_array_equal(head[0],np.concatenate([stock,values]))
    np.testing.assert_allclose(head[1],weight,rtol=0.,atol=2e-15)


def check_prefix(raw, world, seed, draw, arm, cfg):
    open_log={r["clock"]:r for r in raw["coupled_states"]}
    probe={r["clock"]:r for r in raw["coupled_votes"]}
    wrote={r["clock"]:r for r in raw["coupled_writes"]}
    branch_data={r["clock"]:r for r in raw["matched"]}
    update={r["clock"]:r for r in raw["events"] if "write" in r}
    receipts={r["clock"]:r for r in raw["receipts"]}
    data=defaultdict(list)
    tape=bytearray()
    past=[]
    seen_open,seen_write,seen_probe=set(),set(),set()
    options=MODE if arm==SHADOW else ("local" if arm==LOCAL else "joint",)
    measures={key:np.zeros((2,6),dtype=int) for key in options}
    voting={key:np.zeros((2,4),dtype=int) for key in options}
    calls={key:np.zeros(4,dtype=np.int64) for key in options}
    geometry={key:np.zeros(4) for key in options}
    previous=None
    rows=raw["rows"]
    learning=np.zeros((len(WRITES),3),dtype=int)
    truths=old.target_prior(draw,seed) if arm==SHADOW else None
    for t,row in enumerate(rows):
        era,tick=divmod(t,PERIOD)
        if t>=DELAY:
            parent=world["tasks"][t-DELAY]
            if parent["date"]>=0:
                instance=parent,rows[t-DELAY][1],int(row[3])
                data[parent["date"]].append(instance)
                tape.extend(packed(*instance))
        if t in receipts:
            item=example(world["tasks"][t-DELAY])
            p,m=previous
            hit=item[4][(item[3]@p.T-item[-1][:,None]).argmax(axis=0)]==rows[t-DELAY][1]
            rec=receipts[t]
            previous=p,recompute(m,hit,row[3],rec["error"],POWERS[rec["action"]])
        card=world["tasks"][t]
        if tick==0:
            key=public_key(card)
            available,connected=expected_graph(past,key)
            active={}
            margin={}
            if era>=MIN_HISTORY and key not in past and available:
                node=open_log[t]
                seen_open.add(t)
                assert node["pair"]==list(key) and node["connected"] is connected
                assert node["ledger"]==sha256(tape).hexdigest() and node["records"]*ENTRY_BYTES==len(tape)
                assert set(node["search"])==set(options)
                for name,signal in node["search"].items():
                    state=np.asarray(signal["factors"],dtype=np.int64).reshape(-1,MODEL_SIZE)
                    assert len(state)<=48 and np.isin(state,ALPHABET).all()
                    centers=old.rank_grid(state,*key,raw=True)
                    assert len(np.unique(centers,axis=0))==len(state)
                    lower,poly,_,n=old.candidate_base(state,past,data)
                    assert lower.tolist()==signal["minimum"] and signal["observed"]==n
                    evaluated=poly@finite_matrix(n)[:,0]
                    alive=evaluated>0.
                    calls[name]+=np.asarray(signal["work"][:4])
                    a,b,c,d,lowest=signal["work"]
                    assert a==TABLES*PRODUCTS*era and b==TABLES*PRODUCTS*node["records"] and d==TABLES and lowest>=0
                    allowed=4096*era*TABLES
                    assert allowed-(era-1)*TABLES<=c<=allowed
                    if name=="joint":
                        assert c==allowed
                    measures[name][int(connected)]+=[1,int(len(state)>0),int(alive.any()),len(state),int(alive.sum()),
                                                    int(lower.min()) if len(state) else 0]
                    if connected:
                        points=old.rank_grid(state,*key)[:,PULSE_ORDER,:]
                        active[name]=(points,poly,n)
                        if truths is not None:
                            real=old.rank_grid(truths,*key,raw=True)[0]
                            if np.linalg.norm(real)>0 and alive.any():
                                x=centers@real/(np.linalg.norm(real)*np.linalg.norm(centers,axis=1).clip(min=1.e-12))
                                geometry[name]+=[1,float(x[alive].max()),float(evaluated@x/evaluated.sum()),len(state)]
                if arm==SHADOW:
                    left,right=(node["search"][k]["work"] for k in MODE)
                    assert left[:2]==right[:2] and left[3]==right[3]
            past.append(key)
        paired_proof={}
        if tick in CLOCK:
            purchased=world["offer"][str(t)][row[4]]
            if tick==CLOCK[1] and active:
                guess=round(prior_probability(purchased,*previous,row[5]),10)
                for name,model in active.items():
                    q=label_vector(purchased,model[0],reweight(model,data[era]))
                    value=None if q is None else q[row[5]]
                    paired_proof[name]=[guess,value]
                    margin[name]=None if value is None else round(value-guess,10)
            instance=purchased,row[5],2
            data[era].append(instance)
            tape.extend(packed(*instance))
        planned=tick in WRITES and bool(active)
        if planned:
            w=wrote[t]
            seen_write.add(t)
            post={name:(ctx[0],reweight(ctx,data[era])) for name,ctx in active.items()}
            features={k:{"modes":int((m.sum(axis=1)>0.).sum()),"margin":margin[k]} for k,(_,m) in post.items()}
            assert w["features"]==features and w["legal"]==sha256(tape).hexdigest()
            assert w["proof"]==(paired_proof if tick==CLOCK[1] else None)
            option=None
            if arm!=SHADOW:
                name=options[0]
                gate=cfg["coupled_fit"]["gates"][str(tick)] if arm==PRIMARY else "available"
                if check_gate(gate,features[name]):
                    option=name
            assert w["used"]==option
            confirm_head(option,w["base"],w["head"],post)
            assert w["head"]==[update[t]["support"],update[t]["start_mass"]]
            learning[WRITES.index(tick)]+=[1,int(any(x["modes"] for x in features.values())),int(option is not None)]
            if arm==SHADOW:
                branch=branch_data[t]
                for name in MODE:
                    z=branch["paths"][name]["write"]
                    take=name if features[name]["modes"] else None
                    assert all(w[k]==z[k] for k in ("clock","proof","features","base","legal"))
                    assert z["used"]==take
                    confirm_head(take,w["base"],z["head"],post)
        if arm==SHADOW and active and tick<CLOCK[1] and card["date"]==era:
            event=probe[t]
            seen_probe.add(t)
            assert event["base"]==row[1] and set(event["law"])==set(active)
            for name,model in active.items():
                law=label_vector(card,model[0],reweight(model,data[era]))
                if law is None:
                    assert event["law"][name] is None
                else:
                    np.testing.assert_allclose(law,event["law"][name],atol=1.1e-9,rtol=0.)
                proposed=row[1] if law is None else int(np.argmax(law))
                voting[name][int(tick>=CLOCK[0])]+=[1,int(law is not None),int(row[1]==row[2]),int(proposed==row[2])]
        if t in update:
            previous=tuple(np.asarray(update[t][k]) for k in ("support","start_mass"))
    assert set(open_log)==seen_open and set(probe)==seen_probe and set(wrote)==seen_write
    assert set(branch_data)==(seen_write if arm==SHADOW else set())
    end=raw["terminal"]
    assert end["coupled_policy"]==arm and end["direction_ledger"]==tape.hex()
    assert end["coupled_peak"]<=2*48*(MODEL_SIZE+34*8)
    return {"search":{k:v.tolist() for k,v in measures.items()},"work":{k:v.tolist() for k,v in calls.items()},
            "orientation":{k:v.round(8).tolist() for k,v in geometry.items()},
            "forecast":{k:v.tolist() for k,v in voting.items()},"writes":learning.tolist(),
            "peak":end["coupled_peak"]}


def branch_total(path, raw, world, draw, truth, faults, seed, clock):
    era=clock//PERIOD
    start,limit=era*PERIOD,(era+1)*PERIOD
    original=raw["rows"]
    first=world["tasks"][start]
    full=original[:clock]+path["rows"]
    assert len(full)==limit
    fee=0
    reached=None
    for t in range(start,limit):
        row=full[t]
        assert row[0]==t and row[2]==independent_answer(world["tasks"][t],truth)
        if t>=DELAY:
            delivered=full[t-DELAY]
            assert row[3] is ((delivered[1]==delivered[2]) ^ (t-DELAY in faults))
        else:
            assert row[3] is None
        if t%PERIOD in CLOCK:
            assert row[4:6]==original[t][4:6]
        else:
            assert row[4:6]==[None,None]
        fee+=int(row[3] is not None)+int(row[4] is not None)
        if reached is None and row[6]>=TARGET:
            reached=[t,fee]
    assert fee==PERIOD+len(CLOCK)
    assert reached==path["mark"]
    bank=tuple(map(np.asarray,path["head"]))
    retain=assess(witness(draw,seed,era,first),*bank,truth)
    score=[sum(q[1]==q[2] for q in path["rows"]),reached[1] if reached else fee,retain]
    assert score==path["score"]
    return np.asarray(score,dtype=int)


def branch_stats(raw, world, draw, truth, faults, seed):
    total=np.zeros((len(WRITES),2,4),dtype=int)
    gate=np.zeros((len(WRITES),len(GATES),4),dtype=int)
    for sample in raw["matched"]:
        t=sample["clock"]
        i=WRITES.index(t%PERIOD)
        a=branch_total(sample["reference"],raw,world,draw,truth,faults,seed,t)
        assert sample["reference"]["rows"]==raw["rows"][t:(t//PERIOD+1)*PERIOD]
        for j,mode in enumerate(MODE):
            v=sample["paths"][mode]
            used=v["write"]["used"] is not None
            b=branch_total(v,raw,world,draw,truth,faults,seed,t)
            total[i,j]+=[int(used),*(b-a)]
            if not used:
                assert a.tolist()==b.tolist()
            if mode=="joint":
                cue=v["write"]["features"][mode]
                for u,rule in enumerate(GATES):
                    if check_gate(rule,cue):
                        gate[i,u]+=[1,*(b-a)]
    return {"matches":total.tolist(),"potential":gate.tolist()}


def learn(rows):
    tally_array=np.asarray([r["arms"][SHADOW]["coupled"]["interventions"]["potential"] for r in rows])
    scored=tally_array.sum(axis=0)

    def best(a):
        def selection(q):
            allowed=[i for i,r in enumerate(q) if r[2]<=0 and r[3]>=-.03*AUDIT_SIZE*r[0]]
            return max(allowed,key=lambda i:(q[i,1],-q[i,2],q[i,3],-q[i,0],-i))
        return [selection(x) for x in a]

    folds=[]
    for group in range(4):
        evaluation=tally_array[group*3:group*3+3].sum(axis=0)
        chosen=best(scored-evaluation)
        folds.append({"gates":[GATES[i] for i in chosen],
                      "changes":[evaluation[j,i].tolist() for j,i in enumerate(chosen)]})
    return {"gates":{str(tick):GATES[k] for tick,k in zip(WRITES,best(scored),strict=True)},
            "scores":scored.tolist(),"folds":folds}


def grade(root, cfg, draw, plan, entry, rerun):
    old.contract_matrix=with_empty_pool
    seed=entry["seed"]
    path=artifact(root,seed)
    assert sha(path)==entry["file"]
    world,truth,faults=binding(draw,seed)
    data=load_gzip(path)
    assert set(data)==set(plan["arms"])
    results={}
    for arm,raw in data.items():
        if rerun:
            assert canonical(trace(cfg,draw,seed,arm))==canonical(raw),arm
        if arm not in (*NEW,SHADOW,OLD_FIXED,SMOOTHER):
            results[arm]=grades(raw,cfg,world,truth,faults,draw,seed,arm)
            continue
        count,targets=tally(raw["rows"],world,truth,faults)
        assert count["paid"]==40 and targets==raw["milestones"]
        published={}
        grade_bank(raw,world,PARENT,published,(0,HORIZON))
        score=assess_bank(raw,published,draw,seed,world,truth)
        assert score["writes"]==80
        if arm==OLD_FIXED:
            cue=old.ledger_audit(raw,world,draw,seed,arm,cfg)
        elif arm==SMOOTHER:
            cue=check_direction(raw,world,cfg,arm)
        else:
            cue=check_prefix(raw,world,seed,draw,arm,cfg)
            if arm==SHADOW:
                cue["interventions"]=branch_stats(raw,world,draw,truth,faults,seed)
        results[arm]=score | {"tally":count,"milestone":targets,"coupled":cue,
                              "late":sum(r[1]==r[2] for r in raw["rows"] if r[0]%PERIOD>=WRITES[0])}
    print("Verified coupled bank",plan["stage"],seed,flush=True)
    return {"cohort":plan["stage"],"seed":seed,"error_count":len(faults),"arms":results}


def detail(score,histories):
    live=score["arms"][PRIMARY]
    best=score["arms"][score["best"]]
    fees=live["strongest_fees"]
    delta=score["first_joint"]
    gate=(delta["effect_pp"]>=1. and delta["interval_95_pp"][0]>0. and fees["common"] and
          fees["feedback"][0]<=fees["feedback"][1] and live["censored_fees"]<=best["censored_fees"] and
          live["erasure"]["effect_pp"]>0. and live["old_effect"]["effect_pp"]>=-3.)
    book={}
    families=defaultdict(lambda:[0,0,0])
    for arm in NEW:
        records=[h["arms"][arm]["coupled"] for h in histories]
        chosen="local" if arm==LOCAL else "joint"
        book[arm]={k:np.asarray([c[k][chosen] for c in records]).sum(axis=0).tolist() for k in ("search","work")}
        book[arm]["writes"]=np.asarray([c["writes"] for c in records]).sum(axis=0).tolist()
        book[arm]["scratch"]=max(c["peak"] for c in records)
    for row in histories:
        ref,now=(row["arms"][k] for k in (TARGETED,PRIMARY))
        for key,a,b in zip(ref["keys"][:-1],ref["probes"][:-1],now["probes"][:-1],strict=True):
            sub=families[key.rsplit(":",1)[0]]
            sub[0]+=a
            sub[1]+=b
            sub[2]+=AUDIT_SIZE
    return {"input":score["input"],"cuda_entry":bool(gate),"policies":book,"families":dict(families)}


def audit(args):
    root=args.root
    plan,draw,cfg=inputs(args)
    archive=read(root/"capture.json")
    tag=sha(root/"input.json")
    assert archive["input"]==tag and [e["seed"] for e in archive["histories"]]==draw["seeds"]
    n=len(draw["seeds"])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        ran=list(pool.map(grade,[root]*n,[cfg]*n,[draw]*n,[plan]*n,archive["histories"],[not args.recorded_only]*n))
    args.out.mkdir(parents=True,exist_ok=True)
    if plan["stage"]=="development":
        recipe=learn(ran)
        durable(args.out/"development.json",{"input":tag,"fit":recipe,"histories":ran})
        durable(args.out/"fit.json",recipe)
        durable(args.out/"verified-fit.json",{"input":tag,"capture":sha(root/"capture.json"),"fit":sha(args.out/"fit.json")})
    else:
        destination=args.out/"program.json"
        report(root,plan,ran,destination,arms=plan["arms"],primary=PRIMARY,reference=TARGETED)
        durable(args.out/"mechanism.json",detail(read(destination),ran))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--recorded-only",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    audit(parser.parse_args())
