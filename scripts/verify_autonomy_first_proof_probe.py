"""Independently grade the proof, answer, receipt and first-refresh chain."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import TARGETED, proof_pick
from scripts.autonomy_first_proof_probe import (
    NEW_WIDTH, POINTS, PROBES, PROOF_GRID, REFRESH_GRID, REPLY_GRID, REPLY_REGRET, WIDTH, WRITE_SHARE, board,
)
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_first_proof_probe import (
    ANCHORS, FIRST, FULL, HORIZON, NEW, PRIMARY, PROOF, PREVIOUS_WRITE, REFRESH, REPLY, SHADOW, SMOOTHER, WRITE,
    arguments, artifact, binding, inputs, trace,
)
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.verify_autonomy_coupled_factor_bank import check_prefix
from scripts.verify_autonomy_early_contest import grades
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_prepulse_direction import check_direction
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import grade_bank
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


STRATEGIES=tuple(product(PROOF_GRID,REPLY_GRID,REFRESH_GRID))
TAIL=np.asarray([sum(comb(24,k)*(i/PROBES)**k*(1-i/PROBES)**(24-k) for k in range(TARGET,25))
                 for i in range(PROBES+1)])


def matrix_value(row):
    return round(float(row[0]+.45*row[2]-.35*row[1]),10)


def answer(v,base,threshold):
    if not any(row[0]>0. for row in v):
        return base,0.
    maximum=max(x[0] for x in v)
    allowed=[i for i,r in enumerate(v) if r[0]>=maximum-REPLY_REGRET-1.e-11 and r[0]>1.e-9]
    pick=max(allowed,key=lambda i:(matrix_value(v[i]),-i))
    advantage=round(matrix_value(v[pick])-matrix_value(v[base]),10)
    return (base if threshold is None or advantage<=threshold else pick),advantage


def purchase(value,reference,threshold,replies):
    i=int(replies is not None)
    best=max(range(4),key=lambda j:(value["choice"][j][i],-j))
    gain=round(value["choice"][best][i]-value["choice"][reference][i],10)
    return (reference if threshold is None or gain<=threshold else best),gain


def expanded_events(rows, probability):
    for w,lead in rows:
        yield w*(1.-probability),lead
        yield w*probability,lead


def tree(log):
    """Enumerate each bought label's own descendants, using the same fixed exam threshold."""
    shape=np.asarray(log["probe"],dtype=np.int64)
    labels=np.asarray(log["present"],dtype=np.int64)
    rate=log["rate"]
    lattice=np.eye(6)[shape].reshape(len(shape),-1)
    possible=np.asarray(log["proofs"],dtype=np.int64)
    waiting=np.asarray(log["queued"],dtype=bool)

    def graded(rows):
        w=np.asarray([m for m,_ in rows])
        old=np.asarray([p for _,p in rows])
        p=(w@lattice).reshape(-1,PROBES,6).round(12).argmax(axis=2)
        right=(p[:,None,:]==shape[None,:,:]).sum(axis=2)
        record=np.maximum(old,TAIL[right])
        return list(zip(w,record,strict=True)),float((w*record).sum()),float((w*right).sum()/PROBES)

    outcome=np.zeros((4,6,6,7))
    proportions=np.zeros((4,6))
    expected=np.zeros((4,2))
    for j,card in enumerate(possible):
        for z in sorted(set(card)):
            mask=card==z
            proportions[j,z]=mask.mean()
            split=proportions[j,z]
            stock,hit0,_=graded([(mask/len(mask),np.zeros(len(mask)))])
            after_one,hit1,_=graded(list(expanded_events(stock,np.where(waiting[0],1.-rate,rate))))
            after_two,hit2,_=graded(list(expanded_events(after_one,np.where(waiting[1],1.-rate,rate))))
            for guess in range(6):
                condition=np.where(labels==guess,1.-rate,rate)
                _,hit3,next_score=graded(list(expanded_events(after_two,condition)))
                fee=2*(split-hit0)+(split-hit1)+(split-hit2)+4*(split-hit3)
                outcome[j,z,guess]=np.array([(mask&(labels==guess)).mean(),fee,next_score,hit0,hit1,hit2,hit3])/split
            layer=outcome[j,z].round(10)
            greedy=int(layer[:,0].argmax())
            exploratory,_=answer(layer,greedy,0.)
            for k,g in enumerate((greedy,exploratory)):
                row=layer[g]
                expected[j,k]+=proportions[j,z]*(row[0]+.45*row[2]-.35*row[1])
    return proportions,outcome,expected


def votes(points,card):
    _,_,_,features,codes,ties=example(card)
    return codes[(features @ np.asarray(points).T - ties[:,None]).argmax(axis=0)]


def quantiles(theta,mass,n):
    t=(np.arange(n)+.5)/n
    return np.round(theta[np.searchsorted(np.cumsum(mass),t)],6)


def check_design(plan,rows,world):
    clock=plan["clock"]
    theta,mass=map(np.asarray,plan["prior"])
    assert theta.ndim==2 and theta.shape==(len(mass),7) and min(mass)>0. and abs(mass.sum()-1.)<1.e-9
    start=quantiles(theta,mass,POINTS)
    cards=world["offer"][str(clock)]
    current=world["tasks"][clock]
    trace=plan["design"]
    assert 0.<trace["rate"]<.5
    assert trace["proofs"]==[votes(start,q).tolist() for q in cards]
    assert trace["present"]==votes(start,current).tolist()
    wait=[(votes(start,world["tasks"][k])==rows[k][1]).tolist() for k in (clock-2,clock-1)]
    assert trace["queued"]==wait
    cols,ids,labels=board()
    result=[]
    for x,t,c in zip(cols,ids,labels,strict=True):
        result.append(c[(x @ start.T - t[:,None]).argmax(axis=0)])
    assert trace["probe"]==np.stack(result,axis=1).tolist()
    w,y,v=tree(trace)
    issued=plan["values"]
    np.testing.assert_allclose(w,issued["weights"],atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(y,issued["values"],atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(v,issued["choice"],atol=1.e-9,rtol=0.)
    assert issued["prediction_nodes"]==4*6*(1+2+4+6*8)


def confirm_refresh(refresh,plan,rows,world,threshold,paid,award):
    t=plan["clock"]
    assert refresh["clock"]==t+DELAY
    theta,prior=map(np.asarray,plan["prior"])
    p=prior*(votes(theta,world["offer"][str(t)][paid])==award)
    error=plan["design"]["rate"]
    bids=[t-2,t-1,t]
    assert refresh["bits"]==[rows[x+DELAY][3] for x in bids]
    assert refresh["submissions"]==[rows[x][1] for x in bids]
    for x,bit in zip(bids,refresh["bits"],strict=True):
        label=votes(theta,world["tasks"][x])
        p*=np.where((label==rows[x][1])==bit,1.-error,error)
    s=float(p.sum())
    q=p/s if s>0. else None
    stats=[s,0. if q is None else 1./float(q@q),int((p>0).sum())]
    np.testing.assert_allclose(stats,refresh["stats"],rtol=0.,atol=5.1e-9)
    chosen=threshold is not None and s>0. and round(stats[1],8)>=threshold
    assert refresh["used"] is chosen
    base,mass=map(np.asarray,refresh["base"])
    if chosen:
        positive=q>0
        old=quantiles(base,mass,WIDTH-NEW_WIDTH)
        wanted=quantiles(theta[positive],q[positive],NEW_WIDTH)
        np.testing.assert_array_equal(refresh["head"][0],np.vstack((old,wanted)))
        targets=[(1.-WRITE_SHARE)/len(old)]*len(old)+[WRITE_SHARE/len(wanted)]*len(wanted)
        np.testing.assert_allclose(refresh["head"][1],targets,rtol=0.,atol=1.e-14)
    else:
        assert refresh["base"]==refresh["head"]


def controls(arm,cfg):
    if arm==PRIMARY:
        return cfg["probe_fit"]["policy"]
    if arm==SHADOW:
        return (None,None,None)
    return (.02 if arm in (FULL,PROOF) else None,
            .015 if arm in (FULL,REPLY) else None,
            5. if arm in (FULL,WRITE) else None)


def assess_path(path,stock,clock,world,draw,seed,faults,truth):
    era=clock//PERIOD
    beginning,end=era*PERIOD,(era+1)*PERIOD
    staged=stock[:clock]+path["rows"]
    assert len(staged)==end
    attained=None
    total=0
    windows=np.zeros(3,dtype=int)
    for t in range(beginning,end):
        row=staged[t]
        assert row[0]==t and row[2]==independent_answer(world["tasks"][t],truth)
        prior=staged[t-DELAY]
        assert row[3] is ((prior[1]==prior[2]) ^ (t-DELAY in faults))
        if t%PERIOD in CLOCK:
            menu=world["offer"][str(t)]
            assert 0<=row[4]<len(menu) and row[5]==independent_answer(menu[row[4]],truth)
        else:
            assert row[4:6]==[None,None]
        total+=int(row[3] is not None)+int(row[4] is not None)
        if attained is None and row[6]>=TARGET:
            attained=[t,total]
        if t>=clock:
            windows[int(t>=clock+DELAY)+int(t>=beginning+CLOCK[1])]+=int(row[1]==row[2])
    assert total==PERIOD+2 and attained==path["mark"]
    probes=witness(draw,seed,era,world["tasks"][beginning])
    saved=assess(probes,*map(np.asarray,path["head"]),truth)
    value=[int(windows.sum()),total if attained is None else attained[1],saved]
    assert value==path["score"]
    return windows


def choose_branch(cases,proof,policy):
    a,b,c=policy
    selected,_=purchase(proof["values"],proof["reference"],a,b)
    switch = b is not None and cases[selected][1]["reply"]["margin"]>b
    branch=cases[selected][int(switch)]
    refreshed=branch["versions"][1]
    use=c is not None and refreshed["refresh"]["used"] and refreshed["refresh"]["stats"][1]>=c
    leaf=branch["versions"][int(use)]
    return leaf,[int(selected!=proof["reference"]),int(branch["reply"]["base"]!=branch["reply"]["answer"]),int(use)]


def check_arm(raw,world,draw,seed,truth,bad,arm,cfg):
    rows=raw["rows"]
    plans={p["clock"]:p for p in raw["probe_plans"]}
    replies={p["clock"]:p for p in raw["probe_replies"]}
    writes={p["clock"]:p for p in raw["probe_refreshes"]}
    events={e["clock"]:e for e in raw["events"] if "write" in e}
    anchor={p["clock"]:p["cases"] for p in raw["matched"]}
    prior={e["clock"]:e for e in raw["contest_proofs"]}
    expected={era*PERIOD+FIRST for era in ANCHORS}
    assert set(plans)==set(replies)==expected and set(writes)=={t+DELAY for t in expected}
    counts=np.zeros(6,dtype=int)
    alternatives=np.zeros((len(STRATEGIES),6),dtype=int)
    probes=np.zeros((4,2,2,3),dtype=int)
    for t in sorted(plans):
        plan,reply,record=plans[t],replies[t],writes[t+DELAY]
        assert plan["reference"]==proof_pick(prior[t]["values"],prior[t]["base"])
        check_design(plan,rows,world)
        policy=controls(arm,cfg)
        buy,pm=purchase(plan["values"],plan["reference"],*policy[:2])
        assert plan["margin"]==pm and buy==plan["paid"]==rows[t][4]
        assert rows[t][5]==plan["award"]
        vectors=plan["values"]["values"][buy][plan["award"]]
        chosen,gain=answer(vectors,reply["base"],policy[1])
        proposal,_=answer(vectors,reply["base"],0.)
        assert reply["proposal"]==proposal and abs(reply["margin"]-gain)<9.e-10
        assert chosen==reply["answer"]==rows[t][1]
        confirm_refresh(record,plan,rows,world,policy[2],buy,plan["award"])
        assert record["head"]==[events[t+DELAY]["support"],events[t+DELAY]["start_mass"]]
        counts += [int(buy!=plan["reference"]),int(chosen!=reply["base"]),int(record["used"]),
                   int(record["stats"][0]>0.),plan["values"]["prediction_nodes"],int(bool(vectors[0][3]))]
        if arm!=SHADOW:
            continue
        matched=anchor[t]
        baseline=matched[plan["reference"]][0]["versions"][0]
        ref=np.asarray(baseline["score"])
        assert baseline["rows"]==rows[t:(t//PERIOD+1)*PERIOD]
        assert baseline["mark"]==raw["milestones"][t//PERIOD]
        digest=stamp([plan["prior"],plan["design"]])
        for j,group in enumerate(matched):
            for k,case in enumerate(group):
                assert case["before"]==digest
                r=float(case["reply"]["margin"])
                for m,leaf in enumerate(case["versions"]):
                    all_rows=rows[:t]+leaf["rows"]
                    assert all_rows[t][4]==j and all_rows[t][5]==case["award"]
                    actual=case["reply"]
                    values=plan["values"]["values"][j][case["award"]]
                    out,pred=answer(values,actual["base"],0. if k else None)
                    assert out==actual["answer"]==all_rows[t][1] and abs(pred-r)<9.e-10
                    confirm_refresh(leaf["refresh"],plan,all_rows,world,0. if m else None,j,case["award"])
                    probes[j,k,m]+=assess_path(leaf,rows,t,world,draw,seed,bad,truth)
                assert case["versions"][0]["rows"][:DELAY]==case["versions"][1]["rows"][:DELAY]
        for i,rule in enumerate(STRATEGIES):
            leaf,changed=choose_branch(matched,plan,rule)
            alternatives[i]+=[*(np.asarray(leaf["score"])-ref),*changed]
    assert set(anchor)==(expected if arm==SHADOW else set())
    assert raw["terminal"]["probe_arm"]==arm and raw["terminal"]["probe_storage"]<=64*1024
    return {"actions":counts.tolist(),"strategy_effects":alternatives.tolist(),"windows":probes.tolist(),
            "working_bytes":raw["terminal"]["probe_storage"]}


def learn(history):
    scores=np.asarray([h["arms"][SHADOW]["probed"]["strategy_effects"] for h in history])
    total=scores.sum(axis=0)
    samples=len(history)*len(ANCHORS)

    def choose(c,size):
        allowed=[i for i,v in enumerate(c) if v[1]<=0 and v[2]>=-.03*size*AUDIT_SIZE]
        return max(allowed,key=lambda i:(c[i][0],-c[i][1],c[i][2],-sum(c[i][3:]),-i))

    folds=[]
    for k in range(4):
        hold=scores[k*3:k*3+3].sum(axis=0)
        use=choose(total-hold,samples-3*len(ANCHORS))
        folds.append({"policy":list(STRATEGIES[use]),"delta":hold[use].tolist()})
    index=choose(total,samples)
    return {"policy":list(STRATEGIES[index]),"grid":[list(x) for x in STRATEGIES],
            "training":total.tolist(),"folds":folds}


def grade(root,cfg,draw,method,item,replay):
    seed=item["seed"]
    path=artifact(root,seed)
    assert sha(path)==item["file"]
    raw=load_gzip(path)
    assert set(raw)==set(method["arms"])
    world,truth,bad=binding(draw,seed)
    result={}
    for arm,state in raw.items():
        if replay:
            assert canonical(trace(cfg,draw,seed,arm))==canonical(state),arm
        if arm not in (*NEW,SHADOW,SMOOTHER,PREVIOUS_WRITE):
            result[arm]=grades(state,cfg,world,truth,bad,draw,seed,arm)
            continue
        hits,marks=tally(state["rows"],world,truth,bad)
        assert hits["paid"]==40 and marks==state["milestones"]
        bank={}
        grade_bank(state,world,PARENT,bank,(0,HORIZON))
        received=assess_bank(state,bank,draw,seed,world,truth)
        assert received["writes"]==80
        if arm==PREVIOUS_WRITE:
            from scripts import verify_autonomy_hard_count_direction as hard
            from scripts.score_autonomy_hard_count_direction import with_empty_pool
            hard.contract_matrix=with_empty_pool
            action=check_prefix(state,world,seed,draw,arm,cfg)
        elif arm==SMOOTHER:
            action=check_direction(state,world,cfg,arm)
        else:
            action=check_arm(state,world,draw,seed,truth,bad,arm,cfg)
        result[arm]=received|{"tally":hits,"milestone":marks,"probed":action,
                              "late":sum(p[1]==p[2] for p in state["rows"] if p[0]%PERIOD>=CLOCK[1])}
    print("Verified proof-probe",method["stage"],seed,flush=True)
    return {"seed":seed,"error_count":len(bad),"cohort":method["stage"],"arms":result}


def gate(scored,samples):
    current=scored["arms"][PRIMARY]
    best=scored["arms"][scored["best"]]
    known=current["strongest_fees"]
    central=scored["first_joint"]
    passes=(central["effect_pp"]>=1. and central["interval_95_pp"][0]>0. and known["common"]>0
            and known["feedback"][0]<=known["feedback"][1] and current["censored_fees"]<=best["censored_fees"]
            and current["old_effect"]["effect_pp"]>=-3. and current["erasure"]["effect_pp"]>0.)
    control={}
    for arm in NEW:
        raw=[h["arms"][arm]["probed"] for h in samples]
        control[arm]={"actions":np.asarray([s["actions"] for s in raw]).sum(axis=0).tolist(),
                      "working_bytes":max(s["working_bytes"] for s in raw)}
    by=defaultdict(lambda:[0,0,0])
    for h in samples:
        ref,alt=(h["arms"][k] for k in (TARGETED,PRIMARY))
        for key,x,y in zip(ref["keys"][:-1],ref["probes"][:-1],alt["probes"][:-1],strict=True):
            row=by[key.rsplit(":",1)[0]]
            row[0]+=x
            row[1]+=y
            row[2]+=AUDIT_SIZE
    return {"input":scored["input"],"cuda_entry":bool(passes),"policies":control,"families":dict(by)}


def audit(args):
    method,draw,cfg=inputs(args)
    root=args.root
    cap=read(root/"capture.json")
    tag=sha(root/"input.json")
    assert cap["input"]==tag and [s["seed"] for s in cap["histories"]]==draw["seeds"]
    n=len(draw["seeds"])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records=list(pool.map(grade,[root]*n,[cfg]*n,[draw]*n,[method]*n,cap["histories"],[not args.recorded_only]*n))
    args.out.mkdir(parents=True,exist_ok=True)
    if method["stage"]=="development":
        fit=learn(records)
        durable(args.out/"development.json", {"input":tag,"fit":fit,"histories":records})
        durable(args.out/"fit.json",fit)
        durable(args.out/"verified-fit.json",{"input":tag,"capture":sha(root/"capture.json"),"fit":sha(args.out/"fit.json")})
    else:
        out=args.out/"program.json"
        report(root,method,records,out,arms=method["arms"],primary=PRIMARY,reference=TARGETED)
        durable(args.out/"mechanism.json",gate(read(out),records))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--recorded-only",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    audit(p.parse_args())
