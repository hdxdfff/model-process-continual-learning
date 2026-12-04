"""Audit the sealed shared-axis policy against the public event sequence."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, canonical, decode
from scripts.autonomy_direction_credit import MIX_BANK
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_hard_count_direction import ALPHABET, finite_pattern, from_table, lawful_groups
from scripts.autonomy_prepulse_direction import coverage, encode
from scripts.autonomy_shared_axis_products import OFFSETS, atom_bank
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_direction_credit import EQUAL, FULL as OLD_FULL, NEW as OLD_AXES, SINGLE
from scripts.run_autonomy_opening_reissue_prior import PARENT, binding
from scripts.run_autonomy_shared_axis_products import (
    ACTIVE, BUY, BUY_MARGIN, FLAT, FULL, GRAPH, KEEP, NEW, OPTIONS, PRIMARY, RANDOM, REFITS,
    REPLY_MIX, RULE, STEPS, WRITE, arguments, artifact, board, inputs, trace,
)
from scripts.score_autonomy_direction_credit import compared_preferences, compared_update
from scripts import verify_autonomy_direction_credit as old
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS, tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import grade_bank
from scripts.verify_autonomy_verified_value_replay import read, sha


def receive(journal,rows,world,t):
    k=t-DELAY
    if k>=0 and world["tasks"][k]["date"]>=0:
        assert type(rows[t][3]) is bool
        journal.extend(encode(world["tasks"][k],rows[k][1],int(rows[t][3])))


def purchase(journal,rows,world,t):
    row=rows[t]
    journal.extend(encode(world["offer"][str(t)][row[4]],row[5],2))


def released_prefix(raw, world):
    journal=bytearray()
    parts=[]
    rows=raw["rows"]
    for t in range(len(rows)):
        if t%PERIOD==0:
            parts.append(bytes(journal))
        receive(journal,rows,world,t)
        if t%PERIOD in CLOCK:
            purchase(journal,rows,world,t)
    assert bytes(journal).hex()==raw["terminal"]["shared_ledger"]
    pending={str(t+DELAY):encode(world["tasks"][t],rows[t][1],0).hex()
             for t in range(STEPS-DELAY,STEPS) if world["tasks"][t]["date"]>=0}
    assert pending==raw["terminal"]["shared_queue"]
    return parts


def rates(points, raw, n):
    fields,ids,ok,cert=lawful_groups(raw,n+1)[-1]
    predictions=(10*np.einsum("...d,nrd->...nr",points,fields)-ids).argmax(axis=-1)
    labels=ok[np.arange(len(fields)),predictions]
    miss=(~labels[...,~cert]).sum(axis=-1)
    observed=finite_pattern(int((~cert).sum()))
    return labels[...,cert].all(axis=-1) * (miss<len(observed)) * observed[miss.clip(max=len(observed)-1)] * OFFSETS


def encoded(points, fields, ids, codes):
    winner=(10*np.einsum("...d,nrd->...nr",points,fields)-ids).argmax(axis=-1)
    return codes[np.arange(len(fields)),winner]


def offers(points,weight,card,menu):
    probes=board()
    heard=[from_table(v["table"]) for v in (card,*menu)]
    arrays=[np.concatenate((np.stack([getattr(x,k) for x in heard]),probe))
            for k,probe in zip(("fields","ids","codes"),probes,strict=True)]
    codes=encoded(points,*arrays).reshape(-1,len(arrays[0]))
    law=[]
    for j in range(4):
        output=np.zeros((9,6,6))
        for i,q in enumerate((0,*range(5,codes.shape[1]))):
            np.add.at(output[i],(codes[:,j+1],codes[:,q]),weight.ravel())
        law.append(output)
    return np.asarray(law).round(12)


def known_mode(arm,group,seed,t,policy):
    if arm==PRIMARY:
        return policy[group]
    if arm==RANDOM:
        return Random(f"shared-axis-product-random-v1:{seed}:{t}").choice(OPTIONS)
    if arm==RULE:
        return FULL if group==3 else GRAPH
    return arm


def validate_case(anthem,world,prior,era):
    t=era*PERIOD
    assert anthem["clock"]==t and anthem["ledger"]==sha256(prior).hexdigest() and anthem["records"]*40==len(prior)
    assert (anthem["fit_loss"] is not None)==(era in REFITS)
    assert 0<anthem["tested"]<=73 if era in REFITS else anthem["tested"]==0
    key=decode(world["tasks"][t]["selectors"])
    assert anthem["key"]==list(key)
    keys=[decode(world["tasks"][p*PERIOD]["selectors"]) for p in range(era)]
    assert key not in keys
    _,connected=coverage(keys,key)
    quality=anthem["quality"]
    context=2*int(connected)+int(quality[0]-quality[3]>=2.)
    assert sorted(quality,reverse=True)==quality and context==anthem["context"]
    axes=np.asarray(anthem["axes"])
    use=anthem["selected"]
    assert axes.ndim==3 and axes.shape[1:]==(3,7) and len(axes)<=8 and np.isin(axes,ALPHABET).all()
    assert len(use)==len(set(use))==4 and all(i in range(len(axes)) for i in use)
    assert set(anthem["prior"])=={FLAT,GRAPH}
    for p in anthem["prior"].values():
        assert len(p)==4*216 and min(p)>=0 and abs(sum(p)-1)<6.e-10
    return np.concatenate([atom_bank(axes[k]) for k in use]),context


def verify_period(rows,world,prior,case,points,mode,events):
    era=case["clock"]//PERIOD
    t0=case["clock"]
    votes,proofs,writes,axis_votes,axis_proofs = (old.by_time(seq) for seq in events)
    journal=bytearray(prior)
    tuning=np.asarray(case["prior"][FLAT if mode==FLAT else GRAPH])[:,None]
    effects=np.zeros(8,dtype=int)

    def posterior():
        weight=rates(points,journal,era)*tuning
        return None if weight.sum()<=0 else weight/weight.sum()

    for t in range(t0,t0+PERIOD):
        receive(journal,rows,world,t)
        row,card=rows[t],world["tasks"][t]
        w=posterior()
        if t%PERIOD in CLOCK:
            a=axis_proofs[t]
            p=proofs.pop(t)
            assert p["mode"]==mode and p["base"]==a["base"]
            base=p["base"]
            lane=a["lanes"][0]
            support=w is not None and lane["law"] is not None
            assert p["has_joint"]==support
            expected=[]
            if support:
                joint=offers(points,w,card,world["offer"][str(t)])
                np.testing.assert_allclose(p["new_joint"],joint,atol=2.e-12,rtol=0.)
                law=.55*np.asarray(p["new_joint"])+.45*np.asarray(lane["joint"])
                expected=old.estimate_menu(law)
                np.testing.assert_allclose(expected,p["scores"],atol=1.1e-10,rtol=0.)
                best=int(expected.argmax())
                if mode in (BUY,FULL) and p["scores"][best]-p["scores"][base]>BUY_MARGIN:
                    base=best
            else:
                assert not p["new_joint"] and not p["scores"]
            assert base==row[4]==p["choice"]
            effects[int(t%PERIOD==CLOCK[1])]+=int(p["choice"]!=p["base"])
            purchase(journal,rows,world,t)
            w=posterior()
        if t%PERIOD==17:
            item=writes.pop(t)
            assert item["basis_mode"]==mode and item["basis_used"]==item["used"]
            law=None
            if w is not None:
                pub=encoded(points,*board()).reshape(-1,8)
                target=np.asarray([np.bincount(q,weights=w.ravel(),minlength=6) for q in pub.T])
                np.testing.assert_allclose(target,item["basis_target"],atol=2.e-12,rtol=0.)
                law=np.vstack((np.zeros(6),np.asarray(item["basis_target"])))
            else:
                assert item["basis_target"]==[]
            item=item|{"error":item["basis_error"],"candidate":item["basis_candidate"]}
            effects[3]+=old.check_write(item,law,row,OLD_FULL if mode in (WRITE,FULL) else EQUAL)
        if card["date"]!=era:
            assert t not in votes
            continue
        p=votes.pop(t)
        a=axis_votes[t]
        assert p["mode"]==mode and p["base"]==a["label"]
        head=np.asarray(a["head"])
        lane=a["lanes"][0]["law"]
        former=head if lane is None else MIX_BANK*head+(1.-MIX_BANK)*np.asarray(lane[0])
        np.testing.assert_allclose(former,p["former"],atol=7.e-13,rtol=0.)
        expected_answer = p["base"]
        if w is None:
            assert p["alternate"] is None
        else:
            task=from_table(card["table"])
            pred=encoded(points,task.fields[None],task.ids[None],task.codes[None])[...,0]
            ratio=np.bincount(pred.ravel(),weights=w.ravel(),minlength=6)
            np.testing.assert_allclose(ratio,p["alternate"],atol=2.e-12,rtol=0.)
            if mode!=KEEP:
                mix=REPLY_MIX[int(t%PERIOD>=CLOCK[1])]
                expected_answer=int(np.round((1.-mix)*former+mix*np.asarray(p["alternate"]),11).argmax())
        assert expected_answer==p["label"]==row[1]
        effects[2]+=int(p["label"]!=p["base"])
        effects[4]+=int(w is not None)
        phase=int(t%PERIOD>=CLOCK[0])+int(t%PERIOD>=CLOCK[1])
        effects[5+phase]+=int(p["label"]==row[2])-int(p["base"]==row[2])
    assert not any((votes,proofs,writes))
    return effects


def checks(raw,cfg,draw,seed,arm,world,truth,faults,development):
    rows=raw["rows"]
    totals,marks=tally(rows,world,truth,faults)
    assert marks==raw["milestones"] and totals["paid"]==40
    slot={}
    grade_bank(raw,world,PARENT,slot,(0,STEPS))
    bank=assess_bank(raw,slot,draw,seed,world,truth)
    assert bank["writes"]==80
    history=released_prefix(raw,world)
    assert 0<raw["terminal"]["shared_peak"]<=32768
    cases=old.by_time(raw["basis_cases"])
    assert set(cases)=={e*PERIOD for e in ACTIVE}
    options=old.by_time(raw["matched"])
    assert set(options)==(set(cases) if development else set())
    arms=cfg.get("shared_products_fit",{}).get("policy",())
    cost=np.zeros((4,len(OPTIONS),5),dtype=int)
    counts=np.zeros(4,dtype=int)
    actions=np.zeros(8,dtype=int)
    decision=np.zeros(len(OPTIONS),dtype=int)
    batches=(raw["basis_votes"],raw["basis_purchases"],raw["line_writes"],raw["axis_votes"],raw["axis_proofs"])

    def within(events,t):
        return tuple([x for x in s if t<=x["clock"]<t+PERIOD] for s in events)

    for t,case in sorted(cases.items()):
        era=t//PERIOD
        points,context=validate_case(case,world,history[era],era)
        action=known_mode(arm,context,seed,t,arms)
        decision[OPTIONS.index(action)]+=1
        actions += verify_period(rows,world,history[era],case,points,action,within(batches,t))
        if not development:
            continue
        matched=options[t]
        assert matched["context"]==context and set(matched["branches"])==set(OPTIONS)
        counts[context]+=1
        reference=matched["branches"][KEEP]
        assert reference["rows"]==rows[t:t+PERIOD]
        shot=witness(draw,seed,era,world["tasks"][t])
        result=[]
        for mode in OPTIONS:
            branch=matched["branches"][mode]
            events=(branch["votes"],branch["proofs"],[branch["write"]],branch["base_votes"],branch["base_plans"])
            answer=rows[:t]+branch["rows"]
            score=old.world_path(branch,rows,world,truth,faults,era,shot)
            verify_period(answer,world,history[era],case,points,mode,events)
            result.append(score)
        cost[context]+=np.asarray(result)-np.asarray(result[0])
    for event in raw["line_writes"]:
        if not event.get("basis_used"):
            continue
        same=[x for x in raw["events"] if x["clock"]==event["clock"] and "write" in x]
        assert len(same)==1 and same[0]["start_mass"]==same[0]["initial_mass"]==event["mass"]
    return bank|{"tally":totals,"milestone":marks,"late":sum(q[1]==q[2] for q in rows if q[0]%PERIOD>=CLOCK[1]),
                 "profile":actions.tolist(),"decision":decision.tolist(),"changes":cost.tolist(),"contexts":counts.tolist(),
                 "charge":raw["terminal"]["shared_evaluations"], "private":raw["terminal"]["shared_peak"]}


def score_existing(raw,cfg,draw,seed,arm,world,truth,bad):
    if arm in OLD_AXES:
        old.preferences=compared_preferences
        old.update=compared_update
        return old.grade_bank_and_policy(raw,cfg,draw,seed,arm,world,truth,bad)
    return old.grade_old(raw,cfg,draw,seed,arm,world,truth,bad)


def fit(rows):
    data=np.asarray([r["arms"][KEEP]["changes"] for r in rows])
    number=np.asarray([r["arms"][KEEP]["contexts"] for r in rows])
    cohort=np.arange(len(rows))//3
    grid=np.asarray(list(product(range(len(OPTIONS)),repeat=4)))
    groups=np.arange(4)

    def choose(histories):
        summary=data[histories].sum(axis=0)[groups,grid].sum(axis=1)
        supported=number[histories].sum(axis=0)>0
        window=int(number[histories].sum())
        suitable=np.flatnonzero((summary[:,1]<=0)&(summary[:,2]<=0)&(summary[:,3]>=-.03*AUDIT_SIZE*window))
        available=[p for p in suitable if not np.any((grid[p]!=0)&~supported)]
        rank=lambda p:(summary[p,0],-summary[p,1],-summary[p,2],summary[p,3],-int(np.count_nonzero(grid[p])),-int(p))
        best=max(available,key=rank)
        return grid[best],summary[best].tolist()

    chosen,train=choose(np.arange(len(rows)))
    folds=[]
    for marker in sorted(set(cohort)):
        pick,_=choose(cohort!=marker)
        folds.append({"policy":[OPTIONS[i] for i in pick],
                      "delta":data[cohort==marker].sum(axis=0)[groups,pick].sum(axis=0).tolist()})
    return {"policy":[OPTIONS[i] for i in chosen],"training":train,"folds":folds,
            "contexts":number.sum(axis=0).tolist(),"methods":list(OPTIONS),
            "matrix":data.sum(axis=0).tolist()}


def grade(root,cfg,draw,method,item,replay):
    seed=item["seed"]
    path=artifact(root,seed)
    assert sha(path)==item["file"]
    data=load_gzip(path)
    assert set(data)==set(method["arms"])
    world,truth,bad=binding(draw,seed)
    results={}
    development=method["stage"]=="development"
    for arm,raw in data.items():
        if replay:
            assert canonical(trace(cfg,draw,seed,arm,development))==canonical(raw),arm
        results[arm]=checks(raw,cfg,draw,seed,arm,world,truth,bad,development) if arm in NEW else score_existing(
            raw,cfg,draw,seed,arm,world,truth,bad)
    print("Verified shared-axis products",method["stage"],seed,flush=True)
    return {"seed":seed,"error_count":len(bad),"cohort":method["stage"],"arms":results}


def judge(summary,records):
    target=summary["arms"][PRIMARY]
    compare=summary["arms"][summary["best"]]
    eff=summary["first_joint"]
    q=target["strongest_fees"]
    entry=(eff["effect_pp"]>=1. and eff["interval_95_pp"][0]>0. and q["common"]>0
            and q["feedback"][0]<=q["feedback"][1] and target["censored_fees"]<=compare["censored_fees"]
            and target["erasure"]["effect_pp"]>0. and target["old_effect"]["effect_pp"]>=-3.)
    policy={}
    for arm in NEW:
        pol=[r["arms"][arm] for r in records]
        policy[arm]={key:np.asarray([x[key] for x in pol]).sum(axis=0).tolist()
                     for key in ("profile","decision","charge")}
        policy[arm]["private_max"]=max(x["private"] for x in pol)
    family=defaultdict(lambda:[0,0,0])
    for r in records:
        base,learn=(r["arms"][k] for k in (SINGLE,PRIMARY))
        for key,x,y in zip(base["keys"][:-1],base["probes"][:-1],learn["probes"][:-1],strict=True):
            value=family[key.rsplit(":",1)[0]]
            value[0]+=x
            value[1]+=y
            value[2]+=AUDIT_SIZE
    return {"input":summary["input"],"cuda_entry":bool(entry),"policy":policy,"families":dict(family)}


def audit(args):
    method,draw,cfg=inputs(args)
    root=args.root
    tag=sha(root/"input.json")
    item=read(root/"capture.json")
    assert item["input"]==tag and [x["seed"] for x in item["histories"]]==draw["seeds"]
    n=len(item["histories"])
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows=list(pool.map(grade,[root]*n,[cfg]*n,[draw]*n,[method]*n,item["histories"],[not args.recorded_only]*n))
    args.out.mkdir(exist_ok=True,parents=True)
    if method["stage"]=="development":
        values=fit(rows)
        durable(args.out/"fit.json",values)
        durable(args.out/"development.json",{"input":tag,"fit":values,"histories":rows})
        durable(args.out/"verified-fit.json",{"input":tag,"capture":sha(root/"capture.json"),
                                               "fit":sha(args.out/"fit.json")})
    else:
        fname=args.out/"program.json"
        report(root,method,rows,fname,arms=method["arms"],primary=PRIMARY,reference=SINGLE)
        durable(args.out/"mechanism.json",judge(read(fname),rows))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--recorded-only",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    audit(parser.parse_args())
