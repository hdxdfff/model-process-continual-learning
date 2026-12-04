"""Regrade the frozen causal development, independent streams and private banks."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import ARMS, OFFSETS, PRIMARY, REFERENCE, TARGETED, choices_for, contest, proof_pick
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.autonomy_second_proof_readout import MODES, advance, answer, decoder_weights, observed
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_early_contest import (
    CAP, MID, PROOF_PERIODS, STEPS, TAPES, anchor, arguments, binding, end_of_window,
    fit_saved, inputs, physical_part, scope, simulate, trace,
)
from scripts.run_autonomy_early_evidence_transfer import LATE
from scripts.run_autonomy_late_numeric_long import check_physical
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_conditional_margin_projection import check_device as earlier_device, check_main
from scripts.verify_autonomy_early_evidence_transfer import measure as earlier_grade
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_late_conditional_receipts import check_choice
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import checked_map, grade_bank
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def check_trace(raw, world, cfg, seed, arm):
    rows=raw["rows"]
    opinions,settled,plans,late,early,choices=(
        checked_map(raw[k]) for k in ("opinions","settled","plans","answer_values","contests","contest_proofs")
    )
    allowed=[set() for _ in range(6)]
    actions=np.zeros((len(OFFSETS),5),dtype=int)
    changed=0
    previous=set()
    for clock,row in enumerate(rows):
        era,tick=divmod(clock,PERIOD)
        card=world["tasks"][clock]
        if tick==0:
            mode,odds,past=0,0.,0
            group=scope(card).rsplit(":",1)[0]
            recurring=group in previous
            previous.add(group)
        receipt=opinions.get(clock-DELAY)
        if receipt is not None and (clock-DELAY)//PERIOD==era:
            origin=rows[clock-DELAY]
            likelihood=observed(receipt["laws"],origin[1],receipt["error"],row[3])
            delivered=advance(odds,likelihood)
            assert settled[clock]=={"clock":clock,"source":clock-DELAY,"submitted":receipt["submitted"],
                                    "bit":row[3],"likelihood":likelihood.round(12).tolist(),
                                    "prior":odds,"later":delivered}
            odds=delivered
            allowed[1].add(clock)
        if tick>=DELAY and world["tasks"][clock-DELAY]["date"]==era:
            former=example(world["tasks"][clock-DELAY])
            match=(former[4]==rows[clock-DELAY][1])==row[3]
            past+=int(match.any() and not match.all())
        if tick==CLOCK[0]:
            p=choices[clock]
            assert p["verdict"]==row[5] and p["choice"]==row[4] and 0<=p["base"]<4
            assert np.asarray(p["values"]).shape==(4,3) and np.isfinite(p["values"]).all()
            assert len(set(p["pair"]))==2 and all(0<=i<6 for i in p["pair"])
            selected=proof_pick(p["values"],p["base"]) if arm in (PRIMARY,TARGETED) else p["base"]
            assert selected==p["choice"]
            changed+=int(selected!=p["base"])
            allowed[5].add(clock)
        if tick==CLOCK[1]:
            p=plans[clock]
            assert p["selected"]==p["base"]==row[4] and p["label"]==row[5] and p["decoder"]==2
            assert p["prior"]==p["design"]["odds"]==odds
            odds=advance(odds,observed(p["design"]["law"][p["selected"]],row[5],p["design"]["error"]))
            assert p["later"]==odds
            mode=p["decoder"]
            allowed[2].add(clock)
        if tick<CLOCK[0] or card["date"]!=era:
            continue
        p=opinions[clock]
        allowed[0].add(clock)
        assert p["readout"]==mode and p["odds"]==odds and p["scope"]==scope(card)
        assert p["live_weight"]==round(float(decoder_weights(odds)[mode]),12)
        candidates=[answer(np.asarray(p["laws"]),i,odds) for i in range(len(MODES))]
        assert candidates==p["candidates"] and (p["bank"],row[-1])==(candidates[0],candidates[1])
        label=candidates[mode]
        route=("parameters","numeric-active","mixed-active","mixed-active")[mode]
        if tick in OFFSETS:
            c=early[clock]
            assert c["law"][:2]==np.asarray(p["laws"]).round(11).tolist() and c["recurring"] is recurring and c["error"]==p["error"]
            assert c["receipt_count"]==past
            assert all(abs(sum(v)-1.)<7e-10 and min(v)>=0. for v in c["law"])
            assert c["first"]==era*PERIOD+(2 if tick<6 else 6)
            f=contest(clock,label,c["law"],p["error"],past,recurring)
            assert c==f|{k:c[k] for k in ("chosen","first","receipt_count","recurring")}
            selected=choices_for(arm,f,cfg.get("contest_fit"),seed)
            assert c["chosen"]==selected
            alt=c["pair"][selected]
            actions[OFFSETS.index(tick)]+=[1,int(bool(c["features"])),selected,int(alt==row[2]),int(label==row[2])]
            allowed[4].add(clock)
            if selected:
                label,route=alt,"mixed-active"
        if tick>=CLOCK[1]:
            q=late[clock]
            check_choice(q,p,world,label,LATE,seed,cfg.get("late_fit"))
            label=q["chosen"]
            allowed[3].add(clock)
        assert row[1]==p["submitted"]==label and row[7]==route
    assert allowed==list(map(set,(opinions,settled,plans,late,early,choices)))
    return {"replies":actions.tolist(),"targeted_first":changed}


def branch_grade(stock, world, truth, faults, draw, seed, clock, branch):
    end=end_of_window(clock)
    start=clock//PERIOD*PERIOD
    rows=stock[:clock]+branch["rows"]
    assert len(rows)==end
    mark=[]
    for t in range(start,end):
        q=rows[t]
        assert q[0]==t and q[2]==independent_answer(world["tasks"][t],truth)
        if t%PERIOD==0:
            total,current=0,None
        former=t-DELAY
        expect=None if former<0 else (rows[former][1]==rows[former][2])^(former in faults)
        assert q[3] is expect
        bought=t%PERIOD in CLOCK
        if bought:
            assert q[5]==independent_answer(world["offer"][str(t)][q[4]],truth)
        else:
            assert q[4] is q[5] is None
        total+=int(expect is not None)+int(bought)
        if current is None and q[6]>=TARGET:
            current=[t,total]
        if t%PERIOD==PERIOD-1:
            assert total==CAP-(DELAY if t<PERIOD else 0)
            mark.append(current)
    assert mark==branch["marks"]
    points,mass=map(np.asarray,branch["head"])
    assert points.shape==(24,7) and mass.shape==(24,) and (mass>0).all()
    assert assess(world["panel"][start//PERIOD],points,mass,truth)==rows[start+PERIOD-1][6]
    board=witness(draw,seed,start//PERIOD,world["tasks"][start])
    score=[sum(row[1]==row[2] for row in rows[clock:]),
           sum(m[1] if m is not None else CAP for m in mark),assess(board,points,mass,truth)]
    assert score==branch["value"]
    return score


def branch_audit(raw, world, truth, faults, draw, seed):
    stock=raw["rows"]
    decisions,proofs=checked_map(raw["contests"]),checked_map(raw["contest_proofs"])
    chosen=[anchor(seed,era) for era in range(EPOCHS)]
    assert [r["info"]["clock"] for r in raw["matches"]]==[t for t in chosen if decisions[t]["features"]]
    assert [r["info"]["clock"] for r in raw["menus"]]==[e*PERIOD+CLOCK[0] for e in PROOF_PERIODS]
    totals=np.zeros((len(OFFSETS),10),dtype=int)
    menu=np.zeros(8,dtype=int)
    terminal=raw["terminal"]

    def factual(t):
        era=t//PERIOD
        end=end_of_window(t)
        card=world["tasks"][era*PERIOD]
        key=scope(card)
        board=witness(draw,seed,era,card)
        mark=raw["milestones"][era:end//PERIOD]
        return [sum(r[1]==r[2] for r in stock[t:end]),sum(m[1] if m is not None else CAP for m in mark),
                assess(board,np.asarray(terminal["simulated_output"][key]),np.asarray(terminal["published_mass"][key]),truth)]

    for r in raw["matches"]:
        t=r["info"]["clock"]
        d=decisions[t]
        leaf=r["alternative"]
        assert {k:v for k,v in d.items() if k!="chosen"}==r["info"]
        assert leaf["reply"]==d|{"chosen":1}
        assert leaf["rows"][0][1]==d["pair"][1] and stock[t][1]==d["pair"][0]
        assert leaf["rows"][0][3:6]==stock[t][3:6]
        receipt=[stock[t+DELAY][3],leaf["rows"][DELAY][3]]
        assert receipt==r["bits"]
        target=stock[t][2]
        assert (receipt[0]!=receipt[1])==(target in d["pair"])
        assert all(x is ((target==y)^(t in faults)) for x,y in zip(receipt,d["pair"],strict=True))
        values=[factual(t),branch_grade(stock,world,truth,faults,draw,seed,t,leaf)]
        assert values==r["values"]
        diff=np.asarray(values[1])-values[0]
        immediate=int(leaf["rows"][0][1]==target)-int(stock[t][1]==target)
        future=sum((x[1]==x[2])-(y[1]==y[2])
                   for x,y in zip(leaf["rows"][DELAY:],stock[t+DELAY:end_of_window(t)],strict=True))
        totals[OFFSETS.index(t%PERIOD)]+=[1,int(receipt[0]!=receipt[1]),int(t in faults),immediate,future,*diff,
                                        int(target==d["pair"][0]),int(target==d["pair"][1])]
    for r in raw["menus"]:
        p=r["info"]
        t=p["clock"]
        origin=factual(t)
        assert p==proofs[t] and origin==r["reference"]
        assert set(r["alternatives"])=={str(i) for i in range(4) if i!=p["base"]}
        values={p["base"]:origin}
        for name,leaf in r["alternatives"].items():
            k=int(name)
            assert leaf["proof"]==p|{"choice":k,"verdict":leaf["rows"][0][5]}
            assert leaf["rows"][0][4]==k
            values[k]=branch_grade(stock,world,truth,faults,draw,seed,t,leaf)
        move=proof_pick(p["values"],p["base"])
        menu+=[1,int(move!=p["base"]),*list(np.asarray(values[move])-origin),
               max(x[0] for x in values.values())-origin[0],origin[1]-min(x[1] for x in values.values()),
               int(values[move][0]>origin[0])]
    return {"replies":totals.tolist(),"proofs":menu.tolist()}


def grades(raw,cfg,world,truth,faults,draw,seed,arm,bank=None):
    if arm not in ARMS:
        previous_projection=arm in ("margin-learned","conditional-margin")
        result=earlier_grade(raw,cfg,world,truth,faults,draw,seed,LATE if previous_projection else arm,bank)
        if previous_projection:
            result["projection"]=check_main(raw,world,seed,arm,cfg,bank is not None)
        return result
    result,attained=tally(raw["rows"],world,truth,faults)
    assert attained==raw["milestones"]
    device=bank is not None
    if not device:
        bank={}
        grade_bank(raw,world,PARENT,bank,(0,STEPS))
    body=assess_bank(raw,bank,draw,seed,world,truth)
    assert body["writes"]==EPOCHS*len(SCHEDULE)
    policy=check_trace(raw,world,cfg,seed,arm)
    return body|{"tally":result,"milestone":attained,"policy":policy,
                 "late":sum(r[1]==r[2] for r in raw["rows"] if r[0]%PERIOD>=CLOCK[1]),
                 "projection":check_main(raw,world,seed,"reference",cfg,device)}


def check_device(root,cfg,draw,seed,arm,world,listing,replay):
    if arm not in ARMS:
        return earlier_device(root,cfg,draw,seed,arm,world,listing,replay)
    key=f"{seed}-{arm}"

    def loaded(phase):
        path=root/f"{key}-{phase}.json.gz"
        assert sha(path)==listing[path.name]
        return load_gzip(path)

    first,last,cold=map(loaded,(0,1,"readback"))
    terminal=last["state"]
    raw={k:first[k]+last[k] for k in TAPES}|{
        "mid":stamp(first["state"]),"terminal":terminal,"milestones":terminal["milestones"],
        "closed":[terminal["released"][str(i)] for i in range(EPOCHS)],
    }
    bank,bills,calls={},[],0
    for i,part in enumerate((first,last)):
        check_tensor_checkpoint(root,part)
        if replay:
            tape=Trace(part)
            actual=physical_part(cfg,draw,seed,arm,i,tape,first if i else None)
            assert canonical(part)==canonical(actual)
            tape.complete()
        work=Trace(part)
        if i:
            assert work.use("restore",name=f"{key}-{MID}")==first["state"]["slots"]
            assert work.use("audit")==first["audit"]
        else:
            assert work.use("reset") is True
        cell={k:part[k] for k in ("events","opinions","receipts","first_writes","rpcs")}|{"rows":raw["rows"]}
        _,used=grade_bank(cell,world,PARENT,bank,(i*MID,(i+1)*MID),work)
        calls+=used
        check=work.use("audit")
        st=part["state"]
        assert check==part["audit"]
        check_physical({"slots":st["slots"],"published_hashes":st["published_hashes"],
                        "mass_hashes":{k:stamp(x) for k,x in st["published_mass"].items()}},check)
        assert work.use("save",name=f"{key}-{(i+1)*MID}")==part["weights"]
        work.complete()
        bills.append((work.bill,work.peak))
    count,bill,peak=check_readback(cold,last,draw,seed,arm,world)
    bills.append((bill,peak))
    total=np.asarray([x for x,_ in bills]).sum(axis=0)
    assert total[2]==EPOCHS*len(SCHEDULE) and total[7]==len(raw["receipts"]) and total[6]==calls+count
    return raw,bank,last,{"bill":total.tolist(),"cold":count,"peak":max(p for _,p in bills)}


def graded_history(root,cfg,draw,method,captured,listing,replay):
    seed=captured["seed"]
    world,truth,faults=binding(draw,seed)
    stage=method["stage"]
    prefix="branch" if stage=="development" else "run"
    path=root/f"{prefix}-{seed}.json.gz"
    assert sha(path)==captured["file"]
    raw=load_gzip(path)
    result={"seed":seed,"cohort":stage,"error_count":len(faults)}
    if stage=="development":
        if replay:
            assert canonical(raw)==canonical(simulate(cfg,draw,seed,REFERENCE,True))
        result["arms"]={REFERENCE:grades(raw,cfg,world,truth,faults,draw,seed,REFERENCE)}
        result["matched"]=branch_audit(raw,world,truth,faults,draw,seed)
    else:
        found={arm:(cell,None,{}) for arm,cell in raw.items()}
        for arm in method["physical_arms"]:
            cell,bank,terminal,work=check_device(root,cfg,draw,seed,arm,world,listing,replay)
            found[arm]=cell,bank,{"physical":work}
            if arm==PRIMARY:
                path=root/f"{seed}-pressure.json.gz"
                assert sha(path)==listing[path.name]
                result["pressure"]=pressure_grade(draw,seed,load_gzip(path),terminal)
        scores={}
        for arm,(cell,bank,extra) in found.items():
            if replay and bank is None:
                assert canonical(cell)==canonical(trace(cfg,draw,seed,arm))
            scores[arm]=grades(cell,cfg,world,truth,faults,draw,seed,arm,bank)|extra
        assert set(scores)==set(method["arms"])
        result["arms"]=scores
    print("Verified early contest",stage,seed,flush=True)
    return result


def mechanism(histories,method,result,tag):
    main=result["arms"][PRIMARY]
    strongest=result["arms"][result["best"]]
    comparison=result["first_joint"]
    cost=main["strongest_fees"]
    entry=bool(comparison["effect_pp"]>=1. and comparison["interval_95_pp"][0]>0
               and cost["common"] and cost["feedback"][0]<=cost["feedback"][1]
               and main["censored_fees"]<=strongest["censored_fees"]
               and main["erasure"]["effect_pp"]>0 and main["old_effect"]["effect_pp"]>=-3.)
    history=defaultdict(lambda:[0,0,0])
    for row in histories:
        a,b=(row["arms"][arm] for arm in (REFERENCE,PRIMARY))
        for scope0,x,y in zip(a["keys"][:-1],a["probes"][:-1],b["probes"][:-1],strict=True):
            part=history[scope0.rsplit(":",1)[0]]
            part[0]+=x
            part[1]+=y
            part[2]+=AUDIT_SIZE
    policy={}
    for arm in method["arms"]:
        if arm in ARMS:
            records=[r["arms"][arm]["policy"] for r in histories]
            policy[arm]={"targeted_first":sum(x["targeted_first"] for x in records),
                         "replies":np.asarray([x["replies"] for x in records]).sum(axis=0).tolist()}
    summary={"input":tag,"cuda_entry":entry,"families":dict(history),"policies":policy}
    if method["stage"]=="cuda":
        summary["pressure"]=[r["pressure"] for r in histories]
    return summary


def audit(args):
    method,draw,cfg=inputs(args.root,args)
    source=read(args.root/"capture.json")
    entries=source["history"]
    tag=sha(args.root/"input.json")
    assert source["input"]==tag and [q["seed"] for q in entries]==draw["seeds"]
    n=len(entries)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows=list(pool.map(graded_history,[args.root]*n,[cfg]*n,[draw]*n,[method]*n,entries,
                           [source["device"]]*n,[not args.recorded_only]*n))
    if method["stage"]=="development":
        fit=fit_saved(args.root,draw)
        assert fit==read(args.root/"fit.json")
        counts={k:np.asarray([r["matched"][k] for r in rows]).sum(axis=0).tolist()
                for k in ("replies","proofs")}
        durable(args.out,{"input":tag,"groups":counts,"fit":fit,"histories":rows})
        if args.seal_fit:
            durable(args.root/"fit-verified.json",{"input":tag,"capture":sha(args.root/"capture.json"),
                                                   "fit":sha(args.root/"fit.json")})
    else:
        report(args.root,method,rows,args.out,tuple(method["arms"]),PRIMARY,REFERENCE)
        assert args.mechanism is not None
        durable(args.mechanism,mechanism(rows,method,read(args.out),tag))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mechanism",type=Path)
    p.add_argument("--recorded-only",action="store_true")
    p.add_argument("--seal-fit",action="store_true")
    audit(p.parse_args())
