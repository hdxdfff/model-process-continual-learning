"""Rebuild lawful scalar and relation replies without reading the selecting controller."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import permutations, product
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_affine_receipt_graph import FORMS, LABELS
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, LOOKUP, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.study_autonomy_affine_temporal_messages import combine
from scripts.study_autonomy_affine_temporal_survival import survival
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_lookahead_studies import compare
from scripts.verify_autonomy_affine_panel_policy import panel
from scripts.verify_autonomy_affine_temporal_studies import compute,public_input,recompute,update
from scripts.verify_autonomy_packed_verdict import digest,read
from scripts.verify_autonomy_protected_affine_control import apply_notice,condition,old_response,response

SCALARS=tuple((i,key) for i in range(3) for key in ("slope","sum"))
RELATIONS=tuple((a,b,x) for (a,b),x in product(permutations(range(3),2),range(2)))
FIELD=len(FORMS)+1
RELATION=FIELD+2
STATES_DATA=np.asarray(ATOMS)[STATES]


def field(world,role,tag):
    gain=world[...,role,0]
    bias=world[...,role,1]
    if tag=="slope":
        return gain
    assert tag=="sum"
    return (gain+2*bias)%5


def reply(world,id_):
    if id_<6:
        port,tag=SCALARS[id_]
        return field(world,port,tag)
    a,b,x=RELATIONS[id_-6]
    row=(world[...,a,0]*x+world[...,a,1])%5
    return (world[...,b,0]*row+world[...,b,1])%5


def factor(raw):
    history=raw[0]
    decay=.002 if history<10 else .18
    density=np.ones(len(STATES))
    for index in range(4,len(raw),3):
        tag,role,result=raw[index:index+3]
        if tag<len(FORMS):
            density[LOOKUP[FORMS[tag],role]!=result]*=decay/(4*(1-decay))
        elif tag==len(FORMS):
            density[STATES[:,role]!=result]=0.
        elif tag in (FIELD,FIELD+1):
            density[reply(STATES_DATA,2*role+tag-FIELD)!=result]=0.
        else:
            assert RELATION<=tag<RELATION+len(RELATIONS) and role==0
            density[reply(STATES_DATA,6+tag-RELATION)!=result]=0.
    assert density.sum()>0.
    return (density/density.mean()).reshape(20,20,20)


def opening(archive,phase,scope,stored,rates):
    required=[(p[0],tuple(p[1:4]),factor(p)) for p in archive]
    represented={(time,k) for time,ports,_ in required for k in ports}
    for key,(value,stamp) in stored.items():
        if (stamp,key) not in represented:
            dist=np.full(20,.005)
            dist[ATOMS.index(tuple(value))]+=.90
            required.append((stamp,(key,),dist))
    required.sort(key=lambda item:(item[0],item[1]))
    rate=partial(survival,before=rates[0],after=rates[1])
    return combine(required,scope,phase,6,True,edge_stay=rate)[0]


def qualification(seed,p,frame,chosen):
    selection=Random((seed^0x176311)+p).sample(range(30),24)
    tiles=[(f,x) for f in DEV for x in range(5)]
    return sum(chosen[i]==compute(*tiles[i],frame["current"]) for i in selection)


def proof_node(row,log,seen,p,packet,state):
    pid,kind,value=log["proof"]
    node=SCALARS.index((pid,kind))
    correct=reply(np.asarray(row["current"]),node)
    assert correct==value and node not in seen
    seen[node]=value
    condition(p,reply(STATES_DATA,node)==value,0.)
    if node^1 in seen:
        slope,combined=seen[2*pid],seen[2*pid+1]
        atom=(slope,(3*(combined-slope))%5)
        stamp=packet[0]
        identity=row["slots"][pid]
        assert log["write"][0]==pid and log["write"][1]==list(atom)
        assert log["write"][2]==log["evicted"]
        update(state,stamp,identity,atom,log["write"][2])
    else:
        assert "write" not in log and "evicted" not in log
    return node


def rich_node(frame,event,observations,exact,complete,p,state,phase):
    code,value=event["receipt"]
    assert code not in observations and 0<=code<6+len(RELATIONS)
    assert value==reply(np.asarray(frame["current"]),code)
    observations[code]=value
    support=reply(STATES_DATA,code)==value
    exact&=support
    condition(p,support,0.)
    available=STATES[exact]
    assert len(available)>0
    ready={}
    for role in range(3):
        atoms=np.unique(available[:,role])
        if role not in complete and len(atoms)==1:
            ready[role]=list(ATOMS[int(atoms[0])])
    assert len(event["writes"])==len(ready)
    for role,atom,evicted in event["writes"]:
        assert ready.pop(role)==atom
        complete.add(role)
        update(state,phase,frame["slots"][role],atom,evicted)
    return code


def full_mixed(seed,frames,log,rates,rich=False):
    state={}
    archive=[]
    ready={}
    count=Counter()
    for phase,(raw,seen) in enumerate(zip(frames,log["cycles"],strict=True)):
        archive=[p for p in archive if phase-p[0]<=7]
        if phase==10:
            assert sum(1+len(w) for w in archive)==log["archive_bytes"]
        row=bytearray((phase,*raw["slots"]))
        forecast=opening(archive,phase,raw["slots"],state,rates)
        assert panel(forecast,DEV)==seen["start_panel"]
        queue=None
        obtained={}
        exact=np.ones(len(STATES),dtype=bool)
        complete=set()
        local=Counter()
        for clock,(task,event) in enumerate(zip(raw["tasks"],seen["ticks"],strict=True)):
            maybe=ready.pop(25*phase+clock,None)
            assert event["arrivals"]==([maybe] if maybe is not None else [])
            for t,is_old,f,x,label in event["arrivals"]:
                if t==phase and not is_old:
                    row.extend((LABELS[f],x,label))
            apply_notice(forecast,phase,event["arrivals"])
            form,x=public_input(task,raw["aliases"])
            actual=compute(form,x,raw["legacy"] if task["old"] else raw["current"])
            bank={part:tuple(value) for part,(value,_) in state.items()}
            guess=old_response(bank,form,x) if task["old"] else response(forecast,form,x)
            assert actual==task["gold"] and guess==event["answer"],(seed,phase,clock)
            hit=int(actual==guess)
            local.update(first=hit,old=hit*int(task["old"]),released=len(event["arrivals"]),bad=int(task["bad"]))
            if task["notice"] is not None:
                ready[25*phase+clock+5]=[phase,task["old"],form,x,task["notice"]]
            key="receipt" if rich else "proof"
            if key not in event:
                assert queue is None
                continue
            if rich:
                code=rich_node(raw,event,obtained,exact,complete,forecast,state,phase)
                local.update(relation=int(code>=6),completed=len(event["writes"]))
            else:
                code=proof_node(raw,event,obtained,forecast,row,state)
                local["completed"]+=int("write" in event)
            assert len(state)<=8
            local.update(paid=1,primitives=2)
            if queue is None:
                assert clock in (0,7,14)
                queue=code
                continue
            local["certificates"]+=1
            if queue<6 and queue^1==code:
                atom=(obtained[2*(code//2)],3*(obtained[2*(code//2)+1]-obtained[2*(code//2)])%5)
                row.extend((len(FORMS),code//2,ATOMS.index(atom)))
            else:
                if not rich:
                    local["split"]+=1
                for key in (queue,code):
                    room=(FIELD+key%2,key//2) if key<6 else (RELATION+key-6,0)
                    row.extend((*room,obtained[key]))
            queue=None
        assert queue is None
        chosen=panel(forecast,DEV)
        assert chosen==seen["end_panel"]
        points=qualification(seed,phase,raw,chosen)
        assert points==seen["qualification"]
        local.update(qualified=int(points>=18),panel_correct=points)
        assert seen["ordinary_write"] is None
        assert [[k,*state[k]] for k in sorted(state)]==seen["stored"]
        assert all(seen["counts"].get(k,0)==v for k,v in local.items())
        if len(row)>4:
            archive.append(bytes(row))
        count.update(local)
    assert (count["paid"],count["primitives"],count["certificates"])==(32,64,16)
    assert list(ready.values())==log["queue" if rich else "queued"]
    assert all(log["scores"].get(k,0)==v for k,v in count.items())
    return count


def roots(seed,world,source,rates,times):
    packets=[]
    stored={}
    boundaries={}
    recompute(seed,world,source)
    for phase,(frame,raw) in enumerate(zip(world,source["cycles"],strict=True)):
        packets=[pkt for pkt in packets if phase-pkt[0]<=7]
        if phase in times:
            prior=opening(packets,phase,frame["slots"],stored,rates)
            assert panel(prior,DEV)==raw["start_panel"]
            boundaries[phase]=prior,stored
        packet=bytearray((phase,*frame["slots"]))
        checked=None
        for tick in raw["ticks"]:
            for t,old,form,x,label in tick["arrivals"]:
                if not old and t==phase:
                    packet.extend((LABELS[form],x,label))
            if "proof" not in tick:
                continue
            port,name,v=tick["proof"]
            if name=="slope":
                checked=port,v
            else:
                s,gain=checked
                assert s==port and name=="sum"
                cert=(gain,3*(v-gain)%5)
                packet.extend((len(FORMS),port,ATOMS.index(cert)))
                checked=None
        assert checked is None
        packets.append(bytes(packet))
        stored={k:(a,s) for k,a,s in raw["stored"]}
    return boundaries


def branch(seed,p,frame,trace,opening,stored,actions):
    u=opening.copy()
    state={k:tuple(v) for k,(v,_) in stored.items()}
    truth=np.asarray(frame["current"])
    product_=[]
    readings=[]
    sum_=Counter()
    for t,(task,event) in enumerate(zip(frame["tasks"],trace["ticks"],strict=True)):
        apply_notice(u,p,event["arrivals"])
        form,x=public_input(task,frame["aliases"])
        correct=compute(form,x,frame["legacy"] if task["old"] else frame["current"])
        guess=old_response(state,form,x) if task["old"] else response(u,form,x)
        product_.append(guess)
        hit=int(correct==guess)
        sum_.update(first=hit,old=hit*int(task["old"]),early=hit*int(t<7 and not task["old"]))
        if t>=2:
            continue
        code=actions[t]
        value=int(reply(truth,code))
        readings.append(value)
        condition(u,reply(STATES_DATA,code)==value,0.)
        if t==1 and actions[0]<6 and actions[1]==(actions[0]^1):
            place=code//2
            original=dict(zip((SCALARS[i][1] for i in actions),readings,strict=True))
            gain=original["slope"]
            state[frame["slots"][place]]=gain,3*(original["sum"]-gain)%5
    forecast=panel(u,DEV)
    points=qualification(seed,p,frame,forecast)
    sum_.update(panel=points,qualified=int(points>=18))
    return readings,product_,forecast,sum_


def diagnostic(job):
    kind,track,rates=job
    seed=track["seed"]
    world=fixture_forms(seed,DEV)
    scalar=kind=="scalar"
    points=track["treatments" if scalar else "evidence"]
    original=track["opening" if scalar else "factual"]
    base=roots(seed,world,original,rates,[r["phase"] for r in points])
    opportunities=Counter()
    for point in points:
        epoch=point["phase"]
        initial,stored=base[epoch]
        args=(seed,epoch,world[epoch],original["cycles"][epoch],initial,stored)
        paths=point["pairs" if scalar else "fixed"]
        size=6 if scalar else 18
        assert [(a,b) for a,b,*_ in paths]==list(permutations(range(size),2))
        for a,b,correct,qualified in paths:
            measured=branch(*args,(a,b))[3]
            assert measured["first"]==correct and measured["qualified"]==qualified
        for row in point["arms"].values():
            choices=row["decisions" if scalar else "chosen"]
            readings,answers,panel_,score=branch(*args,choices)
            if scalar:
                assert [[*SCALARS[k],r] for k,r in zip(choices,readings,strict=True)]==row["receipts"]
            else:
                assert readings==row["replies"]
            assert answers==row["answers"] and panel_==row["panel"]
            observed=row["score" if scalar else "scores"]
            assert all(observed.get("before_ordinary" if scalar and k=="early" else k,0)==v for k,v in score.items())
        opportunities.update(openings=1,pairs=len(paths),arms=len(point["arms"]))
    return opportunities


def mixed(job):
    seed,roster,rates=job
    world=fixture_forms(seed,DEV)
    checked={}
    for label,raw in roster.items():
        if label.startswith(("split-","pack-")):
            checked[label]=full_mixed(seed,world,raw,rates)
        else:
            checked[label]=recompute(seed,world,raw)[0]
        checked[label]["attained"]=int(checked[label]["qualified"]>=18)
    one,two=roster["pack-paired"],roster["graph-no-write"]
    for a,b in zip(one["cycles"],two["cycles"],strict=True):
        assert all({k:v for k,v in edit.items() if k!="write"}==ref
                   for edit,ref in zip(a["ticks"],b["ticks"],strict=True))
    return checked


def rich(job):
    seed,roster,rates=job
    world=fixture_forms(seed,DEV)
    checked={}
    for label,raw in roster.items():
        if label.startswith("relation-"):
            checked[label]=full_mixed(seed,world,raw,rates,True)
        elif label in ("packed","scalar-durable"):
            checked[label]=full_mixed(seed,world,raw,rates)
        else:
            checked[label]=recompute(seed,world,raw)[0]
        checked[label]["attained"]=int(checked[label]["qualified"]>=18)
    return checked


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("scalar","closed","calibration","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--functional",type=Path)
    p.add_argument("--rich",type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    rates=read(a.calibration)["forecasts"]["calibrated-split"]
    simple,raw=map(read,(a.scalar,a.closed))
    kinds=[("scalar",simple)]
    if a.functional:
        kinds.append(("functional",read(a.functional)))
    results={}
    relational=read(a.rich) if a.rich else None
    enlarged={}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for label,origin in kinds:
            numbers=Counter()
            for report in pool.map(diagnostic,[(label,v,rates) for v in origin["runs"]]):
                numbers.update(report)
            results[label]=numbers
        totals={}
        jobs=[(s,roster,rates) for s,roster in zip(raw["seeds"],raw["runs"],strict=True)]
        for report in pool.map(mixed,jobs):
            for label,count in report.items():
                totals.setdefault(label,Counter()).update(count)
        if relational is not None:
            jobs=[(s,roster,rates) for s,roster in zip(relational["seeds"],relational["runs"],strict=True)]
            for report in pool.map(rich,jobs):
                for label,count in report.items():
                    enlarged.setdefault(label,Counter()).update(count)
    assert all(all(raw["totals"][k][metric]==v for metric,v in out.items()) for k,out in totals.items())
    compare(raw,"split-persistent",raw["contrast"])
    report={"sha_closed":digest(a.closed),"sections":results,"closed":totals}
    if relational is not None:
        assert all(all(relational["totals"][k][metric]==v for metric,v in out.items()) for k,out in enlarged.items())
        compare(relational,"relation-durable",relational["contrast"])
        report.update(sha_rich=digest(a.rich),rich=enlarged)
    save_json(a.output,report)
    print(results,sorted(totals),flush=True)


if __name__=="__main__":
    main()
