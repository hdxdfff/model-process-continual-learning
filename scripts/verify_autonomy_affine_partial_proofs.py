"""Independent replay for evidence allocation, real readouts and qualification."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_online_neural_controller import snapshot_hash
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, HELD, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_recombined_factors import FEATURES, SCOPE, checked_probabilities
from scripts.verify_autonomy_physical_affine_capacity import OLD_SLOTS, OLD_TICKS, endpoint, panel, task_scope
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import (
    INDEX, apply_notice, assay, condition, old_response, ordinary_proposal, packages,
    projected_panel, qualified, response, save_write, start_p,
)

ACTIVE=(0,1,7,14)
SLOPES=np.asarray([k[0] for k in ATOMS])[STATES]
OFFSETS=np.asarray([k[1] for k in ATOMS])[STATES]
REPLIES={"slope":SLOPES,"sum":(SLOPES+2*OFFSETS)%5}


def estimate(probability,role):
    counts=np.bincount(STATES[:,role],weights=probability,minlength=20)
    pick=int(np.argmax(np.round(counts,11)))
    return pick,float(counts[pick])


def current_accuracy(p,forms):
    score=p.astype(np.float32)@FEATURES[forms]
    return float(score.reshape(-1,5).max(axis=1).mean())


def receipt_value(p,offers,forms):
    support=p>0
    candidate=np.asarray([REPLIES[method][support,role] for role,method in offers])
    one_hot=(candidate[:,None,:]==np.arange(5)[None,:,None])
    weight=p[support].astype(np.float32)
    mass=(one_hot*weight).reshape(5*len(offers),-1)
    score=mass@FEATURES[forms][support]
    optimal=score.reshape(len(offers),5,-1,5).max(axis=3).sum(axis=1).mean(axis=1)
    current=current_accuracy(p,forms)
    return {k:float(value)-current for k,value in zip(offers,optimal,strict=True)}


def pick_role(p,forms,ports,stored,ages):
    scores=packages(p,(0,1,2),forms)
    chosen=min(scores,key=lambda j:(-round(scores[j],5),ports[j] in stored,-ages[ports[j]],j))
    return chosen,scores[chosen]


def choose_offer(p,forms,stage,tick,mode,quota,paid,port,extra,slots,stored,ages,price):
    if stage<3:
        if tick in (0,1):
            return (stage,"slope" if tick==0 else "sum"),"initialize"
        return (None,"already-used") if extra else (None,"initialized")
    ahead=19-stage
    if mode=="hybrid":
        if extra or paid==quota:
            return None,"closed"
        required=quota-paid>2*ahead
        aim=6+round((stage-2)*(quota-6)/17)
        if port is None:
            if tick not in (0,7):
                return None,"not-open"
            if paid>=aim+1 and not required:
                return None,"pace-open"
            next_,gain=pick_role(p,forms,slots,stored,ages)
            if not required and current_accuracy(p,forms)>=.65 and gain<.08:
                return None,"qualified-open"
            return (next_,"slope"),"settle-open" if required else "first"
    else:
        if tick==0:
            next_,_=pick_role(p,forms,slots,stored,ages)
            return (next_,"slope"),"first"
        if extra:
            return None,"already-used"
        if mode in ("fixed","random","full"):
            on=mode=="full"
            if mode=="fixed":
                on=((stage-2)*(quota-23)//17)!=((stage-3)*(quota-23)//17)
            if mode=="random":
                on=stage in Random(39035172).sample(range(3,20),quota-23)
            return ((port,"sum"),"scheduled") if on and tick==1 else (None,"schedule-hold")
        remaining=quota-paid-ahead
        if remaining<=0:
            return None,"reserve"
        if mode=="immediate" and tick!=1:
            return None,"immediate-window"
        required=remaining>ahead
    _,confidence=estimate(p,port)
    menu=[(port,"sum")]
    if confidence>=.90:
        menu.extend((role,"slope") for role in range(3) if role!=port)
    value=receipt_value(p,menu,forms)
    remaining_answers=len(set(range(tick+1,25))-OLD_TICKS)
    fees={k:v*remaining_answers/19+(0.07*(1-confidence) if k[1]=="sum" else 0.) for k,v in value.items()}
    offer=min(menu,key=lambda k:(-round(fees[k],8),k))
    if required:
        return offer,"settle"
    if mode=="hybrid":
        if paid>=aim+1:
            return None,"pace"
        mandate=tick==14 and paid<aim-1 and confidence<.90
    else:
        if paid-(stage+4)>=round((stage-2)*(quota-23)/17)+1:
            return None,"pace"
        mandate=False
    if fees[offer]<price and not mandate:
        return None,"defer" if mode!="immediate" and tick<14 else "retain-credit"
    return offer,"complete" if offer[1]=="sum" else "redirect"


def possible_write(p,packets,ports,role,before,stage,mode,already):
    if already:
        return None
    if mode=="hybrid":
        return ordinary_proposal(p,packets,set(),before,ports,stage,"robust",0)
    if str(ports[role]) in OLD_SLOTS:
        return None
    target,mass=estimate(p,role)
    if mass<.90:
        return None
    epsilon=.002 if stage<10 else .18
    minimum=mass
    for command,x,reply in packets:
        q=p.copy()
        condition(q,SCOPE[command,x]==reply,4*(1-epsilon)/epsilon)
        minimum=min(minimum,float(q[STATES[:,role]==target].sum()))
    return (role,ATOMS[target],mass,minimum) if minimum>=.80 else None


def commit(v,role,atom,stage,ports,physical,learned,exact,written,columns,readouts,training):
    assert v["target"]==list(atom) and v["role"]==role
    row={"evicted":v["evicted"],"update":v}
    return save_write(atom,role,stage,ports,row,physical,learned,exact,written,columns,readouts,training)


def partial_prior(ports,stored):
    complete={key:v for key,v in stored.items() if v[1] is not None}
    p=start_p(ports,complete)
    for j,key in enumerate(ports):
        if key in stored and stored[key][1] is None:
            p[SLOPES[:,j]!=stored[key][0]]*=.1/3.7
    return p/p.sum()


def witnessed_slope(offers,wrote,role,slope,ports,stored,written):
    if role is None or wrote or offers is not None:
        return None
    part=ports[role]
    if str(part) in OLD_SLOTS or (part in stored and stored[part][0]==slope):
        return None
    out=None
    if part not in stored and len(stored)==8:
        possible=[k for k,v in stored.items() if v[1] is None]
        if not possible:
            return None
        out=min(possible,key=lambda k:(k in ports,written[k],k))
    return {"role":role,"slope":slope,"evicted":out}


def replay(seed,scenes,forms,mode,quota,fee,trial,physical=False):
    partial=mode=="slope-memory"
    if partial:
        assert not physical
        mode="hybrid"
    scheduled={}
    learned,exact,written={},{},{}
    columns,readouts={},{}
    ages=Counter()
    training=[Counter(),Counter()]
    totals=Counter()
    snapshots=[]
    cycles=[]
    paid=0
    for stage,(scene,reported) in enumerate(zip(scenes,trial["cycles"],strict=True)):
        ports=scene["slots"]
        ages.update(ports)
        belief_start=partial_prior if partial else start_p
        p=belief_start(ports,learned)
        erased=start_p(ports,{})
        symbolic=belief_start(ports,exact)
        selectable={k:v for k,v in learned.items() if v[1] is not None} if partial else learned
        assert projected_panel(p,forms)==reported["start_panel"]
        counts=Counter()
        first=None
        slope=None
        extra=False
        wrote=False
        packets=[]
        for tick,(row,event) in enumerate(zip(scene["tasks"],reported["ticks"],strict=True)):
            clock=stage*25+tick
            settled=[scheduled.pop(clock)] if clock in scheduled else []
            assert settled==event["arrivals"]
            packets.extend((f,x,v) for age,old,f,x,v in settled if age==stage and not old)
            for belief in (p,erased,symbolic):
                apply_notice(belief,stage,settled)
            label,x=task_scope(row["task"],scene["aliases"])
            legacy=row["old"]
            truth=endpoint(scene["legacy"] if legacy else scene["current"],label,x)
            assert legacy==(tick in OLD_TICKS) and truth==row["gold"]
            value=old_response(learned,label,x) if legacy else response(p,label,x)
            if not legacy and value!=event["answer"]:
                checked_probabilities(p,SCOPE[label,x],event["answer"])
                counts["rounded_tie"]+=1
                value=event["answer"]
            assert value==event["answer"]
            programmed=old_response(exact,label,x) if legacy else response(symbolic,label,x)
            cleared=old_response({},label,x) if legacy else response(erased,label,x)
            counts.update(first=int(value==truth),old=int(legacy and value==truth),
                          erased=int(cleared==truth),program_same_tape=int(programmed==truth),
                          bad=int(row["bad"]),released=len(settled))
            if row["notice"] is not None:
                scheduled[clock+5]=[stage,legacy,label,x,row["notice"]]
            if tick not in ACTIVE:
                assert "proof" not in event and "write" not in event
                continue
            offer,reason=choose_offer(p,forms,stage,tick,mode,quota,paid,first,extra,ports,selectable,ages,fee)
            assert event["decision"]==reason,(seed,stage,tick,event,offer,reason)
            counts["decision_"+reason]+=1
            if offer is None:
                assert "proof" not in event and "write" not in event
                continue
            role,kind=offer
            a,b=scene["current"][role]
            receipt=a if kind=="slope" else (a+2*b)%5
            assert event["proof"]==[role,kind,receipt],(seed,stage,tick,event,offer)
            for belief in (p,erased,symbolic):
                condition(belief,REPLIES[kind][:,role]==receipt,0.)
            if first is None:
                assert kind=="slope" and "write" not in event
                first=role
                slope=receipt
            else:
                assert not extra
                extra=True
                if kind=="sum":
                    assert first==role and slope==a
                    score=commit(event["write"],role,(a,b),stage,ports,physical,
                                 learned,exact,written,columns,readouts,training)
                    counts.update(writes=1,write_correct=1,field_exact=score)
                    wrote=True
                else:
                    assert "write" not in event and first!=role
            paid+=1
            counts["paid"]+=1
        ending=projected_panel(p,forms)
        assert ending==reported["end_panel"]
        score=qualified(seed,stage,forms,ending,scene["current"])
        counts.update(qualified=int(score>=18),panel_correct=score)
        target=possible_write(p,packets,ports,first,learned,stage,mode,wrote)
        candidate=reported["late"]
        if target is None:
            assert candidate is None
        else:
            role,atom,mass,robust=target
            assert candidate and abs(mass-candidate["mass"])<2e-9 and abs(robust-candidate["robust"])<2e-9
            fields=commit(candidate,role,atom,stage,ports,physical,learned,exact,written,columns,readouts,training)
            correct=int(atom==tuple(scene["current"][role]))
            counts.update(writes=1,write_correct=correct,late_writes=1,late_correct=correct,field_exact=fields)
        if partial:
            keep=witnessed_slope(candidate,wrote,first,slope,ports,learned,written)
            assert keep==reported["slope_only"]
            if keep is not None:
                retired=keep["evicted"]
                if retired is not None:
                    del learned[retired],written[retired],exact[retired]
                key=ports[first]
                learned[key]=(slope,None)
                exact[key]=(slope,None)
                written[key]=stage
                counts["partial_writes"]+=1
        assert counts["writes"]+counts["partial_writes"]<=1 and len(learned)<=8 and reported["spent"]==paid
        assert reported["atoms"]=={str(k):list(atom) for k,atom in learned.items()}
        assert reported["written"]=={str(k):v for k,v in written.items()}
        if stage in (2,19):
            snapshots.append(panel({str(k):v for k,v in learned.items()},scene["legacy"]))
        if physical:
            assert reported["end"]==readouts and reported["entries"]=={str(k):v for k,v in columns.items()}
            if stage==9:
                checkpoint=trial["checkpoints"][0]
                assert checkpoint["parameters"]==readouts
                assert checkpoint["learning"]=={"spent":paid,"exposure":{str(k):v for k,v in ages.items()}}
        totals.update(counts)
        cycles.append(counts)
    assert paid==totals["paid"]==quota and totals["writes"]<=20
    assert list(scheduled.values())==trial["queued"] and totals["released"]+len(scheduled)==200
    losses={k:v-snapshots[1][k] for k,v in snapshots[0].items()}
    totals["primitives"]=2*paid
    if partial:
        totals["field_writes"]=2*totals["writes"]+totals["partial_writes"]
        assert totals["field_writes"]<=40
    return {"total":totals,"losses":losses,"panels":snapshots,"phases":cycles,"training_fields":training}


def inspect_program(item):
    seed,stage,trace,prices,prior=item
    forms=DEV if stage=="fit" else HELD
    frames=fixture_forms(seed,forms)
    results={}
    for tag,trial in trace.items():
        method,value=tag.split(":")
        if method=="screened-ordinary":
            settings=prior["chosen"]
            score=assay(seed,frames,forms,"screened-gain",settings["threshold"],0.,16,trial,
                        gate=settings["gate"])
        else:
            budget=32 if stage=="fit" else int(value)
            fee=float(value) if stage=="fit" else prices.get(method,0.)
            score=replay(seed,frames,forms,method,budget,fee,trial)
        assert all(score["total"][n]==v for n,v in trial["scores"].items())
        results[tag]=score
    return results


def audit_program(args):
    fit,held=(read(args.folder/name) for name in ("fit.json","results.json"))
    prior=read(args.prior)
    assert fit["chosen"]==held["chosen"] and fit["prior_sha"]==held["prior_sha"]==digest(args.prior)
    assert held["fit_sha"]==digest(args.folder/"fit.json")
    all_totals={}
    samples=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stage,file,count in (("fit",fit,12),("test",held,24)):
            path=args.folder/f"{stage}-seeds.txt"
            seeds=list(map(int,path.read_text().split()))
            assert len(seeds)==len(set(seeds))==count and file["seeds"]==seeds
            assert file["seed_sha"]==digest(path)
            assert set(seeds).isdisjoint(prior["seeds"])
            if stage=="test":
                assert set(seeds).isdisjoint(fit["seeds"])
            sums=defaultdict(Counter)
            tasks=[(seed,stage,row,fit["chosen"],prior) for seed,row in zip(seeds,file["runs"],strict=True)]
            for index,checked in enumerate(pool.map(inspect_program,tasks)):
                for k,r in checked.items():
                    sums[k].update(r["total"])
                if stage=="test":
                    samples.append(checked)
                print("replay",stage,index,flush=True)
            assert all(sums[tag][k]==v for tag,row in file["totals"].items() for k,v in row.items())
            all_totals[stage]=sums
    rates={}
    for tag,v in all_totals["fit"].items():
        kind,fee=tag.split(":")
        rank=(v["first"],v["qualified"],-float(fee))
        if kind not in rates or rank>rates[kind]:
            rates[kind]=rank
    assert {k:-v[-1] for k,v in rates.items()}==fit["chosen"]
    result=all_totals["test"]
    primary="hybrid:32" if fit.get("hybrid") else "deferred:32"
    equal=sorted(k for k in result if k.endswith(":32") and k!=primary)
    strongest=max(equal,key=lambda k:result[k]["first"])
    tags=[*equal,primary,"full:40"]
    points=np.asarray([[r[f]["total"]["first"] for f in tags] for r in samples])
    rng=np.random.default_rng(6410912)
    resampled=points[rng.integers(0,len(samples),(30000,len(samples)))].sum(axis=1)
    score=resampled[:,-2]
    pp=100/(500*len(samples))
    return {"totals":result,"primary":primary,"strongest":strongest,"prices":fit["chosen"],
            "same_paid_pp95":np.quantile((score-resampled[:,:-2].max(axis=1))*pp,[.025,.975]).tolist(),
            "full_pp95":np.quantile((score-resampled[:,-1])*pp,[.025,.975]).tolist(),
            "old_max_loss":{k:max(max(s[k]["losses"].values()) for s in samples) for k in tags},
            "passed_at_cost":{k:v["qualified"]>=432 for k,v in result.items()},
            "raw_sha":digest(args.folder/"results.json")}


def physical(args):
    public=read(args.folder/"public.json")
    hidden=read(args.folder/"verifier.json")
    method=read(args.folder/"method.json")
    logs=read(args.result)
    assert logs["method"]==digest(args.folder/"method.json")
    assert method["truth"]==digest(args.folder/"verifier.json") and method["public"]==digest(args.folder/"public.json")
    assert set(public["arms"])==set(logs["runs"])
    reports={}
    for tag,trial in logs["runs"].items():
        kind,n=tag.split(":")
        tokens=int(n)
        if kind=="screened-ordinary":
            prior=public["prior"]
            scored=assay(hidden["seed"],hidden["data"],HELD,"screened-gain",prior["threshold"],0.,16,
                         trial,True,prior["gate"])
            assert scored["scheduled"]==trial["queued"]
            total=scored["total"]
            writes=total["certificates"]+total["ordinary_writes"]
            paid=total["paid"]
        else:
            scored=replay(hidden["seed"],hidden["data"],HELD,kind,tokens,public["prices"].get(kind,0.),
                          trial,True)
            writes=scored["total"]["writes"]
            paid=scored["total"]["paid"]
        assert paid==tokens and writes<=20
        folder=args.scratch/tag.replace(":","-")
        saved=read(folder/"state.json")
        assert saved["clock"]==10 and len(trial["checkpoints"])==1
        ck=trial["checkpoints"][0]
        assert snapshot_hash({name:(folder/name).read_bytes() for name in saved["weights"]})==saved["weights"]==ck["hashes"]
        assert read(folder/"controller.json")==ck["learning"] and saved["entries"]==trial["cycles"][9]["entries"]
        meters=trial["metering"]
        assert len(meters)==2 and meters[0]["pid"]!=meters[1]["pid"]
        bills=[]
        for segment,gradients in zip(meters,scored.pop("training_fields"),strict=True):
            probes={int(k):m for k,m in segment["fields"].items()}
            lengths=segment["token_lengths"]
            assert len(lengths)==6 and sum(probes.values())==segment["probe_calls"]
            assert segment["steps_per_field"]==4 and segment["done"]
            bills.append({"backward":sum(gradients.values()),
                          "training_tokens":sum(lengths[k]*q for k,q in gradients.items()),
                          "inference_tokens":sum(lengths[k]*q for k,q in probes.items())+sum(lengths),
                          "peak_bytes":segment["peak_bytes"],"parameters":segment["adapter_parameters"]})
        assert sum(row["backward"] for row in bills)==8*writes
        reports[tag]=scored|{"billing":bills,"retained_writes":writes,"cold_exact":True,"seconds":trial["seconds"]}
        print(tag,scored["total"],flush=True)
    return {"reports":reports,"raw_sha":digest(args.result)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("program","physical"))
    for name in ("folder","prior","output","result","scratch"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--workers",default=1,type=int)
    a=p.parse_args()
    row=(audit_program if a.mode=="program" else physical)(a)
    save_json(a.output,row)


if __name__=="__main__":
    main()
