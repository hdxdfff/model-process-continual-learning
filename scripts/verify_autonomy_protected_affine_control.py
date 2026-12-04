"""Independently replay the protected simulated and physical acquisition policies."""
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
from scripts.verify_autonomy_affine_recombined_factors import SCOPE, FEATURES, checked_probabilities
from scripts.verify_autonomy_physical_affine_capacity import (
    OLD_SLOTS, OLD_TICKS, SCOPE as OLD_FORMS, decode, endpoint, panel, task_scope, verify_gradient,
)
from scripts.verify_autonomy_packed_verdict import digest, read

OPEN=(0,7,14)
ROOM=8
PERIODS=20
FIXED=("cycle","random","recency","gain-fixed","gain-retain")
FALLBACK=(1,0)
INDEX={k:i for i,k in enumerate(ATOMS)}
COUNT=20


def start_p(ports,carried):
    priors=[]
    for k in ports:
        v=np.full(COUNT,1/COUNT)
        if k in carried:
            v*=.10
            v[INDEX[carried[k]]]+=.90
        priors.append(v)
    p=priors[0][STATES[:,0]]*priors[1][STATES[:,1]]*priors[2][STATES[:,2]]
    return p/p.sum()


def condition(p,mask,ratio):
    p[~mask]*=ratio
    p/=p.sum()


def response(p,form,x):
    return int(np.argmax(np.round(np.bincount(SCOPE[form,x],weights=p,minlength=5),11)))


def old_response(values,form,x):
    return endpoint([values.get(int(k),FALLBACK) for k in OLD_SLOTS],form,x)


def projected_panel(p,forms):
    return [response(p,f,x) for f in forms for x in range(5)]


def freed(writes,active):
    old={int(k) for k in OLD_SLOTS}
    return sorted((k for k in writes if k not in old),key=lambda q:(q in active,writes[q],q))[0]


def packages(p,available,forms):
    support=p>0
    group=STATES[support]
    targets=FEATURES[forms][support]
    weights=p[support].astype(np.float32)
    complete=p.astype(np.float32)@FEATURES[forms]
    initial=complete.reshape(-1,5).max(axis=1).mean()
    # Score every possible exact part separately and integrate its outcome.
    cells=np.arange(COUNT)[None,:,None]
    answer=np.asarray([group[:,i]==cells[0] for i in available],dtype=np.float32)
    scores=((answer*weights)@targets).reshape(len(available),COUNT,-1,5)
    return {i:float(delta)
            for i,delta in zip(available,scores.max(axis=3).sum(axis=1).mean(axis=1)-initial,strict=True)}


def next_action(step,epoch,p,used,cap,mode,fee,weight,forms,ports,memory,written,age,cert):
    if used==cap:
        return None,"closed"
    number=OPEN.index(step)
    if epoch<=2:
        return (None,"commission-done") if step else (epoch,"commission")
    if mode in FIXED:
        if cap==16 and epoch in (4,8,12,16):
            return None,"schedule-skip"
        if step:
            return None,"fixed-clock"
    feasible=[n for n in range(3) if n not in cert]
    if mode=="cycle":
        return epoch%3,"rotation"
    if mode=="random":
        seed=103943*(epoch+87)+sum((j+1)*part for j,part in enumerate(ports))
        return feasible[Random(seed).randrange(len(feasible))],"random"
    if mode=="recency":
        return min(feasible,key=lambda j:(written.get(ports[j],-1),j)),"recency"
    direct=packages(p,feasible,forms)
    extra={}
    for role in feasible:
        part=ports[role]
        if mode in ("retain","guard-retain","gain-retain"):
            certainty=p[STATES[:,role]==INDEX[memory[part]]].sum() if part in memory else 1/20
            benefit=(1-certainty)*(age[part]+1)/(epoch+4)
            if part not in memory and len(written)==ROOM:
                benefit-=.35*(age[freed(written,ports)]+1)/(epoch+4)
            extra[role]=weight*benefit
        else:
            extra[role]=0.
    pick=min(feasible,key=lambda j:(-round(direct[j]+extra[j],7),j))
    if mode=="screened-gain":
        if step:
            return None,"fixed-clock"
        pick=min(feasible,key=lambda j:(-round(direct[j],5),ports[j] in memory,-age[ports[j]],j))
        if cap-used==PERIODS-epoch:
            return pick,"horizon-settle"
        limit=4+round((epoch-2)*(cap-3)/17)
        if used>=limit:
            return None,"reserve"
        mean=float((p.astype(np.float32)@FEATURES[forms]).reshape(-1,5).max(axis=1).mean())
        return (None,"qualified-stop") if mean>=fee and direct[pick]<.10 else (pick,"best-gain")
    if mode=="adaptive-gain":
        if step:
            return None,"fixed-clock"
        if PERIODS-epoch==cap-used:
            return pick,"horizon-settle"
        return (pick,"best-gain") if direct[pick]>=fee else (None,"confidence-stop")
    if mode.startswith("gain-"):
        return pick,"best-gain"
    slots=(PERIODS-epoch)*3-number
    if cap-used>=slots:
        return pick,"settle"
    threshold=max(.006,fee+.24*(1/3-(cap-used)/slots))
    hold=direct[pick]
    if mode.startswith("guard-"):
        target=3+round((epoch-2)*(cap-3)/17)
        if used>=min(cap,target+1):
            return None,"reserve"
        minimum=cap if epoch==PERIODS-1 else target-1
        if minimum-used>=3-number:
            return pick,"pace"
        remaining=len(set(range(step+2,25))-OLD_TICKS)
        hold*=remaining/19
    return (pick,"buy") if hold+extra[pick]>=threshold else (None,"defer")


def apply_notice(p,end,items):
    for cycle,legacy,form,x,value in items:
        if cycle==end and not legacy:
            noise=.002 if end<10 else .18
            condition(p,SCOPE[form,x]==value,noise/(4*(1-noise)))


def qualified(seed,epoch,forms,responses,answer_key):
    selected=Random((seed ^ 0x176311)+epoch).sample(range(30),24)
    return sum(endpoint(answer_key,forms[k//5],k%5)==responses[k] for k in selected)


def ordinary_proposal(probability,packets,purchased,previous,parts,cycle,gate,count):
    if gate=="none" or count>=4 or cycle<3 or not packets:
        return None
    ratio=(.002 if cycle<10 else .18)
    inverse=4*(1-ratio)/ratio
    omit=[]
    for form,x,y in packets:
        leave=probability.copy()
        condition(leave,SCOPE[form,x]==y,inverse)
        omit.append(leave)
    options=[]
    for j,part in enumerate(parts):
        scores=np.bincount(STATES[:,j],weights=probability,minlength=COUNT)
        z=int(np.argmax(np.round(scores,11)))
        if j in purchased or str(part) in OLD_SLOTS or scores[z]<.90 or ATOMS[z]==previous.get(part):
            continue
        minimum=min(float(v[STATES[:,j]==z].sum()) for v in omit)
        if gate=="confidence" or minimum>=.80:
            options.append((j,ATOMS[z],float(scores[z]),minimum))
    if not options:
        return None
    return min(options,key=lambda row:(-round(row[2],11),-round(row[3],11),row[0]))


def save_write(atom,role,cycle,parts,event,physical,learned,exact,written,columns,readouts,costs,
               choose_removal=freed):
    part=parts[role]
    known=part in written
    removed=choose_removal(written,parts) if not known and len(written)==ROOM else None
    assert event["evicted"]==removed
    if removed is not None:
        del learned[removed],exact[removed],written[removed]
    exact[part]=atom
    learned[part]=atom
    written[part]=cycle
    if not physical:
        return 0
    update=event["update"]
    if known:
        slot=columns[part][0]
    elif removed is not None:
        slot=columns.pop(removed)[0]
        del readouts[str(removed)]
    else:
        occupied={v[0] for v in columns.values()}
        slot=min(set(range(ROOM))-occupied)
    assert update["identity"]==part and update["base_column"]==slot
    assert update["evicted"]==removed
    slopes,biases=update["updates"]
    verify_gradient(slopes,atom[0],1)
    verify_gradient(biases,atom[1],0)
    readouts[str(part)]=update["values"]
    learned[part]=decode({str(part):update["values"]})[str(part)]
    columns[part]=[slot,cycle]
    costs[int(cycle>=10)].update({2*role:4,2*role+1:4})
    return sum(x==y for x,y in zip(atom,learned[part],strict=True))


def assay(seed,scenes,forms,mode,fee,weight,quota,trial,physical=False,gate="none",
          projection=projected_panel,selector=next_action,prior_builder=None,eviction=None,bridge=None,ordinary_filter=None):
    scheduled={}
    learned={}
    readouts={}
    exact={}
    written={}
    columns={}
    age=Counter()
    costs=[Counter(),Counter()]
    used=0
    ordinary_writes=0
    aggregate=Counter()
    stats=[]
    snapshots=[]
    previous=None
    bridge_paths=(bridge,bridge,bridge) if callable(bridge) else bridge
    notice_paths=(tuple(getattr(route,"on_notice",None) for route in bridge_paths)
                  if isinstance(bridge_paths,tuple) else (None,None,None))
    assert len(trial["cycles"])==len(scenes)==20
    def choose_removal(records, parts):
        return freed(records,parts) if eviction is None else eviction(records,parts,cycle,age)

    for cycle,(scene,submitted) in enumerate(zip(scenes,trial["cycles"],strict=True)):
        parts=scene["slots"]
        age.update(parts)
        if prior_builder is None:
            beliefs=start_p(parts,learned)
            no_private=start_p(parts,{})
            exact_prior=start_p(parts,exact)
        else:
            beliefs=prior_builder(parts,learned,written,cycle)
            no_private=prior_builder(parts,{},written,cycle)
            exact_prior=prior_builder(parts,exact,written,cycle)
        transfers=0
        if bridge is not None and previous is not None:
            last_parts, last_beliefs, last_erased, last_exact=previous
            beliefs,transfers=bridge_paths[0](last_parts,last_beliefs,parts,beliefs,learned,cycle)
            no_private,_=bridge_paths[1](last_parts,last_erased,parts,no_private,{},cycle)
            exact_prior,_=bridge_paths[2](last_parts,last_exact,parts,exact_prior,exact,cycle)
        assert projection(beliefs,forms)==submitted["start_panel"]
        pending=None
        done=set()
        ordinary_packets=[]
        counts=Counter(bridge_reuses=transfers) if bridge is not None else Counter()
        assert len(submitted["ticks"])==25
        for tick,(row,event) in enumerate(zip(scene["tasks"],submitted["ticks"],strict=True)):
            clock=cycle*25+tick
            notices=[scheduled.pop(clock)] if clock in scheduled else []
            assert event["arrivals"]==notices
            if gate!="none":
                ordinary_packets.extend((p,x,y) for i,is_old,p,x,y in notices if i==cycle and not is_old)
            for vector,observe_delay in zip((beliefs,no_private,exact_prior),notice_paths,strict=True):
                apply_notice(vector,cycle,notices)
                if observe_delay is not None:
                    observe_delay(vector,cycle,tick,notices)
            form,x=task_scope(row["task"],scene["aliases"])
            old=row["old"]
            truth=endpoint(scene["legacy"] if old else scene["current"],form,x)
            assert old==(tick in OLD_TICKS) and truth==row["gold"]
            if old:
                guess=old_response(learned,form,x)
                expected_exact=old_response(exact,form,x)
                erased=old_response({},form,x)
            else:
                guess=response(beliefs,form,x)
                expected_exact=response(exact_prior,form,x)
                erased=response(no_private,form,x)
                if guess!=event["answer"]:
                    checked_probabilities(beliefs,SCOPE[form,x],event["answer"])
                    counts["rounded_tie"]+=1
                    guess=event["answer"]
            assert event["answer"]==guess
            counts.update(first=int(guess==truth),old=int(old and guess==truth),
                          erased=int(erased==truth),program_same_tape=int(expected_exact==truth),
                          released=len(notices),bad=int(row["bad"]))
            if row["notice"] is not None:
                assert row["bad"]==(row["notice"]!=truth)
                scheduled[clock+5]=[cycle,old,form,x,row["notice"]]
            if pending is not None:
                role,gain=pending
                atom=tuple(scene["current"][role])
                assert gain==atom[0] and event["proof"]==[role,"sum",(atom[0]+2*atom[1])%5]
                for v in (beliefs,no_private,exact_prior):
                    condition(v,STATES[:,role]==INDEX[atom],0.)
                fields=save_write(atom,role,cycle,parts,event,physical,learned,exact,written,
                                  columns,readouts,costs,choose_removal)
                if physical:
                    counts["field_exact"]+=fields
                used+=1
                done.add(role)
                counts["certificates"]+=1
                pending=None
            elif tick in OPEN:
                role,why=selector(tick,cycle,beliefs,used,quota,mode,fee,weight,forms,
                                     parts,learned,written,age,done)
                assert event["decision"]==why,(seed,mode,cycle,tick,event,why)
                counts[why]+=1
                if role is not None:
                    slope=scene["current"][role][0]
                    assert event["proof"]==[role,"slope",slope],(seed,mode,cycle,tick,event,role)
                    mask=np.asarray(ATOMS)[STATES[:,role],0]==slope
                    for v in (beliefs,no_private,exact_prior):
                        condition(v,mask,0.)
                    pending=role,slope
                else:
                    assert "proof" not in event
            else:
                assert "proof" not in event
        assert pending is None
        predictions=projection(beliefs,forms)
        assert predictions==submitted["end_panel"]
        score=qualified(seed,cycle,forms,predictions,scene["current"])
        counts.update(qualified=int(score>=18),panel_correct=score)
        proposal=ordinary_proposal(beliefs,ordinary_packets,done,learned,parts,cycle,gate,ordinary_writes)
        if proposal is not None and ordinary_filter is not None:
            if not ordinary_filter(proposal,beliefs,cycle,parts,learned,written,age,ordinary_writes):
                proposal=None
        issued=submitted.get("ordinary_write")
        if proposal is None:
            assert issued is None,(seed,cycle,issued)
        else:
            role,atom,mass,stable=proposal
            assert issued is not None and issued["role"]==role and issued["atom"]==list(atom)
            assert abs(issued["mass"]-mass)<2e-9 and abs(issued["omitted"]-stable)<2e-9
            assert issued["packets"]==len(ordinary_packets)
            fields=save_write(atom,role,cycle,parts,issued,physical,learned,exact,written,
                              columns,readouts,costs,choose_removal)
            if physical:
                counts["field_exact"]+=fields
            ordinary_writes+=1
            counts.update(ordinary_writes=1,ordinary_correct=int(atom==tuple(scene["current"][role])),
                          ordinary_noisy=int(cycle>=10),
                          ordinary_noisy_correct=int(cycle>=10 and atom==tuple(scene["current"][role])))
        if physical:
            assert submitted["spent"]==used
            assert submitted["entries"]=={str(k):v for k,v in columns.items()}
            assert submitted["end"]==readouts
            if cycle==9:
                checkpoint=trial["checkpoints"][0]
                assert checkpoint["parameters"]==readouts
                learning={"spent":used,"exposure":{str(k):v for k,v in age.items()}}
                if "ordinary_write" in submitted:
                    learning["ordinary_writes"]=ordinary_writes
                assert checkpoint["learning"]==learning
        else:
            states=[[k,list(exact[k]),written[k]] for k in sorted(exact)]
            assert submitted["stored"]==states and submitted["qualification"]==score
            assert all(counts[k]==v for k,v in submitted["counts"].items())
        if cycle in (2,19):
            snapshots.append(panel({str(k):v for k,v in learned.items()},scene["legacy"]))
        if bridge is not None:
            previous=(parts,beliefs,no_private,exact_prior)
        aggregate.update(counts)
        stats.append(dict(counts))
    assert aggregate["certificates"]==used==quota
    assert ordinary_writes<=4 and used+ordinary_writes<=20
    aggregate.update(paid=2*used,primitives=4*used)
    assert aggregate["released"]+len(scheduled)==200
    after,before=snapshots[1],snapshots[0]
    losses={form:before[form]-after[form] for form in OLD_FORMS}
    return {"total":aggregate,"phases":stats,"losses":losses,"panels":snapshots,
            "scheduled":list(scheduled.values()),"training_fields":costs}


def check_program(args):
    seed,mode,forms,parameters,row=args
    scenes=fixture_forms(seed,forms)
    snapshots={}
    for tag,bill in row.items():
        split=tag.split(":")
        kind=split[0]
        if mode=="fit":
            fee,weight=map(float,split[1:])
            quota=20
        else:
            quota=int(split[1])
            fee,weight=parameters.get(kind,(0.,0.))
        verified=assay(seed,scenes,forms,kind,fee,weight,quota,bill)
        assert all(verified["total"][k]==v for k,v in bill["scores"].items())
        snapshots[tag]=verified
    return snapshots


def audit_program(args):
    fit,held=(read(args.folder/x) for x in ("fit.json","results.json"))
    seed_paths=[args.folder/name for name in ("fit-seeds.txt","test-seeds.txt")]
    a,b=[list(map(int,path.read_text().split())) for path in seed_paths]
    assert len(a)==len(set(a))==12 and len(b)==len(set(b))==24 and not set(a)&set(b)
    assert fit["seeds"]==a and held["seeds"]==b and fit["parameters"]==held["parameters"]
    assert fit["seed_sha"]==digest(seed_paths[0]) and held["seed_sha"]==digest(seed_paths[1])
    assert held["fit_sha"]==digest(args.folder/"fit.json")
    totals={}
    samples=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mode,forms,record in (("fit",DEV,fit),("test",HELD,held)):
            aggregate=defaultdict(Counter)
            readings=[(s,mode,forms,fit["parameters"],h) for s,h in zip(record["seeds"],record["runs"],strict=True)]
            for index,verified in enumerate(pool.map(check_program,readings)):
                for method,trial in verified.items():
                    aggregate[method].update(trial["total"])
                if mode=="test":
                    samples.append(verified)
                print("replay",mode,index,flush=True)
            assert all(aggregate[k][m]==v for k,g in record["totals"].items() for m,v in g.items())
            totals[mode]=aggregate
    chosen={}
    for tag in fit["totals"]:
        method,*numbers=tag.split(":")
        config=list(map(float,numbers))
        marker=(totals["fit"][tag]["first"],-config[0],-config[1])
        if method not in chosen or marker>chosen[method][0]:
            chosen[method]=(marker,config)
    assert {k:v[1] for k,v in chosen.items()}==fit["parameters"]
    primary="guard-retain:20" if fit.get("reserved") else "retain:20"
    comparisons=sorted(k for k in totals["test"] if k.endswith(":20") and k!=primary)
    top=max(comparisons,key=lambda k:totals["test"][k]["first"])
    names=[*comparisons,primary]
    paired=np.asarray([[v[m]["total"]["first"] for m in names] for v in samples])
    rng=np.random.default_rng(1061143)
    draws=paired[rng.integers(0,len(samples),(30000,len(samples)))].sum(axis=1)
    differences=(draws[:,-1]-draws[:,:-1].max(axis=1))*100/(500*len(samples))
    segment={}
    for name in names:
        segment[name]=[
            {"first":sum(v[name]["phases"][i]["first"] for v in samples),
             "certificates":sum(v[name]["phases"][i].get("certificates",0) for v in samples)}
            for i in range(20)]
    return {"total":totals["test"],"top":top,"primary":primary,
            "pp_interval":np.quantile(differences,[.025,.975]).tolist(),
            "attained":{k:v["qualified"]>=432 for k,v in totals["test"].items()},
            "segment":segment,"parameters":held["parameters"],
            "worst_old":{m:max(max(v[m]["losses"].values()) for v in samples) for m in samples[0]},
            "raw_sha":digest(args.folder/"results.json")}


def audit_physical(args):
    public=read(args.folder/"public.json")
    hidden=read(args.folder/"verifier.json")
    registered=read(args.folder/"method.json")
    trial=read(args.result)
    assert registered["truth"]==digest(args.folder/"verifier.json")
    assert registered["public"]==digest(args.folder/"public.json")
    assert trial["method"]==digest(args.folder/"method.json")
    assert set(trial["runs"])==set(public["arms"])
    verification={}
    for arm,trace in trial["runs"].items():
        method,fraction=arm.split(":")
        fee,weight=public["parameters"].get(method,(0.,0.))
        gate="none"
        if method=="adaptive-ordinary":
            method="adaptive-gain"
            fee=public["ordinary"]["candidate_fee"]
            gate=public["ordinary"]["gate"]
        elif method=="adaptive-gain":
            fee=public["ordinary"]["matched_fee"]
        out=assay(hidden["seed"],hidden["data"],HELD,method,fee,weight,int(fraction),trace,True,gate)
        assert trace["queued"]==out["scheduled"]
        cold=trace["checkpoints"]
        assert len(cold)==1
        storage=args.scratch/arm.replace(":","-")
        saved=read(storage/"state.json")
        bytes_={name:(storage/name).read_bytes() for name in saved["weights"]}
        assert saved["clock"]==10 and snapshot_hash(bytes_)==saved["weights"]==cold[0]["hashes"]
        assert saved["entries"]==trace["cycles"][9]["entries"]
        assert read(storage/"controller.json")==cold[0]["learning"]
        segments=trace["metering"]
        assert len(segments)==2 and segments[0]["pid"]!=segments[1]["pid"]
        bills=[]
        for group,steps in zip(segments,out.pop("training_fields"),strict=True):
            reads={int(k):v for k,v in group["fields"].items()}
            lengths=group["token_lengths"]
            assert len(lengths)==6 and sum(reads.values())==group["probe_calls"]
            assert group["done"] and group["steps_per_field"]==4
            bills.append({"backward":sum(steps.values()),"coefficient_forwards":sum(reads.values())+6,
                          "training_tokens":sum(lengths[k]*v for k,v in steps.items()),
                          "inference_tokens":sum(lengths[k]*v for k,v in reads.items())+sum(lengths),
                          "peak_bytes":group["peak_bytes"],"parameters":group["adapter_parameters"]})
        assert sum(y["backward"] for y in bills)==8*(int(fraction)+out["total"]["ordinary_writes"])
        verification[arm]=out|{"billing":bills,"seconds":trace["seconds"],"cold_exact":True}
        print(arm,out["total"],"loss",out["losses"],"usage",bills,flush=True)
    return {"reports":verification,"raw_sha":digest(args.result)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("program","physical"))
    for path in ("folder","result","scratch","output"):
        p.add_argument("--"+path,type=Path)
    p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    report=(audit_program if args.mode=="program" else audit_physical)(args)
    save_json(args.output,report)


if __name__=="__main__":
    main()
