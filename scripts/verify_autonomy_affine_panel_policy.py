"""Independently reproduce panel decisions and measure paid qualifications."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import partial
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

from scripts.autonomy_online_neural_controller import snapshot_hash
from scripts.run_autonomy_affine_recombined_factors import DEV, HELD, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_recombined_factors import SCOPE
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay, next_action, packages, projected_panel, start_p
from scripts.verify_autonomy_physical_affine_capacity import OLD_TICKS

PROBABILITIES=np.array([
    float(Fraction(sum(comb(right,k)*comb(30-right,24-k) for k in range(18,25)),comb(30,24)))
    for right in range(31)
])


@lru_cache(maxsize=2)
def matrices(forms):
    ground=np.array([SCOPE[label,t] for label in forms for t in range(5)]).T
    profiles,labels=np.unique(ground,axis=0,return_inverse=True)
    return ground,profiles,labels


def projection(p,forms):
    _,profiles,labels=matrices(forms)
    weights=np.bincount(labels,weights=p,minlength=len(profiles))
    live=np.flatnonzero(weights)
    form=profiles[live]
    mass=weights[live]
    modal=tuple(int(np.argmax(np.round(np.bincount(channel,weights=mass,minlength=5),11)))
                for channel in form.T)
    group=np.lexsort((live,-np.round(mass,12)))[:16]
    common=[modal]
    common.extend(tuple(v) for v in form[group])
    likelihood=[float(mass @ PROBABILITIES[np.count_nonzero(form==t,axis=1)]) for t in common]
    best=int(np.argmax(np.round(likelihood,12)))
    return [int(v) for v in common[best]],likelihood[best]


def panel(p,forms):
    return projection(p,forms)[0]


def future(p,forms,role):
    value=0.
    for k in np.unique(STATES[p>0,role]):
        _,chance=projection(np.where(STATES[:,role]==k,p,0),forms)
        value+=chance
    return value


def review_rescue(step,epoch,p,used,cap,fee,weight,forms,ports,memory,age,cert,launch=None):
    if len(cert)==2:
        return None,"local-cap"
    must=cap-used>2*(19-epoch)
    target=3+round((epoch-2)*(cap-3)/17)
    if used>=target+1 and not must:
        return None,"reserve"
    _,present=projection(p,forms)
    if step==0 and not must:
        uncertain=sum(float(np.bincount(STATES[:,k],weights=p,minlength=20).max())<.85 for k in range(3))
        if uncertain<2:
            early=False
            if launch is not None:
                band=int(present>=.15)+int(present>=.55)+int(present>=.88)
                n,hit=launch.get(f"{uncertain}|{band}|{int(epoch>=10)}",(0,0))
                if n<6:
                    n,hit=launch.get(f"{uncertain}|{band}",(0,0))
                early=n>=6 and (hit+2)/(n+4)>=.62
            if not early:
                return None,"wait-ordinary"
    if present>=fee and not must:
        return None,"qualified-projection"
    if step==14 and used>=target-1 and not must:
        return None,"hold-end"
    viable=[k for k in range(3) if k not in cert]
    accuracy=packages(p,viable,forms)
    change={k:future(p,forms,k)-present for k in viable}
    remaining=len(set(range(step+2,25))-OLD_TICKS)/19
    selected=min(viable,key=lambda k:(-round(.45*accuracy[k]*remaining+.55*change[k],5),
                                      ports[k] in memory,-age[ports[k]],k))
    if must:
        return selected,"settle"
    if cert and change[selected]<weight:
        return None,"small-rescue"
    return selected,"rescue" if cert else "best-gain"


def decide(step,epoch,p,used,cap,mode,fee,weight,forms,ports,memory,written,age,cert,launch=None):
    if mode=="rescue" and epoch>=3 and used<cap:
        return review_rescue(step,epoch,p,used,cap,fee,weight,forms,ports,memory,age,cert,launch)
    if mode not in ("panel-stop","panel-plan") or epoch<3 or used>=cap:
        return next_action(step,epoch,p,used,cap,mode,fee,weight,forms,ports,memory,written,age,cert)
    if step:
        return None,"fixed-clock"
    _,start=projection(p,forms)
    right=packages(p,(0,1,2),forms)
    outcomes={}
    if mode=="panel-plan":
        outcomes={i:future(p,forms,i) for i in right}
        scores={i:weight*score+(1-weight)*(outcomes[i]-start) for i,score in right.items()}
    else:
        scores=right
    selected=min(scores,key=lambda j:(-round(scores[j],5),ports[j] in memory,-age[ports[j]],j))
    if cap-used==20-epoch:
        return selected,"horizon-settle"
    boundary=4+round((epoch-2)*(cap-3)/17)
    if used>=boundary:
        return None,"reserve"
    value=outcomes[selected] if outcomes else future(p,forms,selected)
    threshold=.08 if mode=="panel-stop" else .12
    if start>=fee and value-start<threshold and right[selected]<.08:
        return None,"panel-stop"
    return selected,"best-gain"


def policy(tag,staged,prior,control,registration):
    mode,n=tag.split(":")[:2]
    gate=prior["gate"]
    if staged:
        return "panel-"+mode,16,float(n),float(tag.split(":")[2]),gate,panel
    quota=int(n)
    output=panel
    if mode.startswith("screened-"):
        output=panel if mode.endswith("-panel") else projected_panel
        return "screened-gain",quota,prior["threshold"],0.,gate,output
    if mode in ("panel-acquisition","panel-plan","panel-stop"):
        method="panel-stop" if mode=="panel-stop" else "panel-plan"
        name=method[6:]
        if mode=="panel-acquisition":
            output=projected_panel
        return method,quota,*registration[name],gate,output
    if mode=="fixed-ordinary":
        return "gain-fixed",quota,0.,0.,gate,projected_panel
    if mode=="fixed":
        return "gain-fixed",quota,0.,0.,"none",panel
    if mode=="random":
        return mode,quota,0.,0.,"none",projected_panel
    assert mode=="guard-risk"
    return mode,quota,*control["guard-risk"],"none",panel


def replay_one(req):
    seed,staged,trials,prior,control,config=req
    forms=DEV if staged else HELD
    samples=fixture_forms(seed,forms)
    scores={}
    for tag,trial in trials.items():
        if tag.startswith("rescue:"):
            mode,quota,gate,project="rescue",16,prior["gate"],panel
            fee,weight=map(float,tag.split(":")[1:]) if staged else config["rescue"]
        else:
            mode,quota,fee,weight,gate,project=policy(tag,staged,prior,control,config)
        checked=assay(seed,samples,forms,mode,fee,weight,quota,trial,gate=gate,projection=project,selector=decide)
        assert all(checked["total"][k]==v for k,v in trial["scores"].items())
        scores[tag]=checked
    return scores


def program(args):
    fit,hold=[read(args.folder/name) for name in ("fit.json","results.json")]
    prior,control=read(args.prior),read(args.control)
    assert fit["prior_sha"]==hold["prior_sha"]==digest(args.prior)
    assert fit["control_sha"]==hold["control_sha"]==digest(args.control)
    assert hold["fit_sha"]==digest(args.folder/"fit.json") and fit["chosen"]==hold["chosen"]
    rescue=args.panel is not None
    focus=read(args.panel) if rescue else None
    if rescue:
        assert fit["panel_sha"]==hold["panel_sha"]==digest(args.panel)
        assert focus["prior_sha"]==digest(args.prior) and focus["control_sha"]==digest(args.control)
    config=focus["chosen"]|{"rescue":fit["chosen"]} if rescue else fit["chosen"]
    totals={}
    individual=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group,data,size in (("fit",fit,12),("test",hold,24)):
            seeds_file=args.folder/f"{group}-seeds.txt"
            seeds=list(map(int,seeds_file.read_text().split()))
            assert data["seeds"]==seeds and len(seeds)==len(set(seeds))==size
            assert data["seed_sha"]==digest(seeds_file)
            assert not set(seeds)&set(prior["seeds"]+control["seeds"])
            if rescue:
                assert not set(seeds)&set(focus["seeds"])
            if group=="test":
                assert not set(seeds)&set(fit["seeds"])
            agg=defaultdict(Counter)
            req=[(seed,group=="fit",k,prior["chosen"],control["parameters"],config)
                 for seed,k in zip(seeds,data["runs"],strict=True)]
            for index,output in enumerate(pool.map(replay_one,req)):
                for k,v in output.items():
                    agg[k].update(v["total"])
                    agg[k]["qualifying_histories"]+=v["total"]["qualified"]>=18
                if group=="test":
                    first=output["screened-ordinary:16"]["total"]
                    joint=output["screened-panel:16"]["total"]
                    assert (first["first"],first["paid"],first["ordinary_writes"])==(joint["first"],joint["paid"],joint["ordinary_writes"])
                    assert output["panel-acquisition:16"]["total"]["first"]==output["panel-plan:16"]["total"]["first"]
                    individual.append(output)
                print("replay",group,index,flush=True)
            assert all(agg[k][q]==v for k,score in data["totals"].items() for q,v in score.items())
            totals[group]=agg
    frozen={}
    for tag,v in totals["fit"].items():
        family,fee,weight=tag.split(":")
        rank=v["qualifying_histories"],v["qualified"],v["first"],float(fee),float(weight)
        if family not in frozen or rank>frozen[family]:
            frozen[family]=rank
    verified_configuration={k:list(v[-2:]) for k,v in frozen.items()}
    assert (verified_configuration["rescue"] if rescue else verified_configuration)==fit["chosen"]
    outcome=totals["test"]
    candidate="rescue:16" if rescue else "panel-plan:16"
    priced=sorted(k for k in outcome if k.endswith(":16") and k!=candidate)
    strongest=max(priced,key=lambda k:outcome[k]["first"])
    keys=list(outcome)
    def paired(data,left,right,metric,denominator):
        table=np.array([[s[k]["total"][metric] for k in keys] for s in data])
        random=np.random.default_rng(410344)
        selected=table[random.integers(0,len(data),(30000,len(data)))].sum(axis=1)
        a=selected[:,keys.index(left)]
        b=selected[:,[keys.index(k) for k in right]].max(axis=1)
        return np.quantile((a-b)*100/denominator,[.025,.975]).tolist()
    result={"totals":outcome,"chosen":fit["chosen"],"strongest":strongest,
            "first_same_pp95":paired(individual,candidate,priced,"first",12000),
            "output_only_qualification_pp95":paired(individual,"screened-panel:16",["screened-ordinary:16"],"qualified",480),
            "plan_vs_screen_qualification_pp95":paired(individual,candidate,["screened-panel:16"],"qualified",480),
            "attained":{k:v["qualified"]>=432 for k,v in outcome.items()},
            "old_worst":{k:max(max(r[k]["losses"].values()) for r in individual) for k in keys},
            "raw_sha":digest(args.folder/"results.json")}
    if rescue:
        result["rescue_vs_screen_qualification_pp95"]=paired(
            individual,candidate,["screened-panel:16"],"qualified",480)
    return result


def reconstruct_launch(base):
    assert "fit_sha" not in base
    fee,weight=base["chosen"]
    tag=f"rescue:{fee}:{weight}"
    counts,used=Counter(),Counter()
    for seed,source in zip(base["seeds"],base["runs"],strict=True):
        states=fixture_forms(seed,DEV)
        memory={}
        for i,(state,event) in enumerate(zip(states,source[tag]["cycles"],strict=True)):
            if event["ticks"][0].get("decision")=="wait-ordinary":
                p=start_p(state["slots"],memory)
                qualifies=projection(p,DEV)[1]
                band=int(qualifies>=.15)+int(qualifies>=.55)+int(qualifies>=.88)
                assigned=sum(np.bincount(STATES[:,j],weights=p,minlength=20).max()<.85 for j in range(3))
                assert assigned<2
                keys=(f"{assigned}|{band}",f"{assigned}|{band}|{int(i>=10)}")
                later="proof" in {k for tick in event["ticks"][1:] for k in tick}
                counts.update(keys)
                if later:
                    used.update(keys)
            memory={k:tuple(v) for k,v,_ in event["stored"]}
    return {k:[counts[k],used[k]] for k in sorted(counts)}



def physical_checkpoint(row,trial,quota,dir_):
    assert row["scheduled"]==trial["queued"]
    found=row["total"]
    assert found["paid"]==quota*2 and found["certificates"]+found["ordinary_writes"]<=20
    state=read(dir_/"state.json")
    assert len(trial["checkpoints"])==1
    ck=trial["checkpoints"][0]
    assert state["clock"]==10 and state["entries"]==trial["cycles"][9]["entries"]
    assert snapshot_hash({k:(dir_/k).read_bytes() for k in state["weights"]})==state["weights"]==ck["hashes"]
    assert read(dir_/"controller.json")==ck["learning"]
    meters=trial["metering"]
    assert len(meters)==2 and meters[0]["pid"]!=meters[1]["pid"]
    costs=[]
    for m,train in zip(meters,row.pop("training_fields"),strict=True):
        seen={int(k):v for k,v in m["fields"].items()}
        count=m["token_lengths"]
        assert m["done"] and m["steps_per_field"]==4 and sum(seen.values())==m["probe_calls"]
        costs.append({"training_tokens":sum(count[k]*v for k,v in train.items()),
                      "inference_tokens":sum(count[k]*v for k,v in seen.items())+sum(count),
                      "backward":sum(train.values()),"parameters":m["adapter_parameters"],
                      "peak_bytes":m["peak_bytes"]})
    assert sum(r["backward"] for r in costs)==8*(found["certificates"]+found["ordinary_writes"])
    return row|{"billing":costs,"seconds":trial["seconds"],"cold_exact":True}


def physical(args):
    registration=read(args.folder/"method.json")
    public=read(args.folder/"public.json")
    source=read(args.folder/"verifier.json")
    actual=read(args.result)
    assert actual["method"]==digest(args.folder/"method.json")
    assert registration["public"]==digest(args.folder/"public.json")
    assert registration["truth"]==digest(args.folder/"verifier.json")
    assert set(actual["runs"])==set(public["arms"])
    launch=None
    if "rescue" in registration:
        assert args.rescue is not None and registration["rescue"]==digest(args.rescue)
        training=read(args.rescue)
        launch=reconstruct_launch(training)
        assert launch==public["launch"] and training["chosen"]==public["rescue"]
        assert source["seed"] not in training["seeds"]
    output={}
    for tag,trial in actual["runs"].items():
        choose=decide
        if tag=="learned-launch:16":
            assert launch is not None
            mode,quota,gate,project="rescue",16,public["screened"]["gate"],panel
            fee,weight=public["rescue"]
            choose=partial(decide,launch=launch)
        else:
            mode,quota,fee,weight,gate,project=policy(tag,False,public["screened"],
                                                      {"guard-risk":public["fixed"]},public["panel"])
        row=assay(source["seed"],source["data"],HELD,mode,fee,weight,quota,trial,True,gate,project,choose)
        output[tag]=physical_checkpoint(row,trial,quota,args.scratch/tag.replace(":","-"))
        print(tag,row["total"],flush=True)
    return {"reports":output,"raw_sha":digest(args.result)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("program","physical"))
    for n in ("folder","prior","control","output","result","scratch","panel","rescue"):
        p.add_argument("--"+n,type=Path)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    save_json(a.output,(program if a.mode=="program" else physical)(a))


if __name__=="__main__":
    main()
