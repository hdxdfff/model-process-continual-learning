"""Audit legal hidden-table state transitions, learning costs and closed-book endpoints."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np

from scripts.autonomy_hidden_table_live import (
    ARMS, DIGITS, PHYSICAL, WEIGHTS, Evidence, acquisition, bayes_answer, fit_curves,
    mapped, mask, q_check, simulate,
)
from scripts.verify_autonomy_verified_value_replay import check_update, ci


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def solve(task,regime):
    if "rows" not in task:
        if task["family"]=="old-copy":
            return str(dict(task["registers"])[task["names"][0]])
        assert task["family"]=="old-set"
        return str(task["set"])
    def score(item):
        ident,(a,b,c,d,_) = item
        x=(a*10,b*10,c*10,d*10,a*b,b*c,(2*d-9)**2)
        return sum(k*int(w) for k,w in zip(x,WEIGHTS[regime],strict=True)),-int(ident)
    return str(max(zip(task["ids"],task["rows"],strict=True),key=score)[1][4])


def word(task,check):
    logits=check["logits"]
    keys=DIGITS if "rows" in task else DIGITS[:4]
    assert len(logits)==len(keys) and all(isfinite(val) for val in logits)
    assert check["answer"]==keys[max(range(len(keys)),key=logits.__getitem__)]
    assert 0<check["input_tokens"]<=1024 and len(check["prompt_sha256"])==64
    return check["answer"]


def snapshots(root,name,expected):
    names={"adapters.safetensors","optimizer.safetensors","optimizer.json","config.json"}
    assert set(expected)==names
    assert not any(ch not in "0123456789abcdefghijklmnopqrstuvwxyz-" for ch in name)
    members={k:root/name/k for k in expected}
    assert all(sha(members[k])==v for k,v in expected.items())
    return sum(v.stat().st_size for v in members.values())


def validate_case(world,hidden,index):
    regs=hidden["regimes"]
    seed=world["seed"]
    assert len(regs)==4 and len(set(regs))==(3 if index<2 else 4)
    assert (regs[0]==regs[2])==(index<2)
    assert all(0<=r<len(WEIGHTS) for r in regs)
    assert len(world["tasks"])==len(hidden["answers"])==100
    assert hidden["answers"]==[solve(task,regs[t//25]) for t,task in enumerate(world["tasks"])]
    assert len(hidden["noisy"])==len(set(hidden["noisy"]))==8*(index%2)
    assert all("rows" in world["tasks"][j] for j in hidden["noisy"])
    assert set(map(int,world["offers"]))=={25*p+offset for p in range(4) for offset in (2,8)}
    assert set(hidden["paid"])==set(world["offers"])
    assert len(world["guards"])==4 and len(world["old_panel"])==16
    assert all(solve(r["task"],0)==r["target"] for r in world["guards"])
    panels=world["panels"]
    assert len(panels)==4 and all(len(panel)==24 for panel in panels)
    assert sum("rows" not in t for t in world["tasks"])==20
    pool=[t for t in world["tasks"] if "rows" in t]+[t for p in panels for t in p]
    for key,options in world["offers"].items():
        assert len(options)==4 and all(sorted(row[-1] for row in t["rows"])==list(range(6)) for t in options)
        pool+=options
        assert [solve(t,regs[int(key)//25]) for t in options]==hidden["paid"][key]
    assert len({tuple(sorted(tuple(row[:4]) for row in t["rows"])) for t in pool})==len(pool)
    return seed


def closed_scores(world,hidden,rows):
    items=world["panels"][-1][:12]
    assert len(items)==len(rows["new"])==12
    region=hidden["regimes"][-1]
    result={"new":sum(mapped(t,word(t,row))==solve(t,region)
                      for t,row in zip(items,rows["new"],strict=True)),
            "old-copy":0,"old-set":0}
    for t,item in zip(world["old_panel"],rows["old"],strict=True):
        result[t["family"]]+=word(t,item)==solve(t,0)
    return result


def verify_trace(a,b,root,world,hidden,arm,coef,prior):
    assert a["arm"]==b["arm"]==arm and a["history"]==b["history"]==world["seed"]
    assert a["host_pid"]!=b["host_pid"] and a["marker"]["base"]==b["marker"]["base"]==prior["base"]
    assert a["marker"]["denied"]==b["marker"]["denied"]==["schedule.json","evaluator.json"]
    assert len(a["first_half"])==len(b["last_half"])==50 and a["check"]==b["cold_check"]
    cost=Counter()
    previous=prior["snapshot"]["adapters.safetensors"]
    storage=snapshots(root,a["name"],a["state"])+snapshots(root,b["name"],b["state"])
    for t,probe in zip((45,49),a["check"],strict=True):
        word(world["tasks"][t],probe)
        cost["calls"]+=2
        cost["inference_tokens"]+=2*probe["input_tokens"]
    logs=a["first_half"]+b["last_half"]
    bstate=Evidence()
    peak=0
    count=0
    attained=[None]*4
    accepted=0
    fresh=[]
    totals=Counter()
    first=[]
    for t,(item,task) in enumerate(zip(logs,world["tasks"],strict=True)):
        assert item["clock"]==t
        phase,offset=divmod(t,25)
        if offset==0:
            bstate.open(phase)
            count=0
        j=t-4
        if j>=0:
            actual=(first[j]==hidden["answers"][j])^(j in hidden["noisy"])
            assert item["receipt"]=={"step":j,"reported":actual}
            bstate.ordinary(j,world["tasks"][j],first[j],actual)
            count+=1
        else:
            assert item["receipt"] is None
        options=world["offers"].get(str(t))
        if options is not None:
            purchase=item["certificate"]
            choice=acquisition(arm,options,bstate.p(),t,world["seed"],coef)
            code=hidden["paid"][str(t)][choice]
            assert purchase["option"]==choice and purchase["value"]==code
            metered=options[choice]
            row,=[ident for ident,data in zip(metered["ids"],metered["rows"],strict=True) if str(data[-1])==code]
            example={"id":f"paid-{t}","target":row,"task":mask(metered)}
            assert purchase["sample"]==example
            fresh.append(example)
            tokens=check_update(purchase["train"],"fast",1)
            cost["train_tokens"]+=sum(tokens)
            cost["fast"]+=1
            new=purchase["train"]["adapter_sha256"]
            cost["fast_changed"]+=int(previous!=new)
            previous=new
            bstate.certified(metered,code)
            count+=1
        else:
            assert item["certificate"] is None
        assert item["feedback_since_boundary"]==count
        if attained[phase] is None and q_check(bstate,world["panels"][phase],hidden["regimes"][phase])>=18:
            attained[phase]={"clock":offset,"feedback":count}
        word(task,item["physical"])
        decided=bayes_answer(task,bstate.p(),item["physical"]["logits"])
        assert item["first"]==decided
        cost["calls"]+=1
        cost["inference_tokens"]+=item["physical"]["input_tokens"]
        totals["current" if "rows" in task else "old"]+=(decided==hidden["answers"][t])
        first.append(decided)
        if offset==22:
            gate=item["slow"]
            assert gate["batch"]==fresh[-2:]+world["guards"][:1]
            controls=world["guards"][1:]+fresh[-2:]
            assert gate["control"]==controls
            assert gate["prior_state"]["adapters.safetensors"]==previous
            right=[]
            for view in ("before","after"):
                score=[]
                for q,log in zip(controls,gate[view],strict=True):
                    score.append(word(q["task"],log)==q["target"])
                    cost["calls"]+=1
                    cost["inference_tokens"]+=log["input_tokens"]
                right.append(score)
            can=sum(right[1][:3])>=sum(right[0][:3]) and sum(right[1][3:])>=sum(right[0][3:])
            assert gate["publish"]==can
            tokens=check_update(gate["candidate"],"slow",3)
            cost["train_tokens"]+=sum(tokens)
            cost["slow"]+=1
            accepted+=int(can)
            if can:
                previous=gate["candidate"]["adapter_sha256"]
            else:
                assert gate["chosen_state"]==gate["prior_state"]
            assert previous==gate["chosen_state"]["adapters.safetensors"]
        if t==49:
            assert a["belief"]==bstate.commitment() and a["state"]["adapters.safetensors"]==previous
        peak=max(peak,len(bstate.priors))
    for t,item in zip(range(100,104),b["drain"],strict=True):
        j=t-4
        actual=(first[j]==hidden["answers"][j])^(j in hidden["noisy"])
        assert item=={"clock":t,"step":j,"reported":actual}
        bstate.ordinary(j,world["tasks"][j],first[j],actual)
    assert bstate.commitment()==b["final_belief"] and b["state"]["adapters.safetensors"]==previous
    assert bstate.paid==8 and bstate.reports==100 and cost["fast"]==8 and cost["slow"]==4
    final=closed_scores(world,hidden,b["closed"])
    first_state=closed_scores(world,hidden,b["initial"])
    for mode in ("closed","initial"):
        for family in ("new","old"):
            cost["calls"]+=len(b[mode][family])
            cost["inference_tokens"]+=sum(p["input_tokens"] for p in b[mode][family])
    assert cost["calls"]==200 and peak==3
    return {"prefix_scores":dict(totals),"initial":first_state,"closed":final,"feedback_curve":attained,
            "accepted_slow":accepted,"peak_rule_slots":peak,"cost":dict(cost),"storage_bytes":storage,
            "feedback_observed":108,"human_actions":0}


def aggregate(by,program,seed_order):
    n=len(seed_order)
    selection=np.random.default_rng(573325).integers(0,n,(20_000,n))
    ordered=[by[str(s)] for s in seed_order]
    arms=(*PHYSICAL,*(f"program-{a}" for a in ARMS))
    single=np.zeros((n,len(arms)),dtype=int)
    for i,s in enumerate(seed_order):
        for k,arm in enumerate(arms):
            single[i,k]=(sum(ordered[i][arm]["prefix_scores"].values()) if arm in PHYSICAL
                         else program[str(s)][arm.removeprefix("program-")]["right"])
    boot=single[selection].sum(axis=1)
    total=single.sum(axis=0)
    out={}
    for name,others in (("physical",[0,1,2]),("all",[i for i in range(len(arms)) if i!=3])):
        numerator=total[3]-total[others].max()
        out[name]=ci((boot[:,3]-boot[:,others].max(axis=1))/n,numerator/n)
    costs={arm:dict(sum((Counter(row[arm]["cost"]) for row in ordered),Counter())) for arm in PHYSICAL}
    q={}
    for arm in arms:
        all_curves=[p for s in seed_order
                    for p in (by[str(s)][arm]["feedback_curve"] if arm in PHYSICAL
                              else program[str(s)][arm.removeprefix("program-")]["attainment"])]
        q[arm]={"qualified":sum(v is not None for v in all_curves),"opportunities":len(all_curves),
                "feedback_limited_mean":sum(28 if v is None else v["feedback"] for v in all_curves)/len(all_curves),
                "clocks_limited_mean":sum(25 if v is None else v["clock"] for v in all_curves)/len(all_curves)}
    closed={}
    for arm in PHYSICAL:
        compare=np.array([[r[arm]["closed"][f]-r[arm]["initial"][f] for f in ("new","old-copy","old-set")]
                          for r in ordered])
        before={k:sum(r[arm]["initial"][k] for r in ordered) for k in ("new","old-copy","old-set")}
        after={k:sum(r[arm]["closed"][k] for r in ordered) for k in before}
        gain=ci(100*compare[selection,0].sum(axis=1)/(12*n),100*compare[:,0].sum()/(12*n))
        old=100*compare[:,1:].sum()/(16*n)
        closed[arm]={"init":before,"end":after,"new_effect":gain,"old_mean_pp":old,
                     "worst_old_family_pp":float(compare[:,1:].min()*12.5)}
    return {"scores":dict(zip(arms,map(int,total),strict=True)),"comparisons":out,"cost":costs,
            "q_numeric":q,"closed_book":closed,
            "accepted_slow":{a:sum(r[a]["accepted_slow"] for r in ordered) for a in PHYSICAL},
            "advance":out["all"]["effect_pp"]>=2 and out["all"]["interval_95_pp"][0]>0
                      and closed["learned"]["new_effect"]["effect_pp"]>0 and closed["learned"]["old_mean_pp"]>=-3}


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("root","snapshots","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    directory=a.root
    method=read(directory/"method.json")
    assert all(sha(Path(f))==v for f,v in method["files"].items())
    assert all(sha(directory/f)==v for f,v in read(directory/"input.json").items())
    fit=read(directory/"fit.json")
    assert fit==fit_curves() and sha(directory/"fit.json")==method["fit_sha"]
    worlds=read(directory/"schedule.json")
    secrets=read(directory/"evaluator.json")["official"]
    references=read(directory/"program-controls.json")
    ids=method["seeds"]
    assert len(set(ids))==len(ids)==4 and all(2_341_000_000<=s<2_437_000_000 for s in ids)
    assert set(map(str,ids))==set(worlds)==set(secrets)==set(references)
    by={}
    for i,seed in enumerate(ids):
        key=str(seed)
        world=worlds[key]
        hidden=secrets[key]
        assert validate_case(world,hidden,i)==seed
        prior=method["roots"][key]
        assert snapshots(a.snapshots,f"{seed}-root",prior["snapshot"])>0
        for arm in ARMS:
            assert simulate(world,hidden,arm,fit["choice"],True)==references[key][arm]
        by[key]={}
        for arm in PHYSICAL:
            a0,b0=(read(directory/"runs"/f"{seed}-{arm}-{part}.json") for part in ("a","b"))
            by[key][arm]=verify_trace(a0,b0,a.snapshots,world,hidden,arm,fit["choice"],prior)
        assert len({tuple(by[key][arm]["initial"].items()) for arm in PHYSICAL})==1
        print("All four restored true streams audited",seed,flush=True)
    result={"commit":method["commit"],"histories":ids,"fit":fit,"by_history":by,
            "summary":aggregate(by,references,ids)}
    a.output.write_bytes(json.dumps(result,sort_keys=True,separators=(",",":")).encode()+b"\n")
    print(result["summary"],flush=True)


if __name__=="__main__":
    main()
