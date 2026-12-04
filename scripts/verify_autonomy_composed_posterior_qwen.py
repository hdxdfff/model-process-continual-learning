"""Verify the billed GPU readouts, causal outcomes, and compressed skills."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import independent_answer, make_world, stamp
from scripts.run_autonomy_composed_posterior_qwen import (
    ARMS, BATCH, BIAS, PART, RANGE, STEPS, calls, committed, layout, prompt, segment,
)
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_composed_acquisition import compare_feedback, resign
from scripts.verify_autonomy_verified_value_replay import ci, read


def independent_score(cards, captured, model):
    scope,points,scale,packed=model
    scale_num,den=scale.as_integer_ratio()
    weights=[byte>>offset&15 for byte in bytes.fromhex(packed) for offset in (0,4)]
    assert sum(weights)==15 and len(points)==8
    total=0
    for row,physical in zip(cards,captured,strict=True):
        assert row["selectors"]==scope
        view=row["table"]
        logits=physical["logits"]
        center=sum(logits)/len(logits)
        scores=[]
        for r,label,val in zip(view["rows"],view["ids"],logits,strict=True):
            a,b,c,d,code=r
            axes=(90*a,90*b,90*c,90*d,10*a*b,10*b*c,10*(2*d-9)**2)
            shift=BIAS*min(max((val-center)/3.,-1.),1.)-int(label)/100_000.
            scaled=int(round(shift*10**10))
            scores.append((axes,scaled,code))
        wins=[0]*6
        for theta,count in zip(points,weights,strict=True):
            if count:
                _,_,code=max(scores,key=lambda y:
                    sum(a*b for a,b in zip(theta,y[0],strict=True))*scale_num*10**10+y[1]*810*den)
                wins[code]+=count
        total+=wins.index(max(wins))==row["expected"]
    return total


def validate_capture(world, artifact, stop, device):
    start=0 if stop==PART else PART
    plan=layout(world,start,stop)
    assert (artifact["stop"],artifact["device"])==(stop,device)
    assert artifact["keys"]==list(plan.keys())
    assert artifact["request"]==stamp([prompt(v) for v in plan.values()])
    readouts=artifact["result"]
    records=readouts["records"]
    assert len(records)==len(plan)
    physical=Counter()
    logical=Counter()
    for items,tokens in readouts["batches"]:
        assert 1<=items<=BATCH and 0<tokens<=768
        physical[tokens]+=items
    for row in records:
        assert len(bytes.fromhex(row["prompt"]))==32 and len(row["logits"])==6
        assert np.isfinite(row["logits"]).all()
        logical[row["tokens"]]+=1
    assert physical==logical
    return {"requests":len(plan),"batches":len(readouts["batches"]),
            "tokens":sum(k*v for k,v in physical.items()),"peak":readouts["peak_allocated"]}


def metrics(stories, method):
    n=len(stories)
    rng=np.random.default_rng(method["bootstrap"])
    idx=rng.integers(0,n,(20000,n))
    values={}
    for arm in ARMS:
        rows=[s["arms"][arm] for s in stories]
        before=[sum(r["uncompressed"][:-1]) for r in rows]
        end=[sum(r["final"][:-1]) for r in rows]
        all_final=[sum(r["final"]) for r in rows]
        erased=[sum(r["erased"]) for r in rows]

        def paired(first,last,den):
            delta=np.asarray(last)-first
            return ci(100*delta[idx].sum(axis=1)/den,100*delta.sum()/den)

        worst=min((after-former,s["seed"],i) for s,r in zip(stories,rows,strict=True)
                  for i,(former,after) in enumerate(zip(r["uncompressed"][:-1],r["final"][:-1],strict=True)))
        values[arm]={"first":[r["scores"]["first"] for r in rows],
                     "old":[sum(before),sum(end)],"retention":paired(before,end,n*19*24),
                     "worst":[worst[1],worst[2],round(worst[0]*100/24,9)],
                     "no_retrieval":[sum(all_final),sum(erased)],"parameter":paired(erased,all_final,n*20*24),
                     "paid":sum(r["cost"].get("paid",0) for r in rows),
                     "passes":sum(r["cost"].get("passes",0) for r in rows),
                     "actions":dict(Counter(q for r in rows for q in r["weights"]["actions"])),
                     "first_by_family":dict(sum((Counter(r["scores"]) for r in rows),Counter())),
                     "peak":max(r["weights"]["bytes"] for r in rows)}
    peers=[a for a in ARMS if a!="value"]
    target=max(peers,key=lambda a:sum(values[a]["first"]))
    best=np.maximum.reduce([np.asarray(values[a]["first"])[idx].sum(axis=1) for a in peers])
    own=np.asarray(values["value"]["first"])
    point=100*(own.sum()-sum(values[target]["first"]))/(n*STEPS)
    summary={"comparator":target,"improvement":ci(100*(own[idx].sum(axis=1)-best)/(n*STEPS),point),
             "feedback":compare_feedback(stories,"value",target)}
    return {"arms":values,"summary":summary}


def audit(root,validate_policy):
    m,secret=committed(root)
    assert len(set(m["seeds"]))==3 and all(RANGE[0]<=x<RANGE[1] for x in m["seeds"])
    assert m["arms"]==list(ARMS) and sorted(m["errors"].values())==[0,16,32]
    device_log=read(root/"devices.json")
    gpus=device_log["devices"]
    assert len(gpus)==2 and gpus[0]["pid"]!=gpus[1]["pid"]
    assert gpus[0]["guard"]["records"]==gpus[1]["guard"]["records"]
    assert all(x["denied"]==2 and x["revision"]==m["revision"] for x in gpus)
    assert [x["phase"] for x in gpus]==[PART,STEPS]
    budget=[{"batches":1,"requests":1,"tokens":x["guard"]["records"][0]["tokens"],
             "peak":x["guard"]["peak_allocated"]} for x in gpus]
    stories=[]
    qwen_alone=0
    process_pairs=[]
    for seed in m["seeds"]:
        price=tuple(m["price"])
        world,truth=make_world(seed,secret,m["errors"][str(seed)])
        for phase,stop in enumerate((PART,STEPS)):
            observed=read(root/f"{seed}-capture-{stop}.json")
            budget.append(validate_capture(world,observed,stop,gpus[phase]["pid"]))
        raw=calls(root,seed,PART)|calls(root,seed,STEPS)
        one,two=[read(root/f"{seed}-{k}.json") for k in ("first","last")]
        assert one["pid"]!=two["pid"]
        process_pairs.append([one["pid"],two["pid"]])
        for t,card in enumerate(world["tasks"]):
            if card["date"]<0:
                qwen_alone+=1
            else:
                logits=raw[f"main:{t}"]["logits"]
                index=max(range(6),key=logits.__getitem__)
                qwen_alone+=card["table"]["rows"][index][-1]==independent_answer(card,truth)
        combined={}
        for arm in ARMS:
            partial,latest=one["arms"][arm],two["arms"][arm]
            assert len(partial["records"])==len(latest["records"])==PART
            assert latest["restored"]==stamp(partial["checkpoint"])
            assert latest["wall_pid"]==two["pid"]
            assert len(partial["checkpoint"]["replies"])==4
            result=latest|{"records":partial["records"]+latest["records"]}
            resign(world,truth,result)
            assert result["published"]==result["final"]
            for era,cells in enumerate(world["panel"]):
                packet=[card|{"expected":independent_answer(card,truth)} for card in cells]
                observed=[raw[f"panel:{era}:{q}"] for q in range(len(cells))]
                saved=latest["weights"]["bank"][era]
                assert saved[0]==era and independent_score(packet,observed,saved[1:])==latest["final"][era]
            if validate_policy:
                assert segment(root,seed,world,truth,arm,price,PART)==partial
                again=segment(root,seed,world,truth,arm,price,STEPS)
                assert {k:v for k,v in again.items() if k!="wall_pid"}=={k:v for k,v in latest.items() if k!="wall_pid"}
            combined[arm]=result
        stories.append({"seed":seed,"arms":combined})
        print("Audited real Qwen and posterior",seed,flush=True)
    charges={key:sum(x[key] for x in budget) for key in ("requests","batches","tokens")}
    charges["cuda_peak"]=max(x["peak"] for x in budget)
    return {"source":m["source"],"metrics":metrics(stories,m),"charges":charges,
            "raw_qwen_first":qwen_alone,"policy_processes":process_pairs,
            "gpu_processes":[x["pid"] for x in gpus],"capture_seconds":device_log["seconds"]}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--replay",action="store_true")
    r=p.parse_args()
    output=audit(r.root,r.replay)
    store(r.out,output)
    print(output["charges"],output["metrics"]["summary"],flush=True)
