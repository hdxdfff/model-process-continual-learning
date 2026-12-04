"""Reconstruct physical long-flow answers, legal charges and old skill probes."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

from scripts.autonomy_online_neural_controller import snapshot_hash
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

WIDTH=25
PHASES=20
CAPACITY={"separate":4,"shared":8,"protected":8}
OLD_SLOTS=("0","4","8")
SCOPE=("0102","1210","2021","0221","1102","2011")
OLD_TICKS={4,9,14,19,24}
REPLIES={2,4,7,9,12,14,17,19,22,24}


def endpoint(rules,form,x):
    for letter in form:
        a,b=rules[int(letter)]
        x=(a*x+b)%5
    return x


def decode(states):
    rules={}
    for key,(slopes,biases) in states.items():
        assert len(slopes)==len(biases)==5
        assert all(math.isfinite(x) for x in slopes+biases)
        rules[key]=(max(range(1,5),key=slopes.__getitem__),
                    max(range(5),key=biases.__getitem__))
    return rules


def choose(rules,identities):
    return [rules.get(k,(1,0)) for k in identities]


def task_scope(value,alias):
    translation=str.maketrans("".join(alias),"012")
    form=value["program"].translate(translation)
    if value["domain"]=="tool":
        x=value["value"]
    else:
        x=dict(value["rows"])[value["target_row"]]
    return form,x


def panel(rules,truth):
    program=choose(rules,OLD_SLOTS)
    return {pattern:sum(endpoint(program,pattern,x)==endpoint(truth,pattern,x) for x in range(5))
            for pattern in SCOPE}


def verify_gradient(trace,target,first):
    assert len(trace)==4
    for scores,loss,gradient in trace:
        assert len(scores)==5-first and all(math.isfinite(x) for x in scores)
        top=max(scores)
        check=top+math.log(math.fsum(math.exp(x-top) for x in scores))-scores[target-first]
        assert abs(check-loss)<3e-6 and math.isfinite(gradient) and gradient>=0.


def verify_arm(label,frames,trial,cold_root):
    capacity=CAPACITY[label]
    width=8//capacity
    column_map={}
    exact={}
    previous={}
    queue={}
    tally=Counter()
    prompt_probes=[Counter(),Counter()]
    prompt_updates=[Counter(),Counter()]
    old_panels=[]
    per_cycle=[]
    replacements=[]
    assert len(trial["phases"])==len(frames)==PHASES
    assert all(phase["legacy"]==frames[0]["legacy"] for phase in frames)
    for cycle,(phase,submitted) in enumerate(zip(frames,trial["phases"],strict=True)):
        arm_stats=Counter()
        role=phase["role"]
        live=[str(x) for x in phase["slots"]]
        assert all(int(k)//4==i for i,k in enumerate(live))
        part=live[role]
        target=phase["current"][role]
        update=submitted["update"]
        assert str(update["identity"])==part
        evicted=None
        if part not in column_map:
            free=set(range(0,8,width)).difference(x[0] for x in column_map.values())
            if free:
                col=min(free)
            else:
                if label=="protected":
                    candidates=[k for k in column_map if k not in OLD_SLOTS]
                    evicted=min(candidates,key=lambda k:(k in live,column_map[k][1],int(k)))
                else:
                    evicted=min(column_map,key=lambda k:(column_map[k][1],int(k)))
                col,_=column_map.pop(evicted)
        else:
            col,_=column_map[part]
        assert update["base_column"]==col
        assert update["evicted"]==(None if evicted is None else int(evicted))
        previous_exact=exact.copy()
        if evicted is not None:
            exact.pop(evicted)
            replacements.append({"cycle":cycle,"part":int(evicted),"column":col})
        exact[part]=tuple(target)
        column_map[part]=[col,cycle]
        assert submitted["entries"]==column_map
        assert len(column_map)<=capacity and submitted["end"].keys()==column_map.keys()
        assert update["values"]==submitted["end"][part]
        for key in previous.keys() & submitted["end"].keys() - {part}:
            assert previous[key]==submitted["end"][key], (label,cycle,key)
        decode_after=decode(submitted["end"])
        decode_before=decode(previous)
        arm_stats["field_exact"]=sum(int(a==b) for a,b in zip(decode_after[part],target))
        arm_stats["part_exact"]=arm_stats["field_exact"]==2
        for k,(answer,tape) in enumerate(zip(target,update["updates"],strict=True)):
            verify_gradient(tape,answer,1-k)
        assert len(submitted["task_ledger"])==len(phase["tasks"])==WIDTH
        intervals=int(cycle>=10)
        for key in column_map:
            field=2*(int(key)//4)
            prompt_probes[intervals].update((field,field+1))
        prompt_updates[intervals][2*role]+=4
        prompt_updates[intervals][2*role+1]+=4
        for tick,(row,event) in enumerate(zip(phase["tasks"],submitted["task_ledger"],strict=True)):
            clock=cycle*WIDTH+tick
            assert row["old"]==(tick in OLD_TICKS)
            form,x=task_scope(row["task"],phase["aliases"])
            truth=phase["legacy"] if row["old"] else phase["current"]
            correct=endpoint(truth,form,x)
            assert correct==row["gold"]
            if tick in REPLIES:
                assert row["notice"] is not None
                assert row["bad"]==(row["notice"]!=correct)
                queue[clock+5]=[clock,row["old"],row["notice"]]
            else:
                assert row["notice"] is None
            arrivals=[queue.pop(clock)] if clock in queue else []
            assert event["notices"]==arrivals
            selected=OLD_SLOTS if row["old"] else live
            current=decode_before if tick<=1 else decode_after
            first=endpoint(choose(current,selected),form,x)
            assert first==event["first"]
            symbolic=previous_exact if tick<=1 else exact
            arm_stats.update(model=int(first==correct),old=int(row["old"] and first==correct),
                             program=int(endpoint(choose(symbolic,selected),form,x)==correct),
                             blank=int(x==correct),ordinary=len(arrivals),bad=int(row["bad"]))
            if tick in (0,1):
                a,b=target
                # The authority queried F(0), F(1) and returned their difference or sum.
                value=a if tick==0 else (a+2*b)%5
                assert event["proof"]==[role,("slope","sum")[tick],value]
                arm_stats.update(proofs=1,primitive_calls=2)
            else:
                assert "proof" not in event
        if cycle in (2,19):
            old_panels.append(panel(decode_after,phase["legacy"]))
        if cycle==9:
            cold=trial["cold"]
            state=read(cold_root/label/"state.json")
            assert cold["parameters"]==submitted["end"] and cold["hashes"]==state["weights"]
            assert state["clock"]==10 and state["entries"]==column_map
            files={k:(cold_root/label/k).read_bytes() for k in state["weights"]}
            assert snapshot_hash(files)==cold["hashes"]
            for key in column_map:
                field=2*(int(key)//4)
                prompt_probes[1].update((field,field+1))
        previous=submitted["end"]
        tally.update(arm_stats)
        per_cycle.append(dict(arm_stats))
    assert trial["queued_at_end"]==list(queue.values())
    assert tally["ordinary"]+len(queue)==200
    assert len(trial["billing"])==2 and len({x["pid"] for x in trial["billing"]})==2
    meters=[]
    for index,(bill,probes,updates) in enumerate(zip(trial["billing"],prompt_probes,prompt_updates,strict=True)):
        assert bill["steps_per_field"]==4 and bill["done"]
        assert bill["segment"]==[index*10,(index+1)*10]
        assert bill["probe_calls"]==sum(probes.values())
        lengths=bill["token_lengths"]
        assert len(lengths)==6
        meters.append({"probe_calls":sum(probes.values()),"backward_calls":sum(updates.values()),
                       "inference_tokens":sum(lengths[f]*probes[f] for f in probes)+sum(lengths),
                       "training_tokens":sum(lengths[f]*updates[f] for f in updates),
                       "probe_calls_including_base":sum(probes.values())+6,
                       "peak_bytes":bill["peak_bytes"],"adapter_parameters":bill["adapter_parameters"]})
    assert tally["proofs"]==40 and tally["primitive_calls"]==80
    before,after=old_panels
    losses={form:before[form]-after[form] for form in SCOPE}
    return {"scores":tally,"old_panels":old_panels,"old_loss":losses,"meter":meters,
            "old_most_affected":min(losses,key=lambda form:(-losses[form],form)),
            "evictions":replacements,"per_cycle":per_cycle,"cold_exact":True,
            "seconds":trial["seconds"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for path in ("folder","scratch","result","output"):
        parser.add_argument("--"+path,type=Path,required=True)
    args=parser.parse_args()
    method=read(args.folder/"method.json")
    trials=read(args.result)
    assert trials["method"]==digest(args.folder/"method.json")
    assert method["truth"]==digest(args.folder/"verifier.json")
    frames=read(args.folder/"verifier.json")["data"]
    reports={name:verify_arm(name,frames,arm,args.scratch) for name,arm in trials["trials"].items()}
    assert reports.keys()==read(args.folder/"public.json")["arms"].keys()
    for metric in ("proofs","primitive_calls","bad","ordinary"):
        assert len({row["scores"][metric] for row in reports.values()})==1
    count={o["adapter_parameters"] for r in reports.values() for o in r["meter"]}
    assert len(count)==1
    save_json(args.output,{"reports":reports,"result_sha":digest(args.result)})
    print({k:{x:v[x] for x in ("scores","old_panels","meter")} for k,v in reports.items()})


if __name__=="__main__":
    main()
