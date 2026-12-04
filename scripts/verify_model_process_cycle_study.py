"""Capture and independently score sealed model-process cycles and held-out probes."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from math import fsum, log
from os import getpid
from pathlib import Path
from sqlite3 import connect

from model_process.store import canonical
from scripts.model_process_cycle_workload import ARMS, DELAY, LABELS, TASKS, file_hash, put, seal_reads


def read(path):
    return loads(path.read_bytes())


def fingerprint(item):
    return sha256(canonical(item)).hexdigest()


def semantics(item):
    """Reparse each closed task without importing the workload generator's interpreter."""
    if item["protocol"]=="json":
        raw=loads(item["body"])
    else:
        header,*tail=item["body"].splitlines()
        if item["domain"]=="dsl":
            raw=[int(header.split()[1]),[[op,int(k)] for op,k in map(str.split,tail)]]
        else:
            op,predicate,key=header.split()
            raw=[op,predicate,int(key),[list(map(int,r.split())) for r in tail]]
    if item["domain"]=="dsl":
        value,steps=raw
        for op,operand in steps:
            if op=="ADD":
                value+=operand
            elif op=="SUB":
                value-=operand
            elif op=="MUL":
                value*=operand
            else:
                raise ValueError("unknown DSL operation")
        family="-".join(["dsl",*[x[0] for x in steps]])
    else:
        op,predicate,key,table=raw
        assert predicate in ("EQ","GE")
        found=[v for k,v in table if (k==key if predicate=="EQ" else k>=key)]
        reduce={"SUM":sum,"COUNT":len,"MAX":lambda x:max(x,default=0),"MIN":lambda x:min(x,default=0)}
        value=reduce[op](found)
        family=f"table-{op}-{predicate}"
    return value%4,fingerprint([item["domain"],raw]),family


def validate_dataset(home, entry):
    for name,expected in entry["objects"].items():
        assert file_hash(home/f"{name}.json")==expected
    stream=read(home/"public.json")["stream"]
    due=read(home/"evaluator.json")["stream"]
    queries=read(home/"audit-public.json")["audit"]
    answers=read(home/"audit-private.json")["audit"]
    mapping,seen,families={},{},set()
    for lane,items,truth in (("stream",stream,due),("audit",queries,answers)):
        for task,target in zip(items,truth,strict=True):
            residue,key,family=semantics(task)
            assert target["task_id"]==task["task_id"] and target["fingerprint"]==key and target["family"]==family
            assert key not in seen and target["label"] in LABELS
            seen[key]=lane
            protocol=task["protocol"]
            group=mapping.setdefault(protocol,{})
            assert group.setdefault(residue,target["label"])==target["label"]
            if lane=="stream":
                families.add(family)
            if lane=="audit" and target["lane"]=="transfer":
                assert family not in families
    assert all(set(v)==set(range(4)) and set(v.values())==set(LABELS) for v in mapping.values())
    return stream,due,queries,answers


def lookup_object(root,digest):
    binary=(root/"objects"/digest).read_bytes()
    assert sha256(binary).hexdigest()==digest
    return binary


def check_commit(root,head):
    metadata=loads(lookup_object(root,head))
    for digest in metadata["objects"].values():
        lookup_object(root,digest)
    return metadata


def chosen(scores):
    assert len(scores)==4 and all(0.<=p<=1. for p in scores) and abs(fsum(scores)-1.)<2.e-7
    return LABELS[max(range(4),key=scores.__getitem__)]


def statistics(predictions,label):
    guess=[chosen(p) for p in predictions]
    hit=[g==y for g,y in zip(guess,label,strict=True)]
    return {"correct":sum(hit),"n":len(hit),
            "confidence_brier":round(fsum((max(p)-good)**2 for p,good in zip(predictions,hit,strict=True))/len(hit),10),
            "label_nll":round(-fsum(log(max(1.e-9,p[LABELS.index(y)]))
                                    for p,y in zip(predictions,label,strict=True))/len(hit),10)}


def check_run(folder,method,stream,due,arm,*,learning_arm=None):
    training=arm in ("process","online-lora") if learning_arm is None else learning_arm
    count=method["cycles"]
    ledger=read(folder/"ledger.json")
    steps=ledger["submissions"]
    assert len(steps)==count*TASKS and [s["step"] for s in steps]==list(range(count*TASKS))
    timeline=[]
    learned=Counter()
    outcomes=[]
    state=folder/"state"
    initial=read(folder/"initial.json")
    assert initial["snapshot"]==check_commit(state,initial["head"])["objects"]
    previous=None
    sessions=[]
    for end in method["boundaries"]:
        saved=read(folder/f"session-{end:03d}.json")
        assert saved["from"]==(0 if previous is None else previous["until"])
        assert saved["until"]==end and saved["idle"]=="hibernate"
        if method.get("candidate_marks"):
            assert saved["blocked_direct_reads"]==["audit-private.json","audit-public.json","evaluator.json"]
        if previous is not None:
            assert saved["pid"]!=previous["pid"]
            assert saved["resumed_witness"]==previous["witness"]
            assert saved["goals"]==previous["goals"]
        meta=check_commit(state,saved["head"])
        assert meta["metadata"]["kind"]=="hibernated" and meta["objects"]==saved["snapshot"]
        assert meta["state"]==saved["state"]
        assert all(saved["measured"][k]<=saved["lease"][k]<=method["budget"][k] for k in method["budget"])
        sessions.append(saved)
        previous=saved
    assert len({r["pid"] for r in sessions})==len(sessions)
    for i in range(count):
        block=read(folder/f"cycle-{i+1:03d}.json")
        assert block["cycle"]==i+1
        source=block["update"]["source"]
        assert source in (TASKS*i,TASKS*i+1)
        for pred in block["predictions"]:
            s=pred["step"]
            assert s==len(timeline) and s//TASKS==i and pred["task"]==stream[s]["task_id"]
            assert chosen(pred["probability"])==pred["selected"]==steps[s]["action"]
            receipt=steps[s]["receipt"]
            assert receipt["verified_target"]==due[s]["label"]
            assert receipt["correct"]==(due[s]["label"]==pred["selected"])
            assert steps[s]["release_clock"]==s+1+DELAY
            assert all(steps[j]["release_clock"]<=s and stream[j]["protocol"]==stream[s]["protocol"]
                       for j in pred["sources"])
            assert pred["sources"]==[] or arm=="rag"
            timeline.append(pred["probability"])
        update=block["update"]
        assert set(update["gates"]).issubset({"current","revisit"})
        assert update["gates"]["current"]==TASKS*i+2
        assert len(update["gate"])==2 and update["cost"]["forward_sequences"] in (2,4,6)
        for phase in update["gate"]:
            for (group,k),values in zip(update["gates"].items(),phase["probabilities"],strict=True):
                assert k%TASKS==2 and steps[k]["release_clock"]<=(i+1)*TASKS
                expected=-log(max(1.e-9,values[LABELS.index(due[k]["label"])]))
                assert abs(phase["losses"][group]-expected)<1.e-10
        result=update["result"]
        marks=update.get("candidates_for_audit",[])
        if i+1 in method.get("candidate_marks",[]) and training:
            assert len(marks)==2 and marks[0]==update["before"]["adapters.safetensors"]
            assert all(lookup_object(state,k) for k in marks)
            if result["accepted"]:
                assert marks[1]==update["after"]["adapters.safetensors"]
        else:
            assert not marks
        kind=update["decision"]["action"]
        learned[kind]+=1
        learned["accepted"]+=int(result["accepted"])
        learned["rejected"]+=int(not result["accepted"] and training)
        if result["accepted"]:
            meta=check_commit(state,block["head"])
            assert meta["objects"]==update["after"] and result["commit"]==block["head"]
        else:
            assert update["before"]==update["after"]
        if arm=="process":
            expected=all(update["gate"][1]["losses"][k]-value<=method["loss_limit"]+1.e-12
                         for k,value in update["gate"][0]["losses"].items())
            assert expected==result["accepted"]
        outcomes.append(block["head"])
    manifest=sessions[-1]
    labels=[row["label"] for row in due]
    report=statistics(timeline,labels)
    for domain in ("dsl","table"):
        which=[i for i,t in enumerate(stream) if t["domain"]==domain]
        report[domain]=statistics([timeline[i] for i in which],[labels[i] for i in which])
    if any(t["lane"]=="old-protocol" for t in due):
        which=[i for i,t in enumerate(due) if t["lane"]=="old-protocol"]
        report["old_protocol"]=statistics([timeline[i] for i in which],[labels[i] for i in which])
    read_only=(state/"metadata.sqlite").resolve().as_uri()+"?mode=ro"
    with connect(read_only,uri=True) as db:
        status,head=db.execute("SELECT status,head FROM processes WHERE id LIKE ?",("mp-%-"+arm,)).fetchone()
    assert (status,head)==("HIBERNATED",manifest["head"])
    report.update(learner=dict(learned),cost=manifest["measured"],sessions=len(sessions),
                  seconds=round(fsum(s["seconds"] for s in sessions),6),
                  peak_cuda_bytes=max(s["peak_cuda_bytes"] for s in sessions),heads=len(set(outcomes)))
    return report


def capture(args, method, entry, home, *, online_slots=None, learning_arm=None):
    training=args.arm in ("process","online-lora") if learning_arm is None else learning_arm
    from model_process import ProcessStore
    from mpbench.h1_workload import Task
    from scripts.model_process_cycle_backend import CycleBackend
    from scripts.run_model_process_cycle_study import neighbor_prompt
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=args.study/"runs"/str(args.seed)/args.arm
    denied=seal_reads(home/f"{p}.json" for p in ("audit-private","evaluator"))
    assert file_hash(home/"audit-public.json")==entry["objects"]["audit-public"]
    all_tasks=[Task(**r) for r in read(home/"public.json")["stream"]]
    audit=[Task(**r) for r in read(home/"audit-public.json")["audit"]]
    ledger=read(folder/"ledger.json")["submissions"]
    heads={0:read(folder/"initial.json")["head"]}|{
        until:read(folder/f"session-{until:03d}.json")["head"] for until in method["boundaries"]
        if until in {method["cycles"],method["cycles"]//2}
    }
    store=ProcessStore(folder/"state")
    backend=CycleBackend(args.model,args.seed,args.arm=="online-lora" if online_slots is None else online_slots)
    predictions={}
    if method["cycles"] >= 100:
        middle=read(folder/f"cycle-{method['cycles']//2:03d}.json")
        heads[method["cycles"]//2]=middle["head"]

    def forecasts(prompts):
        output=[]
        for offset in range(0,len(prompts),4):
            output.extend(backend.probabilities(prompts[offset:offset+4]))
        return output

    closed_prompts=[backend.prompt(task.prompt()) for task in audit]
    for cycle,head in heads.items():
        backend.restore(store.snapshot(head))
        seen={r["step"]:r for r in ledger if r["release_clock"]<=cycle*TASKS or cycle==method["cycles"]}
        if args.arm=="rag":
            planned=[neighbor_prompt(backend,task,all_tasks,seen) for task in audit]
        else:
            planned=[(backend.prompt(task.prompt()),[]) for task in audit]
        prompts=[v[0] for v in planned]
        predictions[str(cycle)]={"head":head,
            "forecasts":forecasts(prompts),"sources":[v[1] for v in planned],
            "forward_tokens":sum(len(backend.tokenize(p)) for p in prompts)}
    last=store.snapshot(heads[method["cycles"]])
    erasure=last|{"adapters.safetensors":store.snapshot(heads[0])["adapters.safetensors"]}
    reread={}
    if training:
        backend.restore(erasure)
        reread["erased"]=forecasts(closed_prompts)
    comparisons={}
    for clock in method.get("candidate_marks",[]):
        if clock>method["cycles"]:
            continue
        saved=read(folder/f"cycle-{clock:03d}.json")
        marks=saved["update"].get("candidates_for_audit",[])
        if not marks:
            continue
        derived=[]
        for digest in marks:
            backend.restore(last|{"adapters.safetensors":store.get(digest)})
            derived.append(forecasts(closed_prompts))
        comparisons[str(clock)]={"objects":marks,"predictions":derived}
    put(folder/"audit-capture.json",{"seed":args.seed,"arm":args.arm,"pid":getpid(),
        "input":entry["objects"]["audit-public"],"predictions":predictions,"erasure":reread,
        "candidates":comparisons,"blocked_direct_reads":denied})
    print("Sealed independent predictions",args.seed,args.arm,flush=True)


def score(root,method,registration,selected,output,held):
    summary={}
    for entry in registration["cohorts"]:
        seed=entry["seed"]
        if selected is not None and seed!=selected:
            continue
        home=root/"cohorts"/str(seed)
        if held:
            assert all((root/"runs"/str(seed)/arm/"audit-capture.json").is_file() for arm in ARMS)
            stream,due,queries,answers=validate_dataset(home,entry)
        else:
            stream=read(home/"public.json")["stream"]
            due=read(home/"evaluator.json")["stream"]
            assert file_hash(home/"evaluator.json")==entry["objects"]["evaluator"]
        summary[str(seed)]={}
        for arm in ARMS:
            folder=root/"runs"/str(seed)/arm
            if not (folder/"ledger.json").is_file():
                continue
            review=check_run(folder,method,stream,due,arm)
            if held:
                packed=read(folder/"audit-capture.json")
                assert packed["seed"]==seed and packed["arm"]==arm and packed["input"]==entry["objects"]["audit-public"]
                assert packed["blocked_direct_reads"]==["audit-private.json","evaluator.json"]
                assert packed["pid"] not in {read(folder/f"session-{x:03d}.json")["pid"] for x in method["boundaries"]}
                review["held"]={}
                for cycle,e in packed["predictions"].items():
                    if cycle=="0":
                        recorded=read(folder/"initial.json")
                    else:
                        prefix="session" if int(cycle) in method["boundaries"] else "cycle"
                        recorded=read(folder/f"{prefix}-{int(cycle):03d}.json")
                    assert e["head"]==recorded["head"]
                    assert len(e["sources"])==len(queries) and len(e["forecasts"])==len(queries)
                    assert all(j+1+DELAY<=int(cycle)*TASKS or int(cycle)==method["cycles"]
                               for group in e["sources"] for j in group)
                    review["held"][cycle]={}
                    for lane in ("retention","transfer"):
                        where=[j for j,x in enumerate(answers) if x["lane"]==lane]
                        report=statistics([e["forecasts"][j] for j in where],[answers[j]["label"] for j in where])
                        review["held"][cycle][lane]=report
                    review["held"][cycle]["input_tokens"]=e["forward_tokens"]
                labels=[x["label"] for x in answers]
                if packed["erasure"]:
                    erased=packed["erasure"]["erased"]
                    assert erased==packed["predictions"]["0"]["forecasts"]
                    review["private_weight_erased"]=statistics(erased,labels)
                    review["private_weight_live"]=statistics(packed["predictions"][str(method["cycles"])]["forecasts"],labels)
                if packed["candidates"]:
                    c=[]
                    for k,observation in packed["candidates"].items():
                        raw=read(folder/f"cycle-{int(k):03d}.json")["update"]
                        assert observation["objects"]==raw["candidates_for_audit"]
                        before,after=[statistics(x,labels) for x in observation["predictions"]]
                        c.append({"cycle":int(k),"accepted":raw["result"]["accepted"],
                                  "held_correct_delta":after["correct"]-before["correct"],
                                  "held_nll_delta":round(after["label_nll"]-before["label_nll"],10)})
                    review["candidate_held"]=sorted(c,key=lambda row:row["cycle"])
            summary[str(seed)][arm]=review
    put(output,{"study":file_hash(root/"registration.json"),"cycles":method["cycles"],"held":held,"results":summary})
    for seed,arms in summary.items():
        print(seed,[(arm,x["correct"],x["n"],x["learner"]["accepted"]) for arm,x in arms.items()],flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("capture","stream","score"))
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    method=read(args.study/"method.json")
    registration=read(args.study/"registration.json")
    assert registration["method"]==file_hash(args.study/"method.json")
    if args.phase=="capture":
        entry,=[e for e in registration["cohorts"] if e["seed"]==args.seed]
        capture(args,method,entry,args.study/"cohorts"/str(args.seed))
    else:
        score(args.study,method,registration,args.seed,args.output,args.phase=="score")


if __name__=="__main__":
    main()
