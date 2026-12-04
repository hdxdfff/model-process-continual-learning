"""Replay purchases, due receipts, publications and held outcomes independently."""

from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from contextlib import closing
from hashlib import sha256
from json import loads
from math import isfinite, log
from pathlib import Path
from sqlite3 import Row, connect
from statistics import mean

from scripts.audit_model_process_semantic_transfer import bootstrap
from scripts.model_process_active_quota import ARMS, MAX_DROP, MIN_LOCAL, WINDOW, anchors, confidence, used
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash, put
from scripts.model_process_step_feedback import parse_target
from scripts.run_model_process_active_quota import registry
from scripts.verify_model_process_cycle_study import read
from scripts.verify_model_process_step_feedback import canonical_state, dataset, score_view


def probability_ok(values):
    assert len(values)==4 and all(0 <= x <= 1 for x in values)
    assert abs(sum(values)-1)<2.e-6


def reselect(earlier, frozen, value, slot, purchased, active):
    basis=sorted(earlier) if active else frozen
    left=bisect_left(basis,value)
    right=bisect_right(basis,value)
    fraction=(left+right+1)/(2*(len(basis)+1))
    remaining=TASKS-slot
    threshold=.5
    for _ in range(max(0,remaining-2)):
        threshold-=threshold**2*.5
    if remaining==1:
        threshold=1.
    return {"percentile":fraction,"cutoff":threshold,"reference":len(basis),
            "rolling":active,"buy":not purchased and fraction<=threshold}


def load_database(folder):
    uri=(folder/"state"/"metadata.sqlite").resolve().as_uri()+"?mode=ro&immutable=1"
    with closing(connect(uri,uri=True)) as db:
        db.row_factory=Row
        cursor,clock,manifest=db.execute("SELECT cursor,clock,body FROM stream_manifest").fetchone()
        result=db.execute("SELECT id, head, status FROM processes").fetchall()
        process,=[dict(row) for row in result]
        receipts=[]
        for row in db.execute("SELECT s.*,a.head FROM stream_submissions s JOIN stream_attempts a "
                              "ON s.attempt=a.id ORDER BY s.step"):
            item=dict(row)
            if item["receipt"] is not None:
                item["receipt"]=loads(item["receipt"])
            receipts.append(item)
        operations=[]
        for row in db.execute("SELECT * FROM stream_attempts ORDER BY id"):
            item=dict(row)
            for name in ("reserved","actual","outcome"):
                item[name]=loads(item[name])
            assert item["status"]=="done" and item["actual"]==item["reserved"]
            operations.append(item)
        bindings=dict(db.execute("SELECT episode_id, learned_commit FROM experiences"))
    dump=read(folder/"ledger.json")
    for row,task_id in zip(receipts,loads(manifest)["task_ids"],strict=True):
        row["task_id"]=task_id
    assert dump=={"submissions":receipts,"attempts":operations}
    return process,cursor,clock,loads(manifest),receipts,operations,bindings


def version(folder, head):
    path=folder/"state"/"objects"/head
    assert file_hash(path)==head
    return read(path)


def trace(folder, spec, entry, arm, tasks, truth, model):
    process,cursor,clock,manifest,records,operations,binding=load_database(folder)
    assert len(tasks)==cursor and cursor+DELAY==clock
    assert manifest["task_ids"]==[x["task_id"] for x in tasks]
    assert manifest["budgets"]==spec["budget"] and manifest["delay"]==DELAY
    first_stop,final=spec["segments"]
    states=[read(folder/f"session-{i:03d}.json") for i in spec["segments"]]
    initial=read(folder/"initial.json")
    half,last=states
    assert half["until"]==last["from"]==first_stop and last["until"]==final
    assert half["pid"]!=last["pid"] and half["witness"]==last["resumed"]
    assert half["from"]==0 and half["resumed"] is None and last["pending"]==[]
    assert process=={"id":f"quota-{entry['seed']}-{arm}","head":last["head"],"status":"HIBERNATED"}
    assert len(half["blocked"])==len(last["blocked"])==(3 if spec["pilot"] else 9)
    assert all(v["state"]["goals"]==manifest["identity"] for v in states)
    for item in (initial,half,last):
        canonical_state(folder,item["head"],item["snapshot"])
    width=initial["width"]
    assert width==half["width"]==last["width"]
    stream=iter(operations)
    header=initial["head"]
    prior=defaultdict(lambda:deque(maxlen=WINDOW))
    training,pending=[],[]
    option_counts=Counter()
    outcome=Counter()
    running=[]
    metered=Counter()
    candidate=Counter()
    run_losses=[]
    all_states={}
    selected=set()

    def operation(kind,step,cost=None):
        item=next(stream)
        assert (item["kind"],item["step"],item["head"])==(kind,step,header)
        if cost is not None:
            assert item["actual"]==cost
        metered.update(item["actual"])
        return item

    def update(virtual_clock,planned):
        nonlocal header
        while pending and pending[0]+1+DELAY<=virtual_clock:
            step=pending.pop(0)
            training.append(step)
            marker=operation("verify",step,{"receipt_calls":1})
            receipt=records[step]["receipt"]
            reference=truth[step]["proof"]
            target=parse_target(receipt["verified_target"])
            assert target==reference
            assert marker["outcome"]=={"released":True}
            is_correct=str(reference["terminal"])==records[step]["action"]
            assert receipt["correct"]==is_correct
            outcome["verified_wrong"]+=not is_correct
            anchor=anchors(entry["seed"],training)
            old=truth[anchor]["proof"]["terminal"]
            from_receipt= records[anchor]["receipt"]
            assert parse_target(from_receipt["verified_target"])["terminal"]==old
            length=running[step]
            anchor_length=running[anchor]
            cost=used(length,width,True)
            for key,value in used(anchor_length,width).items():
                cost[key]+=2*value
            update_row=operation("learn",step,cost)
            note=next(planned)
            assert note["anchor"]==anchor and note["anchor_target"]==old and note["step"]==step
            assert note["before_head"]==header
            before,after=note["anchor_probabilities"]
            for p in (before,after):
                probability_ok(p)
            x,y=(log(max(p[old],1.e-9)) for p in (before,after))
            accepted=x-y<=MAX_DROP
            assert note["validation"]=={"before":{"earlier_receipt":x},"after":{"earlier_receipt":y},
                                        "max_drop":MAX_DROP,"accept":accepted}
            assert accepted==note["accepted"]
            metrics=note["metrics"]
            assert metrics["target"]==reference["terminal"] and metrics["gradient"]>0 and isfinite(metrics["loss"])
            assert (metrics["width"],metrics["length"],metrics["optimizer_steps"])==(width,length,1)
            assert metrics["prompt_sha256"]==sha256(records[step]["observation"].encode()).hexdigest()
            if accepted:
                head=note["head"]
                node=version(folder,head)
                assert node["parent"]==header and node["process_id"]==process["id"]
                assert node["metadata"]["validation"]==note["validation"] and node["metadata"]["metrics"]==metrics
                assert node["metadata"]["episode_id"]==records[step]["task_id"]
                assert node["objects"]["adapters.safetensors"]!=version(folder,header)["objects"]["adapters.safetensors"]
                header=head
            else:
                assert note["head"]==header
            reference_head=header if accepted else None
            assert binding[records[step]["task_id"]]==reference_head
            assert update_row["outcome"]==dict(note,learned_commit=reference_head)
            candidate["accepted" if accepted else "rejected"]+=1

    for cycle in range(final):
        if cycle==first_stop:
            item=operation("probe",None,used(running[0],running[0]))
            assert item["outcome"]=={"witness":last["resumed"]}
        record=read(folder/f"cycle-{cycle+1:03d}.json")
        assert record["through"]==cycle+1
        planned=iter(record["learning"])
        bought=False
        for pos,frame in enumerate(record["forecasts"]):
            step=cycle*TASKS+pos
            item=operation("predict",step)
            cost=item["actual"]
            length=cost["forward_tokens"]
            assert 0<length<=width and cost==used(length,length)
            running.append(length)
            assert item["outcome"]=={"submitted":True}
            task=tasks[step]
            physical=frame["physical"]
            p=physical["p"]
            probability_ok(p)
            truth_digit=truth[step]["proof"]["terminal"]
            chosen=max(range(4),key=p.__getitem__)
            assert chosen==physical["action"] and str(chosen)==records[step]["action"]
            assert records[step]["attempt"]==item["id"] and records[step]["release_clock"]==step+1+DELAY
            assert records[step]["head"]==header and frame["id"]==task["task_id"] and frame["step"]==step
            key=f"{task['domain']}:{task['protocol']}"
            assert frame["bucket"]==key
            value=confidence(model["weights"],physical,key)
            assert frame["confidence"]==value
            old=prior[key]
            active=(arm=="rolling" and len(old)>=MIN_LOCAL)
            planned_choice=reselect(old,model["fixed"][key],value,pos,bought,active)
            assert frame["selector"]==planned_choice
            old.append(value)
            right=chosen==truth_digit
            outcome["first_correct"]+=right
            outcome[task["domain"]+"_correct"]+=right
            outcome[task["domain"]+"_n"]+=1
            run_losses.append((value-int(right))**2)
            if bought_now:=planned_choice["buy"]:
                assert operation("probe",step,{"purchases":1})["outcome"]=={"purchase":step,"cycle":cycle}
                pending.append(step)
                selected.add(step)
                option_counts[str(pos+1)]+=1
            bought=bought or bought_now
            update(step+1,planned)
        assert bought and len(record["forecasts"])==TASKS
        if cycle+1==final:
            update(len(tasks)+DELAY,planned)
        assert next(planned,None) is None and record["head"]==header
        if cycle+1 in spec["segments"]:
            anchor=half if cycle+1==first_stop else last
            item=operation("probe",None,used(running[0],running[0]))
            assert item["outcome"]=={"witness":anchor["witness"]}
            assert anchor["pending"]==pending and anchor["trained"]==len(training)
            assert anchor["state"]["accepted_updates"]==candidate["accepted"]
            assert all(dict(metered)==anchor[scope] for scope in ("measured","charged"))
            sleep=version(folder,anchor["head"])
            assert sleep["parent"]==header and sleep["metadata"]=={"kind":"hibernated"}
            assert sleep["objects"]==version(folder,header)["objects"] and sleep["state"]==anchor["state"]
            header=anchor["head"]
            all_states[str(cycle+1)]={"head":header,"training":len(training),"published":candidate["accepted"]}
    assert next(stream,None) is None and not pending and len(training)==len(selected)==final
    assert len(binding)==final and all((row["receipt"] is not None)==(step in selected) for step,row in enumerate(records))
    assert len(running)==len(tasks) and max(running)<=width<max(running)+16
    return {"forecast":dict(outcome),"purchases":dict(option_counts),"learning":dict(candidate),
            "cost":dict(metered),"brier":round(mean(run_losses),9),"states":all_states,
            "initial":initial["snapshot"],"operations":len(operations),
            "seconds":round(sum(x["seconds"] for x in states),6),
            "peak_cuda":max(x["peak_cuda"] for x in states)},records


def matches_score(root, seed, entry, history, tasks, held, labels, receipts, method):
    path=root/f"forecast-{seed}.json"
    locked=read(path)
    assert locked["registration"]==file_hash(root/"registration.json") and locked["seed"]==entry["seed"]
    assert len(locked["blocked"])==(2 if method["pilot"] else 6)
    panels=locked["panels"]
    assert all(locked["initial"]==history[role]["initial"] for role in ARMS)
    baseline=panels["frozen"]
    expected=[x["prompt_sha256"] for x in baseline]
    result={"frozen":score_view(baseline,held,labels,"verbal"),
            "rag":score_view(panels["rag"]["forecast"],held,labels,"verbal")}
    rags=0
    for item,query in zip(panels["rag"]["refs"],held,strict=True):
        assert item["id"]==query["task_id"]
        step=item["source"]
        if step is not None:
            assert type(step) is int and 0<=step<len(tasks)
            assert tasks[step]["domain"]==query["domain"] and receipts[step]["receipt"] is not None
            rags+=1
    for role in ARMS:
        result[role]={}
        for stop,frame in panels[role].items():
            assert frame["head"]==history[role]["states"][stop]["head"]
            assert [x["prompt_sha256"] for x in frame["prediction"]]==expected
            result[role][stop]=score_view(frame["prediction"],held,labels,"verbal")
    result["rag_retrieved"]=rags
    result["raw_sha256"]=file_hash(path)
    return result


def score(root,out):
    method,lock=registry(root)
    excluded=root/"excluded.json"
    assert method["prior"]==file_hash(excluded)
    used_shapes=set(read(excluded))
    assert len(used_shapes)==method["prior_count"]
    model=read(root/"confidence.json")
    results={}
    differences=[]
    for entry in lock["cohorts"]:
        seed=str(entry["seed"])
        home=root/"cohorts"/seed
        public,terminal,held,truth=dataset(home,entry,method["cycles"]*TASKS,used_shapes)
        data={}
        for arm in ARMS:
            scope=root/"runs"/seed/arm
            data[arm],rows=trace(scope,method,entry,arm,public,terminal,model)
            if arm=="fixed":
                fixed_rows=rows
        fixed,rolling=(data[arm] for arm in ARMS)
        shared=("forward_calls","forward_sequences","forward_padded","backward_sequences",
                "backward_padded","receipt_calls","purchases")
        assert all(fixed["cost"][name]==rolling["cost"][name] for name in shared)
        delta=100*(rolling["forecast"]["first_correct"]-fixed["forecast"]["first_correct"])/len(public)
        differences.append(delta)
        data["audit"]=matches_score(root,seed,entry,data,public,held,truth,fixed_rows,method)
        results[seed]=data
    combined={"by_seed":results,"main":{"mean_pp":round(mean(differences),9),"per_seed_pp":differences,
              "interval_pp":bootstrap(differences)},"prior_geometries":method["prior_count"],
              "new_geometries":len(used_shapes)-method["prior_count"],
              "verified_ops":sum(row[arm]["operations"] for row in results.values() for arm in ARMS),
              "registration":file_hash(root/"registration.json"),"pilot":method["pilot"]}
    put(out,combined)
    for seed, report in results.items():
        print(seed,{arm:{key:report[arm][key] for key in ("forecast","purchases","learning")} for arm in ARMS},flush=True)
    print("Primary",combined["main"],"verified ops",combined["verified_ops"],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    score(a.study.resolve(),a.output)
