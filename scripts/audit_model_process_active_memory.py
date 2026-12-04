"""Hold inference shape fixed while crossing actual private state and legal receipt memory."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from mpbench.h1_workload import Task
from scripts.audit_model_process_semantic_transfer import bootstrap
from scripts.model_process_active_quota import ARMS
from scripts.model_process_cycle_workload import TASKS, file_hash, put, seal_reads
from scripts.model_process_step_feedback import MAX_TOKENS
from scripts.run_model_process_active_quota import registry
from scripts.run_model_process_step_feedback import digest, encode, rag_requests, setup_torch
from scripts.verify_model_process_cycle_study import lookup_object, read
from scripts.verify_model_process_step_feedback import dataset, score_view


STATES=("initial",*ARMS)
MEMORIES=("none",*ARMS)
METHOD="memory-factorial-method.json"
BATCH=4


def register(root):
    assert not (root/"score.json").exists()
    put(root/METHOD,{"analysis":file_hash(Path(__file__)),"study_method":file_hash(root/"method.json"),
                     "registration":file_hash(root/"registration.json"),"states":STATES,"memory":MEMORIES,
                     "batch":BATCH,"same_padding":"max across all memory conditions for each group",
                     "frozen_before_main_score":True})


def method(root):
    spec=read(root/METHOD)
    assert spec["analysis"]==file_hash(Path(__file__)) and spec["study_method"]==file_hash(root/"method.json")
    assert spec["registration"]==file_hash(root/"registration.json") and spec["frozen_before_main_score"]
    assert spec["states"]==list(STATES) and spec["memory"]==list(MEMORIES) and spec["batch"]==BATCH
    return spec


def paths(root,seed,moment):
    parent=root/"runs"/str(seed)
    selected={}
    for role in STATES:
        trace=parent/("fixed" if role=="initial" else role)
        file=trace/("initial.json" if role=="initial" else f"session-{moment:03d}.json")
        selected[role]=(trace/"state",read(file))
    return selected


def run(root,seed,weights):
    from scripts.model_process_step_backend import StepBackend

    method(root)
    study,lock=registry(root)
    torch=setup_torch(seed)
    entry,=(row for row in lock["cohorts"] if row["seed"]==seed)
    guarded=seal_reads(root/"cohorts"/str(instance["seed"])/f"{suffix}.json"
                      for instance in lock["cohorts"] for suffix in ("evaluator","audit-private"))
    home=root/"cohorts"/str(seed)
    for tag in ("public","audit-public"):
        assert file_hash(home/f"{tag}.json")==entry["objects"][tag]
    public=[Task(**row) for row in read(home/"public.json")["stream"]]
    held=[Task(**row) for row in read(home/"audit-public.json")["audit"]]
    net=StepBackend(weights,seed)
    panel={"none":[(task.task_id,*encode(net,task,"verbal")) for task in held]}
    references={}
    for role in ARMS:
        trace=root/"runs"/str(seed)/role
        panel[role],references[role]=rag_requests(net,held,public,read(trace/"ledger.json"))
    widths=[]
    for at in range(0,len(held),BATCH):
        widths.append(max(net.length(prompt) for lane in panel.values() for _,prompt,_ in lane[at:at+BATCH]))
    results={}
    heads={}
    for role,(location,record) in paths(root,seed,study["cycles"]).items():
        current=record["snapshot"]
        net.restore({name:lookup_object(location,checksum) for name,checksum in current.items()})
        assert digest(net)==current
        heads[role]=record["head"]
        outputs={}
        for memory,items in panel.items():
            block=[]
            with torch.inference_mode():
                for offset,width in enumerate(widths):
                    batch=items[offset*BATCH:(offset+1)*BATCH]
                    texts=[prompt for _,prompt,_ in batch]
                    values=net.logits(texts,width)[:,:4].softmax(-1).cpu().tolist()
                    for (identity,prompt,_),row in zip(batch,values,strict=True):
                        block.append({"id":identity,"p":[round(x,9) for x in row],"tokens":net.length(prompt),
                                      "padded":width,"prompt_sha256":sha256(prompt.encode()).hexdigest()})
            outputs[memory]=block
        assert digest(net)==current
        results[role]=outputs
    put(root/f"memory-forecast-{seed}.json",{"method":file_hash(root/METHOD),"seed":seed,"guarded":guarded,
               "heads":heads,"references":references,"forwards":sum(len(items) for row in results.values()
               for items in row.values()),"batches":len(widths)*len(STATES)*len(MEMORIES),"results":results})
    print("Nine actual held cells sealed",seed,flush=True)


def cases(root,entry,study,seen):
    seed=entry["seed"]
    folder=root/"cohorts"/str(seed)
    stream,_,held,truth=dataset(folder,entry,study["cycles"]*TASKS,seen)
    matches=read(root/f"memory-forecast-{seed}.json")
    assert matches["seed"]==seed and matches["method"]==file_hash(root/METHOD)
    assert matches["guarded"]==sorted(["audit-private.json","evaluator.json"]*len(read(root/"registration.json")["cohorts"]))
    assert matches["forwards"]==len(held)*9 and matches["batches"]==len(held)//BATCH*9
    for role,(location,record) in paths(root,seed,study["cycles"]).items():
        assert matches["heads"][role]==record["head"]
    for arm in ARMS:
        ledger=read(root/"runs"/str(seed)/arm/"ledger.json")
        for retrieval,query in zip(matches["references"][arm],held,strict=True):
            step=retrieval["source"]
            assert retrieval["id"]==query["task_id"]
            if step is not None:
                assert type(step) is int and 0<=step<len(stream)
                assert stream[step]["domain"]==query["domain"] and ledger["submissions"][step]["receipt"] is not None
    common=[row["padded"] for row in matches["results"]["initial"]["none"]]
    details={}
    for role in STATES:
        details[role]={}
        for lane in MEMORIES:
            rows=matches["results"][role][lane]
            base=matches["results"]["initial"][lane]
            assert [item["padded"] for item in rows]==common
            assert [item["prompt_sha256"] for item in rows]==[item["prompt_sha256"] for item in base]
            details[role][lane]=score_view(rows,held,truth,"verbal")
    return {"rows":details,"sequences":matches["forwards"],"batches":matches["batches"],
            "padded_positions_per_cell":sum(common),"evidence":file_hash(root/f"memory-forecast-{seed}.json")}


def score(root,output):
    method(root)
    study,lock=registry(root)
    seen=set(read(root/"excluded.json"))
    per_seed={str(entry["seed"]):cases(root,entry,study,seen) for entry in lock["cohorts"]}
    pooled={}
    cells={}
    for role in STATES:
        pooled[role]={}
        for memory in MEMORIES:
            totals={key:Counter() for key in ("all","retention","transfer")}
            for row in per_seed.values():
                for key,value in totals.items():
                    value.update(row["rows"][role][memory]["groups"][key])
            pooled[role][memory]=totals
    for arm in ARMS:
        effects={}
        for group in ("all","retention","transfer"):
            estimates=[]
            for row in per_seed.values():
                def value(head,source):
                    values=row["rows"][head][source]["groups"][group]
                    return 100*values["correct"]/values["n"]
                state=value(arm,"none")-value("initial","none")
                memory=value("initial",arm)-value("initial","none")
                both=value(arm,arm)-value("initial","none")
                estimates.append((state,memory,both-state-memory))
            effects[group]={name:{"mean_pp":round(mean(numbers),8),"interval_pp":bootstrap(numbers)}
                            for name,numbers in zip(("state","memory","interaction"),zip(*estimates,strict=True),strict=True)}
        cells[arm]=effects
    put(output,{"method":file_hash(root/METHOD),"by_seed":per_seed,"pooled":pooled,"contrasts":cells,
                "forward_sequences":sum(row["sequences"] for row in per_seed.values()),
                "same_shape":True})
    print("Fixed-size state by memory endpoint",{
        role:{lane:dict(pooled[role][lane]["transfer"]) for lane in MEMORIES} for role in STATES},flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("register","capture","score"):
        q=sub.add_parser(mode)
        q.add_argument("--study",type=Path,required=True)
        if mode=="capture":
            q.add_argument("--seed",type=int,required=True)
            q.add_argument("--model",type=Path,required=True)
        if mode=="score":
            q.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    root=a.study.resolve()
    if a.mode=="register":
        register(root)
    elif a.mode=="capture":
        run(root,a.seed,a.model.resolve())
    else:
        score(root,a.output)


if __name__=="__main__":
    main()
