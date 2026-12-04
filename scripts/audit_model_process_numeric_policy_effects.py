"""Measure paired next-block effects of actually attempted numerical updates."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from json import loads
from pathlib import Path

import torch

from model_process.records import TrainingExample
from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import TASKS, file_hash, put
from scripts.model_process_numeric_cell import NumericalCell
from scripts.run_model_process_numeric_cell import encode, learned_digest
from scripts.run_model_process_step_feedback import best
from scripts.verify_model_process_cycle_study import lookup_object, read


GATED = ("first-validated", "surprise-validated")


def anchors(backend,rows,prior):
    for sample in prior:
        actual=backend.infer(encode(rows[sample["index"]]))["digit"]
        assert actual==sample["p"]


def capture_one(study,entry,policy,cycles):
    seed=entry["seed"]
    public=study/"cohorts"/str(seed)/"public.json"
    assert file_hash(public)==entry["objects"]["public"]
    tasks=read(public)["stream"]
    folder=study/"runs"/str(seed)/policy
    seals=read(folder/"sealed.json")
    for name,digest in seals.items():
        assert file_hash(folder/name)==digest
    records=read(folder/"forecasts.json")
    ledger=read(folder/"ledger.json")
    state=folder/"state"
    model=NumericalCell(seed,"shared-trace")
    captured=[]
    for i,entry in enumerate(records["decisions"][:-1]):
        head=loads(lookup_object(state,entry["parent"]))
        assert head["base"]==model.base_ref.to_dict()
        original={name:lookup_object(state,digest) for name,digest in head["objects"].items()}
        model.restore(original)
        before_gate,after_gate=entry["scans"]
        anchors(model,tasks,before_gate)
        begin=(i+1)*TASKS
        prompts=[encode(row) for row in tasks[begin:begin+TASKS]]
        first=[model.infer(p) for p in prompts]
        row=ledger["submissions"][entry["chosen"]]
        example=TrainingExample(row["observation"],row["receipt"]["verified_target"])
        metric=model.update_fast([example],1)
        assert metric==entry["metrics"]
        anchors(model,tasks,after_gate)
        later=[model.infer(p) for p in prompts]
        deployed=records["stream"][begin:begin+TASKS]
        assert [x["answer"] for x in deployed]==(later if entry["accepted"] else first)
        if entry["accepted"]:
            actual=loads(lookup_object(state,entry["head"]))
            assert learned_digest(model)==actual["objects"]
        captured.append({"cycle":i+1,"chosen":entry["chosen"],"released":entry["accepted"],
                         "input_ids":[row["task"]["task_id"] for row in tasks[begin:begin+TASKS]],
                         "parent":entry["parent"],"before":first,"after":later})
    assert len(captured)==cycles-1
    return {"seed":seed,"policy":policy,"outputs":captured}


def grade(study,capture,index):
    reports=[]
    for row in capture:
        entry=index[row["seed"]]
        private=study/"cohorts"/str(row["seed"])/"evaluator.json"
        assert file_hash(private)==entry["objects"]["evaluator"]
        targets={r["task_id"]:r for r in read(private)["stream"]}
        outcomes=defaultdict(Counter)
        for block in row["outputs"]:
            key="accepted" if block["released"] else "rejected"
            t=outcomes[key]
            t["blocks"]+=1
            net=0
            for name,a,b in zip(block["input_ids"],block["before"],block["after"],strict=True):
                answer=targets[name]
                digit,letter=answer["digit"],answer["label"]
                before=int(best(a["digit"])==digit)
                after=int(best(b["digit"])==digit)
                t.update({"tasks":1,"before_digit":before,"after_digit":after,
                          "before_code":int(LABELS[best(a["code"])]==letter),
                          "after_code":int(LABELS[best(b["code"])]==letter)})
                net += after-before
            t["beneficial"]+=int(net>0)
            t["harmful"]+=int(net<0)
            t["tied"]+=int(net==0)
        reports.append({"seed":row["seed"],"policy":row["policy"],"effects":outcomes})
    return reports


def audit(study,output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    method, manifest, audit=(read(study/name) for name in ("method.json","registration.json","verification.json"))
    signature=file_hash(study/"registration.json")
    assert audit["verified"] and audit["registration"]==signature
    assert file_hash(Path("scripts/model_process_numeric_cell.py"))==method["files"]["scripts/model_process_numeric_cell.py"]
    output.mkdir()
    captures=[]
    index={entry["seed"]:entry for entry in manifest["cohorts"]}
    for entry in index.values():
        for arm in GATED:
            captures.append(capture_one(study,entry,arm,method["cycles"]))
            print("COUNTERFACTUAL REPLAY",entry["seed"],arm,len(captures[-1]["outputs"]),flush=True)
    sealed=output/"predictions.json"
    put(sealed,{"input":signature,"replays":captures})
    reports=grade(study,read(sealed)["replays"],index)
    totals=defaultdict(Counter)
    for entry in reports:
        for kind,counts in entry["effects"].items():
            totals[kind].update(counts)
    put(output/"effects.json",{"registration":signature,"capture":file_hash(sealed),
        "reports":reports,"totals":totals,"metric":"paired next block, before any subsequent learning"})
    print("ACTUAL NEXT-BLOCK EFFECTS",dict(totals),flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    cli.add_argument("output",type=Path)
    user_args=cli.parse_args()
    audit(user_args.study,user_args.output)
