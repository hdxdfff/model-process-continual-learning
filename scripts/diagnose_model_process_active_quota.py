"""Hold predictive tapes fixed to isolate the purchase-selection rule after the live trial."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.model_process_active_quota import ARMS, ScoreReference
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash, put
from scripts.run_model_process_active_quota import registry
from scripts.verify_model_process_cycle_study import read


METHOD="selection-diagnostic-method.json"


def register(root):
    assert not (root/"score.json").exists()
    put(root/METHOD,{"analysis":file_hash(Path(__file__)),"primary":file_hash(root/"method.json"),
                     "registered_before_score":True,
                     "design":"Both acquisition policies on each sealed trajectory. No alternate training states realized.",
                     "operations":["release timing","chosen slot","wrong draft coverage","within-cycle ideal coverage"]})


def same_tape(root,seed,source,cycles,buckets,actor):
    folder=root/"runs"/seed/source
    lane=root/"cohorts"/seed/"evaluator.json"
    private=read(lane)["stream"]
    decision=ScoreReference(buckets,actor=="rolling")
    metrics=Counter()
    slots=Counter()
    selected=[]
    for cycle in range(cycles):
        done=False
        record=read(folder/f"cycle-{cycle+1:03d}.json")
        wrong=[]
        for pos, row in enumerate(record["forecasts"]):
            measured=row["physical"]
            task=private[row["step"]]
            assert task["task_id"]==row["id"]
            predicted=str(measured["action"])
            wrong.append(predicted!=task["label"])
            result=decision.choose(row["bucket"],row["confidence"],TASKS-pos,done)
            if actor==source:
                assert result==row["selector"]
            metrics["use_local"]+=result["rolling"]
            if result["buy"]:
                selected.append(row["step"])
                metrics["verified_wrong"]+=wrong[-1]
                due=pos+1+DELAY
                metrics["release_before_cycle_final"]+=due<TASKS
                metrics["release_after_cycle_final"]+=due>TASKS
                slots[str(pos+1)]+=1
                done=True
        assert done and len(wrong)==TASKS
        metrics["possible_wrong"]+=any(wrong)
    assert len(selected)==cycles and sum(slots.values())==cycles
    return {"metrics":dict(metrics),"purchases":dict(slots),"selected":selected}


def score(root,output):
    spec,lock=registry(root)
    original=read(root/"score.json")
    bind=read(root/METHOD)
    assert bind["analysis"]==file_hash(Path(__file__)) and bind["primary"]==file_hash(root/"method.json")
    assert bind["registered_before_score"]
    reference=read(root/"confidence.json")["fixed"]
    outcomes={}
    for entry in lock["cohorts"]:
        seed=str(entry["seed"])
        source_path=root/"cohorts"/seed/"evaluator.json"
        assert file_hash(source_path)==entry["objects"]["evaluator"]
        traces={}
        for tape in ARMS:
            traces[tape]={role:same_tape(root,seed,tape,spec["cycles"],reference,role) for role in ARMS}
            result=traces[tape][tape]
            assert result["purchases"]==original["by_seed"][seed][tape]["purchases"]
            assert result["metrics"]["verified_wrong"]==original["by_seed"][seed][tape]["forecast"]["verified_wrong"]
        replies={role:traces[role][role]["selected"] for role in ARMS}
        same=sum(a==b for a,b in zip(replies["fixed"],replies["rolling"],strict=True))
        outcomes[seed]={"matching_live_receipts":same,"tapes":traces}
    put(output,{"source":file_hash(root/"score.json"),"method":file_hash(root/METHOD),
                "extra_model_forwards":0,"by_seed":outcomes})
    print("Fixed-tape comparison",{
        k:{side:{arm:v["metrics"] for arm,v in x.items()} for side,x in d["tapes"].items()}
        for k,d in outcomes.items()},flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="operation",required=True)
    for phase in ("register","score"):
        q=sub.add_parser(phase)
        q.add_argument("--study",type=Path,required=True)
        if phase=="score":
            q.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.operation=="register":
        register(a.study)
    else:
        score(a.study,a.output)
