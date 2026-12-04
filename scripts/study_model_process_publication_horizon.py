"""Test the downstream effect of vetoing exactly one real candidate."""

from argparse import ArgumentParser
from math import fsum
from pathlib import Path
from time import monotonic

from model_process import ProcessStore, TrainingExample
from mpbench.h1_workload import Task
from scripts.calibrate_model_process_gate import log_loss, old_inputs
from scripts.model_process_cycle_workload import file_hash, put, seal_reads
from scripts.run_model_process_cycle_study import seals
from scripts.verify_model_process_cycle_study import chosen, read, validate_dataset


HORIZON=6
WINDOWS=((11,35),(61,85))
MODES=("accept","veto")
EFFECT_GROUPS=("near_harm","near_benefit")


def register(study,raw,output):
    input_file=study/"development-records.json"
    table=read(input_file)
    selected=[]
    for seed in read(study/"calibration.json")["seeds"]:
        for low,high in WINDOWS:
            eligible=[row for row in table if row["seed"]==seed and low<=row["cycle"]<=high]
            for name,sign in zip(EFFECT_GROUPS,(1,-1),strict=True):
                choices=[row for row in eligible if row["risk"]*sign>.02]
                selected.append({"seed":seed,"window":[low,high],"group":name,
                                 "start":choices[0]["cycle"] if choices else None})
    output.mkdir()
    put(output/"method.json",{"source":file_hash(raw/"registration.json"),"data":file_hash(input_file),
        "code":file_hash(Path(__file__)),"selected":selected,"baseline":"all-committed online-lora",
        "horizon":HORIZON,"modes":MODES})


def capture_one(raw,study,output,seed,model_path):
    import torch
    from scripts.model_process_cycle_backend import CycleBackend

    protocol=read(output/"method.json")
    assert protocol["source"]==file_hash(raw/"registration.json")
    assert protocol["code"]==file_hash(Path(__file__))
    assert protocol["data"]==file_hash(study/"development-records.json")
    entry,origin,cohort=old_inputs(raw,seed)
    assert file_hash(cohort/"audit-public.json")==entry["objects"]["audit-public"]
    guard=seal_reads(cohort/f"{name}.json" for name in ("audit-private","evaluator"))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    start_time=monotonic()
    backend=CycleBackend(model_path,seed,True)
    probes=[backend.prompt(Task(**x).prompt()) for x in read(cohort/"audit-public.json")["audit"]]
    source=ProcessStore(origin/"state")
    known=[None,*[read(origin/f"cycle-{i:03d}.json") for i in range(1,101)]]
    ledger=read(origin/"ledger.json")["submissions"]
    registered=read(study/f"dev-{seed}.json")["forecasts"]
    capture=[]

    def panel():
        return [row for offset in range(0,len(probes),4) for row in backend.probabilities(probes[offset:offset+4])]

    for case in protocol["selected"]:
        if case["seed"]!=seed or case["start"] is None:
            continue
        start=case["start"]
        finish=start+HORIZON
        starting=source.snapshot(known[start-1]["head"])
        branches={}
        for arm in MODES:
            backend.restore(starting)
            trajectory=[]
            for i in range(start,finish+1):
                factual=known[i]["update"]
                before=backend.snapshot()
                expected_indices=[p["step"] for p in known[i]["predictions"]]
                predictions=[backend.infer(ledger[j]["observation"]) for j in expected_indices]
                received=ledger[factual["source"]]
                assert received["release_clock"]<=expected_indices[-1]+1
                step=TrainingExample(received["observation"],received["receipt"]["verified_target"])
                metrics=backend.update_fast([step],1)
                candidate=seals(backend)
                if i==start and arm=="veto":
                    backend.restore(before)
                    assert backend.snapshot()==before
                current=seals(backend)
                if arm=="accept":
                    assert predictions==[p["probability"] for p in known[i]["predictions"]]
                    assert metrics==factual["result"]["metrics"] and current==factual["after"]
                record={"cycle":i,"predictions":predictions,"candidate":candidate,"current":current,
                        "metrics":metrics,"source":factual["source"]}
                if i in (start,finish):
                    record["panel"]=panel()
                    if arm=="accept":
                        assert record["panel"]==registered[i]["scores"]
                trajectory.append(record)
            branches[arm]=trajectory
        assert branches["accept"][0]["candidate"]==branches["veto"][0]["candidate"]
        assert branches["accept"][0]["predictions"]==branches["veto"][0]["predictions"]
        assert branches["veto"][0]["panel"]==registered[start-1]["scores"]
        capture.append({"case":case,"arms":branches,"protocol":known[start]["update"]["gates"].get("revisit"),
                        "initial":registered[start-1]["scores"]})
        print("Delayed effect",seed,start,case["group"],flush=True)
    put(output/f"fork-{seed}.json",{"seed":seed,"cases":capture,"guard":guard,"seconds":monotonic()-start_time,
                                   "method":file_hash(output/"method.json"),
                                   "backward_sequences":len(capture)*len(MODES)*(1+HORIZON)})


def evaluate(raw,output):
    method=read(output/"method.json")
    sha=file_hash(output/"method.json")
    choices=[]
    for seed in sorted({row["seed"] for row in method["selected"]}):
        entry,_,cohort=old_inputs(raw,seed)
        tape=read(output/f"fork-{seed}.json")
        assert tape["method"]==sha and tape["guard"]==["audit-private.json","evaluator.json"]
        expected=[x for x in method["selected"] if x["seed"]==seed and x["start"] is not None]
        assert [x["case"] for x in tape["cases"]]==expected
        assert tape["backward_sequences"]==len(expected)*(1+HORIZON)*2
        stream,due,probe,truth=validate_dataset(cohort,entry)
        labels=[x["label"] for x in truth]
        for row in tape["cases"]:
            values=row["arms"]
            assert values["accept"][0]["candidate"]==values["veto"][0]["candidate"]
            assert values["veto"][0]["panel"]==row["initial"]
            start=row["case"]["start"]
            nll={}
            useful={}
            for arm in MODES:
                early,last=values[arm][0],values[arm][-1]
                assert [x["cycle"] for x in values[arm]]==list(range(start,start+HORIZON+1))
                select=stream[row["protocol"]]["protocol"] if row["protocol"] is not None else None
                risks={}
                for phase,prediction in (("early",early["panel"]),("late",last["panel"])):
                    losses=[log_loss(p,t) for p,t in zip(prediction,labels,strict=True)]
                    overall=fsum(losses)/len(losses)
                    old=[x for x,task in zip(losses,probe,strict=True) if task["protocol"]==select]
                    risks[phase]={"mean":overall,"revisit":fsum(old)/len(old) if old else overall}
                nll[arm]=risks
                correct=0
                for step in values[arm][1:]:
                    cycle=step["cycle"]
                    truth_here=[x["label"] for x in due[(cycle-1)*5:cycle*5]]
                    correct+=sum(chosen(p)==t for p,t in zip(step["predictions"],truth_here,strict=True))
                useful[arm]=correct
            differences={stage:{k:round(nll["accept"][stage][k]-nll["veto"][stage][k],12)
                                for k in ("mean","revisit")} for stage in ("early","late")}
            choices.append(row["case"]|{"loss_accept_minus_veto":differences,"following_correct":useful})
    groups={}
    for name in EFFECT_GROUPS:
        rows=[r for r in choices if r["group"]==name]
        groups[name]={"pairs":len(rows),"mean_nll_early":round(fsum(x["loss_accept_minus_veto"]["early"]["mean"]
                              for x in rows)/len(rows),12) if rows else None,
                      "mean_nll_late":round(fsum(x["loss_accept_minus_veto"]["late"]["mean"]
                              for x in rows)/len(rows),12) if rows else None,
                      "following_correct":{arm:sum(r["following_correct"][arm] for r in rows) for arm in MODES},
                      "following_total":len(rows)*HORIZON*5}
    put(output/"summary.json",{"method":sha,"groups":groups,"pairs":choices})
    print(groups,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","capture","score"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int)
    p.add_argument("--model",type=Path)
    a=p.parse_args()
    if a.phase=="register":
        register(a.study,a.raw,a.output)
    elif a.phase=="capture":
        capture_one(a.raw,a.study,a.output,a.seed,a.model)
    else:
        evaluate(a.raw,a.output)
