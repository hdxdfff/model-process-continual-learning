"""Calibrate publication decisions on previously sealed real Qwen candidates."""

from argparse import ArgumentParser
from math import fsum, log
from pathlib import Path
from time import monotonic

from model_process import ProcessStore
from mpbench.h1_workload import Task
from scripts.model_process_cycle_workload import LABELS, file_hash, put, seal_reads
from scripts.verify_model_process_cycle_study import read, validate_dataset


REGULARIZATION = (.1, .5, 2.)
FEATURES = ("current_delta", "revisit_delta", "uniform_delta", "mean_tv",
            "mean_trained_label_delta", "has_revisit")
VERSION = "publication-gate-v1"


def log_loss(values, label):
    return -log(max(values[LABELS.index(label)], 1e-9))


def gate_features(before, after, labels, trained_label):
    if len(before) not in (1, 2):
        raise ValueError("one current and optionally one revisit probe required")
    sets = list(zip(before, after, labels, strict=True))
    deltas = [log_loss(b,label)-log_loss(a,label) for a,b,label in sets]
    uniform = fsum(log_loss(b,label)-log_loss(a,label) for a,b,_ in sets for label in LABELS)
    tv = fsum(abs(x-y) for a,b,_ in sets for x,y in zip(a,b,strict=True))
    train = fsum(log_loss(b,trained_label)-log_loss(a,trained_label) for a,b,_ in sets)
    return [deltas[0],deltas[-1],uniform/(4*len(sets)),tv/(2*len(sets)),train/len(sets),int(len(sets)==2)]


def policy_decision(mode, features, frozen):
    if mode == "all":
        return True, None
    if mode == "sentinel":
        score = max(features[:2]) - .03
    elif mode == "calibrated":
        scaled = [(x-m)/s for x,m,s in zip(features,frozen["mean"],frozen["scale"],strict=True)]
        score = frozen["intercept"]+fsum(x*w for x,w in zip(scaled,frozen["weight"],strict=True))
    else:
        raise ValueError("unknown publication policy")
    return score <= 0., score


def old_inputs(root, seed):
    path = root/"runs"/str(seed)/"online-lora"
    entry, = [s for s in read(root/"registration.json")["cohorts"] if s["seed"]==seed]
    return entry,path,root/"cohorts"/str(seed)


def capture(source, model, output, seed, fixture=False):
    import torch
    from scripts.model_process_cycle_backend import CycleBackend

    entry, path, cohort = old_inputs(source,seed)
    start = monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    assert file_hash(cohort/"audit-public.json")==entry["objects"]["audit-public"]
    guard = seal_reads(cohort/f"{lane}.json" for lane in ("audit-private","evaluator"))
    probes = [Task(**item) for item in read(cohort/"audit-public.json")["audit"]]
    backend = CycleBackend(model,seed,True)
    store = ProcessStore(path/"state")
    prompts = [backend.prompt(item.prompt()) for item in probes]
    initial = read(path/"initial.json")["head"]
    cycles = range(101) if not fixture else (0,1,100)
    forecasts = []
    for cycle in cycles:
        head = read(path/f"cycle-{cycle:03d}.json")["head"] if cycle else initial
        backend.restore(store.snapshot(head))
        scores = [row for i in range(0,len(prompts),4) for row in backend.probabilities(prompts[i:i+4])]
        forecasts.append({"cycle":cycle,"head":head,"scores":scores})
        if cycle in (0,100):
            frozen = read(path/"audit-capture.json")["predictions"][str(cycle)]["forecasts"]
            assert scores==frozen
        if cycle%20==0:
            print("Captured",seed,cycle,flush=True)
    put(output,{"seed":seed,"registration":file_hash(source/"registration.json"),
                "public":entry["objects"]["audit-public"],"forecasts":forecasts,"blocked_reads":guard,
                "forward_calls":len(forecasts)*len(prompts)//4,"forward_padded":len(forecasts)*len(prompts)*320,
                "seconds":monotonic()-start,"cuda_bytes":torch.cuda.max_memory_allocated()})


def records(source, workspace, seed):
    entry,path,cohort = old_inputs(source,seed)
    data = read(workspace/f"dev-{seed}.json")
    assert data["registration"]==file_hash(source/"registration.json")
    assert data["public"]==entry["objects"]["audit-public"]
    assert data["blocked_reads"]==["audit-private.json","evaluator.json"]
    stream,due,probes,truth = validate_dataset(cohort,entry)
    observed = data["forecasts"]
    assert [row["cycle"] for row in observed]==list(range(101))
    for left,right in zip(observed,observed[1:]):
        row = read(path/f"cycle-{right['cycle']:03d}.json")
        update = row["update"]
        assert row["head"]==right["head"] and update["result"]["accepted"]
        gates = update["gates"]
        labels = [due[k]["label"] for k in gates.values()]
        for version in update["gate"]:
            assert all(abs(log_loss(p,l)-version["losses"][group])<1.e-10 for
                       group,p,l in zip(gates,version["probabilities"],labels,strict=True))
        features = gate_features(*[v["probabilities"] for v in update["gate"]],labels,
                                 due[update["source"]]["label"])
        losses = [log_loss(b,t["label"])-log_loss(a,t["label"])
                  for a,b,t in zip(left["scores"],right["scores"],truth,strict=True)]
        mean = fsum(losses)/len(losses)
        old_protocol = stream[gates["revisit"]]["protocol"] if "revisit" in gates else None
        revisit = [x for x,p in zip(losses,probes,strict=True) if p["protocol"]==old_protocol]
        worst_group = max(mean,fsum(revisit)/len(revisit)) if revisit else mean
        yield {"seed":seed,"cycle":right["cycle"],"features":features,"risk":worst_group,"mean_nll":mean}


def fit_rows(items, rate):
    import numpy as np

    points = np.array([r["features"] for r in items])
    target = np.array([r["risk"] for r in items])
    mean = points.mean(axis=0)
    scale = np.maximum(points.std(axis=0),1e-6)
    design = (points-mean)/scale
    weight = np.linalg.solve(design.T@design+rate*len(points)*np.eye(design.shape[1]),
                             design.T@(target-target.mean()))
    return {"mean":mean.tolist(),"scale":scale.tolist(),"weight":weight.tolist(),
            "intercept":float(target.mean())}


def assess(mode, rows, recipe):
    accepted = [r for r in rows if (mode!="reject" and policy_decision(mode,r["features"],recipe)[0])]
    return {"risk_per_candidate":round(fsum(r["risk"] for r in accepted)/len(rows),12),
            "mean_nll_per_candidate":round(fsum(r["mean_nll"] for r in accepted)/len(rows),12),
            "accepted":len(accepted),"harmful_accepted_under_target":sum(r["risk"]>0 for r in accepted),
            "beneficial_rejected_under_target":sum(r["risk"]<0 for r in rows)-sum(r["risk"]<0 for r in accepted),
            "candidates":len(rows)}


def fit(source, workspace):
    seeds = [r["seed"] for r in read(source/"registration.json")["cohorts"]]
    assert len(seeds)==3
    dataset = [r for seed in seeds for r in records(source,workspace,seed)]
    put(workspace/"development-records.json",dataset)
    comparisons = {mode:assess(mode,dataset,None) for mode in ("all","sentinel","reject")}
    heldout = []
    for rate in REGULARIZATION:
        marks = []
        by_seed = {}
        for seed in seeds:
            training = [r for r in dataset if r["seed"]!=seed]
            testing = [r for r in dataset if r["seed"]==seed]
            found = fit_rows(training,rate)
            by_seed[str(seed)] = assess("calibrated",testing,found)
            marks.append(by_seed[str(seed)]["risk_per_candidate"])
        heldout.append({"rate":rate,"risk":round(fsum(marks)/len(marks),12),"by_seed":by_seed})
    selected = min(heldout,key=lambda record:(record["risk"],-record["rate"]))
    output = {"version":VERSION,"features":FEATURES,"target":"max(mean_nll, mean_revisit_nll)",
              "risk_threshold":0.,"inputs":[file_hash(workspace/f"dev-{s}.json") for s in seeds],
              "seeds":seeds,"development":file_hash(workspace/"development-records.json"),
              "controls":comparisons,"leave_one_seed_out":heldout,"selected":selected,
              "coefficients":fit_rows(dataset,selected["rate"])}
    put(workspace/"calibration.json",output)
    print("Calibration",file_hash(workspace/"calibration.json"),selected,flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fixture","capture","fit"))
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--seed",type=int)
    args = p.parse_args()
    if args.phase=="fit":
        fit(args.source,args.workspace)
    else:
        name = f"dev-{args.seed}.json" if args.phase=="capture" else "gpu-fixture.json"
        capture(args.source,args.model,args.workspace/name,args.seed,args.phase=="fixture")


if __name__=="__main__":
    main()
