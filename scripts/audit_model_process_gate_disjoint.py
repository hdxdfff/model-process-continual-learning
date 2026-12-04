"""Test the held versions on globally disjoint prompts with separate label release."""

from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from random import Random
from secrets import token_hex
from time import monotonic

from model_process import ProcessStore
from mpbench.h1_workload import Task, _candidate, _render
from scripts.model_process_cycle_workload import (
    DOMAINS, LABELS, PROTOCOLS, file_hash, fingerprint, put, seal_reads,
)
from scripts.verify_model_process_candidate_gate import MODES
from scripts.verify_model_process_cycle_study import read, semantics, statistics, validate_dataset


def cohort_rows(root):
    return read(root/"registration.json")["cohorts"]


def public_geometry(root):
    seen=set()
    for member in cohort_rows(root):
        home=root/"cohorts"/str(member["seed"])
        for file,collection in (("public","stream"),("audit-public","audit")):
            path=home/f"{file}.json"
            assert file_hash(path)==member["objects"][file]
            seen.update(semantics(item)[1] for item in read(path)[collection])
    return seen


def register(old,new,output):
    excluded=public_geometry(old)|public_geometry(new)
    commitment=sorted(excluded)
    nonce=token_hex(24)
    output.mkdir()
    put(output/"excluded.json",commitment)
    origins=[]
    for entry in cohort_rows(new):
        seed=entry["seed"]
        prompts=[]
        for protocol in PROTOCOLS:
            for domain in DOMAINS:
                for lane,axis in (("retention","first"),("transfer","gate")):
                    for residue in range(len(LABELS)):
                        random=Random(f"{nonce}:{seed}:{protocol}:{domain}:{axis}:{residue}")
                        for _ in range(20_000):
                            _,value,answer=_candidate(random,domain,axis)
                            digest=fingerprint([domain,value])
                            if digest not in excluded and answer%len(LABELS)==residue:
                                break
                        else:
                            raise RuntimeError("disjoint test shape could not be constructed")
                        excluded.add(digest)
                        task_id=fingerprint([nonce,seed,protocol,lane,digest])[:32]
                        task=Task(task_id,100,domain,protocol,_render(domain,protocol,value))
                        prompts.append({"task":asdict(task),"lane":lane})
        path=output/f"public-{seed}.json"
        put(path,prompts)
        origins.append({"seed":seed,"public":file_hash(path)})
    method={"source":file_hash(old/"registration.json"),"prospective":file_hash(new/"registration.json"),
            "code":file_hash(Path(__file__)),"excluded":file_hash(output/"excluded.json"),
            "nonce":nonce,"examples":origins,"policy":"same shape with globally new semantic payload",
            "human":0,"evaluation":"initial and final closed-brain states"}
    put(output/"method.json",method)


def predict(new,output,seed,model):
    import torch
    from scripts.model_process_cycle_backend import CycleBackend

    start=monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    method=read(output/"method.json")
    assert method["code"]==file_hash(Path(__file__))
    assert method["prospective"]==file_hash(new/"registration.json")
    entry,=[r for r in method["examples"] if r["seed"]==seed]
    home=new/"cohorts"/str(seed)
    guardian=seal_reads(home/f"{name}.json" for name in ("audit-private","evaluator"))
    path=output/f"public-{seed}.json"
    assert file_hash(path)==entry["public"]
    probes=[Task(**r["task"]) for r in read(path)]
    backend=CycleBackend(model,seed,True)
    prompts=[backend.prompt(task.prompt()) for task in probes]
    states={}
    for arm in MODES:
        case=new/"runs"/str(seed)/arm
        store=ProcessStore(case/"state")
        heads={stage:read(case/name)["head"] for stage,name in (
            ("initial","initial.json"),("terminal","session-100.json"))}
        states[arm]={}
        for phase,head in heads.items():
            backend.restore(store.snapshot(head))
            forecasts=[p for i in range(0,len(prompts),4) for p in backend.probabilities(prompts[i:i+4])]
            states[arm][phase]={"head":head,"scores":forecasts}
    assert states["all"]["initial"]["scores"]==states["sentinel"]["initial"]["scores"]==states["calibrated"]["initial"]["scores"]
    put(output/f"pred-{seed}.json",{"method":file_hash(output/"method.json"),"seed":seed,"predictions":states,
                                    "guardian":guardian,"seconds":monotonic()-start,"forward_sequences":192})


def score(old,new,output):
    method=read(output/"method.json")
    assert method["source"]==file_hash(old/"registration.json")
    assert method["prospective"]==file_hash(new/"registration.json")
    assert method["excluded"]==file_hash(output/"excluded.json")
    seen=public_geometry(old)|public_geometry(new)
    assert seen==set(read(output/"excluded.json"))
    assert all((output/f"pred-{row['seed']}.json").is_file() for row in method["examples"])
    origins={r["seed"]:r for r in cohort_rows(new)}
    result={}
    for entry in method["examples"]:
        seed=entry["seed"]
        filename=output/f"public-{seed}.json"
        assert entry["public"]==file_hash(filename)
        path=new/"cohorts"/str(seed)
        flow,due,_,_=validate_dataset(path,origins[seed])
        mapping={(x["protocol"],semantics(x)[0]):y["label"] for x,y in zip(flow,due,strict=True)}
        probes=read(filename)
        truth=[]
        for row in probes:
            task=row["task"]
            residue,digest,_=semantics(task)
            assert digest not in seen
            seen.add(digest)
            truth.append(mapping[task["protocol"],residue])
        raw=read(output/f"pred-{seed}.json")
        assert raw["method"]==file_hash(output/"method.json") and raw["seed"]==seed
        assert raw["guardian"]==["audit-private.json","evaluator.json"]
        result[str(seed)]={}
        for arm in MODES:
            parent=new/"runs"/str(seed)/arm
            by_phase={}
            for phase,stored in raw["predictions"][arm].items():
                fn="initial.json" if phase=="initial" else "session-100.json"
                assert stored["head"]==read(parent/fn)["head"]
                pred=stored["scores"]
                report={"all":statistics(pred,truth)}
                for lane in ("retention","transfer"):
                    indices=[i for i,r in enumerate(probes) if r["lane"]==lane]
                    report[lane]=statistics([pred[i] for i in indices],[truth[i] for i in indices])
                by_phase[phase]=report
            result[str(seed)][arm]=by_phase
    totals={}
    for arm in MODES:
        totals[arm]={phase:{lane:sum(s[arm][phase][lane]["correct"] for s in result.values())
                            for lane in ("all","retention","transfer")} for phase in ("initial","terminal")}
    put(output/"summary.json",{"method":file_hash(output/"method.json"),"counts":totals,"groups":result})
    print(totals,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","predict","score"))
    p.add_argument("--old",type=Path)
    p.add_argument("--new",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int)
    p.add_argument("--model",type=Path)
    a=p.parse_args()
    if a.phase=="register":
        register(a.old,a.new,a.output)
    elif a.phase=="predict":
        predict(a.new,a.output,a.seed,a.model)
    else:
        score(a.old,a.new,a.output)
