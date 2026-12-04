"""Test how much a predicted intermediate can accomplish by a fixed public decoder."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from mpbench.h1_workload import Task
from scripts.audit_model_process_semantic_transfer import bootstrap, public_parts
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_step_feedback import ARMS, OPS
from scripts.run_model_process_step_feedback import best, inputs
from scripts.verify_model_process_cycle_study import read, semantics


def image_of_step(item):
    task = Task(**item)
    raw = public_parts(task)
    if task.domain == "table":
        _, predicate, bound, rows = raw
        valid = {i for i,(k,_) in enumerate(rows,1) if (k==bound if predicate=="EQ" else k>=bound)}
        return [0,*[v%4 for _,v in rows]], valid or {0}
    _, program = raw
    outcomes = []
    for digit in range(4):
        for operation, operand in program[2:]:
            digit = OPS[operation](digit,operand)%4
        outcomes.append(digit)
    return outcomes,set(range(4))


def registered(root):
    plan = read(root/"step-decoder-method.json")
    assert plan["program"]==file_hash(Path(__file__))
    assert plan["trial"]==file_hash(root/"registration.json")
    return plan


def analyze(root):
    plan = registered(root)
    method, registry = inputs(root)
    raw = read(root/"score.json")
    assert raw["registration"]==plan["trial"]
    all_groups = defaultdict(list)
    for row in registry["cohorts"]:
        seed = str(row["seed"])
        public=root/"cohorts"/seed/"audit-public.json"
        assert file_hash(public)==row["objects"]["audit-public"]
        queries=read(public)["audit"]
        evaluator=root/"cohorts"/seed/"audit-private.json"
        assert file_hash(evaluator)==row["objects"]["audit-private"]
        labels=read(evaluator)["audit"]
        path=root/f"forecast-{seed}.json"
        assert file_hash(path)==raw["histories"][seed]["forecast_sha"]
        tape=read(path)
        views={"frozen":tape["frozen"]}
        for name in ARMS:
            views[name]=tape["learned"][name][str(method["cycles"])]["forecast"]
        for model, group in views.items():
            counts=defaultdict(Counter)
            for item, label, direct, intermediate in zip(queries,labels,group["verbal"],group["step"],strict=True):
                assert item["task_id"]==label["task_id"]==direct["id"]==intermediate["id"]
                expected=semantics(item)[0]
                mapping, eligible=image_of_step(item)
                assert len(mapping)==len(intermediate["p"])
                ideal=label["proof"]["intermediate"]
                assert expected==mapping[ideal] and ideal in eligible
                step=best(intermediate["p"])
                terminal=best(direct["p"])
                lifted=[0.0]*4
                for digit, p in zip(mapping,intermediate["p"],strict=True):
                    lifted[digit]+=p
                decision=best(lifted)
                d="transfer" if label["lane"]=="transfer" else "retention"
                for cell in ("all",item["domain"],d,item["domain"]+"/"+d):
                    counts[cell].update({"n":1,"direct":terminal==expected,
                        "chosen_step":step==ideal,"decoded_step":mapping[step]==expected,
                        "decoded_distribution":decision==expected,"invalid_step":step not in eligible,
                        "agreement":terminal==decision,"agreement_correct":terminal==decision==expected,
                        "oracle_either":terminal==expected or decision==expected})
            for scope,data in counts.items():
                key=f"{model}/{scope}"
                assert data["direct"]==raw["histories"][seed]["frozen"]["verbal"]["groups"][scope]["correct"] if model=="frozen" else (
                    data["direct"]==raw["histories"][seed]["heads"][model][str(method["cycles"])]["verbal"]["groups"][scope]["correct"])
                all_groups[key].append({"seed":seed,**data})
    result={}
    for key, cells in all_groups.items():
        tally=Counter()
        for cell in cells:
            tally.update({k:v for k,v in cell.items() if k!="seed"})
        d=[100*(t["decoded_distribution"]-t["direct"])/t["n"] for t in cells]
        result[key]={"counts":dict(tally),"by_history":cells,"projection_delta_pp":round(mean(d),6),
                     "interval_pp":bootstrap(d)}
    return {"source":file_hash(root/"score.json"),"planned_before_unblind":plan["before_unblind"],
            "additional_gpu_forwards":0,"effects":result}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","score"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.phase=="register":
        inputs(a.study)
        put(a.study/"step-decoder-method.json",{"trial":file_hash(a.study/"registration.json"),
            "program":file_hash(Path(__file__)),"before_unblind":not(a.study/"score.json").exists(),
            "readout":"decode only the model's row or midpoint with the remaining public operations"})
    else:
        result=analyze(a.study)
        put(a.output,result)
        for key,row in result["effects"].items():
            if key.endswith("/transfer") or key.endswith("/table"):
                print(key,row["counts"],row["projection_delta_pp"],flush=True)


if __name__=="__main__":
    main()
