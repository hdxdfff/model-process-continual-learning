"""Run new matched trajectories differing only in candidate publication."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from secrets import randbelow, token_hex
from subprocess import check_output

from scripts.calibrate_model_process_gate import VERSION, gate_features, log_loss, policy_decision
from scripts.model_process_cycle_workload import CANDIDATE_MARKS, file_hash, put, task_data
from scripts.run_model_process_cycle_study import ENDINGS, budget, cost, cycle_gates, read, rows, run, seals
from scripts.verify_model_process_cycle_study import capture


ARMS=("all","sentinel","calibrated")
FILES=(
    "scripts/calibrate_model_process_gate.py","scripts/run_model_process_candidate_gate.py",
    "scripts/verify_model_process_candidate_gate.py","scripts/run_model_process_cycle_study.py",
    "scripts/verify_model_process_cycle_study.py","scripts/model_process_cycle_workload.py",
    "scripts/model_process_cycle_backend.py","scripts/run_h1_development.py","docs/model-process-candidate-gate.md",
    "src/model_process/runtime.py","src/model_process/store.py","src/model_process/neural.py",
    "src/model_process/records.py","src/model_process/supervisor.py",
    "src/mpbench/stream_ledger.py","src/mpbench/h1_evaluator.py","src/mpbench/h1_workload.py",
)


def register(root, calibration, engineering):
    if check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("commit the scheduled comparison before drawing seeds")
    recipe=read(calibration)
    assert recipe["version"]==VERSION
    source=file_hash(calibration)
    cycles=8 if engineering else 100
    boundary=[4,8] if engineering else list(ENDINGS)
    low=4_318_800_000 if engineering else 4_318_100_000
    n=1 if engineering else 3
    seeds=set()
    while len(seeds)<n:
        seeds.add(low+randbelow(500_000))
    assert seeds.isdisjoint(recipe["seeds"])
    root.mkdir()
    with (root/"calibration.json").open("xb") as f:
        f.write(calibration.read_bytes())
    method={"version":VERSION,"cycles":cycles,"boundaries":boundary,"arms":ARMS,"budget":budget(cycles),
            "candidate_marks":CANDIDATE_MARKS,"loss_limit":.03,"idle_cost":3,"calibration":source,
            "engineering":engineering,"human":0,"files":{f:file_hash(Path(f)) for f in FILES}}
    put(root/"method.json",method)
    cohort=[]
    for seed in sorted(seeds):
        dest=root/"cohorts"/str(seed)
        dest.mkdir(parents=True)
        names=("public","evaluator","audit-public","audit-private")
        for name,value in zip(names,task_data(seed,token_hex(24),cycles),strict=True):
            p=dest/f"{name}.json"
            put(p,value)
            if name in ("evaluator","audit-private"):
                p.chmod(0o600)
        cohort.append({"seed":seed,"objects":{name:file_hash(dest/f"{name}.json") for name in names}})
    put(root/"registration.json",{"method":file_hash(root/"method.json"),"cohorts":cohort})
    print("REGISTERED",file_hash(root/"registration.json"),sorted(seeds),flush=True)


def inputs(root,seed):
    method=read(root/"method.json")
    reg=read(root/"registration.json")
    assert method["calibration"]==file_hash(root/"calibration.json")
    assert reg["method"]==file_hash(root/"method.json")
    assert method["files"]=={f:file_hash(Path(f)) for f in FILES}
    entry,=[row for row in reg["cohorts"] if row["seed"]==seed]
    home=root/"cohorts"/str(seed)
    assert file_hash(home/"public.json")==entry["objects"]["public"]
    return method,entry,home


def publish(process,ledger,predictions,tasks,cycle,arm,*,coefficients):
    source=predictions[1]["step"]
    records=rows(ledger)
    gates=cycle_gates(tasks,cycle)
    prompts=[records[k]["observation"] for k in gates.values()]
    labels=[records[k]["receipt"]["verified_target"] for k in gates.values()]
    backend=process.backend
    experience=ledger.experience(source)
    length=len(backend.tokenize(experience.observation))
    expenses=cost([len(backend.tokenize(p)) for p in prompts]*2+[length]*2,4,train=length)
    attempt=ledger.begin("learn",expenses,step=source)
    process.observe(experience)
    before=seals(backend)
    measures=[]
    marks=[]
    decision={}

    def evaluate(model):
        p=model.probabilities(prompts)
        losses={k:log_loss(values,label) for k,values,label in zip(gates,p,labels,strict=True)}
        measures.append({"losses":losses,"probabilities":p})
        if cycle+1 in CANDIDATE_MARKS:
            marks.append(process.store.put(model.snapshot()["adapters.safetensors"]))
        if len(measures)==1:
            return {"publication":0.}
        features=gate_features(measures[0]["probabilities"],p,labels,experience.target)
        accepted,risk=policy_decision(arm,features,coefficients)
        decision.update(features=features,risk=risk,publish=accepted,candidate=seals(model))
        return {"publication":-1. if not accepted else 0.}

    result=process.learn(experience.episode_id,evaluate,steps=1,max_drop=0.)
    assert result["accepted"]==decision["publish"]
    after=seals(backend)
    if result["accepted"]:
        assert decision["candidate"]==after
    else:
        assert before==after
    output={"source":source,"decision":{"action":"linear-adapter",**decision},"gates":gates,"gate":measures,
            "before":before,"after":after,"result":result,"cost":expenses,"candidates_for_audit":marks}
    ledger.finish(attempt,expenses,output)
    return output


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","run","capture"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--calibration",type=Path)
    p.add_argument("--engineering",action="store_true")
    p.add_argument("--model",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--until",type=int)
    args=p.parse_args()
    if args.phase=="register":
        register(args.study,args.calibration,args.engineering)
    elif args.phase=="run":
        formula=read(args.study/"calibration.json")["coefficients"]
        run(args,input_reader=inputs,writer=partial(publish,coefficients=formula),online_slots=True,experiment=VERSION)
    else:
        capture(args,*inputs(args.study,args.seed),online_slots=True,learning_arm=True)


if __name__=="__main__":
    main()
