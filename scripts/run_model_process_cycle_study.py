"""Exercise the frozen model process over paired real Qwen learning cycles."""

from argparse import ArgumentParser
from hashlib import sha256
from json import loads
from math import log
from os import getpid
from pathlib import Path
from secrets import randbelow, token_hex
from subprocess import check_output
from time import monotonic

from model_process import ModelProcess, ProcessStore
from model_process.supervisor import choose_dispatch, choose_learning
from mpbench.h1_workload import Task, public_remainder
from mpbench.stream_ledger import open_stream
from scripts.model_process_cycle_workload import (
    ARMS, CANDIDATE_MARKS, DELAY, LABELS, REVISION, TASKS, VERSION, file_hash, put, seal_reads, task_data,
)
from scripts.run_h1_development import assessor, deliver


FILES=(
    "scripts/run_model_process_cycle_study.py","scripts/model_process_cycle_workload.py",
    "scripts/model_process_cycle_backend.py","src/model_process/supervisor.py",
    "scripts/verify_model_process_cycle_study.py","scripts/analyze_model_process_cycle_study.py",
    "scripts/check_model_process_cycle_lifecycle.py","docs/model-process-cycle-study.md",
    "src/model_process/runtime.py","src/model_process/store.py","src/model_process/neural.py",
    "src/model_process/records.py","src/mpbench/stream_ledger.py","src/mpbench/h1_evaluator.py",
    "src/mpbench/h1_workload.py","scripts/run_h1_development.py",
)
ENDINGS=(20,40,60,80,100)
LIMIT=320
DROP=.03


def read(path):
    return loads(path.read_bytes())


def budget(cycles):
    # Accounts for first answers, two matched validation passes, one
    # teacher+train forward per cycle, and paired cold-resume witnesses.
    return {"forward_sequences":(TASKS+6)*cycles+14, "forward_padded":LIMIT*((TASKS+6)*cycles+14),
            "forward_tokens":LIMIT*((TASKS+6)*cycles+14), "forward_calls":(TASKS+4)*cycles+14,
            "receipt_calls":TASKS*cycles, "retrieved_examples":2*TASKS*cycles,
            "backward_sequences":cycles, "backward_padded":LIMIT*cycles, "train_tokens":LIMIT*cycles}


def register(root, engineering):
    count=4 if engineering else 100
    modes=1 if engineering else 3
    low=4_315_100_000 if engineering else 4_316_100_000
    seeds=sorted({low+randbelow(500_000) for _ in range(modes)})
    while len(seeds)!=modes:
        seeds=sorted(set(seeds)|{low+randbelow(500_000)})
    if not engineering and check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("commit the experiment protocol before drawing formal seeds")
    root.mkdir()
    method={"version":VERSION,"base":REVISION,"cycles":count,"arms":ARMS,
            "mode":"engineering" if engineering else "continuous-study",
            "budget":budget(count),"loss_limit":DROP,"idle_cost":3,
            "boundaries":[2,4] if engineering else list(ENDINGS),"candidate_marks":CANDIDATE_MARKS,
            "files":{f:file_hash(Path(f)) for f in FILES},"human":0}
    put(root/"method.json",method)
    cohort=[]
    for seed in seeds:
        dest=root/"cohorts"/str(seed)
        dest.mkdir(parents=True)
        data=task_data(seed,token_hex(24),count)
        names=("public","evaluator","audit-public","audit-private")
        for name,value in zip(names,data,strict=True):
            p=dest/f"{name}.json"
            put(p,value)
            if name.endswith("private") or name=="evaluator":
                p.chmod(0o600)
        cohort.append({"seed":seed,"objects":{name:file_hash(dest/f"{name}.json") for name in names}})
    put(root/"registration.json",{"method":file_hash(root/"method.json"),"cohorts":cohort})
    print("REGISTERED",file_hash(root/"registration.json"),seeds,flush=True)


def inputs(root, seed):
    method=read(root/"method.json")
    registration=read(root/"registration.json")
    assert file_hash(root/"method.json")==registration["method"]
    assert method["files"]=={f:file_hash(Path(f)) for f in FILES}
    cohort,= [x for x in registration["cohorts"] if x["seed"]==seed]
    location=root/"cohorts"/str(seed)
    assert file_hash(location/"public.json")==cohort["objects"]["public"]
    return method,cohort,location


def cost(lengths, calls, *, train=0, retrieved=0):
    units={"forward_sequences":len(lengths),"forward_tokens":sum(lengths),
           "forward_padded":LIMIT*len(lengths),"forward_calls":calls}
    if train:
        units.update(backward_sequences=1,backward_padded=LIMIT,train_tokens=train)
    if retrieved:
        units["retrieved_examples"]=retrieved
    return units


def neighbor_prompt(backend, task, tasks, receipts):
    """Use the public semantics to retrieve only verified same-protocol neighbors."""
    score=public_remainder(task)
    authorized=[r for r in receipts.values() if r["receipt"] and tasks[r["step"]].protocol==task.protocol]
    ranked=sorted(authorized,key=lambda row:(public_remainder(tasks[row["step"]])==score,
                  tasks[row["step"]].domain==task.domain,row["step"]),reverse=True)[:2]
    chosen=[]
    for candidate in ranked:
        k=candidate["step"]
        ex=f"{tasks[k].domain}:\n{tasks[k].body}\nLabel: {candidate['receipt']['verified_target']}"
        proposed=[*chosen,(k,ex)]
        block="\n\n".join(x[1] for x in proposed)
        prompt=backend.prompt(f"Verified past examples in this protocol:\n{block}\n\n{task.prompt()}")
        if len(backend.tokenize(prompt))<=LIMIT:
            chosen=proposed
    if not chosen:
        return backend.prompt(task.prompt()),[]
    examples="\n\n".join(x[1] for x in chosen)
    return backend.prompt(f"Verified past examples in this protocol:\n{examples}\n\n{task.prompt()}"),[x[0] for x in chosen]


def loss(probabilities, label):
    return -log(max(1.e-9,probabilities[LABELS.index(label)]))


def seals(model):
    return {k:sha256(v).hexdigest() for k,v in model.snapshot().items()}


def rows(ledger):
    return {row["step"]:row for row in ledger.records()["submissions"]}


def submit(process, ledger, tasks, evaluator, step, arm):
    deliver(ledger,evaluator)
    task,backend=tasks[step],process.backend
    observation=backend.prompt(task.prompt())
    prompt,support=(neighbor_prompt(backend,task,tasks,rows(ledger)) if arm=="rag" else (observation,[]))
    units=cost([len(backend.tokenize(prompt))],1,retrieved=len(support))
    attempt=ledger.begin("predict",units,step=step)
    assert choose_dispatch(task_ready=True,idle_slots=0,reload_cost=3)=="infer"
    p=process.infer(prompt)
    selected=LABELS[max(range(len(LABELS)),key=p.__getitem__)]
    ledger.submit(attempt,observation,selected,units)
    return {"step":step,"task":task.task_id,"probability":p,"selected":selected,"sources":support}


def cycle_gates(tasks, cycle):
    base=TASKS*cycle
    gates={"current":base+2}
    latest=next((i for i in range(cycle-1,-1,-1)
                 if tasks[TASKS*i+2].protocol!=tasks[base+2].protocol),None)
    if latest is not None:
        gates["revisit"]=TASKS*latest+2
    return gates


def write_cycle(process, ledger, predictions, tasks, cycle, arm):
    records=rows(ledger)
    candidates=[(r["step"],loss(r["probability"],records[r["step"]]["receipt"]["verified_target"]))
                for r in predictions[:2]]
    gates=cycle_gates(tasks,cycle)
    backend=process.backend
    prompts=[records[k]["observation"] for k in gates.values()]
    labels=[records[k]["receipt"]["verified_target"] for k in gates.values()]
    work=[]
    def measure(model):
        scores=model.probabilities(prompts)
        values={name:loss(p,label) for name,p,label in zip(gates,scores,labels,strict=True)}
        work.append({"losses":values,"probabilities":scores})
        return {name:-v for name,v in values.items()}

    # Use the most recent measurement of this very old-protocol sentinel.
    previous = None
    recent_fast = 0
    after_consolidation = True
    for row in reversed(ledger.records()["attempts"]):
        outcome = row["outcome"]
        if outcome is None or "gate" not in outcome:
            continue
        if previous is None and "revisit" in gates and outcome["gates"].get("revisit") == gates["revisit"]:
            previous = outcome["gate"][-1]["losses"]["revisit"]
        if outcome["result"]["accepted"]:
            if outcome["decision"]["action"] == "consolidate":
                after_consolidation = False
            elif after_consolidation:
                recent_fast += 1
    lease=ledger.budgets["backward_sequences"]-ledger.snapshot()["charged"]["backward_sequences"]
    decision=choose_learning(candidates,lease=lease,live_updates=recent_fast,revisit_loss=previous)
    source=decision.source if arm=="process" else candidates[-1][0]
    active=arm in ("process","online-lora") and decision.steps>0
    prompt_tokens=[len(backend.tokenize(text)) for text in prompts]
    example_tokens=len(backend.tokenize(records[source]["observation"]))
    lengths=2*prompt_tokens+([example_tokens]*2 if active else [])
    bill=cost(lengths,4 if active else 2,train=example_tokens if active else 0)
    attempt=ledger.begin("learn" if active else "probe",bill,step=source)
    if active:
        experience=ledger.experience(source)
        process.observe(experience)
        before=seals(backend)
        candidates_for_audit=[]
        def validate(model):
            measured=measure(model)
            if cycle+1 in CANDIDATE_MARKS:
                digest=process.store.put(model.snapshot()["adapters.safetensors"])
                candidates_for_audit.append(digest)
            return measured if arm=="process" else {"baseline-observational-only":0.}
        if arm=="process" and decision.action=="consolidate":
            result=process.consolidate(validate,steps=decision.steps,max_drop=DROP,replay_limit=1)
        else:
            result=process.learn(experience.episode_id,validate,steps=1,max_drop=DROP)
        after=seals(backend)
        if not result["accepted"]:
            assert before==after
    else:
        candidates_for_audit=[]
        before=after=seals(backend)
        measure(backend)
        measure(backend)
        result={"accepted":False,"reason":"frozen parameters"}
    output={"source":source,"decision":decision.__dict__ if arm=="process" else {"action":"linear-adapter" if active else "retain"},
            "gates":gates,"gate":work,"before":before,"after":after,"result":result,"cost":bill,
            "candidates_for_audit":candidates_for_audit}
    ledger.finish(attempt,bill,output)
    return output


def witness(process, ledger, task):
    prompt=process.backend.prompt(task.prompt())
    units=cost([len(process.backend.tokenize(prompt))],1)
    attempt=ledger.begin("probe",units)
    value=process.infer(prompt)
    ledger.finish(attempt,units,{"resume_witness":value})
    return value


def run(args, *, input_reader=inputs, writer=write_cycle, online_slots=None, experiment=VERSION):
    from scripts.model_process_cycle_backend import CycleBackend
    import torch

    start=monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    root,seed,arm=args.study,args.seed,args.arm
    method,cohort,home=input_reader(root,seed)
    denied=seal_reads(home/f"{p}.json" for p in ("evaluator","audit-public","audit-private"))
    tasks=[Task(**t) for t in read(home/"public.json")["stream"]]
    destination=root/"runs"/str(seed)/arm
    destination.mkdir(parents=True,exist_ok=True)
    state_store=ProcessStore(destination/"state")
    backend=CycleBackend(args.model,seed,arm=="online-lora" if online_slots is None else online_slots)
    process_id=f"mp-{seed}-{arm}"
    previous=sorted(destination.glob("session-*.json"))
    if previous:
        saved=read(previous[-1])
        assert saved["pid"]!=getpid() and saved["until"]<args.until
        before=saved["until"]
        process=ModelProcess.resume(state_store,process_id,backend)
        assert process.commit==saved["head"] and seals(backend)==saved["snapshot"]
        assert process.state["goals"]==saved["goals"]
    else:
        before=0
        process=ModelProcess.spawn(state_store,backend,process_id,
            goals={"experiment":experiment,"input":file_hash(root/"registration.json")})
        put(destination/"initial.json",{"head":process.commit,"snapshot":seals(backend),"base":backend.base_ref.to_dict()})
    next_boundary=next(x for x in method["boundaries"] if x>before)
    assert args.until==next_boundary
    prior_result=None
    identity={"version":experiment,"study":file_hash(root/"registration.json"),"cohort":cohort,"arm":arm}
    with open_stream(state_store,process_id,[t.task_id for t in tasks],DELAY,method["budget"],identity) as ledger:
        assert ledger.snapshot()["cursor"]==before*TASKS, "unexpected work after the sealed boundary"
        if previous:
            prior_result=witness(process,ledger,tasks[0])
            assert prior_result==saved["witness"]
        with assessor(home/"evaluator.json",state_store.root/"metadata.sqlite",cohort["objects"]["evaluator"]) as evaluator:
            for cycle in range(before,args.until):
                predictions=[submit(process,ledger,tasks,evaluator,i,arm)
                             for i in range(TASKS*cycle,TASKS*(cycle+1))]
                deliver(ledger,evaluator)
                result=writer(process,ledger,predictions,tasks,cycle,arm)
                put(destination/f"cycle-{cycle+1:03d}.json",
                    {"cycle":cycle+1,"head":process.commit,"predictions":predictions,"update":result})
                if (cycle+1)%10==0 or cycle+1==args.until:
                    print("CYCLE",seed,arm,cycle+1,process.state,flush=True)
            if args.until==method["cycles"]:
                ledger.drain_clock()
                deliver(ledger,evaluator)
                put(destination/"ledger.json",ledger.records())
        reference=witness(process,ledger,tasks[0])
        snapshot=seals(backend)
        idle=choose_dispatch(task_ready=False,idle_slots=4,reload_cost=method["idle_cost"])
        assert idle=="hibernate"
        process.hibernate()
        checkpoint=ledger.snapshot()
    put(destination/f"session-{args.until:03d}.json",
        {"from":before,"until":args.until,"pid":getpid(),"head":process.commit,
         "resumed_witness":prior_result,"witness":reference,"snapshot":snapshot,"goals":process.state["goals"],
         "state":process.state,"idle":idle,"blocked_direct_reads":denied,
         "lease":checkpoint["charged"],"measured":checkpoint["measured"],
         "peak_cuda_bytes":torch.cuda.max_memory_allocated(),"seconds":monotonic()-start})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","run"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--engineering",action="store_true")
    p.add_argument("--model",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--until",type=int)
    args=p.parse_args()
    if args.phase=="register":
        register(args.study,args.engineering)
    else:
        run(args)


if __name__=="__main__":
    main()
