"""Execute matched live acquisition and receipt-triggered learning on real private adapters."""

from argparse import ArgumentParser
from hashlib import sha256
from math import isfinite
from os import getpid
from pathlib import Path
from secrets import randbelow, token_hex
from subprocess import check_output
from time import monotonic

from mpbench.h1_workload import Task
from scripts.audit_model_process_semantic_transfer import TARGET
from scripts.model_process_active_quota import (
    ARMS, MAX_DROP, VERSION, ScoreReference, anchors, assessor, bucket, budget,
    confidence, earn_prior, frozen_reference, negative_loss, used,
)
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash, put, seal_reads
from scripts.model_process_step_feedback import MAX_TOKENS, dataset, parse_target, question
from scripts.run_model_process_step_feedback import best, digest, encode, predict, rag_requests, setup_torch
from scripts.verify_model_process_cycle_study import lookup_object, read, semantics


FILES = (
    "scripts/run_model_process_active_quota.py", "scripts/model_process_active_quota.py",
    "scripts/verify_model_process_active_quota.py", "scripts/model_process_cycle_workload.py",
    "scripts/model_process_step_backend.py", "scripts/model_process_step_feedback.py",
    "scripts/run_model_process_step_feedback.py", "scripts/verify_model_process_step_feedback.py",
    "scripts/run_model_process_instance_forecast.py", "scripts/model_process_instance_forecast.py",
    "scripts/audit_model_process_semantic_transfer.py", "scripts/audit_model_process_readout_state.py",
    "src/model_process/neural.py", "src/model_process/runtime.py", "src/model_process/store.py",
    "src/model_process/records.py", "src/mpbench/h1_workload.py", "src/mpbench/stream_ledger.py",
    "src/mpbench/h1_evaluator.py", "docs/model-process-active-quota.md",
)
OBJECTS = ("public", "evaluator", "audit-public", "audit-private")


def freeze():
    return {name:file_hash(Path(name)) for name in FILES}


def add_previous(source, seen):
    _, prior = registry(source)
    for entry in prior["cohorts"]:
        directory = source/"cohorts"/str(entry["seed"])
        for name,key in ((OBJECTS[0],"stream"),(OBJECTS[2],"audit")):
            path = directory/f"{name}.json"
            assert file_hash(path)==entry["objects"][name]
            for task in read(path)[key]:
                _,shape,_ = semantics(task)
                assert shape not in seen
                seen.add(shape)


def register(root, forecast, steps, previous=None):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    pilot = previous is None
    cycles, cohort_count = (12,1) if pilot else (100,3)
    seen = earn_prior(steps,forecast)
    if previous:
        assert (previous/"run.exit").read_text().strip()=="0"
        add_previous(previous,seen)
    assert len(seen)==(10749 if pilot else 10905)
    root.mkdir()
    put(root/"excluded.json",sorted(seen))
    put(root/"confidence.json",frozen_reference(forecast))
    put(root/"method.json",{"files":freeze(),"base":TARGET,"version":VERSION,"cycles":cycles,
          "goals":"causal reference from earlier scores, purchase-only labels, protected publication",
          "arms":ARMS,"segments":[cycles//2,cycles],"budget":budget(cycles),"reference":file_hash(root/"confidence.json"),
          "pilot":pilot,"previous":file_hash(previous/"registration.json") if previous else None,
          "prior_count":len(seen),"prior":file_hash(root/"excluded.json"),"report":"unweighted paired first answers",
          "sources":{"forecast":file_hash(forecast/"method.json"),"step":file_hash(steps/"registration.json")}})
    offset = 4_329_000_000 if pilot else 4_328_000_000
    seeds=set()
    while len(seeds)<cohort_count:
        seeds.add(offset+randbelow(400_000))
    entries=[]
    for seed in sorted(seeds):
        directory=root/"cohorts"/str(seed)
        directory.mkdir(parents=True)
        nonce=token_hex(24)
        hashes={}
        for kind, sheet in zip(OBJECTS,dataset(seed,nonce,seen,cycles),strict=True):
            file=directory/f"{kind}.json"
            put(file,sheet)
            if kind in ("evaluator","audit-private"):
                file.chmod(0o600)
            hashes[kind]=file_hash(file)
        entries.append({"seed":seed,"objects":hashes,"nonce":nonce})
    put(root/"registration.json",{"method":file_hash(root/"method.json"),"cohorts":entries})
    print("Registered",file_hash(root/"registration.json"),sorted(seeds),flush=True)


def registry(root):
    spec, lock=(read(root/name) for name in ("method.json","registration.json"))
    assert lock["method"] == file_hash(root/"method.json")
    assert spec["files"]==freeze() and spec["base"]==TARGET and spec["version"]==VERSION
    assert spec["reference"]==file_hash(root/"confidence.json")
    assert spec["budget"]==budget(spec["cycles"]) and spec["arms"]==list(ARMS)
    return spec,lock


def build_backend(weights, seed):
    import torch
    from scripts.model_process_step_backend import StepBackend
    from scripts.run_model_process_instance_forecast import neural_reads

    class ActiveBackend(StepBackend):
        def __init__(self):
            super().__init__(weights,seed)
            self.projection=[]
            self.window=MAX_TOKENS

        def infer(self, observation):
            job=(None,None,"verbal",sha256(observation.encode()).hexdigest(),self.tokens_for(observation))
            result,=neural_reads(self,[job],torch,self.projection)
            return {key:result[key] for key in ("p","h","mass","action")}

        def anchor(self, observation):
            with torch.inference_mode():
                p=self.logits([observation],self.window)[0,:4].softmax(0).cpu().tolist()
                return [round(x,10) for x in p]

        def update_fast(self, examples, steps):
            row,=examples
            if steps!=1:
                raise ValueError("one tracked backward per purchased label")
            terminal=parse_target(row.target)["terminal"]
            optimizer=self.fast_optimizer
            optimizer.zero_grad(set_to_none=True)
            try:
                logits=self.logits([row.prompt],self.window)[:,:4]
                loss=torch.nn.functional.cross_entropy(logits,torch.tensor([terminal],device=self.device))
                assert torch.isfinite(loss)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group["params"]],
                    1.0,error_if_nonfinite=True)
                optimizer.step()
                return {"loss":float(loss.detach().cpu()),"gradient":float(norm.detach().cpu()),
                        "target":terminal,"length":self.length(row.prompt),"width":self.window,
                        "optimizer_steps":1,"prompt_sha256":sha256(row.prompt.encode()).hexdigest()}
            finally:
                optimizer.zero_grad(set_to_none=True)

    return ActiveBackend()


def select_purchase(ledger,step):
    cost={"purchases":1}
    attempt=ledger.begin("probe",cost,step=step)
    ledger.finish(attempt,cost,{"purchase":step,"cycle":step//TASKS})


def publish(process, ledger, step, old):
    source, anchor=(ledger.experience(item) for item in (step,old))
    model=process.backend
    original=process.commit
    original_parts=process.store.commit(original)["objects"]
    target = parse_target(anchor.target)["terminal"]
    cost=used(model.length(source.observation),model.window,training=True)
    for name,value in used(model.length(anchor.observation),model.window).items():
        cost[name]+=2*value
    attempt=ledger.begin("learn",cost,step=step)
    traces=[]
    def evaluate(backend):
        p=backend.anchor(anchor.observation)
        traces.append(p)
        return {"earlier_receipt":negative_loss(p,target)}
    process.observe(source)
    result=process.learn(source.episode_id,evaluate,max_drop=MAX_DROP)
    assert len(traces)==2
    assert result["metrics"]["optimizer_steps"]==1 and isfinite(result["metrics"]["loss"])
    if not result["accepted"]:
        assert process.commit==original and digest(model)==original_parts
    record={"step":step,"anchor":old,"anchor_target":target,"before_head":original,
            "validation":result["validation"],"anchor_probabilities":traces, "metrics":result["metrics"],
            "accepted":result["accepted"],"head":result["commit"]}
    ledger.finish(attempt,cost,record)
    return record


def mature(process,ledger,query,tasks,pending,trained,clock,seed):
    events=[]
    while pending and pending[0]+1+DELAY<=clock:
        step=pending.pop(0)
        cost={"receipt_calls":1}
        attempt=ledger.begin("verify",cost,step=step)
        answer=query(attempt)
        receipt=parse_target(answer["verified_target"])
        assert receipt["id"]==tasks[step].task_id
        ledger.release(attempt,receipt["id"],cost,**answer)
        trained.append(step)
        events.append(publish(process,ledger,step,anchors(seed,trained)))
    return events


def restore_earlier(folder, reference, stop):
    pending,trained=[],[]
    for cycle in range(1,stop+1):
        row=read(folder/f"cycle-{cycle:03d}.json")
        for item in row["forecasts"]:
            reference.push(item["bucket"],item["confidence"])
            if item["selector"]["buy"]:
                pending.append(item["step"])
        for result in row["learning"]:
            trained.append(result["step"])
            pending.remove(result["step"])
    return pending,trained


def witness(process,ledger,observation):
    size=process.backend.length(observation)
    cost=used(size,size)
    attempt=ledger.begin("probe",cost)
    measured=process.infer(observation)
    ledger.finish(attempt,cost,{"witness":measured})
    return measured


def run(root,seed,arm,until,weights):
    from model_process import ModelProcess, ProcessStore
    from mpbench.stream_ledger import open_stream

    started=monotonic()
    torch=setup_torch(seed)
    spec,registered=registry(root)
    entry,=(item for item in registered["cohorts"] if item["seed"]==seed)
    protected=[root/"cohorts"/str(row["seed"])/f"{name}.json"
               for row in registered["cohorts"] for name in OBJECTS[1:]]
    guarded=seal_reads(protected)
    home=root/"cohorts"/str(seed)
    public=home/"public.json"
    assert file_hash(public)==entry["objects"]["public"]
    tasks=[Task(**row) for row in read(public)["stream"]]
    policy=read(root/"confidence.json")
    reference=ScoreReference(policy["fixed"],arm=="rolling")
    folder=root/"runs"/str(seed)/arm
    folder.mkdir(parents=True,exist_ok=True)
    store=ProcessStore(folder/"state")
    backend=build_backend(weights,seed)
    prompts=[encode(backend,item,"verbal")[0] for item in tasks]
    lens=[backend.length(x) for x in prompts]
    backend.window=((max(lens)+15)//16)*16
    assert backend.window<=MAX_TOKENS
    process_id=f"quota-{seed}-{arm}"
    goals={"version":VERSION,"registration":file_hash(root/"registration.json"),"arm":arm}
    saved=sorted(folder.glob("session-*.json"))
    if saved:
        prior=read(saved[-1])
        start=prior["until"]
        assert prior["pid"]!=getpid() and prior["state"]["goals"]==goals and prior["width"]==backend.window
        process=ModelProcess.resume(store,process_id,backend)
        assert prior["head"]==process.commit and prior["snapshot"]==digest(backend)
    else:
        start=0
        process=ModelProcess.spawn(store,backend,process_id,goals=goals)
        put(folder/"initial.json",{"head":process.commit,"snapshot":digest(backend),
                                   "base":backend.base_ref.to_dict(),"width":backend.window})
    assert until==next(stop for stop in spec["segments"] if stop>start)
    pending,trained=restore_earlier(folder,reference,start)
    with open_stream(store,process_id,[x.task_id for x in tasks],DELAY,spec["budget"],goals) as ledger:
        mark=ledger.snapshot()
        assert mark["cursor"]==start*TASKS
        assert mark["measured"]["purchases"]==start and mark["measured"]["receipt_calls"]==len(trained)
        resumed=None
        if saved:
            assert pending==prior["pending"] and len(trained)==prior["trained"]
            resumed=witness(process,ledger,prompts[0])
            assert resumed==prior["witness"]
        with assessor(home/"evaluator.json",store.root/"metadata.sqlite",entry["objects"]["evaluator"]) as query:
            for cycle in range(start,until):
                picked=False
                forecasts,learned=[],[]
                for pos in range(TASKS):
                    step=cycle*TASKS+pos
                    cost=used(lens[step],lens[step])
                    attempt=ledger.begin("predict",cost,step=step)
                    physical=process.infer(prompts[step])
                    action=str(best(physical["p"]))
                    assert action==str(physical["action"])
                    ledger.submit(attempt,prompts[step],action,cost)
                    key=bucket(tasks[step])
                    prediction=confidence(policy["weights"],physical,key)
                    choice=reference.choose(key,prediction,TASKS-pos,picked)
                    if choice["buy"]:
                        pending.append(step)
                        select_purchase(ledger,step)
                        picked=True
                    forecasts.append({"step":step,"id":tasks[step].task_id,"bucket":key,
                                      "confidence":prediction,"selector":choice,"physical":physical})
                    learned.extend(mature(process,ledger,query,tasks,pending,trained,step+1,seed))
                assert picked
                if cycle+1==spec["cycles"]:
                    ledger.drain_clock()
                    learned.extend(mature(process,ledger,query,tasks,pending,trained,len(tasks)+DELAY,seed))
                    assert not pending and len(trained)==spec["cycles"]
                put(folder/f"cycle-{cycle+1:03d}.json",{"forecasts":forecasts,"learning":learned,
                                                        "through":cycle+1,"head":process.commit})
                if cycle+1==until or (cycle+1)%10==0:
                    print("Active",seed,arm,cycle+1,"trained",len(trained),
                          "published",process.state["accepted_updates"],flush=True)
        test=witness(process,ledger,prompts[0])
        if until==spec["cycles"]:
            put(folder/"ledger.json",ledger.records())
        state=digest(backend)
        process.hibernate()
        cost=ledger.snapshot()
    put(folder/f"session-{until:03d}.json",{"pid":getpid(),"from":start,"until":until,"head":process.commit,
                  "state":process.state,"snapshot":state,"witness":test,"resumed":resumed,"blocked":guarded,
                  "width":backend.window,"pending":pending,"trained":len(trained),"measured":cost["measured"],
                  "charged":cost["charged"],"seconds":round(monotonic()-started,6),
                  "peak_cuda":torch.cuda.max_memory_allocated()})


def capture(root,seed,weights):
    from scripts.model_process_step_backend import StepBackend

    setup_torch(seed)
    spec,register=registry(root)
    entry,=(item for item in register["cohorts"] if item["seed"]==seed)
    home=root/"cohorts"/str(seed)
    guarded=seal_reads(root/"cohorts"/str(item["seed"])/f"{name}.json"
                       for item in register["cohorts"] for name in ("audit-private","evaluator"))
    for kind in ("public","audit-public"):
        assert file_hash(home/f"{kind}.json")==entry["objects"][kind]
    stream=[Task(**row) for row in read(home/"public.json")["stream"]]
    held=[Task(**row) for row in read(home/"audit-public.json")["audit"]]
    net=StepBackend(weights,seed)
    req=[(task.task_id,net.prompt(question(task,"verbal")[0]),4) for task in held]
    result={}
    source=None
    for arm in ARMS:
        current=root/"runs"/str(seed)/arm
        initial=read(current/"initial.json")
        if source is None:
            source=initial["snapshot"]
            net.restore({key:lookup_object(current/"state",ref) for key,ref in source.items()})
            assert digest(net)==source
            result["frozen"]=predict(net,req)
            choices,refs=rag_requests(net,held,stream,read(current/"ledger.json"))
            result["rag"]={"forecast":predict(net,choices),"refs":refs}
        assert initial["snapshot"]==source
        result[arm]={}
        for stop in spec["segments"]:
            end=read(current/f"session-{stop:03d}.json")
            identity=end["snapshot"]
            net.restore({key:lookup_object(current/"state",ref) for key,ref in identity.items()})
            assert digest(net)==identity
            result[arm][str(stop)]={"head":end["head"],"prediction":predict(net,req)}
    put(root/f"forecast-{seed}.json",{"seed":seed,"registration":file_hash(root/"registration.json"),
                                      "blocked":guarded,"initial":source,"panels":result})


def main():
    parser=ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    for action in ("register","run","capture"):
        p=sub.add_parser(action)
        p.add_argument("--study",type=Path,required=True)
        if action=="register":
            p.add_argument("--forecast",type=Path,required=True)
            p.add_argument("--steps",type=Path,required=True)
            p.add_argument("--previous",type=Path)
        else:
            p.add_argument("--seed",type=int,required=True)
            p.add_argument("--model",type=Path,required=True)
        if action=="run":
            p.add_argument("--arm",choices=ARMS,required=True)
            p.add_argument("--until",type=int,required=True)
    args=parser.parse_args()
    root=args.study.resolve()
    if args.cmd=="register":
        register(root,args.forecast.resolve(),args.steps.resolve(),args.previous.resolve() if args.previous else None)
    elif args.cmd=="run":
        run(root,args.seed,args.arm,args.until,args.model.resolve())
    else:
        capture(root,args.seed,args.model.resolve())


if __name__=="__main__":
    main()
