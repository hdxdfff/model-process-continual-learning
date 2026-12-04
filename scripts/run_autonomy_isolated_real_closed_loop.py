#!/usr/bin/env python3
"""Run a live GPU controller using only metered feedback from an independent scorer."""
from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

import numpy as np

from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_autonomy_delayed_skill_return import CODE,H,OPS,POWERS,run,world
from scripts.run_autonomy_predictive_budget import future_guidance,plan
from scripts.run_targeted_table_schedule import read,sha
from scripts.train_h1_audit_histories import save_json

SEED=107181
CYCLES=4
ARMS=("physical","strong")
LONG_ARMS=("physical","physical-uninterrupted","strong")
RESTARTS=(175,350)
FILES=("scripts/run_autonomy_isolated_real_closed_loop.py","docs/autonomy-isolated-real-closed-loop.md",
       "scripts/run_autonomy_delayed_skill_return.py","scripts/run_autonomy_physical_reward_distribution.py",
       "scripts/run_autonomy_physical_controller_distillation.py","scripts/run_autonomy_predictive_budget.py")


def frozen(cycles):
    if subprocess.check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("commit evaluator contract and learner before creating the closed trial")
    return {"files":{name:sha(Path(name).read_bytes()) for name in FILES},
            "cycles":cycles,"public_seed":SEED if cycles==CYCLES else SEED+500,
            "arms":list(ARMS if cycles==CYCLES else LONG_ARMS),
            "restart_clocks":list(RESTARTS) if cycles==20 else [],
            "bad_receipt_count":16 if cycles==20 else 0}


def prepare(args, registered=None):
    args.folder.mkdir(parents=True,exist_ok=False)
    doc=frozen(args.cycles) if registered is None else registered
    trace,_,scope,offers,_,_=world(doc["public_seed"],args.cycles)
    public={"trace":[[flag,v.tolist()] for flag,v in trace],
            "load":[[density.tolist(),delay] for density,delay in scope],
            "offers":{str(key):value for key,value in offers.items()}}
    target=args.folder/"public.json"
    save_json(target,public)
    salt=secrets.randbits(128)
    _,_,_,_,verification,_=world(salt,args.cycles)
    protected=secrets.randbelow(H)
    answers=[]
    for i,(old,raw) in enumerate(trace):
        adjust,*state=verification[i//25*25]
        member=int(np.asarray(state[:OPS])@POWERS)
        answers.append(int(raw[protected]) if old else int((raw[member]+adjust)%CODE))
    sealed=args.folder/"verifier.json"
    with os.fdopen(os.open(sealed,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as stream:
        trials=[i for i,(old,_) in enumerate(trace) if not old]
        corrupted=sorted(secrets.SystemRandom().sample(trials,doc["bad_receipt_count"]))
        json.dump({"first":answers,"legal_support":verification,"bad_receipts":corrupted},
                  stream,sort_keys=True)
        stream.write("\n")
    save_json(args.folder/"method.json",{"frozen":doc,"verifier_sha":sha(sealed.read_bytes()),
                                         "public_sha":sha(target.read_bytes())})


def send(stream,message):
    stream.write(json.dumps(message,separators=(",",":"))+"\n")
    stream.flush()


def receive(stream):
    line=stream.readline()
    if not line:
        raise RuntimeError("the isolated physical inference process disconnected")
    return json.loads(line)


def physical_policy(args,purchase_control=None):
    import torch

    from scripts.run_autonomy_long_term_distillation import descriptor
    from scripts.run_autonomy_physical_controller_distillation import grammar,physical
    from scripts.run_autonomy_strong_policy_residual import current_values
    from scripts.run_targeted_table_development import backend

    if args.model.resolve().name!=QWEN2:
        raise ValueError("the physical verification uses the fixed model")
    torch.manual_seed(106710)
    net=backend(args.model)
    expected=read(args.adapter/"train-soft-control.json")["digest"]
    weights={k:(args.adapter/"soft-control-weights"/k).read_bytes() for k in expected}
    if {k:sha(payload) for k,payload in weights.items()}!=expected:
        raise ValueError("the registered physical controller state changed")
    net.restore(weights)
    labels=grammar(net)
    near,far=future_guidance()
    context=[]

    def act(clock,params,spent,workload):
        base=plan(near,far,(0.,.06),"short",clock,params,spent,workload)
        prior=9 if base is None else base
        with torch.inference_mode():
            model,n,prompt=physical(net,descriptor(clock,params,spent,workload),labels)
        scores=model.cpu().numpy()
        ranking=current_values(near,clock,params)
        fence={0,9,prior,*map(int,np.argsort(-ranking,kind="stable")[:3])}
        chosen=max(sorted(fence),key=lambda k:scores[k])
        if scores[chosen]-scores[prior]<=.35:
            chosen=prior
        original=chosen
        if purchase_control is not None:
            chosen=purchase_control(clock,spent,original,prior)
        context.append({"clock":clock,"action":chosen,"fallback":prior,"prompt":prompt,
                        "tokens":n,"logits":scores.tolist()})
        if purchase_control is not None:
            context[-1]["raw_action"]=original
        return None if chosen==9 else chosen
    return act,context


def worker(args,purchase_control=None):
    try:
        with (args.folder/"verifier.json").open("rb"):
            raise ValueError("the learner can read the sealed verifier file")
    except PermissionError:
        send(sys.stdout,{"isolated":True})
    data=read(args.folder/"public.json")
    raw=([(p,np.asarray(values)) for p,values in data["trace"]],None,
         [(np.asarray(a),s) for a,s in data["load"]],
         {int(k):v for k,v in data["offers"].items()},None,None)
    if args.arm.startswith("physical"):
        act,context=physical_policy(args,purchase_control)
    else:
        near,far=future_guidance()
        act=partial(plan,near,far,(0.,.06),"balanced")
        context=[]

    def witness(event,**kwargs):
        send(sys.stdout,{"event":event,**kwargs})
        return receive(sys.stdin)
    before=read(args.resume) if args.resume is not None else None
    outcome=run(raw,"phase-rule",(.35,.25,.17),policy=act,oracle=witness,
                checkpoint=before,stop_at=args.stop_at)
    reply={"physical":context,"child_namespace_pid":os.getpid()}
    if "checkpoint" in outcome:
        reply["checkpoint"]=outcome["checkpoint"]
    else:
        reply["submission"]=outcome
    send(sys.stdout,reply)


class Verifier:
    def __init__(self,data,hidden):
        self.data=data
        self.hidden=hidden
        self.first=[]
        self.support=[]
        self.votes=set()
        self.task_count=len(data["trace"])
        self.bad=set(hidden.get("bad_receipts",[]))

    def receipt_clock(self, step):
        return step + self.data["load"][step//25][1]

    def receipt(self,ask):
        event=ask["event"]
        clock=ask["clock"]
        progress=len(self.first)
        if (type(clock) is not int or
                (clock!=progress and not progress==self.task_count<=clock<self.task_count+7)):
            raise ValueError("receipt did not follow a real commitment")
        if event=="submit":
            answer=ask["answer"]
            if clock>=self.task_count or type(answer) is not int or not 0<=answer<CODE:
                raise ValueError("illegal first submission")
            self.first.append(answer)
            return True
        if event=="verdict":
            step=ask["step"]
            if type(step) is not int or not 0<=step<progress or step in self.votes:
                raise ValueError("unknown or repeated delayed feedback")
            if clock < self.receipt_clock(step):
                raise ValueError("feedback was queried early")
            self.votes.add(step)
            correct=self.first[step]==self.hidden["first"][step]
            return not correct if step in self.bad else correct
        if event!="support":
            raise ValueError("unknown verification operation")
        selection=self.data["offers"].get(str(clock))
        choice=ask["choice"]
        recent=[t for t,_ in self.support if t//100==clock//100]
        if (selection is None or clock in recent or len(recent)>=5 or
                type(choice) is not int or not 0<=choice<len(selection)):
            raise ValueError("unauthorized standalone verification purchase")
        self.support.append([clock,choice])
        return self.hidden["legal_support"][str(clock)][choice]

    def finish(self,ledger):
        if (ledger!={"first":self.first,"purchases":self.support,"paid":len(self.support)} or
                self.votes!=set(range(self.task_count))):
            raise ValueError("first, feedback or cost ledger differs from verifier")
        status=[actual==wanted for actual,wanted in zip(self.first,self.hidden["first"],strict=True)]
        return {"correct":sum(status),"old":sum(ok and item[0] for ok,item in zip(status,self.data["trace"],strict=True)),
                "paid":len(self.support),"delayed_receipts":len(self.votes),"bad_receipts":len(self.bad)}


def worker_launch(args,module):
    workspace=Path.cwd()
    folder=args.folder
    roots=[workspace,folder/"public.json",args.model.parent.parent,args.adapter,args.wheels,args.nvidia,args.torch,
           *(Path(p) for p in ("/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom"))]
    command=["unshare","--user","--map-root-user","--pid","--net","--mount-proc","--fork",str(args.launcher),
             *(f"r:{root}" for root in roots),
             f"w:{args.scratch}","w:/dev/dxg","w:/dev/null","--","/usr/bin/python3","-S","-B","-m",
             module,"worker","--folder",str(folder),
             "--model",str(args.model),"--adapter",str(args.adapter)]
    env={"PATH":"/usr/bin:/bin","PYTHONPATH":os.pathsep.join(map(str,(workspace/"src",args.wheels,args.nvidia))),
         "USER":"autonomy","LOGNAME":"autonomy","HOME":str(args.scratch),"TMPDIR":str(args.scratch),
         "TORCHINDUCTOR_CACHE_DIR":str(args.scratch/"torchinductor"),"HF_HOME":str(args.scratch/"hf"),
         "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"2",
         "OPENBLAS_NUM_THREADS":"1","LD_LIBRARY_PATH":"/usr/lib/wsl/lib"}
    return command,env


def execute(args):
    workspace=Path.cwd()
    folder=args.folder
    if folder.is_relative_to(workspace):
        raise ValueError("use an independent worktree with assessment material outside the source tree")
    commitment=read(folder/"method.json")
    paths=[folder/"public.json",folder/"verifier.json"]
    if (commitment["frozen"]!=frozen(args.cycles) or commitment["public_sha"]!=sha(paths[0].read_bytes()) or
            commitment["verifier_sha"]!=sha(paths[1].read_bytes())):
        raise ValueError("method or independently prepared evidence changed")
    data,hidden=(read(p) for p in paths)
    command,env=worker_launch(args,"scripts.run_autonomy_isolated_real_closed_loop")
    results={}
    registered=commitment["frozen"]
    for arm in registered["arms"]:
        verifier=Verifier(data,hidden)
        stops=registered["restart_clocks"] if arm=="physical" else []
        checkpoint=None
        whole=[]
        children=[]
        saved=[]
        for deadline in (*stops,None):
            invocation=[*command,"--arm",arm]
            if deadline is not None:
                invocation+=["--stop-at",str(deadline)]
            if checkpoint is not None:
                invocation+=["--resume",str(checkpoint)]
            with subprocess.Popen(invocation,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                  bufsize=1,text=True,env=env) as subject:
                try:
                    if receive(subject.stdout)!={"isolated":True}:
                        raise ValueError("private read isolation failed")
                    while True:
                        message=receive(subject.stdout)
                        if "submission" in message or "checkpoint" in message:
                            break
                        send(subject.stdin,verifier.receipt(message))
                except BaseException:
                    subject.terminate()
                    raise
                finally:
                    subject.stdin.close()
                if subject.wait(timeout=30):
                    raise RuntimeError("isolated physical policy failed")
            whole.extend(message["physical"])
            children.append(subject.pid)
            if deadline is not None:
                state=message["checkpoint"]
                if (state["next"]!=deadline or state["scores"]!=verifier.first or
                        state["receipts"]!=verifier.support):
                    raise ValueError("private checkpoint does not match external first-answer and cost ledger")
                checkpoint=args.scratch/f"{arm}-checkpoint-{deadline}.json"
                save_json(checkpoint,state)
                recorded=folder/checkpoint.name
                save_json(recorded,state)
                saved.append({"clock":deadline,"sha":sha(recorded.read_bytes())})
                print(arm,deadline,"durable checkpoint verified",flush=True)
        score=verifier.finish(message["submission"])
        if arm.startswith("physical") and not whole:
            raise ValueError("the closed loop never ran actual model decisions")
        if len(set(children))!=len(children):
            raise ValueError("a checkpoint did not relaunch the isolated process")
        results[arm]={"score":score,"raw":{"submission":message["submission"],"physical":whole},
                      "pids":children,"checkpoint":saved}
        print(arm,score,len(whole),"metered GPU action forwards",flush=True)
    exact=None
    if args.cycles==20:
        exact=(results["physical"]["raw"]==results["physical-uninterrupted"]["raw"] and
               results["physical"]["score"]==results["physical-uninterrupted"]["score"])
        if not exact:
            raise ValueError("actual resumed and uninterrupted physical trajectories diverged")
    save_json(folder/"result.json",{"phase":"actual-gpu-isolated-closed-loop-preflight","claim":"private data reads denied",
                                    "commitment":sha((folder/"method.json").read_bytes()),"runs":results,
                                    "actual_restart_matches_uninterrupted":exact})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("prepare","worker","execute"))
    for key in ("folder","model","adapter","launcher","wheels","nvidia","torch","scratch"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--arm",choices=LONG_ARMS)
    cli.add_argument("--cycles",type=int,choices=(4,20),default=4)
    cli.add_argument("--stop-at",type=int)
    cli.add_argument("--resume",type=Path)
    args=cli.parse_args()
    if args.folder is None:
        cli.error("--folder required")
    args.folder=args.folder.resolve()
    {"prepare":prepare,"worker":worker,"execute":execute}[args.mode](args)


if __name__=="__main__":
    main()
