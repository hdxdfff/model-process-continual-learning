#!/usr/bin/env python3
"""Exercise mutable private state, causal GPU decisions and cold restore in one loop."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from scripts import run_autonomy_isolated_real_closed_loop as custody
from scripts.run_autonomy_delayed_skill_return import OPS,run
from scripts.run_autonomy_predictive_budget import future_guidance,plan
from scripts.run_targeted_table_schedule import read,sha
from scripts.train_h1_audit_histories import save_json

MODULE="scripts.run_autonomy_integrated_neural_loop"
FILES=("scripts/run_autonomy_integrated_neural_loop.py","scripts/autonomy_online_neural_controller.py",
       "docs/autonomy-integrated-neural-loop.md","scripts/run_autonomy_isolated_real_closed_loop.py",
       "scripts/run_autonomy_delayed_skill_return.py","scripts/autonomy_holdout_boundary.c")
ARMS=("adaptive","adaptive-continuous","frozen","strong")
PAUSE=50
SEED=108501


def manifest():
    if subprocess.check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("freeze source before generating development materials")
    return {"files":{p:sha(Path(p).read_bytes()) for p in FILES},"cycles":4,"public_seed":SEED,
            "arms":list(ARMS),"restart_clocks":[PAUSE],"bad_receipt_count":4,
            "phase":"integrated-neural-development","memory_archive_bytes":24*(2**20)}


def make(args):
    from scripts.probe_factorial_bottleneck import QWEN2

    args.cycles=4
    method=manifest()
    if args.model.resolve().name!=QWEN2:
        raise ValueError("pin the accompanying actual model revision")
    method["base_revision"]=QWEN2
    method["initial_adapters"]=read(args.adapter/"train-soft-control.json")["digest"]
    custody.prepare(args,method)
    public=args.folder/"public.json"
    hidden=args.folder/"verifier.json"
    generated=read(public)
    private=read(hidden)
    probes=[]
    labels=[]
    for phase in range(4):
        for name,fields in (("code",(0,)),("skill",range(1,OPS+1))):
            for field in fields:
                for style in (3,4):
                    probes.append([phase+1,name,field,style])
                    labels.append(private["legal_support"][str(25*phase)][field])
    generated["probes"]=probes
    private["probe_truth"]=labels
    save_json(public,generated)
    save_json(hidden,private)
    os.chmod(hidden,0o600)
    save_json(args.folder/"method.json",{"frozen":method,"public_sha":sha(public.read_bytes()),
                                         "verifier_sha":sha(hidden.read_bytes())})
    print("Physical preflight public and private commitments sealed.",flush=True)


def hashes(blobs):
    return {name:sha(value) for name,value in blobs.items()}


def write_checkpoint(path,core,actor,net):
    path.mkdir(parents=False,exist_ok=False)
    blobs=net.snapshot()
    for name,blob in blobs.items():
        (path/name).write_bytes(blob)
    size=sum(len(b) for b in blobs.values())
    save_json(path/"state.json",{"core":core,"actor":actor.records(),"sha":hashes(blobs),"blob_bytes":size})
    size+= (path/"state.json").stat().st_size
    if size>24*2**20:
        raise ValueError("durable learning state exceeds the capacity contract")
    return {"path":path.name,"sha":sha((path/"state.json").read_bytes()),"bytes":size,
            "snapshot":hashes(blobs),"next":core["next"]}


def worker(args):
    try:
        (args.folder/"verifier.json").open("rb").close()
    except PermissionError:
        custody.send(os.sys.stdout,{"isolated":True})
    else:
        raise ValueError("private scoring file is readable")
    public=read(args.folder/"public.json")
    trace=([(old,np.asarray(v)) for old,v in public["trace"]],None,
           [(np.asarray(x),d) for x,d in public["load"]],{int(k):v for k,v in public["offers"].items()},None,None)
    before=None if args.resume is None else read(args.resume/"state.json")
    current=None
    association=None
    if args.arm!="strong":
        import torch
        from scripts.autonomy_online_neural_controller import OnlineActor
        from scripts.probe_factorial_bottleneck import QWEN2
        from scripts.run_targeted_table_development import backend

        if args.model.resolve().name!=QWEN2:
            raise ValueError("mismatched hardware checkpoint")
        torch.manual_seed(SEED)
        current=backend(args.model)
        association=OnlineActor(current,"frozen" if args.arm=="frozen" else "adaptive",args.adapter,
                                None if before is None else before["actor"])
        if before is not None:
            pieces={name:(args.resume/name).read_bytes() for name in before["sha"]}
            if hashes(pieces)!=before["sha"]:
                raise ValueError("cold resume rejected changed private state")
            current.restore(pieces)
            if hashes(current.snapshot())!=before["sha"]:
                raise ValueError("cold resume lost optimizer or RNG state")
        take=association.acquisition
        reply=association.decide
    else:
        now,later=future_guidance()
        def take(clock,belief,used,load):
            return plan(now,later,(.6,.12),"balanced",clock,belief,used,load)
        reply=None

    def report(event,**data):
        custody.send(os.sys.stdout,{"event":event,**data})
        response=custody.receive(os.sys.stdin)
        if event=="support" and association is not None:
            association.remember(data["clock"],data["choice"],response)
        return response

    internal=run(trace,"phase-rule",(.35,.25,.17),policy=take,answer_policy=reply,oracle=report,
                 checkpoint=None if before is None else before["core"],stop_at=args.stop_at)
    if args.stop_at is not None:
        path=args.scratch/f"integrated-{args.arm}-{args.stop_at}"
        report_out={"checkpoint":write_checkpoint(path,internal["checkpoint"],association,current)}
    elif association is None:
        report_out={"submission":internal,"state":None,"probe":None,"snapshot":None}
    else:
        probes=association.no_retrieval(public["probes"])
        private=hashes(current.snapshot())
        report_out={"submission":internal,"state":association.records(),"probe":probes,"snapshot":private}
    custody.send(os.sys.stdout,report_out)


def endpoint(scores,expected):
    if scores is None:
        return None
    output={}
    for arm,records in scores.items():
        hits=[r["choice"]==gold for r,gold in zip(records,expected,strict=True)]
        output[arm]={"hits":sum(hits),"count":len(hits),
                     "code":sum(v for i,v in enumerate(hits) if i%18<2),
                     "primitive":sum(v for i,v in enumerate(hits) if i%18>=2)}
    return output


def execute(args):
    if args.folder.is_relative_to(Path.cwd()) or args.scratch.is_relative_to(Path.cwd()):
        raise ValueError("separate the detached code, hidden fixtures, and writable runtime")
    method=read(args.folder/"method.json")
    public,private=[args.folder/f"{x}.json" for x in ("public","verifier")]
    active=manifest()
    if any(method["frozen"].get(k)!=value for k,value in active.items()):
        raise ValueError("method or sealed conditions changed")
    if method["frozen"]["base_revision"]!=args.model.resolve().name or method["frozen"]["initial_adapters"]!=read(args.adapter/"train-soft-control.json")["digest"]:
        raise ValueError("the pinned neural state changed")
    if (method["public_sha"],method["verifier_sha"])!=(sha(public.read_bytes()),sha(private.read_bytes())):
        raise ValueError("experiment fixtures changed")
    public,private=read(public),read(private)
    command,env=custody.worker_launch(args,MODULE)
    runs={}
    for arm in ARMS:
        verifier=custody.Verifier(public,private)
        before=None
        clocks=[PAUSE,None] if arm=="adaptive" else [None]
        children=[]
        resume_data=None
        start=time.monotonic()
        for clock in clocks:
            invocation=[*command,"--arm",arm,"--scratch",str(args.scratch)]
            if clock is not None:
                invocation+=["--stop-at",str(clock)]
            if before is not None:
                invocation+=["--resume",str(before)]
            with subprocess.Popen(invocation,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=1,
                                  text=True,env=env) as child:
                try:
                    if custody.receive(child.stdout)!={"isolated":True}:
                        raise ValueError("missing kernel read denial")
                    while True:
                        payload=custody.receive(child.stdout)
                        if "submission" in payload or "checkpoint" in payload:
                            break
                        custody.send(child.stdin,verifier.receipt(payload))
                except BaseException:
                    child.terminate()
                    raise
                finally:
                    child.stdin.close()
                if child.wait(timeout=30):
                    raise RuntimeError("isolated learner did not exit successfully")
            children.append(child.pid)
            if clock is not None:
                resume_data=payload["checkpoint"]
                before=args.scratch/resume_data["path"]
                state=read(before/"state.json")
                if (state["core"]["next"],state["core"]["scores"],state["core"]["receipts"])!=(clock,verifier.first,verifier.support):
                    raise ValueError("private recovery and external judge disagree")
                if sha((before/"state.json").read_bytes())!=resume_data["sha"]:
                    raise ValueError("invalid serialized controller state")
                shutil.copytree(before,args.folder/"resume-evidence")
                print(arm,clock,"physical checkpoint archived and child exited",flush=True)
        result=verifier.finish(payload["submission"])
        record={"score":result,"endpoint":endpoint(payload["probe"],private["probe_truth"]),
                "learner":payload,"restarts":resume_data,"processes":children,
                "elapsed_seconds":time.monotonic()-start}
        runs[arm]=record
        save_json(args.folder/f"{arm}.json",record)
        print(arm,result,record["endpoint"],flush=True)
    exact=runs["adaptive"]["learner"]==runs["adaptive-continuous"]["learner"]
    if not exact or len(set(runs["adaptive"]["processes"]))!=2:
        raise ValueError("resumed real learning did not match continuous operation")
    changes=runs["adaptive"]["learner"]["state"]["events"]
    if not any(x["action"]=="fast-update" for x in changes) or not any(x.get("attempt") for x in changes):
        raise ValueError("run did not physically exercise both learning and a retention candidate")
    save_json(args.folder/"result.json",{"phase":"integrated-physical-development-preflight",
                                       "private_file_access":"kernel denied","exact_resume":exact,"runs":runs,
                                       "method_sha":sha((args.folder/"method.json").read_bytes())})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","worker","execute"))
    for name in ("folder","model","adapter","launcher","wheels","nvidia","torch","scratch","resume"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--stop-at",type=int)
    args=p.parse_args()
    args.folder=args.folder.resolve()
    {"prepare":make,"worker":worker,"execute":execute}[args.mode](args)


if __name__=="__main__":
    main()
