"""Exercise matched affine coefficient storage with real CUDA and a cold restart."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from time import monotonic
from types import MethodType

from scripts import run_autonomy_isolated_real_closed_loop as boundary
from scripts import run_autonomy_tool_trace_transfer as wire
from scripts.autonomy_online_neural_controller import snapshot_hash
from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_autonomy_affine_recombined_factors import ATOMS, HELD, OLD, P, WEAK
from scripts.run_autonomy_packed_verdict import build_net
from scripts.run_autonomy_physical_dsl_primitive_transfer import forward
from scripts.run_autonomy_physical_recombined_affine import ROLES, STEPS, certify, coefficient, evaluate, write
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

METHOD="scripts.run_autonomy_physical_affine_capacity"
FILE=Path("scripts/run_autonomy_physical_affine_capacity.py")
ARMS={"separate":2,"shared":1}
PROTECTED="protected"
LETTERS=("ABCDE","FGHIJ")
LEGACY=(0,4,8)
STOPS=(0,10,20)
WIDTH=25
PROOFS={0:"slope",1:"sum"}
FIELDS=("affine gain","affine offset")
PROMPTS=tuple(
    f"Return the stored {field} of the workflow operation {role}. Residues are "
    f"{', '.join(f'{label}={value}' for value,label in enumerate(LETTERS[kind]))}. Give one letter."
    for role in ROLES for kind,field in enumerate(FIELDS)
)


def fixture(seed):
    hidden=Random(seed)
    visible=Random(seed ^ 0x5397747)
    bank=[a for _ in ROLES for a in hidden.sample(ATOMS,4)]
    legacy=[bank[i] for i in LEGACY]
    introductions=[i for i in range(12) if i not in LEGACY]
    visible.shuffle(introductions)
    # The public support opportunity visits all twelve parts, then revisits parts
    # in a new order. Replacements keep the same public identifier.
    supported=list(LEGACY)+introductions+visible.sample(introductions,8)
    frames=[]
    for cycle,identity in enumerate(supported):
        slots=[4*i+visible.randrange(4) for i in range(3)] if cycle>=3 else list(LEGACY)
        role=identity//4
        slots[role]=identity
        if cycle in (11,16):
            bank[identity]=hidden.choice([a for a in ATOMS if a!=bank[identity]])
        current=[bank[i] for i in slots]
        aliases=list("012")
        visible.shuffle(aliases)
        tasks=[]
        for tick in range(WIDTH):
            old=tick in OLD
            form=visible.choice(HELD)
            x=visible.randrange(P)
            raw="".join(aliases[int(k)] for k in form)
            if (cycle+tick)%2:
                task={"domain":"tool","program":raw,"value":x}
            else:
                rows=[["primary",x],["context",visible.randrange(P)]]
                visible.shuffle(rows)
                task={"domain":"table","program":raw,"rows":rows,"target_row":"primary"}
            gold=evaluate(legacy if old else current,form,x)
            bad=not old and cycle>=10 and tick in WEAK and hidden.randrange(5)==0
            reply=(gold+hidden.randrange(1,P))%P if bad else gold
            tasks.append({"task":task,"gold":gold,"old":old,"notice":reply if tick in WEAK else None,
                          "bad":bad})
        frames.append({"slots":slots,"aliases":aliases,"role":role,"current":current,
                       "legacy":legacy,"tasks":tasks})
    assert len(frames)==STOPS[-1] and sum(row["bad"] for f in frames for row in f["tasks"])>0
    return frames


class PrivateSlots:
    def __init__(self,net,ids,labels,zero,columns,protect=False):
        self.net=net
        self.ids=ids
        self.labels=labels
        self.zero=zero
        self.columns=columns
        self.protect=protect
        self.entries={}
        self.cache={}
        self.calls=0

    def read(self,identity):
        import torch

        if identity not in self.entries:
            return None
        if identity not in self.cache:
            slot,_=self.entries[identity]
            field=2*(identity//4)
            with torch.inference_mode():
                samples=[(coefficient(self.net,self.ids,self.labels[k],field+k,
                                      slot+k*(self.columns-1))-self.zero[field+k]).tolist()
                         for k in range(2)]
            self.cache[identity]=samples
            self.calls+=2
        return self.cache[identity]

    def record(self):
        return {str(i):self.read(i) for i in sorted(self.entries)}

    def key(self,identities):
        result=[]
        for identity in identities:
            samples=self.read(identity)
            if samples is None:
                result.append((1,0))
            else:
                result.append((max(range(1,P),key=samples[0].__getitem__),
                               max(range(P),key=samples[1].__getitem__)))
        return result

    def train(self,identity,cycle,target,active):
        import torch

        replacement=None
        if identity in self.entries:
            start,_=self.entries[identity]
        else:
            starts=set(range(0,8,self.columns))
            free=starts.difference(x[0] for x in self.entries.values())
            if free:
                start=min(free)
            else:
                if self.protect:
                    candidates=[i for i in self.entries if i not in LEGACY]
                    replacement=min(candidates,key=lambda i:(i in active,self.entries[i][1],i))
                else:
                    replacement=min(self.entries,key=lambda i:(self.entries[i][1],i))
                start,_=self.entries.pop(replacement)
                with torch.no_grad():
                    for slot in range(start,start+self.columns):
                        for layer in self.net.layers.values():
                            side=layer.slow if slot<4 else layer.fast
                            side.B[:,slot%4].zero_()
        self.entries[identity]=(start,cycle)
        field=2*(identity//4)
        changes=[write(self.net,self.ids,self.labels[k],self.zero,field+k,
                       start+k*(self.columns-1),target[k]) for k in range(2)]
        self.cache.clear()
        return {"identity":identity,"base_column":start,"evicted":replacement,
                "updates":changes,"values":self.read(identity)}

    def suspend(self,folder,clock):
        folder.mkdir()
        state=self.net.snapshot()
        hashes=snapshot_hash(state)
        for name,data in state.items():
            (folder/name).write_bytes(data)
        save_json(folder/"state.json",{"weights":hashes,"entries":self.entries,"clock":clock})
        return hashes

    def restore(self,folder,clock):
        state=read(folder/"state.json")
        assert state["clock"]==clock
        weights={name:(folder/name).read_bytes() for name in state["weights"]}
        assert snapshot_hash(weights)==state["weights"]
        self.net.restore(weights)
        assert snapshot_hash(self.net.snapshot())==state["weights"]
        self.entries={int(i):tuple(x) for i,x in state["entries"].items()}
        return state["weights"]


def actor(args,slots):
    continuing=args.begin!=0
    checkpoint=Path(os.environ["HOME"])/args.arm
    if continuing:
        hashes=slots.restore(checkpoint,args.begin)
        assert wire.send("reopened",hashes=hashes,parameters=slots.record())
    for cycle in range(args.begin,args.end):
        start=wire.send("phase",cycle=cycle)
        role=start["role"]
        identities=start["slots"]
        aliases=start["aliases"]
        phase=[]
        gain=None
        update=None
        for tick in range(WIDTH):
            message=wire.send("task",cycle=cycle,tick=tick)
            task=message["task"]
            form="".join(str(aliases.index(k)) for k in task["program"])
            x=task["value"] if task["domain"]=="tool" else dict(task["rows"])[task["target_row"]]
            first=evaluate(slots.key(LEGACY if message["old"] else identities),form,x)
            notices=wire.send("answer",cycle=cycle,tick=tick,first=first)
            item={"first":first,"notices":notices}
            if tick in PROOFS:
                kind=PROOFS[tick]
                value=wire.send("proof",cycle=cycle,tick=tick,role=role,kind=kind)
                item["proof"]=[role,kind,value]
                if tick==0:
                    gain=value
                else:
                    offset=((value-gain)*3)%P
                    update=slots.train(identities[role],cycle,(gain,offset),identities)
            phase.append(item)
        latest=slots.record()
        out={"task_ledger":phase,"update":update,"entries":slots.entries.copy(),"end":latest}
        assert wire.send("phase_record",cycle=cycle,record=out)
    if args.end!=STOPS[-1]:
        hashes=slots.suspend(checkpoint,args.end)
        assert wire.send("closed",hashes=hashes,parameters=latest)
    return slots.calls


def worker(args):
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    for name in ("verifier.json","method.json"):
        try:
            (args.folder/name).open("rb").close()
        except PermissionError:
            continue
        raise RuntimeError("sealed truth readable by physical learner")
    boundary.send(sys.stdout,{"label_custody":"kernel-denied"})
    net=build_net(args)
    for layer in net.layers.values():
        layer.forward=MethodType(forward,layer)
    labels=[]
    for alphabet in LETTERS:
        tokens=[net.tokenizer.encode(" "+k,add_special_tokens=False) for k in alphabet]
        assert all(len(x)==1 for x in tokens)
        labels.append(torch.tensor([x[0] for x in tokens],device=net.device))
    assert len(set(torch.cat(labels).tolist()))==10
    assert not any(torch.count_nonzero(m.B).item() for layer in net.layers.values()
                   for m in (layer.slow,layer.fast))
    ids=[torch.tensor([net.tokenizer.encode(net.prompt(p)+"Value:",add_special_tokens=False)],
                      device=net.device) for p in PROMPTS]
    with torch.inference_mode():
        zero=[coefficient(net,ids,labels[k%2],k,k).clone() for k in range(len(ids))]
    slots=PrivateSlots(net,ids,labels,zero,ARMS.get(args.arm,1),args.arm==PROTECTED)
    read_calls=actor(args,slots)
    boundary.send(sys.stdout,{"done":True,"probe_calls":read_calls,"steps_per_field":STEPS,
                              "peak_bytes":torch.cuda.max_memory_allocated(net.device),
                              "token_lengths":[int(t.numel()) for t in ids],
                              "adapter_parameters":sum(p.numel() for layer in net.layers.values()
                                  for unit in (layer.slow,layer.fast) for p in unit.parameters())})


def register(args):
    assert not subprocess.check_output(["git","status","--porcelain","--",str(FILE)]).strip()
    args.folder.mkdir()
    arms={PROTECTED:1} if args.protected else ARMS
    save_json(args.folder/"public.json",{"width":WIDTH,"stops":STOPS,"arms":arms})
    save_json(args.folder/"verifier.json",{"seed":args.seed,"data":fixture(args.seed)})
    os.chmod(args.folder/"verifier.json",0o600)
    save_json(args.folder/"method.json",{"source":digest(FILE),"model":QWEN2,
              "public":digest(args.folder/"public.json"),"truth":digest(args.folder/"verifier.json"),
              "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})


def require(child,event,**where):
    message=boundary.receive(child.stdout)
    assert message.pop("event")==event
    assert all(message.pop(k)==v for k,v in where.items())
    return message


def drive(child,begin,end,frames,records,previous,queue):
    wire.expect(child.stdout,{"label_custody":"kernel-denied"})
    if begin:
        reported=require(child,"reopened")
        assert reported==previous
        boundary.send(child.stdin,True)
    for cycle in range(begin,end):
        frame=frames[cycle]
        assert not require(child,"phase",cycle=cycle)
        boundary.send(child.stdin,{k:frame[k] for k in ("slots","aliases","role")})
        submitted=[]
        for tick,row in enumerate(frame["tasks"]):
            clock=cycle*WIDTH+tick
            assert not require(child,"task",cycle=cycle,tick=tick)
            boundary.send(child.stdin,{k:row[k] for k in ("task","old")})
            answer=require(child,"answer",cycle=cycle,tick=tick)
            assert len(answer)==1 and type(answer["first"]) is int and 0<=answer["first"]<P
            if row["notice"] is not None:
                queue[clock+5]=[clock,row["old"],row["notice"]]
            answer["notices"]=[queue.pop(clock)] if clock in queue else []
            boundary.send(child.stdin,answer["notices"])
            if tick in PROOFS:
                role=frame["role"]
                kind=PROOFS[tick]
                assert not require(child,"proof",cycle=cycle,tick=tick,role=role,kind=kind)
                value=certify(frame["current"],role,kind)
                answer["proof"]=[role,kind,value]
                boundary.send(child.stdin,value)
            submitted.append(answer)
        report=require(child,"phase_record",cycle=cycle)["record"]
        assert report["task_ledger"]==submitted
        records[cycle]=report
        boundary.send(child.stdin,True)
        print("cycle",cycle,"first",sum(a["first"]==r["gold"] for a,r in zip(submitted,frame["tasks"])),
              "update",report["update"]["identity"],"evicted",report["update"]["evicted"],flush=True)
    if end<STOPS[-1]:
        # This development isolation flushes feedback only when it is due.
        # Keep the post-boundary receipts in the authority and release after resume.
        closed=require(child,"closed")
        assert closed["parameters"]==records[end-1]["end"]
        boundary.send(child.stdin,True)
    else:
        closed=None
    metrics=boundary.receive(child.stdout)
    assert metrics["done"] and child.wait(timeout=30)==0
    return closed,metrics,queue


def execute(args):
    assert not args.folder.is_relative_to(Path.cwd())
    method=read(args.folder/"method.json")
    assert digest(FILE)==method["source"] and args.model.name==QWEN2==method["model"]
    assert digest(args.folder/"public.json")==method["public"]
    assert digest(args.folder/"verifier.json")==method["truth"]
    frames=read(args.folder/"verifier.json")["data"]
    command,env=boundary.worker_launch(args,METHOD)
    env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1")
    run={}
    public=read(args.folder/"public.json")
    for arm in public["arms"]:
        start=monotonic()
        entries=[None]*STOPS[-1]
        queue={}
        previous=None
        restore_record=None
        usage=[]
        for begin,end in zip(STOPS[:-1],STOPS[1:],strict=True):
            invocation=[*command,"--arm",arm,"--begin",str(begin),"--end",str(end)]
            print("physical segment",arm,begin,end,flush=True)
            with subprocess.Popen(invocation,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                  text=True,bufsize=1,env=env) as child:
                try:
                    previous,meter,_=drive(child,begin,end,frames,entries,previous,queue)
                except BaseException:
                    child.terminate()
                    raise
                usage.append({"segment":[begin,end],"pid":child.pid,**meter})
                if previous is not None:
                    restore_record=previous
                save_json(args.output.with_suffix(f".{arm}.{end}.json"),{
                    "arm":arm,"phases":entries[:end],"cold":restore_record,"billing":usage})
        assert len({u["pid"] for u in usage})==2
        run[arm]={"phases":entries,"cold":restore_record,"billing":usage,
                  "queued_at_end":list(queue.values()),"seconds":monotonic()-start}
    save_json(args.output,{"trials":run,"method":digest(args.folder/"method.json")})
    print("Complete physical long flow with new-process cold restore",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","execute"))
    for name in ("folder","model","adapter","scratch","output","launcher","torch","wheels","nvidia"):
        p.add_argument("--"+name,type=Path)
    for name in ("seed","begin","end"):
        p.add_argument("--"+name,type=int)
    p.add_argument("--arm",choices=(*ARMS,PROTECTED))
    p.add_argument("--protected",action="store_true")
    args=p.parse_args()
    globals()[args.mode](args)


if __name__=="__main__":
    main()
