"""Measure real, closed-book affine coefficient reuse across unseen programs."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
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
from scripts.run_autonomy_affine_recombined_factors import HELD, OLD, P
from scripts.run_autonomy_packed_verdict import build_net
from scripts.run_autonomy_physical_dsl_primitive_transfer import forward
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest,read

FILE="scripts/run_autonomy_physical_recombined_affine.py"
METHOD="scripts.run_autonomy_physical_recombined_affine"
ARMS=("retain","overwrite")
CYCLES=4
HISTORIES=4
STEPS=4
OPEN=(0,1,6,11)
ROLES=("Saffron","Harbor","Birch")
FORMS=HELD
PROMPTS=tuple(
    f"Return the stored {kind} of the workflow operation {role}. Residues are A=0, B=1, C=2, D=3 and E=4. Give one letter."
    for role,kind in product(ROLES,("affine gain","affine offset"))
)


def fixture(seed,drift):
    r=Random(seed)
    base=[(r.randrange(1,5),r.randrange(5)) for _ in range(4)]
    while base[3]==base[0]:
        base[3]=(r.randrange(1,5),r.randrange(5))
    frames=[]
    for epoch in range(CYCLES):
        context=epoch%2
        if drift and epoch==3:
            gain,offset=base[3]
            base[3]=((gain%4)+1,offset)
        live=[base[3 if context else 0],base[1],base[2]]
        legacy=base[:3]
        aliases=list("012")
        r.shuffle(aliases)
        tasks=[]
        for tick in range(25):
            p=r.choice(FORMS)
            x=r.randrange(P)
            wire_word="".join(aliases[int(op)] for op in p)
            rows=[["blue",x],["green",r.randrange(P)]]
            r.shuffle(rows)
            task={"domain":"tool","program":wire_word,"value":x} if (epoch+tick)%2 else {
                "domain":"table","program":wire_word,"rows":rows,"target_row":"blue"
            }
            tasks.append({"task":task,"old":tick in OLD,"scope":[p,x]})
        frames.append({"context":context,"aliases":aliases,"current":live,"legacy":legacy,"tasks":tasks})
    return frames


def evaluate(key, steps, start):
    for op in steps:
        a,b=key[int(op)]
        start=(a*start+b)%P
    return start


def certify(key, role, kind):
    a,b=key[role]
    left=(a*0+b)%P
    right=(a*1+b)%P
    return (right-left if kind=="slope" else right+left)%P


def slot_pairs(which,variant):
    first=6 if which=="retain" and variant else 0
    return ((first,first+1),(2,3),(4,5))


def identities(context):
    return (3 if context else 0,1,2)


def schedule(last,context,completed):
    valid=[j for j in range(3) if j not in completed]
    return min(valid,key=lambda j:(last.get(identities(context)[j],-1),j))


def coefficient(net,ids,labels,field,slot):
    for layer in net.layers.values():
        layer.active_slot=divmod(slot,4)
    v=net.model(input_ids=ids[field],use_cache=False,logits_to_keep=1).logits
    return v[0,-1].index_select(0,labels).float()


def read_all(net,ids,labels,zero):
    import torch
    with torch.inference_mode():
        return [(coefficient(net,ids,labels,slot if slot<6 else slot-6,slot)-zero[slot if slot<6 else slot-6]).tolist()
                for slot in range(8)]


def write(net, ids, labels, zero, field, slot, target):
    import torch

    unit="slow" if slot<4 else "fast"
    optimizer=getattr(net,unit+"_optimizer")
    columns=[getattr(layer,unit).B for layer in net.layers.values()]
    for p in columns:
        p.requires_grad_(True)
    optimizer.state.clear()
    trace=[]
    floor=1 if field%2==0 else 0
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        logits=(coefficient(net,ids,labels,field,slot)-zero[field])[floor:]
        loss=-logits.log_softmax(0)[target-floor]
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(columns,1.)
        assert torch.isfinite(norm)
        optimizer.step()
        trace.append([logits.detach().tolist(),float(loss.detach()),float(norm.detach())])
    optimizer.zero_grad(set_to_none=True)
    return trace


def decoded(readout, arm, context):
    key=[]
    for slope,bias in slot_pairs(arm,context):
        a=max(range(1,P),key=lambda k:readout[slope][k])
        b=max(range(P),key=lambda k:readout[bias][k])
        key.append([a,b])
    return key


def save_cold(net):
    root=Path(os.environ["HOME"])/"cold"
    root.mkdir()
    state=net.snapshot()
    hashes=snapshot_hash(state)
    for name,data in state.items():
        (root/name).write_bytes(data)
    save_json(root/"hashes.json",hashes)
    return hashes


def actor(net,ids,labels,zero,origin,history,arm):
    net.restore(origin)
    last={}
    ledger=[]
    for phase in range(CYCLES):
        expires=wire.send("phase",history=history,arm=arm,phase=phase)
        context=expires["context"]
        aliases=expires["aliases"]
        score=read_all(net,ids,labels,zero)
        baseline=score
        tasks=[]
        learned=[]
        complete=set()
        for tick in range(25):
            message=wire.send("task",history=history,arm=arm,phase=phase,tick=tick)
            thing=message["task"]
            command="".join(str(aliases.index(c)) for c in thing["program"])
            point=thing["value"] if thing["domain"]=="tool" else dict(thing["rows"])[thing["target_row"]]
            ctx=0 if message["old"] else context
            answer=evaluate(decoded(score,arm,ctx),command,point)
            info={"first":answer}
            assert wire.send("answer",history=history,arm=arm,phase=phase,tick=tick,first=answer)
            if tick in OPEN:
                if tick in (0,6):
                    role=schedule(last,context,complete)
                    slope=wire.send("proof",history=history,arm=arm,phase=phase,tick=tick,role=role,kind="slope")
                    info["credit"]=[role,"slope",slope]
                else:
                    pair=wire.send("proof",history=history,arm=arm,phase=phase,tick=tick,role=role,kind="sum")
                    offset=((pair-slope)*3)%5
                    info["credit"]=[role,"sum",pair]
                    routes=slot_pairs(arm,context)[role]
                    changes=[write(net,ids,labels,zero,2*role+i,routes[i],value)
                             for i,value in enumerate((slope,offset))]
                    score=read_all(net,ids,labels,zero)
                    learned.append({"role":role,"fields":[slope,offset],"updates":changes,"after":score,"slots":routes,
                                    "tick":tick})
                    last[identities(context)[role]]=phase
                    complete.add(role)
            tasks.append(info)
        ledger.append({"ticks":tasks,"begin":baseline,"trained":learned,"end":score})
    checkpoint=save_cold(net) if history==0 and arm=="retain" else None
    return {"episodes":ledger,"checkpoint":checkpoint}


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
        raise RuntimeError("sealed answers readable by the learner")
    boundary.send(sys.stdout,{"label_custody":"kernel-denied"})
    net=build_net(args)
    for layer in net.layers.values():
        layer.forward=MethodType(forward,layer)
    codes=[net.tokenizer.encode(" "+k,add_special_tokens=False) for k in "ABCDE"]
    assert all(len(k)==1 for k in codes)
    labels=torch.tensor([k[0] for k in codes],device=net.device)
    ids=[torch.tensor([net.tokenizer.encode(net.prompt(p)+"Value:",add_special_tokens=False)],device=net.device)
         for p in PROMPTS]
    with torch.inference_mode():
        zero=[coefficient(net,ids,labels,k,k).clone() for k in range(6)]
    origin=net.snapshot()
    if args.cold:
        target=Path(os.environ["HOME"])/"cold"
        hashes=read(target/"hashes.json")
        bytes_={k:(target/k).read_bytes() for k in hashes}
        assert snapshot_hash(bytes_)==hashes
        net.restore(bytes_)
        assert snapshot_hash(net.snapshot())==hashes
        boundary.send(sys.stdout,{"cold":read_all(net,ids,labels,zero),"hashes":hashes})
    else:
        for h in range(read(args.folder/"public.json")["count"]):
            for arm in ARMS:
                trace=actor(net,ids,labels,zero,origin,h,arm)
                assert wire.send("record",history=h,arm=arm,data=trace)
    boundary.send(sys.stdout,{"done":True,"peak_bytes":torch.cuda.max_memory_allocated(net.device),
                               "prompt_tokens":[int(t.numel()) for t in ids],
                               "adapter_parameters":sum(p.numel() for m in net.layers.values() for part in (m.slow,m.fast)
                                                        for p in part.parameters())})


def register(a):
    assert len(a.seeds)==len(set(a.seeds))==HISTORIES
    assert not subprocess.check_output(["git","status","--porcelain","--",FILE]).strip()
    a.folder.mkdir()
    save_json(a.folder/"public.json",{"count":HISTORIES})
    save_json(a.folder/"verifier.json",{"seeds":a.seeds,"data":[fixture(s,i%2) for i,s in enumerate(a.seeds)]})
    os.chmod(a.folder/"verifier.json",0o600)
    save_json(a.folder/"method.json",{"sha":digest(Path(FILE)),"authority":digest(a.folder/"verifier.json"),
                                     "public":digest(a.folder/"public.json"),"base":QWEN2,
                                     "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})


def drive(child,history,data,arm,prior):
    offers={}
    seen=[]
    given=Counter()
    for phase,frame in enumerate(data):
        announce=boundary.receive(child.stdout)
        assert announce=={"event":"phase","history":history,"arm":arm,"phase":phase}
        boundary.send(child.stdin,{"context":frame["context"],"aliases":frame["aliases"]})
        for tick,row in enumerate(frame["tasks"]):
            ask=boundary.receive(child.stdout)
            assert ask=={"event":"task","history":history,"arm":arm,"phase":phase,"tick":tick}
            boundary.send(child.stdin,{"task":row["task"],"old":row["old"]})
            answer=boundary.receive(child.stdout)
            first=answer["first"]
            assert answer=={"event":"answer","history":history,"arm":arm,"phase":phase,"tick":tick,"first":first}
            assert type(first) is int and 0<=first<P
            boundary.send(child.stdin,True)
            seen.append(first)
            if tick in OPEN:
                request=boundary.receive(child.stdout)
                role,kind=request["role"],request["kind"]
                assert request=={"event":"proof","history":history,"arm":arm,"phase":phase,"tick":tick,"role":role,"kind":kind}
                assert type(role) is int and 0<=role<3 and kind==("slope" if tick in (0,6) else "sum")
                if tick in (1,11):
                    prev=0 if tick==1 else 6
                    assert offers[phase,prev][0]==role
                value=certify(frame["current"],role,kind)
                offers[phase,tick]=[role,kind,value]
                if prior is not None:
                    assert prior[phase,tick]==offers[phase,tick]
                given.update(proofs=1,primitives=2)
                boundary.send(child.stdin,value)
    record=boundary.receive(child.stdout)
    assert record["event"]=="record" and record["history"]==history and record["arm"]==arm
    result=record["data"]
    assert seen==[v["first"] for p in result["episodes"] for v in p["ticks"]]
    assert offers=={(i,j):point["credit"] for i,p in enumerate(result["episodes"]) for j,point in enumerate(p["ticks"]) if "credit" in point}
    boundary.send(child.stdin,True)
    return result|{"billed":given},offers


def execute(a):
    m=read(a.folder/"method.json")
    assert digest(Path(FILE))==m["sha"] and a.model.name==QWEN2==m["base"]
    assert digest(a.folder/"verifier.json")==m["authority"] and digest(a.folder/"public.json")==m["public"]
    command,env=boundary.worker_launch(a,METHOD)
    env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="1")
    rules=read(a.folder/"verifier.json")
    ledger=[]
    memory=[]
    start=monotonic()
    for cold in (False,True):
        args=[*command,"--cold"] if cold else command
        with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env=env) as child:
            try:
                wire.expect(child.stdout,{"label_custody":"kernel-denied"})
                if cold:
                    frozen=boundary.receive(child.stdout)
                else:
                    for h,data in enumerate(rules["data"]):
                        current={}
                        tape=None
                        for arm in ARMS:
                            current[arm],tape=drive(child,h,data,arm,tape)
                        ledger.append(current)
                        save_json(a.output.with_suffix(f".{h}.json"),current)
                        print("physical history",h,"complete",flush=True)
                metrics=boundary.receive(child.stdout)
                assert metrics["done"] and child.wait(timeout=30)==0
                memory.append({"proc":child.pid,"billing":metrics})
            except BaseException:
                child.terminate()
                raise
    observed=ledger[0]["retain"]
    assert frozen["hashes"]==observed["checkpoint"] and frozen["cold"]==observed["episodes"][-1]["end"]
    assert memory[0]["proc"]!=memory[1]["proc"]
    deltas={"trials":ledger,"cold":frozen,"resources":memory,"seconds":monotonic()-start,
            "method_sha":digest(a.folder/"method.json"),"authority_sha":m["authority"]}
    save_json(a.output,deltas)
    print("Complete real affine pilot and exact second-process restore",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","execute"))
    p.add_argument("--cold",action="store_true")
    for k in ("folder","model","adapter","scratch","output","launcher","torch","wheels","nvidia"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--seeds",nargs="+",type=int)
    a=p.parse_args()
    globals()[a.mode](a)


if __name__=="__main__":
    main()
