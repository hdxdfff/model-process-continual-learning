"""Run fresh composed-rule development histories with a physical Qwen row readout."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from string import ascii_uppercase
from subprocess import PIPE, Popen, check_output
from time import monotonic
import json
import os
import sys

import numpy as np

from scripts.autonomy_composed_acquisition import independent_panels
from scripts.autonomy_composed_posterior import PERIOD, STEPS, PosteriorStream, example, run_history, stamp
from scripts.autonomy_composed_rank import independent_answer, make_world
from scripts.probe_factorial_bottleneck import QWEN2, get_backend
from scripts.run_autonomy_composed_posterior import frozen as previous
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


PART=250
BATCH=12
BIAS=.12
RANGE=(3_710_100_000,3_740_100_000)
ARMS=("fixed","random","entropy","early-random","value-paid","value")
FILES=("scripts/run_autonomy_composed_posterior_qwen.py","scripts/autonomy_composed_posterior.py",
       "scripts/autonomy_composed_acquisition.py","scripts/autonomy_composed_rank.py",
       "scripts/autonomy_hidden_table_live.py","scripts/probe_factorial_bottleneck.py",
       "scripts/autonomy_holdout_boundary.c","docs/autonomy-composed-posterior-qwen.md")


def prompt(card):
    sample=card["table"]
    layout=sample["schema"]
    rows=[]
    for key,r,id in zip(ascii_uppercase,sample["rows"],sample["ids"]):
        a,b,c,d,_=r
        text=(f"a={a} b={b} c={c} d={d}" if layout==0 else f"d={d} b={b} a={a} c={c}")
        rows.append(f"{key}. {text} (id {id})")
    return (f"Rank this table for the visible contract {'/'.join(card['selectors'])}. "
            "The current weights on a, b, c, d, a*b, b*c, and (2*d-9)^2 are unknown. "
            "Give your best plausible choice of a top row from the supplied numeric fields. "
            "Use only these inputs. Reply with a single letter A through F.\n"+"\n".join(rows))


def layout(world,start,stop):
    result={}
    for t in range(start,stop):
        card=world["tasks"][t]
        if card["date"]>=0:
            result[f"main:{t}"]=card
        for i,offer in enumerate(world["offer"].get(str(t),())):
            result[f"menu:{t}:{i}"]=offer
    for era in range(start//PERIOD,stop//PERIOD):
        for i,card in enumerate(world["panel"][era]):
            result[f"panel:{era}:{i}"]=card
    return result


def send(channel,message):
    channel.write(json.dumps(message,separators=(",",":"))+"\n")
    channel.flush()


def receive(channel):
    row=channel.readline()
    if not row:
        raise RuntimeError("isolated reader closed before replying")
    return json.loads(row)


def physical(args):
    for secret in (args.private,args.ledger):
        try:
            secret.read_bytes()
        except PermissionError:
            continue
        raise RuntimeError("evaluator record accessible from the model")
    import torch

    handle=get_backend(args.model)
    tokenizer=handle.tokenizer
    letters=[tokenizer.encode(" "+x,add_special_tokens=False) for x in ascii_uppercase[:6]]
    shared=[]
    while min(map(len,letters))>1 and len({x[0] for x in letters})==1:
        shared.append(letters[0][0])
        letters=[ids[1:] for ids in letters]
    assert all(len(x)==1 for x in letters)
    tokens=torch.tensor([x[0] for x in letters],dtype=torch.int64,device="cuda")
    send(sys.stdout,{"denied":2,"revision":QWEN2,"gpu":torch.cuda.get_device_name()})
    for line in sys.stdin:
        group=json.loads(line)
        if not group:
            return
        assert isinstance(group,list) and 1<=len(group)<=1024 and all(isinstance(x,str) for x in group)
        sequences=defaultdict(list)
        for n,query in enumerate(group):
            text=handle.prompt(query)+"Choice:"
            ids=tokenizer.encode(text,add_special_tokens=False)+shared
            assert 0<len(ids)<=768
            sequences[len(ids)].append((n,ids,sha256(text.encode()).hexdigest()))
        result=[None]*len(group)
        bill=[]
        for size,items in sequences.items():
            for start in range(0,len(items),BATCH):
                portion=items[start:start+BATCH]
                packed=torch.tensor([x[1] for x in portion],dtype=torch.int64,device="cuda")
                with torch.inference_mode():
                    logits=handle.model(input_ids=packed,use_cache=False,logits_to_keep=1).logits[:,-1,:]
                    rows=logits.index_select(1,tokens).float().cpu().tolist()
                for old,values in zip(portion,rows,strict=True):
                    result[old[0]]={"tokens":size,"prompt":old[2],"logits":values}
                bill.append([len(portion),size])
        send(sys.stdout,{"records":result,"batches":bill,"peak_allocated":torch.cuda.max_memory_allocated()})


@contextmanager
def reader(args,phase):
    scratch=args.root/f"device-{phase}"
    scratch.mkdir()
    private=args.root/"draw.json"
    sealed=args.root/"method.json"
    source=args.source.resolve()
    model=args.model.resolve()
    roots=(source,model.parent.parent,*args.site,*(Path(x) for x in (
        "/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom")))
    assert not any(private.is_relative_to(x) or sealed.is_relative_to(x) for x in roots)
    argv=["unshare","--user","--map-root-user","--pid","--net","--mount-proc","--fork",str(args.launcher),
          *(f"r:{root}" for root in roots),f"w:{scratch}","w:/dev/dxg","w:/dev/null","--",
          "/usr/bin/python3","-S","-B","-m","scripts.run_autonomy_composed_posterior_qwen","worker",
          "--model",str(model),"--private",str(private),"--ledger",str(sealed)]
    env={"PATH":"/usr/bin:/bin","HOME":str(scratch),"TMPDIR":str(scratch),"PYTHONUNBUFFERED":"1",
         "PYTHONPATH":os.pathsep.join(map(str,(source/"src",source,*args.site))),
         "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8",
         "LD_LIBRARY_PATH":"/usr/lib/wsl/lib","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
         "HF_HOME":str(scratch/"hf"),"TORCHINDUCTOR_CACHE_DIR":str(scratch/"torchinductor")}
    with (args.root/f"worker-{phase}.log").open("x") as log, Popen(
            argv,cwd=source,env=env,stdin=PIPE,stdout=PIPE,stderr=log,text=True) as proc:
        try:
            info=receive(proc.stdout)
            assert info["denied"]==2 and info["revision"]==QWEN2
            def ask(texts):
                send(proc.stdin,texts)
                return receive(proc.stdout)
            yield proc.pid,info,ask
            send(proc.stdin,[])
            assert proc.wait(timeout=30)==0
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def prepare(root,parent):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    old,fit,_=previous(parent)
    root.mkdir()
    seeds=SystemRandom().sample(range(*RANGE),3)
    method={"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "files":{f:sha(Path(f)) for f in FILES},"seeds":seeds,"arms":list(ARMS),
            "errors":{str(s):16*i for i,s in enumerate(seeds)},"price":fit["price"],
            "parent":sha(parent/"method.json"),"parent_fit":sha(parent/"fit.json"),
            "revision":QWEN2,"tasks":STEPS,"cycles":20,"max_batch":BATCH,"row_bias":BIAS,"bootstrap":847187}
    store(root/"draw.json",{"nonce":token_hex(20)})
    (root/"draw.json").chmod(0o600)
    store(root/"method.json",method)
    store(root/"input.json",{f:sha(root/f) for f in ("draw.json","method.json")})


def committed(root):
    for f,d in read(root/"input.json").items():
        assert sha(root/f)==d
    m=read(root/"method.json")
    for f,d in m["files"].items():
        assert sha(Path(f))==d
    return m,read(root/"draw.json")["nonce"]


def capture(args):
    root=args.root
    m,nonce=committed(root)
    all_worlds={s:make_world(s,nonce,m["errors"][str(s)])[0] for s in m["seeds"]}
    guard=prompt(all_worlds[m["seeds"][0]]["tasks"][0])
    sentinel=None
    devices=[]
    started=monotonic()
    for start,stop in ((0,PART),(PART,STEPS)):
        with reader(args,stop) as (pid,info,call):
            probe=call([guard])
            if sentinel is not None:
                assert probe["records"]==sentinel["records"]
            sentinel=probe
            devices.append({"phase":stop,"pid":pid,"guard":probe,**info})
            for seed,world in all_worlds.items():
                queries=layout(world,start,stop)
                payload=[prompt(v) for v in queries.values()]
                result=call(payload)
                saved={"device":pid,"keys":list(queries),"result":result,
                       "request":stamp(payload),"stop":stop}
                store(root/f"{seed}-capture-{stop}.json",saved)
                print("Physical Qwen capture",seed,stop,len(payload),len(result["batches"]),flush=True)
    store(root/"devices.json",{"devices":devices,"seconds":round(monotonic()-started,6)})


def physical_tie(raw,bias):
    values=np.asarray(raw,dtype=float)
    assert values.shape==(6,) and np.isfinite(values).all()
    return np.round(bias-BIAS*np.clip((values-values.mean())/3.,-1.,1.),10)


def biased(card,readout):
    sample=example(card)
    return (*sample[:-1],physical_tie(readout["logits"],sample[-1]))


def augment(worker, world, readings):
    for t,card in enumerate(world["tasks"]):
        k=f"main:{t}"
        if k in readings:
            worker.samples[t]=biased(card,readings[k])
    for key,menu in world["offer"].items():
        if f"menu:{key}:0" in readings:
            worker.offers[int(key)]=[biased(card,readings[f"menu:{key}:{i}"]) for i,card in enumerate(menu)]
    for era,rows in enumerate(world["panel"]):
        if f"panel:{era}:0" in readings:
            pre,current,_,code,gold=worker.panels[era]
            updated=np.stack([biased(card,readings[f"panel:{era}:{q}"])[-1] for q,card in enumerate(rows)])
            worker.panels[era]=(pre,current,updated,code,gold)


def calls(root, seed, stop):
    capture=read(root/f"{seed}-capture-{stop}.json")
    return dict(zip(capture["keys"],capture["result"]["records"],strict=True))


def segment(root,seed,world,truth,arm,price,stop):
    panels=independent_panels(world,truth)
    reader=PosteriorStream(seed,arm,world,truth,price,panels)
    if stop==STEPS:
        prior=read(root/f"{seed}-first.json")["arms"][arm]
        reader.restore(prior["checkpoint"])
        assert reader.snapshot()==prior["checkpoint"]
        observed=calls(root,seed,PART)|calls(root,seed,STEPS)
    else:
        observed=calls(root,seed,PART)
    augment(reader,world,observed)
    while reader.t<stop:
        reader.begin()
        reader.move()
    if stop==PART:
        return {"checkpoint":reader.snapshot(),"records":reader.records}
    return reader.finish()|{"restored":stamp(prior["checkpoint"]),"wall_pid":os.getpid()}


def execute(root, stop):
    m,nonce=committed(root)
    for seed in m["seeds"]:
        world,truth=make_world(seed,nonce,m["errors"][str(seed)])
        result={a:segment(root,seed,world,truth,a,tuple(m["price"]),stop) for a in ARMS}
        tag="first" if stop==PART else "last"
        store(root/f"{seed}-{tag}.json",{"pid":os.getpid(),"arms":result})
        print("Frozen Qwen and posterior; segment completed",seed,stop,[len(x["records"]) for x in result.values()],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("worker","prepare","capture","execute"))
    for n in ("model","root","parent","source","launcher","private","ledger"):
        p.add_argument("--"+n,type=Path)
    p.add_argument("--site",type=Path,action="append",default=[])
    p.add_argument("--stop",type=int,choices=(PART,STEPS))
    args=p.parse_args()
    if args.mode=="worker":
        physical(args)
    elif args.mode=="prepare":
        prepare(args.root,args.parent)
    elif args.mode=="capture":
        capture(args)
    else:
        execute(args.root,args.stop)
