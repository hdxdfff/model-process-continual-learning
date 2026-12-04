"""Learn six categorical primitive fields in real bounded adapter columns."""
from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import product
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from time import monotonic
from types import MethodType

from scripts import run_autonomy_isolated_real_closed_loop as custody
from scripts import run_autonomy_tool_trace_transfer as wire
from scripts.autonomy_online_neural_controller import snapshot_hash
from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_autonomy_packed_verdict import build_net
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest,read

MODULE = "scripts.run_autonomy_physical_dsl_primitive_transfer"
FILES = ("scripts/run_autonomy_physical_dsl_primitive_transfer.py",
         "docs/autonomy-physical-dsl-primitive-transfer.md",
         "scripts/run_autonomy_noncommutative_dsl.py")
ROOTS = tuple(product(range(3),range(3),range(3),range(3),range(3),range(5)))
NAMES = ("Lark","River","Cedar","Juniper","Vista","Current binding")
STEPS = 4
COUNT = 8
COLD = 1


def calculate(program,modes):
    x,operations = program
    for j in operations:
        trit = modes[j]
        x = ((1,2,4)[trit]*x+(1,2,0)[trit]+j)%5
    return x


def witness(index,config,menu):
    return config[index] if index<6 else (calculate(menu[index-6],config)+config[5])%5


def certify(index,config,menu):
    if index<5:
        actual = [calculate([source,[index]],config) for source in range(5)]
        possible = []
        for v in range(3):
            proposed = list(config)
            proposed[index] = v
            if [calculate([source,[index]],proposed) for source in range(5)]==actual:
                possible.append(v)
        assert len(possible)==1
        return possible[0]
    if index==5:
        return (calculate([0,[]],config)+config[5])%5
    return (calculate(menu[index-6],config)+config[5])%5


def fixture(seed,force):
    rng = Random(seed)
    old = [rng.randrange(3) for _ in range(5)]+[rng.randrange(5)]
    new = old.copy()
    new[5] = rng.randrange(5)
    if force:
        j = rng.randrange(5)
        new[j] = (old[j]+rng.choice((1,2)))%3

    def generate(size,count):
        return [[rng.randrange(5),[rng.randrange(5) for _ in range(size)]] for _ in range(count)]

    return {"old":old,"new":new,"menu":generate(2,8),"queries":[generate(4,24),generate(5,24)]}


def allowed(prior,path,menu):
    payload = tuple(prior)
    limited = [s for s in ROOTS if sum(a!=b for a,b in zip(s[:5],payload[:5],strict=True))<=1]
    for q,answer in path:
        limited = [x for x in limited if witness(q,x,menu)==answer]
    if limited:
        return limited,False
    return [x for x in ROOTS if all(witness(q,x,menu)==answer for q,answer in path)],True


def selector(weights,live,menu,fallback):
    cuts = {}
    for j in range(6+len(menu)):
        groups = {}
        for i,s in enumerate(live):
            groups.setdefault(witness(j,s,menu),[]).append(i)
        if len(groups)>1:
            cuts[j] = tuple(sum(1<<i for i in g) for g in groups.values())
    if fallback:
        return min(cuts,key=lambda j:(max(cell.bit_count() for cell in cuts[j]),j))

    @lru_cache(None)
    def mass(mask):
        return sum(w for i,w in enumerate(weights) if mask&(1<<i))

    @lru_cache(None)
    def plan(mask):
        if mask.bit_count()<2:
            return 0,None
        candidates = []
        for j,column in cuts.items():
            parts = [c&mask for c in column if c&mask]
            if len(parts)>1:
                delay = mass(mask)+sum(plan(block)[0] for block in parts)
                candidates.append((delay,j))
        return min(candidates)

    return plan((1<<len(live))-1)[1]


def render(field):
    kind = "a trit (A=0, B=1, C=2)" if field<5 else "a residue (A=0, B=1, C=2, D=3, E=4)"
    return f"Read the stored DSL value for the field {NAMES[field]}. The value is {kind}. Return one letter."


def forward(layer,x):
    from torch.nn.functional import linear

    side,column = layer.active_slot
    unit = layer.slow if not side else layer.fast
    a = unit.A[column:column+1].detach()
    b = unit.B[:,column:column+1]
    return layer.base(x)+linear(linear(x.to(a.dtype),a),b).to(x.dtype)*unit.scale


def scores(net,inputs,letters,field,slot):
    for layer in net.layers.values():
        layer.active_slot = divmod(slot,4)
    logits = net.model(input_ids=inputs[field],use_cache=False,logits_to_keep=1).logits
    count = 3 if field<5 else 5
    return logits[0,-1].index_select(0,letters[:count]).float()


def readout(net,inputs,letters,zero,routes):
    import torch

    with torch.inference_mode():
        return [(scores(net,inputs,letters,i,slot)-zero[i]).tolist() for i,slot in enumerate(routes)]


def decoded(logits):
    return tuple(max(range(len(v)),key=v.__getitem__) for v in logits)


def write(net,inputs,letters,zero,field,slot,value):
    import torch

    kind = "slow" if slot<4 else "fast"
    optimizer = net.slow_optimizer if slot<4 else net.fast_optimizer
    columns = [getattr(layer,kind).B for layer in net.layers.values()]
    for column in columns:
        column.requires_grad_(True)
    optimizer.state.clear()
    journal = []
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        logits = scores(net,inputs,letters,field,slot)-zero[field]
        loss = -logits.log_softmax(0)[value]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(columns,1.)
        assert torch.isfinite(norm)
        optimizer.step()
        journal.append([logits.detach().tolist(),float(loss.detach()),float(norm.detach())])
    optimizer.zero_grad(set_to_none=True)
    return journal


def save_cold(net,routes):
    target = Path(os.environ["HOME"])/"cold"
    target.mkdir()
    raw = net.snapshot()
    hashes = snapshot_hash(raw)
    for name,data in raw.items():
        (target/name).write_bytes(data)
    save_json(target/"state.json",{"routes":routes,"hashes":hashes})
    return hashes


def play(net,inputs,alphabet,zero,origin,index):
    original = list(range(6))
    net.restore(origin)
    acquired = []
    for field in original:
        value = wire.send("old-proof",history=index,field=field)
        acquired.append([field,value,write(net,inputs,alphabet,zero,field,field,value)])
    prior_logits = readout(net,inputs,alphabet,zero,original)
    prior = decoded(prior_logits)
    snapshot = net.snapshot()
    menu = wire.send("menu",history=index)
    paid = []
    for _ in range(6):
        live,fallback = allowed(prior,paid,menu)
        if len(live)<2:
            break
        weights = [10 if s[:5]==prior[:5] else 1 for s in live]
        q = selector(weights,live,menu,fallback)
        y = wire.send("new-proof",history=index,index=q)
        paid.append([q,y])
    live,fallback = allowed(prior,paid,menu)
    target = live[0] if len(live)==1 else None
    fields = [k for k in original if k==5 or prior[k]!=target[k]] if target is not None else []
    representable = target is not None and len(fields)<=2
    arms = {}
    for condition in ("overwrite","retain"):
        net.restore(snapshot)
        routes = original.copy()
        changes = []
        if representable:
            for field in fields:
                slot = field
                if condition=="retain":
                    slot = 6 if field==5 else 7
                routes[field] = slot
                changes.append([field,slot,target[field],write(net,inputs,alphabet,zero,field,slot,target[field])])
        past = readout(net,inputs,alphabet,zero,original)
        current = readout(net,inputs,alphabet,zero,routes)
        record = {"routes":routes,"updates":changes,"past":past,"current":current,
                  "admitted":representable and decoded(current)==target}
        if index==COLD and condition=="retain":
            record["checkpoint"] = save_cold(net,routes)
        arms[condition] = record
    net.restore(origin)
    blank = readout(net,inputs,alphabet,zero,arms["retain"]["routes"])
    return {"acquired":acquired,"prior":prior_logits,"paid":paid,"remaining":len(live),
            "fallback":fallback,"arms":arms,"erased":blank}


def worker(args):
    import torch
    from hashlib import sha256

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for name in ("verifier.json","method.json"):
        try:
            (args.folder/name).open("rb").close()
        except PermissionError:
            continue
        raise RuntimeError("sealed data readable by physical learner")
    custody.send(sys.stdout,{"label_custody":"kernel-denied"})
    net = build_net(args)
    for layer in net.layers.values():
        layer.forward = MethodType(forward,layer)
    alphabet = torch.tensor([net.tokenizer.encode(" "+c,add_special_tokens=False)[0] for c in "ABCDE"],
                            device=net.device)
    prompt = [net.prompt(render(k))+"Value:" for k in range(6)]
    ids = [net.tokenizer.encode(s,add_special_tokens=False) for s in prompt]
    inputs = [torch.tensor([item],device=net.device) for item in ids]
    with torch.inference_mode():
        zero = [scores(net,inputs,alphabet,k,k).clone() for k in range(6)]
    origin = net.snapshot()
    if args.cold:
        folder = Path(os.environ["HOME"])/"cold"
        control = read(folder/"state.json")
        restored = {n:(folder/n).read_bytes() for n in control["hashes"]}
        assert snapshot_hash(restored)==control["hashes"]
        net.restore(restored)
        assert snapshot_hash(net.snapshot())==control["hashes"]
        current = readout(net,inputs,alphabet,zero,control["routes"])
        past = readout(net,inputs,alphabet,zero,list(range(6)))
        custody.send(sys.stdout,{"event":"cold","data":{"current":current,"past":past,"routes":control["routes"]}})
    else:
        for i in range(read(args.folder/"public.json")["count"]):
            record = play(net,inputs,alphabet,zero,origin,i)
            assert wire.send("record",history=i,data=record)
    custody.send(sys.stdout,{"done":True,"prompts":[[len(v),sha256(s.encode()).hexdigest()]
                  for v,s in zip(ids,prompt,strict=True)],
                  "params":sum(p.numel() for l in net.layers.values() for a in (l.slow,l.fast) for p in a.parameters()),
                  "peak":torch.cuda.max_memory_allocated(net.device)})


def register(args):
    assert len(args.seeds)==len(set(args.seeds))==COUNT
    assert not subprocess.check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    args.folder.mkdir()
    save_json(args.folder/"public.json",{"count":COUNT})
    save_json(args.folder/"verifier.json",{"seeds":args.seeds,
              "histories":[fixture(s,i%2) for i,s in enumerate(args.seeds)]})
    os.chmod(args.folder/"verifier.json",0o600)
    save_json(args.folder/"method.json",{"sources":{f:digest(Path(f)) for f in FILES},"base":QWEN2,
             "authority":digest(args.folder/"verifier.json"),"public":digest(args.folder/"public.json"),
             "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})


def drive(child,source,num):
    old,paid = [],[]
    while True:
        x = custody.receive(child.stdout)
        assert x["history"]==num
        if x["event"]=="old-proof":
            assert x["field"]==len(old)<6
            j = x["field"]
            value = certify(j,source["old"],source["menu"])
            old.append([j,value])
        elif x["event"]=="menu":
            assert len(old)==6
            value = source["menu"]
        elif x["event"]=="new-proof":
            j = x["index"]
            assert type(j) is int and 0<=j<14 and len(old)==6 and len(paid)<6 and j not in [a for a,b in paid]
            value = certify(j,source["new"],source["menu"])
            paid.append([j,value])
        else:
            assert x["event"]=="record"
            record = x["data"]
            assert record["paid"]==paid and [[a,b] for a,b,_ in record["acquired"]]==old
            custody.send(child.stdin,True)
            return record
        custody.send(child.stdin,value)


def execute(args):
    assert not args.folder.is_relative_to(Path.cwd()) and not args.scratch.is_relative_to(Path.cwd())
    m = read(args.folder/"method.json")
    assert m["sources"]=={f:digest(Path(f)) for f in FILES} and args.model.name==QWEN2==m["base"]
    assert m["authority"]==digest(args.folder/"verifier.json") and m["public"]==digest(args.folder/"public.json")
    command,env = custody.worker_launch(args,MODULE)
    env.update(CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="1")
    data = read(args.folder/"verifier.json")
    out,children = [],[]
    begin = monotonic()
    for cold in (False,True):
        cmd = [*command,"--cold"] if cold else command
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env=env) as child:
            try:
                wire.expect(child.stdout,{"label_custody":"kernel-denied"})
                if cold:
                    message = custody.receive(child.stdout)
                    assert message["event"]=="cold"
                    frozen = message["data"]
                else:
                    for i,source in enumerate(data["histories"]):
                        out.append(drive(child,source,i))
                        save_json(args.output.with_suffix(f".{i}.json"),out[-1])
                        print(i,len(out[-1]["paid"]),{k:v["admitted"] for k,v in out[-1]["arms"].items()},flush=True)
                billing = custody.receive(child.stdout)
                assert billing["done"] and child.wait(timeout=30)==0
                children.append({"pid":child.pid,"billing":billing})
            except BaseException:
                child.terminate()
                raise
    reference = out[COLD]["arms"]["retain"]
    assert children[0]["pid"]!=children[1]["pid"]
    same = all(reference[k]==v for k,v in frozen.items())
    save_json(args.output,{"isolated":True,"method":digest(args.folder/"method.json"),
                  "runs":out,"cold":frozen|{"equal":same},"children":children,"seconds":monotonic()-begin})
    assert same
    print("All physical primitive histories and exact cold readout complete.",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","execute"))
    p.add_argument("--cold",action="store_true")
    for k in ("folder","model","adapter","scratch","output","launcher","torch","wheels","nvidia"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--seeds",type=int,nargs="+")
    args = p.parse_args()
    globals()[args.mode](args)


if __name__=="__main__":
    main()
