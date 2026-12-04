"""Learn rank parameters from certified winners through real Qwen adapter gradients."""

from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from math import isfinite
from os import pathsep
from pathlib import Path
from secrets import token_hex
from string import ascii_uppercase
from subprocess import PIPE, Popen, check_output
from sys import stdin, stdout
from time import monotonic

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, PERIOD
from scripts.autonomy_composed_feasible import FeasibleLearner
from scripts.autonomy_composed_rank import TARGET, example, independent_answer, make_world, stamp
from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_autonomy_composed_full_frontier import REFERENCE, evaluate, readings
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


NAME = "ordinal-logit-adapter-two-contracts-v1"
ARMS = ("ordinal", "view-aligned")
ERAS = (2, 4)
STEPS = 4
RATE = .002
MSE_WEIGHT = .20
SCALE = 3.
TEMPERATURE = .45
RANGE = (3_974_000_000, 3_975_000_000)
COUNT = 9
FILES = (
    "scripts/run_autonomy_composed_ordinal_lora.py", "docs/autonomy-composed-ordinal-lora.md",
    "scripts/autonomy_composed_rank.py", "scripts/autonomy_holdout_boundary.c",
    "scripts/autonomy_dual_project_isolated.py", "scripts/run_targeted_table_development.py",
    "scripts/probe_factorial_bottleneck.py", "src/mpbench/h1_qwen.py", "src/model_process/neural.py",
)


def prepare(root, earlier):
    assert not check_output(["git","status","--porcelain","--",*FILES], text=True).strip()
    root.mkdir()
    old = read(earlier/"plan.json")
    law = {k:old["runtime"][k] for k in ("price","fit","rate","margin")}
    lock = {"design":NAME,"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "files":{p:sha(Path(p)) for p in FILES}, "prior_result":sha(earlier/"audit.json"),
            "recipe":law,"model":QWEN2,"arms":list(ARMS),"eras":list(ERAS),
            "training":[STEPS,RATE,MSE_WEIGHT,SCALE,TEMPERATURE]}
    durable(root/"method.json",lock)
    cohort = draw_history_keys(RANGE,COUNT)
    p = root/"draw.json"
    durable(p,{"nonce":token_hex(24),"seeds":cohort,"errors":{str(s):16*(i%3) for i,s in enumerate(cohort)}})
    p.chmod(0o600)
    durable(root/"input.json",{f:sha(root/f) for f in ("method.json","draw.json")})
    print("Locked physical protocol before nine fresh independent histories",sha(root/"input.json"),flush=True)


def protocol(root):
    for f,h in read(root/"input.json").items():
        assert sha(root/f)==h
    cfg = read(root/"method.json")
    assert cfg["design"]==NAME and cfg["training"]==[STEPS,RATE,MSE_WEIGHT,SCALE,TEMPERATURE]
    for name,h in cfg["files"].items():
        assert sha(Path(name))==h
    return cfg,read(root/"draw.json")


def fixture(seed, draw, cfg):
    noise, nonce = draw["errors"][str(seed)], draw["nonce"]
    world, truth = make_world(seed,nonce,noise)
    outcome = evaluate(seed,noise,nonce,cfg["recipe"],readings(seed,noise,nonce,None),with_branches=False)["rule"]
    phases = []
    for era in ERAS:
        scope = world["tasks"][era*PERIOD]["selectors"]
        phase = {"scope":scope,"proofs":[]}
        for pos in CLOCK:
            clock = era*PERIOD+pos
            row = outcome["records"][clock]
            j, label = row[4:]
            card = world["offer"][str(clock)][j]
            assert independent_answer(card,truth)==label
            _,_,_,x,codes,ties = example(card)
            winners = np.flatnonzero(codes==label)
            assert len(winners)==1
            phase["proofs"].append({"clock":clock,"address":j,"verdict":label,"card":stamp(card),
                                    "x":x.tolist(),"ties":ties.tolist(),"winner":int(winners[0])})
        phases.append(phase)
    return world, truth, phases


def addresses(scope):
    first, second = scope
    return (
        f"Contract {first}/{second}. Use the seven coefficients of the standard numeric rank rule. "
        "Its coefficients correspond to a, b, c, d, a*b, b*c and (2*d-9)^2. Report its latent order.",
        f"Numeric ranking profile for the public selectors {first} and {second}. The seven terms are "
        "the four fields, the first two products and a squared centred last field. Identify the profile.",
    )


class Learner:
    def __init__(self, model):
        import torch
        from scripts.run_targeted_table_development import backend

        self.torch = torch
        torch.manual_seed(83951)
        self.net = backend(model)
        tok = self.net.tokenizer
        markers = [tok.encode(" "+x,add_special_tokens=False) for x in ascii_uppercase[:14]]
        self.extra = []
        while min(map(len,markers))>1 and len({t[0] for t in markers})==1:
            self.extra.append(markers[0][0])
            markers = [t[1:] for t in markers]
        assert all(len(t)==1 for t in markers) and len({t[0] for t in markers})==14
        self.markers = torch.tensor([t[0] for t in markers],device=self.net.device)
        self.initial = self.net.snapshot()
        self.init_a = [m.fast.A.detach().clone() for m in self.net.layers.values()]
        self.bill = [0,0,0,0]
        self.age = {}

    def reset(self, arm):
        self.net.restore(self.initial)
        self.age = {}
        self.arm = arm
        self.bill = [0,0,0,0]
        for g in self.net.fast_optimizer.param_groups:
            g["lr"]=RATE

    def tokens(self, scope):
        tok = self.net.tokenizer
        items = [tok.encode(self.net.prompt(v)+"Profile:",add_special_tokens=False)+self.extra for v in addresses(scope)]
        assert all(0<len(ids)<=192 for ids in items)
        return [self.torch.tensor([ids],device=self.net.device) for ids in items]

    def forward(self, forms, training=False):
        outputs = []
        for ids in forms:
            logits = self.net.model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1]
            outputs.append(logits.index_select(0,self.markers).float())
            self.bill[0] += 1
            self.bill[1] += ids.shape[-1]
            self.bill[3] += int(training)*ids.shape[-1]
        pairs = self.torch.stack(outputs).reshape(2,7,2)
        return pairs[:,:,0]-pairs[:,:,1]

    def new_scope(self, scope):
        forms = self.tokens(scope)
        snapshot = self.net.snapshot()
        self.net.restore(self.initial)
        with self.torch.inference_mode():
            offset = self.forward(forms).clone()
        self.net.restore(snapshot)
        self.age[tuple(scope)] = forms, offset
        return self.vector(scope)

    def vector(self, scope, slow_only=False):
        forms, offset = self.age[tuple(scope)]
        with self.torch.inference_mode():
            for layer in self.net.layers.values():
                layer.fast_enabled = not slow_only
            try:
                return (SCALE*(self.forward(forms)-offset)).cpu().tolist()
            finally:
                for layer in self.net.layers.values():
                    layer.fast_enabled = True

    def train(self, scope, proof):
        torch = self.torch
        x, ties = (torch.tensor(proof[k],device=self.net.device,dtype=torch.float32) for k in ("x","ties"))
        forms, offset = self.age[tuple(scope)]
        assert len(x)==len(ties)==6 and proof["winner"] in range(6)
        stats = []
        for _ in range(STEPS):
            self.net.fast_optimizer.zero_grad(set_to_none=True)
            weights = SCALE*(self.forward(forms,True)-offset)
            value = (weights @ x.T-ties)/TEMPERATURE
            loss = -torch.log_softmax(value,dim=-1)[:,proof["winner"]].mean()
            difference = (weights[0]-weights[1]).square().mean()
            objective = loss + MSE_WEIGHT*difference if self.arm=="view-aligned" else loss
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [p for m in self.net.layers.values() for p in m.fast.parameters()],max_norm=1.
            )
            self.net.fast_optimizer.step()
            self.bill[2] += 1
            stats.append([round(float(loss.item()),9),round(float(difference.item()),9),round(float(norm.item()),9)])
        self.net.fast_optimizer.zero_grad(set_to_none=True)
        return {"loss":stats,"vector":self.vector(scope)}

    def publish(self, scope):
        before = self.vector(scope)
        with self.torch.no_grad():
            for layer, initial in zip(self.net.layers.values(),self.init_a,strict=True):
                assert layer.fast.scale==layer.slow.scale and layer.slow.A.shape==layer.fast.A.shape
                assert not self.torch.count_nonzero(layer.slow.B)
                layer.slow.A.copy_(layer.fast.A)
                layer.slow.B.copy_(layer.fast.B)
                layer.fast.A.copy_(initial)
                layer.fast.B.zero_()
        self.net.fast_optimizer.state.clear()
        after = self.vector(scope)
        assert before==after
        return after

    def erased(self, scopes):
        present = self.net.snapshot()
        self.net.restore(self.initial)
        result = [self.vector(scope) for scope in scopes]
        self.net.restore(present)
        assert all(value==0. for stage in result for view in stage for value in view)
        return result

    def files(self, root):
        root.mkdir()
        state = self.net.snapshot()
        for name, value in state.items():
            with (root/name).open("xb") as f:
                f.write(value)
        return {name:sha256(value).hexdigest() for name,value in state.items()}

    def restore(self, at, scopes):
        self.reset("ordinal")
        for group in scopes:
            self.new_scope(group)
        state = {f.name:f.read_bytes() for f in at.iterdir() if f.is_file()}
        self.net.restore(state)
        assert self.net.snapshot()==state
        return [self.vector(s) for s in scopes]+[self.vector(scopes[0],True)]


def worker(args):
    for secret in args.deny:
        try:
            secret.read_bytes()
        except PermissionError:
            continue
        raise RuntimeError("evaluator readable in an isolated worker")
    net = Learner(args.model)
    count = sum(p.numel() for layer in net.net.layers.values()
                for maker in (layer.fast,layer.slow) for p in maker.parameters())
    send(stdout,{"denied":len(args.deny),"base":net.net.base_ref.to_dict(),"parameters":count})
    from json import loads

    for line in stdin:
        packet = loads(line)
        if not packet:
            return
        cmd = packet["cmd"]
        if cmd=="reset":
            assert packet["arm"] in ARMS
            net.reset(packet["arm"])
            output = True
        elif cmd=="start":
            output = net.new_scope(packet["scope"])
        elif cmd=="receipt":
            output = net.train(packet["scope"],packet["proof"])
        elif cmd=="publish":
            output = net.publish(packet["scope"])
        elif cmd=="vector":
            output = net.vector(packet["scope"],packet.get("slow",False))
        elif cmd=="erase":
            output = net.erased(packet["scopes"])
        elif cmd=="save":
            output = net.files(args.snapshots/packet["name"])
        else:
            assert cmd=="restore"
            output = net.restore(args.snapshots/packet["name"],packet["scopes"])
        send(stdout,{"value":output,"bill":net.bill,"peak":net.torch.cuda.max_memory_allocated()})


@contextmanager
def isolated(args, phase):
    scratch = args.root/f"device-{phase}"
    scratch.mkdir()
    snapshots = args.root/"snapshots"
    protected = (args.root/"draw.json",args.root/"method.json")
    roots = [args.source,args.model.parent.parent,*args.site,*(Path(x) for x in
             ("/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom"))]
    assert all(not any(p.is_relative_to(r) for r in (*roots,snapshots,scratch)) for p in protected)
    command = ["unshare","--user","--map-root-user","--pid","--net","--mount-proc","--fork",
               str(args.launcher),*(f"r:{p}" for p in roots),f"w:{scratch}",
               f"{'w' if phase=='train' else 'r'}:{snapshots}","w:/dev/dxg","w:/dev/null","--",
               "/usr/bin/python3","-S","-B","-m","scripts.run_autonomy_composed_ordinal_lora","worker",
               "--model",str(args.model),"--snapshots",str(snapshots)]
    for path in protected:
        command.extend(("--deny",str(path)))
    env = {"PATH":"/usr/bin:/bin","HOME":str(scratch),"TMPDIR":str(scratch),"PYTHONUNBUFFERED":"1",
           "PYTHONPATH":pathsep.join(map(str,(args.source/"src",args.source,*args.site))),
           "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8",
           "LD_LIBRARY_PATH":"/usr/lib/wsl/lib","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
           "HF_HOME":str(scratch/"hf"),"TORCHINDUCTOR_CACHE_DIR":str(scratch/"torchinductor")}
    with (args.root/f"worker-{phase}.log").open("x") as log, Popen(
         command,cwd=args.source,env=env,stdin=PIPE,stdout=PIPE,stderr=log,text=True
    ) as proc:
        try:
            info=receive(proc.stdout)
            assert info["denied"]==2 and info["base"]["revision"]==QWEN2
            def call(cmd,**inputs):
                send(proc.stdin,inputs|{"cmd":cmd})
                return receive(proc.stdout)
            yield call,info
            send(proc.stdin,{})
            assert proc.wait(timeout=30)==0
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def stage(call, scope, lesson):
    start = call("start",scope=scope)["value"]
    updates = []
    for proof in lesson:
        packet = {key:proof[key] for key in ("x","ties","winner")}
        updates.append(call("receipt",scope=scope,proof=packet)["value"])
    return {"before":start,"updates":updates}


def capture(args):
    root = args.root
    cfg,draw = protocol(root)
    (root/"snapshots").mkdir()
    clock = monotonic()
    with isolated(args,"train") as (call,info):
        for seed in draw["seeds"]:
            _,_,cases = fixture(seed,draw,cfg)
            scopes = [phase["scope"] for phase in cases]
            assert scopes[0]!=scopes[1]
            traces = {}
            for arm in ARMS:
                assert call("reset",arm=arm)["value"] is True
                first = stage(call,scopes[0],cases[0]["proofs"])
                published = call("publish",scope=scopes[0])["value"]
                second = stage(call,scopes[1],cases[1]["proofs"])
                old = call("vector",scope=scopes[0])["value"]
                old_slow = call("vector",scope=scopes[0],slow=True)["value"]
                zero = call("erase",scopes=scopes)["value"]
                saved = call("save",name=f"{seed}-{arm}")
                traces[arm] = {"first":first,"second":second,"published":published,"old":old,
                               "old_slow":old_slow,"erased":zero,"files":saved["value"],"bill":saved["bill"],"peak":saved["peak"]}
            save_gzip(root/f"trace-{seed}.json.gz",{"seed":seed,"cases":cases,"arms":traces})
            print("Trained two contracts",seed,flush=True)
    cold = {}
    with isolated(args,"cold") as (call,other):
        assert info==other
        for seed in draw["seeds"]:
            row = load_gzip(root/f"trace-{seed}.json.gz")
            scopes = [phase["scope"] for phase in row["cases"]]
            cold[str(seed)] = {}
            for arm,trace in row["arms"].items():
                replay = call("restore",name=f"{seed}-{arm}",scopes=scopes)
                assert replay["value"]==[trace["old"],trace["second"]["updates"][-1]["vector"],trace["old_slow"]]
                cold[str(seed)][arm] = replay
            print("Cold-restored two contracts",seed,flush=True)
    store = {"devices":[info,other],"restore":cold,"seconds":round(monotonic()-clock,6)}
    durable(root/"devices.json",store)


def count(cards, vectors, truth):
    from math import fsum
    totals = [0,0]
    for i,card in enumerate(cards):
        _,_,_,fields,labels,ties = example(card)
        vector = vectors[card["table"]["schema"]]
        order = [fsum(f*w for f,w in zip(row,vector,strict=True))-tie for row,tie in zip(fields,ties,strict=True)]
        pick = max(range(len(order)),key=order.__getitem__)
        totals[card["table"]["schema"]] += int(labels[pick]==independent_answer(card,truth))
    return totals


def program_panels(world, truth, cases, recipe, seed):
    results = []
    for era, phase in zip(ERAS,cases,strict=True):
        learner = FeasibleLearner(seed, "active-paid", recipe["price"], 0.)
        learner.open(0,phase["scope"])
        panel = world["panel"][era]

        def score():
            return sum(learner.predict((0,*example(card)[1:])) == independent_answer(card,truth)
                       for card in panel)

        q = [score()]
        for proof in phase["proofs"]:
            card = world["offer"][str(proof["clock"])][proof["address"]]
            learner.certify_raw((0,*example(card)[1:]),proof["verdict"])
            q.append(score())
        results.append(q)
    return results


def routine(root, output):
    cfg,draw = protocol(root)
    recorded = read(root/"devices.json")
    by_arm = {arm:[] for arm in ARMS}
    rows, references, numeric = [], {}, {}
    for seed in draw["seeds"]:
        world,truth,cases = fixture(seed,draw,cfg)
        src = root/f"trace-{seed}.json.gz"
        r = load_gzip(src)
        assert r["seed"]==seed and r["cases"]==cases
        references[src.name]=sha(src)
        numeric[str(seed)] = program_panels(world,truth,cases,cfg["recipe"],seed)
        rows.append({"error_count":draw["errors"][str(seed)]})
        for arm,a in r["arms"].items():
            assert set(a["files"])=={"adapters.safetensors","config.json","optimizer.json","optimizer.safetensors"}
            assert all(sha(root/"snapshots"/f"{seed}-{arm}"/name)==d for name,d in a["files"].items())
            assert a["first"]["updates"][-1]["vector"] == a["published"] == a["old_slow"]
            restore = recorded["restore"][str(seed)][arm]
            assert restore["value"]==[a["old"],a["second"]["updates"][-1]["vector"],a["old_slow"]]
            probe = [world["panel"][era] for era in ERAS]
            q = []
            for j,name in enumerate(("first","second")):
                e = a[name]
                vectors = [e["before"],*(f["vector"] for f in e["updates"])]
                q.append([count(probe[j],u,truth) for u in vectors])
                assert all(len(u["loss"])==STEPS and all(isfinite(v) for row in u["loss"] for v in row)
                           for u in e["updates"])
            assert a["bill"][2]==2*len(CLOCK)*STEPS and a["bill"][1]>=a["bill"][3]>0
            assert a["erased"]==[[[0.]*7]*2]*2
            initial = [count(x,state,truth) for x,state in zip(probe,a["erased"],strict=True)]
            by_arm[arm].append({"seed":seed,"q":q,"old":count(probe[0],a["old"],truth),
                                "slow_old":count(probe[0],a["old_slow"],truth),"erased":initial,
                                "cost":a["bill"],"peak":a["peak"],"cold_cost":restore["bill"]})
    resample = samples_by_history(rows,109782)
    def effect(vals):
        vals=np.asarray(vals)
        return ci(100*vals[resample].mean(axis=1)/24,100*vals.mean()/24)
    result = {}
    for arm,histories in by_arm.items():
        old = [sum(h["old"])-sum(h["q"][0][-1]) for h in histories]
        learned = [sum(h["q"][1][-1])-sum(h["erased"][1]) for h in histories]
        states = [0,0,0,0]
        for h in histories:
            for path in h["q"]:
                k = next((i for i,n in enumerate(path) if sum(n)>=TARGET),3)
                states[k]+=1
        result[arm] = {"new_after_two":sum(sum(h["q"][1][-1]) for h in histories),
                       "no_retrieval":effect(learned),"old":effect(old),
                       "worst_old_layout":min((h["old"][i]-h["q"][0][-1][i],h["seed"],i)
                                              for h in histories for i in range(2)),
                       "hold":states,"histories":histories,
                       "cost":np.sum([h["cost"] for h in histories],axis=0).tolist(),
                       "cold_cost":np.sum([h["cold_cost"] for h in histories],axis=0).tolist()}
    delta = [sum(a["q"][1][-1])-sum(b["q"][1][-1]) for a,b in zip(by_arm[ARMS[1]],by_arm[ARMS[0]],strict=True)]
    doc = {"protocol":NAME,"study":sha(root/"input.json"),"arms":result,"aligned_minus_ordinal":effect(delta),
           "raw":references,"devices":recorded["devices"],"seconds":recorded["seconds"],
           "same_proof_program":numeric}
    durable(output,doc)
    for arm,r in result.items():
        print(arm,{k:v for k,v in r.items() if k!="histories"},flush=True)
    print("Aligned minus equal-step ordinal",doc["aligned_minus_ordinal"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","capture","audit","worker"))
    for field in ("root","earlier","model","launcher","source","snapshots","out"):
        parser.add_argument("--"+field,type=lambda s:Path(s).resolve())
    for field in ("site","deny"):
        parser.add_argument("--"+field,action="append",default=[],type=lambda s:Path(s).resolve())
    args=parser.parse_args()
    if args.mode=="prepare":
        prepare(args.root,args.earlier)
    elif args.mode=="capture":
        capture(args)
    elif args.mode=="audit":
        routine(args.root,args.out)
    else:
        worker(args)
