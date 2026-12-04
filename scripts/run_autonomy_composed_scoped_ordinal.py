"""Apply fixed-capacity physical routing to a closed table/DSL development stream."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from json import loads
from math import sqrt
from os import pathsep
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import PIPE, Popen, check_output
from sys import stdin, stdout
from time import monotonic

import numpy as np

from scripts.autonomy_composed_feasible import FeasibleLearner
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, TARGET, example, independent_answer, make_world, soft, stamp
from scripts.autonomy_composed_scoped_ordinal import ARMS, SLOTS, STEPS as BACKWARD, RoutedLearner, TEMPERATURE
from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.verify_autonomy_verified_value_replay import read, sha


STUDY = "scoped-rank100-routed-predictive-v1"
PHASES = 4
STEPS = PHASES*PERIOD
PART = STEPS//2
N = 6
RANGE = (3_976_000_000,3_977_000_000)
NUMERICAL = ("fixed","random","rule")
TEACHING = prior_observations(12,"ordinal-forecast-teaching-public-v1")[:2]
GATE = prior_observations(12,"ordinal-retention-independent-public-v1")[:2]
KEEP = "predictive-value"
FILES = (
    "scripts/run_autonomy_composed_scoped_ordinal.py","scripts/autonomy_composed_scoped_ordinal.py",
    "scripts/run_autonomy_composed_ordinal_lora.py","scripts/autonomy_composed_rank.py",
    "scripts/autonomy_holdout_boundary.c","docs/autonomy-composed-scoped-ordinal.md","src/model_process/neural.py",
)


def scope(card):
    return "/".join(card["selectors"])+":"+str(card["date"])


def phase_of(text):
    return int(text.rsplit(":",1)[1])


def develop_hazard(previous):
    orig = read(previous/"held.json")
    expected = read(previous/"audit.json")
    fits = {str(i):[] for i in range(1,PHASES+1)}
    for seed in orig["seeds"]:
        path=previous/f"held-{seed}.json.gz"
        assert sha(path)==expected["files"][path.name]
        w,_=make_world(seed,orig["nonce"],orig["errors"][str(seed)])
        for era in range(1,PHASES+1):
            future=Counter(q["date"] for q in w["tasks"][era*PERIOD:(era+1)*PERIOD])
            for d in range(1,era+1):
                fits[str(d)].append(future[era-d])
    return {k:round(sum(a)/len(a),10) for k,a in fits.items()}


def prepare(root, previous, physical):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    root.mkdir()
    older = read(physical/"audit.json")
    setting = read(previous/"plan.json")["runtime"]
    lock={"study":STUDY,"git":check_output(["git","rev-parse","HEAD"],text=True).strip(),
          "files":{f:sha(Path(f)) for f in FILES},"history_parent":sha(previous/"audit.json"),
          "physical_parent":sha(physical/"audit.json"),"base":older["physical_device"]["base"],
          "hazard":develop_hazard(previous),"price":setting["price"],
          "arms":[*ARMS,*NUMERICAL],"tasks":STEPS,"phases":PHASES,"slots":SLOTS,
          "parameters":older["physical_device"]["parameters"],"resume":PART,"backward":BACKWARD}
    durable(root/"method.json",lock)
    seeds=draw_history_keys(RANGE,N)
    path=root/"draw.json"
    durable(path,{"seeds":seeds,"errors":{str(s):3*(i%3) for i,s in enumerate(seeds)},"nonce":token_hex(24)})
    path.chmod(0o600)
    durable(root/"input.json",{f:sha(root/f) for f in ("method.json","draw.json")})
    print("Locked six fresh closed histories",sha(root/"input.json"),flush=True)


def protocol(root):
    for f,h in read(root/"input.json").items():
        assert sha(root/f)==h
    cfg,draw=(read(root/f) for f in ("method.json","draw.json"))
    assert cfg["study"]==STUDY and cfg["tasks"]==STEPS and cfg["resume"]==PART
    for name,h in cfg["files"].items():
        assert sha(Path(name))==h
    assert len(draw["seeds"])==N and set(draw["errors"].values())=={0,3,6}
    return cfg,draw


def world_for(seed,draw):
    world,truth=make_world(seed,draw["nonce"],0)
    rng=Random(f"scoped-ordinal-faults:{draw['nonce']}:{seed}")
    faults=set(rng.sample(range(STEPS),draw["errors"][str(seed)]))
    return world,truth,faults


def teacher(actor, cards):
    fields,tie=cards
    mass=actor.weights()
    winner=choices(actor.points,fields,tie)
    return np.round((winner[:,None,:]==np.arange(6)[None,:,None]) @ mass,11)


def private_row(fields,tie,theta):
    values=np.einsum("vhf,rf->vhr",theta,fields)-tie[None,None]
    return soft(values/TEMPERATURE).mean(axis=1)


def private_answer(card,theta):
    item=example(card)
    probability=private_row(item[3],item[-1],np.asarray(theta))[card["table"]["schema"]]
    projections=np.bincount(item[4],weights=probability,minlength=6)
    return int(np.round(projections,11).argmax())


def quality(actor, theta):
    x,tie=GATE
    known=teacher(actor,GATE)
    guess=[int(np.round(private_row(f,t,np.asarray(theta))[i%2],11).argmax())
           for i,(f,t) in enumerate(zip(x,tie,strict=True))]
    return round(float(known[np.arange(len(guess)),guess].mean()),10)


def decide_release(arm,current,slots,merit,hazard):
    if None in slots:
        return slots.index(None),None
    if arm!=KEEP:
        return min(range(SLOTS),key=lambda i:phase_of(slots[i])),None
    era=phase_of(current)
    values={name:round(max(0.,merit[name]-1/6)*hazard[str(1+era-phase_of(name))],10)
            for name in [*slots,current]}
    retire=min(values,key=lambda key:(values[key],phase_of(key)))
    return (None if retire==current else slots.index(retire)),values


class Driver:
    def __init__(self, seed, arm, world, truth, faults, recipe, invoke):
        self.seed,self.arm,self.world,self.truth,self.faults=seed,arm,world,truth,faults
        self.recipe=recipe
        self.learner=FeasibleLearner(seed,"active-paid",recipe["price"],0.)
        self.invoke=invoke
        self.physical=arm in ARMS
        self.epoch=-1
        self.pending={}
        self.slots=[None]*SLOTS
        self.coefficients={}
        self.merit={}
        self.active=None
        self.certificates=0
        self.cost=0
        self.milestones=[None]*PHASES
        self.rows=[]
        self.events=[]
        self.released={}
        self.rpcs=[]
        self.peak=0

    def call(self, command, **values):
        request=values|{"cmd":command}
        response=self.invoke(request)
        self.rpcs.append([request,response])
        self.peak=max(self.peak,response["peak"])
        return response["value"]

    def start(self, epoch, card):
        self.epoch=epoch
        self.active=scope(card)
        self.certificates=0
        self.cost=0
        self.learner.open(epoch,card["selectors"])
        if self.physical:
            self.coefficients[self.active]=self.call("start",scope=self.active)

    def buy(self, clock):
        card_menu=self.world["offer"][str(clock)]
        menu=[example(card) for card in card_menu]
        if self.arm=="fixed":
            pick=clock//2%len(menu)
        elif self.arm=="random":
            pick=Random(f"routed-ordinal-cert:{self.seed}:{clock}").randrange(len(menu))
        else:
            pick=int(first_passage(self.learner,menu,clock)[1:,-2].argmin())
        evidence=card_menu[pick]
        ticket=independent_answer(evidence,self.truth)
        self.learner.certify_raw(menu[pick],ticket)
        self.certificates+=1
        self.cost+=1
        if self.physical:
            allowed=menu[pick]
            answer=int(np.flatnonzero(allowed[4]==ticket)[0])
            update={"x":allowed[3].tolist(),"ties":allowed[-1].tolist(),"winner":answer}
            labels={"rows":TEACHING[0].tolist(),"ties":TEACHING[1].tolist(),
                    "target":teacher(self.learner,TEACHING).tolist()}
            response=self.call("learn",evidence=update,proxy=labels)
            self.coefficients[self.active]=response["vector"]
            assert len(response["steps"])==BACKWARD
            self.events.append({"clock":clock,"proof":stamp(evidence),"buy":pick,"verdict":ticket,
                                "proxy_sha":stamp(labels),"loss":response["steps"]})
        return pick,ticket

    def prediction(self, card, closed=False):
        if card["date"]<0:
            return independent_answer(card,None),"dsl"
        key=scope(card)
        if self.physical and key in self.coefficients and (closed or key!=self.active or self.certificates):
            return private_answer(card,self.coefficients[key]),"parameters"
        if self.physical and closed:
            return private_answer(card,np.zeros((2,2,7))),"erased-fallback"
        return self.learner.predict(example(card)),"numeric"

    def panel(self, era, closed=False):
        return sum(self.prediction(card,closed)[0]==independent_answer(card,self.truth)
                   for card in self.world["panel"][era])

    def release(self, clock, panel):
        if self.physical:
            self.merit[self.active]=quality(self.learner,self.coefficients[self.active])
            slot,values=decide_release(self.arm,self.active,self.slots,self.merit,self.recipe["hazard"])
            returned=self.call("release",slot=slot)
            previous=self.slots.copy()
            if slot is None:
                del self.merit[self.active]
            else:
                if previous[slot] is not None:
                    del self.merit[previous[slot]]
                self.slots[slot]=self.active
            assert returned["slots"]==self.slots
            assert returned["last"]==self.coefficients[self.active]
            kept={k:self.coefficients[k] for k in self.slots if k is not None}
            assert returned["vectors"]==kept
            self.coefficients=kept
            self.events.append({"clock":clock,"slot":slot,"merit":self.merit.copy(),"risk":values,
                                "prior":previous,"slots":self.slots.copy(),"kept_hash":stamp(kept)})
        self.released[str(self.epoch)]=panel
        self.learner.publish()
        self.active=None

    def step(self, clock):
        card=self.world["tasks"][clock]
        epoch,offset=divmod(clock,PERIOD)
        if offset==0:
            self.cost=0
        received=self.pending.pop(clock,None)
        if received is not None:
            self.learner.observe(clock-DELAY,received)
            self.cost+=1
        if offset==0:
            # Arrivals at a phase boundary are charged to the new phase.
            arrived=int(received is not None)
            self.start(epoch,card)
            self.cost=arrived
        option,ticket=self.buy(clock) if offset in CLOCK else (None,None)
        answer,route=self.prediction(card)
        correct=independent_answer(card,self.truth)
        matched=answer if card["date"]<0 else self.learner.predict(example(card))
        self.learner.store(clock,example(card) if card["date"]>=0 else None,answer)
        self.pending[clock+DELAY]=(answer==correct)^(clock in self.faults)
        level=self.panel(epoch)
        if level>=TARGET and self.milestones[epoch] is None:
            self.milestones[epoch]=[clock,self.cost]
        self.rows.append([clock,answer,correct,received,option,ticket,level,route,matched])
        if offset==PERIOD-1:
            self.release(clock,level)

    def checkpoint(self):
        assert self.active is None and self.physical
        return {"epoch":self.epoch,"agent":self.learner.save(),
                "sealed_receipts":list(map(list,sorted(self.pending.items()))),
                "milestones":self.milestones.copy(),"slots":self.slots.copy(),
                "readout":self.coefficients.copy(),"merit":self.merit.copy(),
                "released":self.released.copy(),"cost":self.cost}

    def restore(self, s):
        assert self.physical and self.active is None
        self.epoch=s["epoch"]
        self.learner.restore(s["agent"])
        self.pending=dict(s["sealed_receipts"])
        self.milestones=s["milestones"].copy()
        self.slots=s["slots"].copy()
        self.coefficients=s["readout"].copy()
        self.merit=s["merit"].copy()
        self.released=s["released"].copy()
        self.cost=s["cost"]
        assert self.checkpoint()==s


def physical_half(seed,arm,world,truth,faults,recipe,invoke,part,previous=None):
    run=Driver(seed,arm,world,truth,faults,recipe,invoke)
    middle=part==0
    state_name=f"{seed}-{arm}-{PART if middle else STEPS}"
    if middle:
        assert run.call("reset",arm=arm) is True
    else:
        s=previous["state"]
        run.restore(s)
        restored=run.call("restore",name=f"{seed}-{arm}-{PART}",arm=arm,slots=run.slots)
        assert restored==run.coefficients
    for t in range(part*PART,(part+1)*PART):
        run.step(t)
    state=run.checkpoint()
    weights=run.call("save",name=state_name)
    ledger={"seed":seed,"arm":arm,"part":part,"events":run.events,"rows":run.rows,
            "state":state,"snapshot":weights,"rpcs":run.rpcs,"peak":run.peak}
    if not middle:
        all_scopes=[scope(world["tasks"][e*PERIOD]) for e in range(PHASES)]
        zero=run.call("erase",scopes=all_scopes)
        assert all(zero[name]==np.zeros((2,2,7)).tolist() for name in all_scopes)
        ledger["end"]=[run.panel(e,closed=True) for e in range(PHASES)]
        ledger["erasure"]=[sum(private_answer(q,zero[all_scopes[e]])==independent_answer(q,truth)
                                for q in world["panel"][e]) for e in range(PHASES)]
        assert all(t>=STEPS for t in run.pending)
        for due,passed in sorted(run.pending.items()):
            run.learner.observe(due-DELAY,passed)
        assert run.learner.stats["ordinary"]==STEPS
    return ledger


def numerical_run(seed,arm,world,truth,faults,cfg):
    run=Driver(seed,arm,world,truth,faults,cfg,None)
    for t in range(STEPS):
        run.step(t)
    return {"rows":run.rows,"milestones":run.milestones,"released":run.released}


def worker(args):
    for path in args.deny:
        try:
            path.read_bytes()
        except PermissionError:
            continue
        raise RuntimeError("sealed evaluator path accessible")
    state=RoutedLearner(args.model)
    count=sum(p.numel() for layer in state.net.layers.values()
              for lora in (layer.fast,layer.slow) for p in lora.parameters())
    send(stdout,{"base":state.net.base_ref.to_dict(),"parameters":count,"denied":len(args.deny)})
    for line in stdin:
        frame=loads(line)
        if not frame:
            return
        cmd=frame["cmd"]
        if cmd=="reset":
            assert frame["arm"] in ARMS
            state.reset(frame["arm"])
            output=True
        elif cmd=="start":
            output=state.start(frame["scope"])
        elif cmd=="learn":
            output=state.learn(frame["evidence"],frame["proxy"])
        elif cmd=="release":
            output=state.release(frame["slot"])
        elif cmd=="erase":
            output=state.check_erasure(frame["scopes"])
        else:
            name=frame["name"]
            assert name.isascii() and all(c.isalnum() or c=="-" for c in name)
            path=args.snapshots/name
            if cmd=="save":
                output=state.files(path)
            else:
                assert cmd=="restore"
                output=state.load_checkpoint(path,frame["arm"],frame["slots"])
        send(stdout,{"value":output,"bill":state.bill,"peak":state.torch.cuda.max_memory_allocated()})


@contextmanager
def isolated(args,part,lock):
    scratch=args.root/f"device-{part}"
    scratch.mkdir()
    states=args.root/"snapshots"
    protected=[args.root/p for p in ("draw.json","method.json")]
    roots=[args.source,args.model.parent.parent,*args.site,*(Path(s) for s in
            ("/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom"))]
    assert all(not any(p.is_relative_to(root) for root in (*roots,scratch,states)) for p in protected)
    cmd=["unshare","--user","--map-root-user","--pid","--net","--mount-proc","--fork",str(args.launcher),
         *(f"r:{p}" for p in roots),f"w:{scratch}",f"{'r' if part==2 else 'w'}:{states}",
         "w:/dev/dxg","w:/dev/null","--","/usr/bin/python3","-S","-B","-m",
         "scripts.run_autonomy_composed_scoped_ordinal","worker","--model",str(args.model),"--snapshots",str(states)]
    for secret in protected:
        cmd.extend(("--deny",str(secret)))
    env={"PATH":"/usr/bin:/bin","HOME":str(scratch),"TMPDIR":str(scratch),"PYTHONUNBUFFERED":"1",
         "PYTHONPATH":pathsep.join(map(str,(args.source/"src",args.source,*args.site))),
         "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8",
         "LD_LIBRARY_PATH":"/usr/lib/wsl/lib","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
         "HF_HOME":str(scratch/"hf"),"TORCHINDUCTOR_CACHE_DIR":str(scratch/"torchinductor")}
    with (args.root/f"worker-{part}.log").open("x") as log,Popen(
      cmd,cwd=args.source,env=env,stdin=PIPE,stdout=PIPE,stderr=log,text=True,
    ) as proc:
        try:
            info=receive(proc.stdout)
            assert info=={"base":lock["base"],"parameters":lock["parameters"],"denied":len(protected)}
            def call(request):
                send(proc.stdin,request)
                return receive(proc.stdout)
            yield proc.pid,info,call
            send(proc.stdin,{})
            assert proc.wait(timeout=30)==0
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def capture(args):
    cfg,draw=protocol(args.root)
    (args.root/"snapshots").mkdir()
    start=monotonic()
    devices=[]
    for part in (0,1):
        with isolated(args,part,cfg) as (pid,info,rpc):
            devices.append({"pid":pid,"info":info})
            for seed in draw["seeds"]:
                w,truth,faults=world_for(seed,draw)
                for arm in ARMS:
                    previous=load_gzip(args.root/f"run-{seed}-{arm}-0.json.gz") if part else None
                    row=physical_half(seed,arm,w,truth,faults,cfg,rpc,part,previous)
                    save_gzip(args.root/f"run-{seed}-{arm}-{part}.json.gz",row)
                print("Physical half",part,"history",seed,flush=True)
    finalizations={}
    with isolated(args,2,cfg) as (pid,info,rpc):
        devices.append({"pid":pid,"info":info})
        for seed in draw["seeds"]:
            finalizations[str(seed)]={}
            for arm in ARMS:
                last=load_gzip(args.root/f"run-{seed}-{arm}-1.json.gz")["state"]
                answer=rpc({"cmd":"restore","name":f"{seed}-{arm}-{STEPS}","arm":arm,"slots":last["slots"]})
                assert answer["value"]==last["readout"]
                finalizations[str(seed)][arm]=answer
            print("Final private snapshot restored",seed,flush=True)
    durable(args.root/"devices.json",{"workers":devices,"cold":finalizations,"seconds":round(monotonic()-start,6)})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","capture","worker"))
    for field in ("root","previous","physical","model","source","launcher","snapshots"):
        p.add_argument("--"+field,type=lambda s:Path(s).resolve())
    for field in ("site","deny"):
        p.add_argument("--"+field,action="append",default=[],type=lambda s:Path(s).resolve())
    a=p.parse_args()
    if a.command=="prepare":
        prepare(a.root,a.previous,a.physical)
    elif a.command=="capture":
        capture(a)
    else:
        worker(a)
