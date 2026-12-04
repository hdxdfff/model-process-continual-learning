"""Prospective compact output-factor learning and purchased evidence allocation."""

from argparse import ArgumentParser
from contextlib import contextmanager
from os import pathsep
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import PIPE, Popen, check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_causal_certificates import ballots, choose, fit
from scripts.autonomy_composed_output_factors import CAPACITY, PARAMETERS, PUBLIC_CACHE
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import EPOCHS, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import FIXED, WINDOWS, support
from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL, scope
from scripts.run_autonomy_hidden_rank_bank import FullDriver, MID, STEPS, ZERO, answer_with_support, binding
from scripts.verify_autonomy_verified_value_replay import read, sha


STUDY = "compact-output-bank-and-legal-purchase-v1"
ARMS = ("output-fixed","output-random","output-rule","output-compact-rule","output-learned")
PRIMARY = ARMS[-1]
COUNT = 6
SEEDS = (3_979_000_000,3_980_000_000)
SOURCES = (
    "scripts/run_autonomy_output_factor_bank.py","scripts/autonomy_composed_output_factors.py",
    "scripts/autonomy_composed_causal_certificates.py","scripts/autonomy_composed_causal_refresh.py",
    "scripts/autonomy_composed_hidden_bank.py","scripts/run_autonomy_hidden_rank_bank.py",
    "scripts/autonomy_composed_rank.py","src/model_process/neural.py",
    "scripts/autonomy_holdout_boundary.c","docs/autonomy-output-factor-bank.md",
)


def prepare(root, prior, profile):
    assert not check_output(["git","status","--porcelain","--",*SOURCES],text=True).strip()
    receipt_fit = read(profile/"certificate-fit.json")
    trials = read(profile/"certificate-branches.json")
    assert receipt_fit==fit(trials) and receipt_fit["source"]==sha(prior/"input.json")
    parent = read(prior/"method.json")
    root.mkdir()
    durable(root/"fit.json", receipt_fit)
    cfg = {"name":STUDY,"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
           "files":{path:sha(Path(path)) for path in SOURCES},"base":parent["base"],"price":parent["price"],
           "old_flow":sha(prior/"input.json"),"certificate_branches":sha(profile/"certificate-branches.json"),
           "timing_branches":sha(profile/"branches.json"),"refresh":list(FIXED),"target":TARGET,
           "parameters":PARAMETERS,"capacity":CAPACITY,"public_cache":PUBLIC_CACHE,
           "arms":[*ARMS,*NUMERICAL],"tasks":STEPS,"periods":EPOCHS,"resume":MID,"bootstrap":748976313}
    durable(root/"method.json",cfg)
    seeds = draw_history_keys(SEEDS,COUNT)
    durable(root/"draw.json",{"seeds":seeds,"errors":{str(k):16*(i%3) for i,k in enumerate(seeds)},"nonce":token_hex(24)})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{name:sha(root/name) for name in ("method.json","draw.json","fit.json")})
    print("Frozen compact factor protocol",sha(root/"input.json"),flush=True)


def inputs(root):
    assert all(sha(root/name)==digest for name,digest in read(root/"input.json").items())
    cfg,draw,fit = (read(root/f) for f in ("method.json","draw.json","fit.json"))
    assert (cfg["name"],cfg["parameters"],cfg["capacity"],cfg["public_cache"])==(STUDY,PARAMETERS,CAPACITY,PUBLIC_CACHE)
    assert (cfg["tasks"],cfg["periods"],cfg["resume"])==(STEPS,EPOCHS,MID)
    assert cfg["arms"]==[*ARMS,*NUMERICAL] and cfg["refresh"]==list(FIXED)
    assert all(sha(Path(path))==digest for path,digest in cfg["files"].items())
    assert len(set(draw["seeds"]))==COUNT and sorted(draw["errors"].values())==[0,0,16,16,32,32]
    return cfg | {"purchase":fit},draw


class OutputDriver(FullDriver):
    def __init__(self, seed, arm, world, truth, faults, method, invoke):
        super().__init__(seed,arm,world,truth,faults,method,invoke)
        assert arm in ARMS
        self.physical = True
        self.slots = [None]*CAPACITY
        self.published_hashes = {}

    def checkpoint(self):
        data = super().checkpoint()
        assert data["readout"]=={}
        return data | {"published_hashes":self.published_hashes.copy()}

    def restore(self, state):
        self.published_hashes = state["published_hashes"].copy()
        super().restore(state)

    def buy(self, clock):
        cards = self.world["offer"][str(clock)]
        menu = [example(card) for card in cards]
        info = {}
        if self.arm==ARMS[0]:
            index = clock//2 % len(cards)
        elif self.arm==ARMS[1]:
            index = Random(f"compact-output-certificate:{self.seed}:{clock}").randrange(len(cards))
        elif self.arm==ARMS[2]:
            index = int(first_passage(self.learner,menu,clock)[1:,-2].argmin())
        else:
            rule,features = ballots(self.learner,menu,self.world["tasks"][clock],clock)
            if self.arm==PRIMARY:
                index,values = choose(self.recipe["purchase"],clock,rule,features)
            else:
                values = np.round(features[:,4]+.25*features[:,5],9).tolist()
                index = rule if values[rule]==max(values) else int(np.argmax(values))
            info = {"rule":rule,"scores":values,"public_features":stamp(features.tolist())}
        card = cards[index]
        label = independent_answer(card,self.truth)
        self.learner.certify_raw(menu[index],label)
        self.certificates += 1
        self.cost += 1
        self.train(clock,"certificate",support(self.learner),paid=index,card=stamp(card),verdict=label,**info)
        return index,label

    def prediction(self, card, closed=False):
        assert not closed
        if card["date"]<0:
            return independent_answer(card,None),"dsl"
        key = scope(card)
        if key in self.slots:
            vector = self.call("recall",scope=key)
            assert stamp(vector)==self.published_hashes[key]
            return answer_with_support(card,vector),"parameters"
        if key == self.active and self.certificates:
            return answer_with_support(card,self.coefficients[key]),"parameters"
        return self.learner.predict(example(card)),"numeric"

    def release(self, clock, panel):
        assert self.write_windows==set(range(len(WINDOWS)))
        slot = self.epoch % CAPACITY
        key = self.active
        result = self.call("commit",slot=slot)
        assert result["evicted"] == self.slots[slot]
        self.slots[slot] = key
        assert result["slots"] == self.slots and result["support"]==self.coefficients.pop(key)
        self.published_hashes[key] = stamp(result["support"])
        if result["evicted"] is not None:
            del self.published_hashes[result["evicted"]]
        self.events.append({"clock":clock,"scope":key,"slot":slot,"evicted":result["evicted"],
                            "published_sha":self.published_hashes[key]})
        self.released[str(self.epoch)] = panel
        self.learner.publish()
        self.active = None


def check_audit(groups, state):
    active = set(k for k in state["slots"] if k is not None)
    assert set(groups["readouts"])==set(groups["erased"])==set(state["published_hashes"])==active
    assert {k:stamp(v) for k,v in groups["readouts"].items()}==state["published_hashes"]
    assert groups["erased"]==dict.fromkeys(active,ZERO)


def part(cfg, draw, seed, arm, run_part, call, prior=None):
    driver = OutputDriver(seed,arm,*binding(draw,seed),cfg,call)
    start,end=(0,MID) if run_part==0 else (MID,STEPS)
    if prior is None:
        assert driver.call("reset") is True
    else:
        driver.restore(prior["state"])
        assert driver.call("restore",name=f"{seed}-{arm}-{start}")==driver.slots
        restored = driver.call("audit")
        check_audit(restored,prior["state"])
    for clock in range(start,end):
        driver.step(clock)
    state = driver.checkpoint()
    files = driver.call("save",name=f"{seed}-{arm}-{end}")
    return {"seed":seed,"arm":arm,"part":run_part,"state":state,"weights":files,"rows":driver.rows,
            "events":driver.events,"rpcs":driver.rpcs,"peak":driver.peak}


@contextmanager
def device(args, index, cfg):
    weights = args.root/"weights"
    local = args.root/f"worker-{index}"
    local.mkdir()
    withheld = [args.root/f for f in ("draw.json","method.json","fit.json")]
    roots = [args.source,args.model.parent.parent,*args.site,*(Path(p) for p in
             ("/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom"))]
    assert all(not any(p.is_relative_to(r) for r in (*roots,local,weights)) for p in withheld)
    cmd = ["unshare","--user","--map-root-user","--pid","--net","--mount-proc","--fork",str(args.launcher),
           *(f"r:{p}" for p in roots),f"{'r' if index==2 else 'w'}:{weights}",
           "w:/dev/dxg","w:/dev/null","--","/usr/bin/python3","-S","-B","-m",
           "scripts.autonomy_composed_output_factors","--model",str(args.model),"--checkpoints",str(weights)]
    for p in withheld:
        cmd += ["--deny",str(p)]
    env = {"PATH":"/usr/bin:/bin","HOME":str(local),"TMPDIR":str(local),"PYTHONUNBUFFERED":"1",
           "PYTHONPATH":pathsep.join(map(str,(args.source/"src",args.source,*args.site))),
           "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8",
           "LD_LIBRARY_PATH":"/usr/lib/wsl/lib","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
    with (args.root/f"worker-{index}.log").open("x") as log, Popen(
        cmd,cwd=args.source,env=env,stdin=PIPE,stdout=PIPE,stderr=log,text=True,
    ) as proc:
        try:
            meta = receive(proc.stdout)
            assert meta=={"base":cfg["base"],"parameters":PARAMETERS,"denied":len(withheld)}
            def call(packet):
                send(proc.stdin,packet)
                return receive(proc.stdout)
            yield {"pid":proc.pid,"info":meta},call
            send(proc.stdin,{})
            assert proc.wait(timeout=30)==0
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def capture(args):
    method,draw = inputs(args.root)
    (args.root/"weights").mkdir()
    live = []
    start = monotonic()
    for stage in (0,1):
        with device(args,stage,method) as (meta, call):
            live.append(meta)
            for seed in draw["seeds"]:
                for arm in ARMS:
                    pre = load_gzip(args.root/f"run-{seed}-{arm}-0.json.gz") if stage else None
                    record = part(method,draw,seed,arm,stage,call,pre)
                    save_gzip(args.root/f"run-{seed}-{arm}-{stage}.json.gz",record)
                print("Completed prospective half",stage,seed,flush=True)
    cold = {}
    with device(args,2,method) as (meta, call):
        live.append(meta)
        for seed in draw["seeds"]:
            cold[str(seed)] = {}
            for arm in ARMS:
                final = load_gzip(args.root/f"run-{seed}-{arm}-1.json.gz")
                restored = call({"op":"restore","name":f"{seed}-{arm}-{STEPS}"})
                assert restored["reply"]==final["state"]["slots"]
                audited = call({"op":"audit"})
                check_audit(audited["reply"],final["state"])
                cold[str(seed)][arm] = audited
            print("Third process checked all twenty retained versions",seed,flush=True)
    durable(args.root/"devices.json",{"processes":live,"cold":cold,"seconds":round(monotonic()-start,6)})


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","capture"))
    parser.add_argument("root",type=lambda p:Path(p).resolve())
    for name in ("prior","profile","model","source","launcher"):
        parser.add_argument("--"+name,type=lambda p:Path(p).resolve())
    parser.add_argument("--site",action="append",default=[],type=lambda p:Path(p).resolve())
    args=parser.parse_args()
    if args.command=="prepare":
        prepare(args.root,args.prior,args.profile)
    else:
        capture(args)
