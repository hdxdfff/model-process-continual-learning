"""Run a matched CUDA development ablation for late evidence in private slots."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from os import pathsep
from pathlib import Path
from secrets import token_hex
from subprocess import PIPE, Popen, check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_output_factors import CAPACITY, PUBLIC_CACHE, WIDTH
from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import DELAY, EPOCHS, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import MASS
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS, WEIGHT_COUNT
from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_receipt_model import Driver as ReceiptDriver, closed as numeric_closed
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL, scope
from scripts.run_autonomy_composed_weight_refresh import NUMERIC
from scripts.run_autonomy_hidden_rank_bank import FullDriver, MID, STEPS, ZERO, binding
from scripts.run_autonomy_output_factor_bank import OutputDriver
from scripts.run_autonomy_versioned_receipt_learning import LATE_TEMPER, contract
from scripts.verify_autonomy_verified_value_replay import read, sha


STUDY = "physical-versioned-late-receipts-development-v1"
ARMS = ("old-hold", "old-update")
PRIMARY = ARMS[1]
COUNT = 6
RANGE = (3_985_000_000, 3_986_000_000)
SOURCES = ("scripts/run_autonomy_physical_late_receipts.py",
           "scripts/autonomy_composed_weighted_output_factors.py",
           "scripts/autonomy_composed_output_factors.py",
           "scripts/run_autonomy_composed_receipt_model.py",
           "scripts/run_autonomy_versioned_receipt_learning.py",
           "scripts/autonomy_composed_receipt_model.py", "scripts/autonomy_composed_rank.py",
           "src/model_process/neural.py", "scripts/autonomy_holdout_boundary.c",
           "docs/autonomy-physical-late-receipts.md")


def prepare(root, previous, physical):
    assert not check_output(["git", "status", "--porcelain", "--", *SOURCES], text=True).strip()
    cfg = {"name": STUDY, "source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "files": {p: sha(Path(p)) for p in SOURCES}, "program": sha(previous/"audit.json"),
           "physical_parent": sha(physical/"input.json"), "base": read(physical/"method.json")["base"],
           "price": read(previous/"method.json")["price"], "physical_arms": list(ARMS),
           "controls": [NUMERIC, *NUMERICAL], "tasks": STEPS, "phases": EPOCHS, "capacity": CAPACITY,
           "width": WIDTH, "parameters": TOTAL_SCALARS, "weights": WEIGHT_COUNT, "basis_cache": PUBLIC_CACHE,
           "restart": MID, "bootstrap": 1869982611}
    root.mkdir()
    durable(root/"method.json", cfg)
    seeds = draw_history_keys(RANGE, COUNT)
    durable(root/"draw.json", {"seeds": seeds, "nonce": token_hex(24),
                               "errors": {str(s): 16*(i % 3) for i,s in enumerate(seeds)}})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json", {p: sha(root/p) for p in ("method.json","draw.json")})
    print("Sealed CUDA late-receipt ablation", sha(root/"input.json"), flush=True)


def inputs(root):
    assert all(sha(root/p) == h for p,h in read(root/"input.json").items())
    cfg, draw = (read(root/p) for p in ("method.json","draw.json"))
    assert cfg["name"]==STUDY and (cfg["tasks"],cfg["phases"],cfg["restart"])==(STEPS,EPOCHS,MID)
    assert cfg["physical_arms"]==list(ARMS) and cfg["controls"]==[NUMERIC,*NUMERICAL]
    assert (cfg["capacity"],cfg["width"],cfg["parameters"],cfg["weights"])==(CAPACITY,WIDTH,TOTAL_SCALARS,WEIGHT_COUNT)
    assert len(set(draw["seeds"]))==COUNT and sorted(draw["errors"].values())==[0,0,16,16,32,32]
    assert all(sha(Path(p))==h for p,h in cfg["files"].items())
    return cfg, draw


def fields(item):
    return {"fields": item[3].tolist(), "codes": item[4].tolist(), "offsets": item[-1].tolist()}


class PhysicalDriver(ReceiptDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, call):
        super().__init__(seed, NUMERIC, world, truth, faults, cfg)
        self.arm = arm
        self.physical = True
        self.invoke = call
        self.active_mass = MASS.copy()
        self.mass_hashes = {}

    def call(self, command, **request):
        result = FullDriver.call(self, command, **request)
        if command == "commit":
            assert result["mass"] == self.active_mass.tolist()
            self.mass_hashes[self.active] = stamp(result["mass"])
        return result

    def train(self, clock, evidence, points, **detail):
        FullDriver.train(self, clock, evidence, points, **detail)
        self.active_mass = MASS.copy()

    def step(self, clock):
        actual = self.pending.get(clock)
        if actual is not None:
            item, answer = self.learner.pending[clock-DELAY]
            if item is not None:
                key = contract(item)
                active = key == self.active and self.certificates
                if active or key in self.mass_hashes:
                    error = float(self.learner.rates @ self.learner.prior)
                    value = self.call("observe", scope=key, **fields(item), answer=answer, bit=actual,
                                      error=error, power=1. if active else LATE_TEMPER,
                                      enable=bool(active or self.arm==PRIMARY))
                    if active:
                        self.active_mass = np.asarray(value["mass"])
                    else:
                        before = self.mass_hashes[key]
                        after = stamp(value["mass"])
                        if self.arm != PRIMARY or not value["informative"]:
                            assert before == after
                        self.mass_hashes[key] = after
                        self.events.append({"clock": clock, "older": key, "sample": clock-DELAY,
                                            "informative": value["informative"], "before": before, "after": after})
        FullDriver.step(self, clock)

    def prediction(self, card, closed=False):
        assert not closed
        if card["date"] < 0:
            return independent_answer(card,None), "dsl"
        key = scope(card)
        item = example(card)
        if key in self.mass_hashes or key == self.active and self.certificates:
            return self.call("vote", scope=key, **fields(item)), "parameters"
        return self.learner.predict(item), "numeric"

    def panel(self, era, closed=False):
        assert not closed
        x, offsets, codes, truth = self.grading[era]
        if self.certificates:
            theta, weight = np.asarray(self.coefficients[self.active]), self.active_mass
        else:
            theta, weight = self.learner.distribution(era)
        return int((score_set(theta,weight,x,offsets,codes) == truth).sum())

    def release(self, clock, panel):
        OutputDriver.release(self, clock, panel)
        self.active_mass = MASS.copy()

    def checkpoint(self):
        return OutputDriver.checkpoint(self) | {"mass_hashes":self.mass_hashes.copy(), "physical_arm":self.arm}

    def restore(self, state):
        assert self.arm == state["physical_arm"]
        self.mass_hashes = state["mass_hashes"].copy()
        OutputDriver.restore(self, state)


def check_physical(state, physical):
    assert set(physical) == {"readouts", "erased", "mass"}
    assert set(physical["readouts"]) == set(physical["mass"]) == set(physical["erased"])
    assert physical["erased"] == dict.fromkeys(physical["mass"], ZERO)
    assert {k: stamp(v) for k,v in physical["readouts"].items()} == state["published_hashes"]
    assert {k: stamp(v) for k,v in physical["mass"].items()} == state["mass_hashes"]
    assert all(len(v)==WIDTH and abs(sum(v)-1.)<1e-12 and min(v)>0. for v in physical["mass"].values())


def part(cfg, draw, seed, arm, index, call, previous=None):
    driver = PhysicalDriver(seed, arm, *binding(draw,seed), cfg, call)
    if index == 0:
        assert driver.call("reset") is True
    else:
        driver.restore(previous["state"])
        assert driver.call("restore", name=f"{seed}-{arm}-{MID}") == driver.slots
        restored = driver.call("audit")
        check_physical(previous["state"], restored)
        assert restored == previous["audit"]
    for t in range(index*MID, (index+1)*MID):
        driver.step(t)
    snapshot = driver.checkpoint()
    state = driver.call("audit")
    check_physical(snapshot,state)
    weights = driver.call("save",name=f"{seed}-{arm}-{(index+1)*MID}")
    return {"seed":seed,"arm":arm,"part":index,"state":snapshot,"audit":state,"weights":weights,
            "rows":driver.rows,"actions":driver.actions,"events":driver.events,"rpcs":driver.rpcs}


@contextmanager
def device(args, index, cfg):
    local = args.root/f"worker-{index}"
    local.mkdir()
    weights = args.root/"weights"
    denied = [args.root/p for p in ("method.json","draw.json","input.json")]
    roots = [args.source,args.model.parent.parent,*args.site,*(Path(p) for p in
             ("/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom"))]
    assert all(not any(p.is_relative_to(r) for r in (*roots,local,weights)) for p in denied)
    mode = "r" if index==2 else "w"
    cmd = ["unshare","--user","--map-root-user","--pid","--net","--mount-proc","--fork",str(args.launcher),
           *(f"r:{p}" for p in roots),f"{mode}:{weights}",f"w:{local}","w:/dev/dxg","w:/dev/null","--",
           "/usr/bin/python3","-S","-B","-m","scripts.autonomy_composed_weighted_output_factors",
           "--model",str(args.model),"--checkpoints",str(weights)]
    for path in denied:
        cmd.extend(("--deny",str(path)))
    env = {"PATH":"/usr/bin:/bin","HOME":str(local),"TMPDIR":str(local),"PYTHONUNBUFFERED":"1",
           "PYTHONPATH":pathsep.join(map(str,(args.source/"src",args.source,*args.site))),
           "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8",
           "LD_LIBRARY_PATH":"/usr/lib/wsl/lib","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
           "USER":"model-worker","TORCHINDUCTOR_CACHE_DIR":str(local/"inductor")}
    with (args.root/f"worker-{index}.log").open("x") as log, Popen(
        cmd, cwd=args.source, env=env, stdin=PIPE, stdout=PIPE, stderr=log, text=True,
    ) as proc:
        try:
            identity = receive(proc.stdout)
            assert identity == {"base":cfg["base"],"parameters":TOTAL_SCALARS,"denied":len(denied)}
            def call(packet):
                send(proc.stdin,packet)
                return receive(proc.stdout)
            yield {"pid":proc.pid,"identity":identity},call
            send(proc.stdin,{})
            assert proc.wait(timeout=30)==0
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def record_numeric(root,cfg,draw,seed):
    name = root/f"numeric-{seed}.json.gz"
    save_gzip(name,{a:numeric_closed(cfg,draw,seed,a) for a in cfg["controls"]})
    return name.name,sha(name)


def capture(args):
    cfg,draw = inputs(args.root)
    (args.root/"weights").mkdir()
    start = monotonic()
    processes, records = [], {}
    for half in (0,1):
        with device(args,half,cfg) as (meta,call):
            processes.append(meta)
            for seed in draw["seeds"]:
                for arm in ARMS:
                    before = load_gzip(args.root/f"run-{seed}-{arm}-0.json.gz") if half else None
                    path = args.root/f"run-{seed}-{arm}-{half}.json.gz"
                    save_gzip(path,part(cfg,draw,seed,arm,half,call,before))
                    records[path.name] = sha(path)
                print("CUDA closed history half complete",half,seed,flush=True)
    cold = {}
    with device(args,2,cfg) as (meta,call):
        processes.append(meta)
        for seed in draw["seeds"]:
            for arm in ARMS:
                name = f"{seed}-{arm}-{STEPS}"
                record = load_gzip(args.root/f"run-{seed}-{arm}-1.json.gz")
                assert call({"op":"restore","name":name})["reply"] == record["state"]["slots"]
                actual = call({"op":"audit"})
                assert actual["reply"] == record["audit"]
                cold[name] = actual
            print("Independent CUDA worker restored final weights",seed,flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for key,value in pool.map(record_numeric,[args.root]*COUNT,[cfg]*COUNT,[draw]*COUNT,draw["seeds"]):
            records[key]=value
    durable(args.root/"capture.json",{"records":records,"workers":processes,"cold":cold,
                                     "wall_seconds":round(monotonic()-start,6)})


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","capture"))
    parser.add_argument("root",type=lambda p:Path(p).resolve())
    for name in ("previous","physical","source","model","launcher"):
        parser.add_argument("--"+name,type=lambda p:Path(p).resolve())
    parser.add_argument("--site",type=lambda p:Path(p).resolve(),action="append",default=[])
    a = parser.parse_args()
    if a.command=="prepare":
        prepare(a.root,a.previous,a.physical)
    else:
        capture(a)
