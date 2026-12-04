"""Measure early versus learned reserved writes in the actual CUDA parameter bank."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_output_factors import CAPACITY, PUBLIC_CACHE, WIDTH
from scripts.autonomy_composed_rank import EPOCHS
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS, WEIGHT_COUNT
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_reserved_consolidation import Allocation
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_physical_late_receipts import PhysicalDriver, check_physical, record_numeric
from scripts.run_autonomy_physical_projection_init import device
from scripts.run_autonomy_reserved_consolidation import CONTROLS
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "physical-reserved-write-development-v1"
ARMS = ("early", "learned-reserve")
COUNT = 6
RANGE = (3_994_000_000, 3_995_000_000)
DOC = "docs/autonomy-physical-reserved-write.md"


class Driver(Allocation, PhysicalDriver):
    def __init__(self, seed, mode, world, truth, errors, cfg, call):
        super().__init__(seed, "old-hold", world, truth, errors, cfg, call)
        self.setup_allocation(mode, cfg["model"])


def prepare(root, parent, physical):
    tracked = check_output(["git", "ls-files", "-z", "scripts", "src", DOC]).decode().split("\0")[:-1]
    assert DOC in tracked and not check_output(["git", "status", "--porcelain", "--", "scripts", "src", DOC])
    program = read(parent/"audit.json")
    assert program["input"] == sha(parent/"input.json")
    fit = read(parent/"fit.json")
    assert fit["input"] == read(parent/"method.json")["parent"]
    config = {"name": NAME, "git": check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "files": {p:sha(Path(p)) for p in tracked}, "parent": sha(parent/"input.json"),
              "program_audit": sha(parent/"audit.json"), "fit": sha(parent/"fit.json"),
              "base": read(physical/"method.json")["base"], "physical_parent": sha(physical/"input.json"),
              "model": fit["model"], "price": read(parent/"method.json")["price"],
              "controls": list(CONTROLS), "physical_arms": list(ARMS),
              "tasks": STEPS, "phases": EPOCHS, "restart": MID, "count": COUNT,
              "width": WIDTH, "capacity": CAPACITY, "basis_cache": PUBLIC_CACHE,
              "parameters": TOTAL_SCALARS, "weights": WEIGHT_COUNT, "bootstrap": 96266413}
    root.mkdir()
    durable(root/"method.json",config)
    seeds = draw_history_keys(RANGE,COUNT)
    durable(root/"draw.json",{"seeds":seeds,"nonce":token_hex(24),
                              "errors":{str(s):16*(i%3) for i,s in enumerate(seeds)}})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{p:sha(root/p) for p in ("method.json","draw.json")})
    print("Frozen Qwen reserved-write ablation",sha(root/"input.json"),flush=True)


def inputs(root):
    sealed = read(root/"input.json")
    assert set(sealed) == {"method.json","draw.json"}
    assert all(sha(root/name)==digest for name,digest in sealed.items())
    cfg,draw = (read(root/x) for x in ("method.json","draw.json"))
    assert cfg["name"]==NAME and cfg["controls"]==list(CONTROLS) and cfg["physical_arms"]==list(ARMS)
    assert (cfg["tasks"],cfg["phases"],cfg["restart"],cfg["count"])==(STEPS,EPOCHS,MID,COUNT)
    assert (cfg["width"],cfg["capacity"],cfg["basis_cache"],cfg["parameters"],cfg["weights"])==(
        WIDTH,CAPACITY,PUBLIC_CACHE,TOTAL_SCALARS,WEIGHT_COUNT)
    assert len(set(draw["seeds"]))==COUNT and all(RANGE[0]<=s<RANGE[1] for s in draw["seeds"])
    assert set(draw["errors"])==set(map(str,draw["seeds"]))
    assert sorted(draw["errors"].values())==[0,0,16,16,32,32]
    return cfg,draw


def part(cfg,draw,seed,arm,half,call,previous=None):
    model=Driver(seed,arm,*binding(draw,seed),cfg,call)
    if previous is None:
        assert half==0 and model.call("reset") is True
    else:
        assert half==1
        model.restore(previous["state"])
        assert model.checkpoint()==previous["state"]
        assert model.call("restore",name=f"{seed}-{arm}-{MID}")==model.slots
        assert model.call("audit")==previous["audit"]
    for t in range(half*MID,(half+1)*MID):
        model.step(t)
    state,audit=model.checkpoint(),model.call("audit")
    check_physical(state,audit)
    weights=model.call("save",name=f"{seed}-{arm}-{(half+1)*MID}")
    return {"seed":seed,"arm":arm,"part":half,"allocations":model.allocations,"state":state,
            "audit":audit,"weights":weights,"rows":model.rows,"actions":model.actions,
            "events":model.events,"rpcs":model.rpcs}


def capture(args):
    cfg,draw=inputs(args.root)
    assert all(sha(Path(p))==sha(args.source/p)==h for p,h in cfg["files"].items())
    (args.root/"weights").mkdir()
    start=monotonic()
    records,workers,cold={},{},{}
    for half in (0,1):
        with device(args,half,cfg) as (identity,call):
            workers[str(half)]=identity
            for seed in draw["seeds"]:
                for arm in ARMS:
                    previous=load_gzip(args.root/f"run-{seed}-{arm}-0.json.gz") if half else None
                    f=args.root/f"run-{seed}-{arm}-{half}.json.gz"
                    save_gzip(f,part(cfg,draw,seed,arm,half,call,previous))
                    records[f.name]=sha(f)
                print("Qwen reserved-write histories paired",half,seed,flush=True)
    with device(args,2,cfg) as (identity,call):
        workers["2"]=identity
        for seed in draw["seeds"]:
            for arm in ARMS:
                name=f"{seed}-{arm}-{STEPS}"
                final=load_gzip(args.root/f"run-{seed}-{arm}-1.json.gz")
                assert call({"op":"restore","name":name})["reply"]==final["state"]["slots"]
                measured=call({"op":"audit"})
                assert measured["reply"]==final["audit"]
                cold[name]=measured
            print("Third process independently read both reserved-write finals",seed,flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for key,digest in pool.map(record_numeric,[args.root]*COUNT,[cfg]*COUNT,[draw]*COUNT,draw["seeds"]):
            records[key]=digest
    durable(args.root/"capture.json",{"records":records,"workers":workers,"cold":cold,
                                     "wall_seconds":round(monotonic()-start,6)})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","capture"))
    p.add_argument("root",type=lambda x:Path(x).resolve())
    for name in ("parent","physical","source","model","launcher"):
        p.add_argument("--"+name,type=lambda x:Path(x).resolve())
    p.add_argument("--site",type=lambda x:Path(x).resolve(),action="append",default=[])
    a=p.parse_args()
    if a.command=="prepare":
        prepare(a.root,a.parent,a.physical)
    else:
        capture(a)
