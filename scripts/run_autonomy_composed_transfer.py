"""Lock cross-scope transfer and run independent real-readout learning histories."""

from argparse import ArgumentParser
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic
import os

from scripts.autonomy_composed_acquisition import PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_rank import make_world, stamp
from scripts.autonomy_composed_transfer import CANDIDATE, MODES, TransferStream
from scripts.run_autonomy_composed_calibrated import track
from scripts.run_autonomy_composed_posterior_qwen import BATCH, QWEN2, calls, capture, committed
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


RANGE=(3_780_000_000,3_819_000_000)
N=6
PARENT="a4e60ea2f88e9bdf46eb0f5c492aa6de115544c346be6ba12dffb08b9f5cd07b"
GRID=(
    ((.005,.008),0.),((.005,.008),.3),((.005,.008),1.25),((.005,.008),3.),
    ((.003,.006),.3),((.008,.012),.3),((.008,.012),1.25),((.014,.018),1.25),
)
FILES=(
    "docs/autonomy-composed-transfer.md",
    "scripts/autonomy_composed_transfer.py",
    "scripts/run_autonomy_composed_transfer.py",
    "scripts/autonomy_composed_calibrated.py",
    "scripts/autonomy_composed_posterior.py",
    "scripts/autonomy_composed_acquisition.py",
    "scripts/autonomy_composed_rank.py",
    "scripts/autonomy_hidden_table_live.py",
    "scripts/run_autonomy_composed_calibrated.py",
    "scripts/run_autonomy_composed_posterior_qwen.py",
    "scripts/probe_factorial_bottleneck.py",
    "scripts/autonomy_holdout_boundary.c",
)


def fit(parent):
    m,nonce=committed(parent)
    assert sha(parent/"independent-audit.json")==PARENT
    points=[[0,0,0,0] for _ in GRID]
    for seed in m["seeds"]:
        w,h=make_world(seed,nonce,m["errors"][str(seed)])
        readout=calls(parent,seed,PART)|calls(parent,seed,STEPS)
        for j,(price,bonus) in enumerate(GRID):
            run=TransferStream(seed,CANDIDATE,w,h,price,bonus,readout)
            track(run,STEPS)
            r=run.finish()
            gain=[r["scores"]["first"],sum(t is not None for t in r["attainment"]),
                  sum(t[1] if t is not None else PERIOD+2 for t in r["attainment"]),r["cost"].get("paid",0)]
            points[j]=[a+b for a,b in zip(points[j],gain,strict=True)]
        print("Measured cross-scope development profile",seed,flush=True)
    top=max(p[0] for p in points)
    support=[j for j,p in enumerate(points) if p[0]>=top-5]
    selected=min(support,key=lambda j:(points[j][2],points[j][3],-points[j][0],j))
    price,bonus=GRID[selected]
    return {"history":m["seeds"],"grid":[[list(p),b] for p,b in GRID],"table":points,"choice":selected,
            "price":list(price),"bonus":bonus,"parent":PARENT,"parent_method":sha(parent/"method.json")}


def prepare(root,parent):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    root.mkdir()
    config=fit(parent)
    store(root/"fit.json",config)
    print("Locked transfer policy",config["choice"],config["price"],config["bonus"],flush=True)
    seeds=SystemRandom().sample(range(*RANGE),N)
    method={"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "files":{f:sha(Path(f)) for f in FILES},
            "protocol":"cross-scope-mixture-v1","arms":list(MODES),"seeds":seeds,
            "development":config["history"],"errors":{str(s):16*(i%3) for i,s in enumerate(seeds)},
            "revision":QWEN2,"cycles":20,"tasks":STEPS,"max_batch":BATCH,
            "price":config["price"],"bonus":config["bonus"],"bootstrap":3517351}
    store(root/"method.json",method)
    store(root/"draw.json",{"nonce":token_hex(20)})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{f:sha(root/f) for f in ("method.json","draw.json","fit.json")})


def half(root,seed,world,truth,method,stop):
    captured=calls(root,seed,PART)
    if stop==STEPS:
        captured|=calls(root,seed,STEPS)
        start=read(root/f"{seed}-first.json")["arms"]
    results={}
    for arm in MODES:
        bonus=method["bonus"] if arm in ("mix-active","mix-active-paid") else 0.
        engine=TransferStream(seed,arm,world,truth,tuple(method["price"]),bonus,captured)
        if stop==STEPS:
            checkpoint=start[arm]["checkpoint"]
            engine.restore(checkpoint)
            assert engine.snapshot()==checkpoint
        track(engine,stop)
        if stop==PART:
            results[arm]={"checkpoint":engine.snapshot(),"records":engine.records,"queries":engine.query_log,
                          "calibration":engine.calibration_log}
        else:
            results[arm]=engine.finish()|{"restored":stamp(checkpoint)}
    return results


def execute(root,stop):
    method,nonce=committed(root)
    start=monotonic()
    key="first" if stop==PART else "last"
    for seed in method["seeds"]:
        path=root/f"{seed}-{key}.json"
        if path.exists():
            continue
        world,truth=make_world(seed,nonce,method["errors"][str(seed)])
        report=half(root,seed,world,truth,method,stop)
        temp=path.with_suffix(".next")
        store(temp,{"pid":os.getpid(),"arms":report})
        temp.replace(path)
        print("Cross-scope half committed",seed,stop,flush=True)
    print("Cross-scope half finished",stop,round(monotonic()-start,3),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","capture","execute"))
    for name in ("root","parent","source","model","launcher"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--site",type=Path,action="append",default=[])
    p.add_argument("--stop",type=int,choices=(PART,STEPS))
    x=p.parse_args()
    if x.mode=="prepare":
        prepare(x.root,x.parent)
    elif x.mode=="capture":
        capture(x)
    else:
        execute(x.root,x.stop)
