"""Freeze legal-only calibration and collect fresh physical Qwen histories."""

from argparse import ArgumentParser
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic
import os

from scripts.autonomy_composed_acquisition import PERIOD, STEPS
from scripts.autonomy_composed_calibrated import ARMS, PART, ReadoutStream
from scripts.autonomy_composed_rank import make_world, stamp
from scripts.run_autonomy_composed_posterior_qwen import (
    BATCH, QWEN2, calls, capture, committed,
)
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


RANGE = (3_745_000_000,3_774_000_000)
N = 6
PARENT = "fd5bf9ca03904b18b7613b97cc969f4111c11500a532121304b792994c50afa4"
TUNABLE = ("calibrated-soft","calibrated-pending","zero-pending")
PRICES = ((0.,0.),(.005,.008),(.008,.018),(.012,.018),(.012,.028),(.018,.038))
FILES = (
    "scripts/autonomy_composed_calibrated.py","scripts/run_autonomy_composed_calibrated.py",
    "docs/autonomy-composed-calibrated.md","scripts/autonomy_composed_posterior.py",
    "scripts/autonomy_composed_acquisition.py","scripts/autonomy_composed_rank.py",
    "scripts/autonomy_hidden_table_live.py","scripts/run_autonomy_composed_posterior_qwen.py",
    "scripts/verify_autonomy_composed_posterior_qwen.py","scripts/probe_factorial_bottleneck.py",
    "scripts/autonomy_holdout_boundary.c",
)


def track(stream,stop):
    while stream.t<stop:
        stream.begin()
        stream.move()


def fit(parent):
    base,secret=committed(parent)
    assert sha(parent/"independent-audit.json")==PARENT
    rows={a:[[0,0,0,0] for _ in PRICES] for a in TUNABLE}
    for seed in base["seeds"]:
        world,truth=make_world(seed,secret,base["errors"][str(seed)])
        channel=calls(parent,seed,PART)|calls(parent,seed,STEPS)
        for arm in TUNABLE:
            for j,price in enumerate(PRICES):
                trace=ReadoutStream(seed,arm,world,truth,price,channel)
                track(trace,STEPS)
                r=trace.finish()
                trial=[r["scores"]["first"],sum(v is not None for v in r["attainment"]),
                       sum(v[1] if v is not None else PERIOD+2 for v in r["attainment"]),
                       r["cost"].get("paid",0)]
                rows[arm][j]=[x+y for x,y in zip(rows[arm][j],trial,strict=True)]
        print("Independently trained prices on prior real readouts",seed,flush=True)
    prices={}
    for a in TUNABLE:
        best=max(r[0] for r in rows[a])
        eligible=[k for k,r in enumerate(rows[a]) if r[0]>=best-5]
        chosen=min(eligible,key=lambda k:(rows[a][k][2],rows[a][k][3],-rows[a][k][0],k))
        prices[a]=list(PRICES[chosen])
    return {"previous_method":sha(parent/"method.json"),"previous_audit":PARENT,
            "seeds":base["seeds"],"prices":prices,"results":rows,"inherited":base["price"]}


def prepare(root,parent):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    root.mkdir()
    tuned=fit(parent)
    store(root/"fit.json",tuned)
    print("Locked true-readout developmental thresholds",tuned["prices"],flush=True)
    seeds=SystemRandom().sample(range(*RANGE),N)
    spec={"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
          "files":{f:sha(Path(f)) for f in FILES},"protocol":"release-calibration-v1",
          "seeds":seeds,"errors":{str(s):16*(i%3) for i,s in enumerate(seeds)},
          "revision":QWEN2,"cycles":20,"tasks":STEPS,"max_batch":BATCH,"arms":list(ARMS),
          "bootstrap":56841949,"dev":tuned["seeds"],
          "prices":{a:tuned["prices"].get(a,tuned["inherited"]) for a in ARMS}}
    store(root/"method.json",spec)
    store(root/"draw.json",{"nonce":token_hex(20)})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{name:sha(root/name) for name in ("method.json","draw.json","fit.json")})


def segment(root,seed,world,truth,method,stop):
    if stop==STEPS:
        from_log=read(root/f"{seed}-first.json")
        readings=calls(root,seed,PART)|calls(root,seed,STEPS)
    else:
        readings=calls(root,seed,PART)
    result={}
    for arm in ARMS:
        stream=ReadoutStream(seed,arm,world,truth,tuple(method["prices"][arm]),readings)
        if stop==STEPS:
            previous=from_log["arms"][arm]["checkpoint"]
            stream.restore(previous)
            assert stream.snapshot()==previous
        track(stream,stop)
        if stop==PART:
            result[arm]={"checkpoint":stream.snapshot(),"records":stream.records,
                         "queries":stream.query_log,"calibration":stream.calibration_log}
        else:
            assert len(stream.records)==PART
            result[arm]=stream.finish()|{"restored":stamp(previous)}
    return result


def execute(root,stop):
    method,nonce=committed(root)
    started=monotonic()
    for seed in method["seeds"]:
        world,hidden=make_world(seed,nonce,method["errors"][str(seed)])
        label="first" if stop==PART else "last"
        out=root/f"{seed}-{label}.json"
        if out.is_file():
            continue
        report=segment(root,seed,world,hidden,method,stop)
        tmp=out.with_suffix(".next")
        store(tmp,{"pid":os.getpid(),"arms":report})
        tmp.replace(out)
        print("Calibrated policy process committed",seed,stop,flush=True)
    print("Calibrated policy segment complete",stop,round(monotonic()-started,3),flush=True)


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
