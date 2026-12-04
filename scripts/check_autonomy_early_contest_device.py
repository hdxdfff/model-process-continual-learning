"""Verify actual early contest execution on a predeclared archived Qwen history."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import PRIMARY, REFERENCE
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_early_contest import FILES, arguments, base, binding, hardware, inputs
from scripts.verify_autonomy_early_contest import check_device, grades
from scripts.verify_autonomy_verified_value_replay import read, sha


SEED=4039642281
ARMS=(REFERENCE,PRIMARY)


def prepare(args):
    tags,_=base(args)
    method,_,_=inputs(args.development,args)
    assert method["stage"]=="development"
    old=read(args.archived_draw)
    assert SEED in old["seeds"]
    cfg=args.development/"fit.json"
    verified={"input":sha(args.development/"input.json"),"capture":sha(args.development/"capture.json")}
    assert read(args.development/"fit-verified.json")==verified|{"fit":sha(cfg)}
    draw={"seeds":[SEED],"nonce":old["nonce"],"errors":{str(SEED):old["errors"][str(SEED)]}}
    args.root.mkdir()
    durable(args.root/"draw.json",draw)
    (args.root/"draw.json").chmod(0o600)
    durable(args.root/"fit.json",read(cfg))
    meta=tags|{"seed":SEED,"physical_arms":list(ARMS),"archived_draw":sha(args.archived_draw),
               "files":{k:sha(Path(k)) for k in FILES},"development":verified}
    durable(args.root/"method.json",meta)
    durable(args.root/"input.json",{k:sha(args.root/k) for k in ("method.json","draw.json","fit.json")})


def sealed(args):
    tags,cfg=base(args)
    assert read(args.root/"input.json")=={k:sha(args.root/k) for k in ("method.json","draw.json","fit.json")}
    method,draw=(read(args.root/k) for k in ("method.json","draw.json"))
    assert all(method[k]==v for k,v in tags.items())
    assert method["seed"]==SEED and draw["seeds"]==[SEED]
    assert method["physical_arms"]==list(ARMS) and method["files"]=={k:sha(Path(k)) for k in FILES}
    cfg["contest_fit"]=read(args.root/"fit.json")
    return method,draw,cfg


def run(args):
    method,draw,cfg=sealed(args)
    start=monotonic()
    workers,files=hardware(args,cfg,method,draw)
    durable(args.root/"capture.json",{"input":sha(args.root/"input.json"),"workers":workers,"files":files,
                                      "seconds":round(monotonic()-start,6)})


def verify(args):
    method,draw,cfg=sealed(args)
    capture=read(args.root/"capture.json")
    assert capture["input"]==sha(args.root/"input.json")
    identities=capture["workers"]
    assert len(identities)==len({x["pid"] for x in identities})==3
    expected={"base":method["base"],"parameters":TOTAL_SCALARS,"denied":3}
    assert all(x["identity"]==expected for x in identities)
    world,truth,faults=binding(draw,SEED)
    scores={}
    for arm in ARMS:
        raw,bank,last,counters=check_device(args.root,cfg,draw,SEED,arm,world,
                                            capture["files"],not args.recorded_only)
        scores[arm]=grades(raw,cfg,world,truth,faults,draw,SEED,arm,bank)|{"hardware":counters}
    p=args.root/f"{SEED}-pressure.json.gz"
    assert sha(p)==capture["files"][p.name]
    pressure=pressure_grade(draw,SEED,load_gzip(p),last)
    durable(args.out,{"input":capture["input"],"seed":SEED,"arms":scores,"pressure":pressure})
    print("Verified the archived physical early contest and actual capacity interventions.",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","capture","verify"))
    arguments(p)
    for name in ("source","model","launcher","archived-draw","out"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--site",type=Path,action="append",default=[])
    p.add_argument("--recorded-only",action="store_true")
    args=p.parse_args()
    {"prepare":prepare,"capture":run,"verify":verify}[args.command](args)
