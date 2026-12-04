"""Fit acquisition thresholds on development histories and freeze a fresh draw."""

from argparse import ArgumentParser
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_acquisition import independent_panels
from scripts.autonomy_composed_posterior import (
    ARMS, CAP, CLOCK, EPOCHS, HEAD_CAP, PARTICLES, PERIOD, STEPS, TARGET, run_history,
)
from scripts.autonomy_composed_rank import make_world
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha

DEV = tuple(range(8285401,8285410))
PRICE = ((0.,0.),(.008,.018),(.012,.035),(.018,.055),(.028,.070),(.048,.100))
RANGE = (3_666_000_000,3_700_000_000)
N = 18
FILES = (
    "docs/autonomy-composed-posterior.md",
    "scripts/autonomy_composed_posterior.py",
    "scripts/run_autonomy_composed_posterior.py",
    "scripts/verify_autonomy_composed_posterior.py",
    "scripts/autonomy_composed_acquisition.py",
    "scripts/autonomy_composed_rank.py",
    "scripts/autonomy_hidden_table_live.py",
    "scripts/run_autonomy_composed_rank.py",
    "scripts/verify_autonomy_composed_acquisition.py",
)


def bill(result):
    epochs=result["attainment"]
    return [result["scores"]["first"],sum(x is not None for x in epochs),
            sum(x[1] if x is not None else PERIOD+2 for x in epochs),
            result["cost"].get("paid",0)]


def development():
    scores=[[0,0,0,0] for _ in PRICE]
    for i,seed in enumerate(DEV):
        world, truth=make_world(seed,"legal-posterior-threshold-v1",16*(i%3))
        panels=independent_panels(world,truth)
        for j,p in enumerate(PRICE):
            scores[j]=[a+b for a,b in zip(scores[j],bill(run_history(seed,world,truth,"value",p,panels)),strict=True)]
        print("Integrated legal-evidence development history",seed,flush=True)
    highest=max(row[0] for row in scores)
    valid=[j for j,row in enumerate(scores) if row[0]>=highest-5]
    selected=min(valid,key=lambda j:(scores[j][2],scores[j][3],-scores[j][0],j))
    return {"seeds":list(DEV),"results":scores,"grid":[list(v) for v in PRICE],
            "chosen":selected,"price":list(PRICE[selected])}


def prepare(root):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    root.mkdir()
    config=development()
    store(root/"fit.json",config)
    print("Bayesian gate set",config["chosen"],config["results"],flush=True)
    seeds=SystemRandom().sample(range(*RANGE),N)
    method={"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "files":{f:sha(Path(f)) for f in FILES},"protocol":"legal-composed-posterior-v1",
            "arms":list(ARMS),"cycles":EPOCHS,"tasks":STEPS,"particles":PARTICLES,
            "target":TARGET,"caps":[CAP,HEAD_CAP],"clocks":list(CLOCK),
            "seeds":seeds,"errors":{str(i):16*(j%3) for j,i in enumerate(seeds)},
            "dev":list(DEV),"price":config["price"],"bootstrap":38175941}
    store(root/"method.json",method)
    store(root/"draw.json",{"nonce":token_hex(20)})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{f:sha(root/f) for f in ("method.json","fit.json","draw.json")})


def frozen(root):
    for f,d in read(root/"input.json").items():
        assert sha(root/f)==d
    method=read(root/"method.json")
    for f,d in method["files"].items():
        assert sha(Path(f))==d
    return method,read(root/"fit.json"),read(root/"draw.json")["nonce"]


def execute(root):
    method,_,secret=frozen(root)
    folder=root/"runs"
    folder.mkdir(exist_ok=True)
    now=monotonic()
    for seed in method["seeds"]:
        space=folder/f"{seed}.json"
        if space.is_file():
            continue
        world, truth=make_world(seed,secret,method["errors"][str(seed)])
        panels=independent_panels(world,truth)
        result={arm:run_history(seed,world,truth,arm,tuple(method["price"]),panels) for arm in ARMS}
        temp=space.with_suffix(".json.next")
        store(temp,{"seed":seed,"protocol":"legal-composed-posterior-v1","arms":result})
        temp.replace(space)
        print("Posterior history committed",seed,[result[a]["scores"]["first"] for a in ARMS],flush=True)
    print("Posterior development completed",round(monotonic()-now,3),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","execute"))
    p.add_argument("root",type=Path)
    r=p.parse_args()
    (prepare if r.mode=="prepare" else execute)(r.root)
