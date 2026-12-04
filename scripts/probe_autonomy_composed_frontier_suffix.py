"""Replay unobserved public suffixes from matched second-certificate states."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_acquisition import CLOCK,EPOCHS,PERIOD,STEPS
from scripts.autonomy_composed_passage import PassageStream
from scripts.autonomy_composed_rank import make_world,stamp
from scripts.autonomy_hidden_table_live import table
from scripts.run_autonomy_composed_full_frontier import CODE,REFERENCE,copy_at,readings,trace_segment
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read,sha


SAMPLES=2
FILES=(*CODE,"scripts/probe_autonomy_composed_frontier_suffix.py","docs/autonomy-composed-frontier-suffix.md")


def sample_tasks(w,clock,seed,draw,sample):
    random=Random(f"sealed-six-row-suffix-v1:{draw}:{seed}:{clock}:{sample}")
    end=clock-CLOCK[1]+PERIOD
    tasks=w["tasks"].copy()
    for t in range(clock+1,end):
        card=tasks[t]
        if card["date"]>=0:
            tasks[t]=card|{"table":table(random,card["table"]["schema"])}
    return tasks


def continue_options(origin,worlds,public):
    snapshot=origin.snapshot()
    stop=origin.t-CLOCK[1]+PERIOD
    results=[]
    for tasks in worlds:
        w=public|{"tasks":tasks}
        outcomes=[]
        for option in range(4):
            run=copy_at(origin,snapshot)
            run.world=w
            board=trace_segment(run,stop,option)
            milestone=run.milestones[(stop-1)//PERIOD]
            outcomes.append({"choice":option,"records":run.records,"panels":board,
                             "attainment":milestone})
        results.append(outcomes)
    return results


def reconstruct(seed,errors,parent_seal,new_draw,m,raw,reference):
    w,truth=make_world(seed,parent_seal,errors)
    root=PassageStream(seed,REFERENCE,w,truth,m,raw)
    cases=[]
    for t in range(STEPS):
        root.begin()
        if t%PERIOD==CLOCK[0]:
            started=reference["cases"][t//PERIOD]
            prefix=root.snapshot()
            assert stamp(prefix)==started["root"]
            clock=t-CLOCK[0]+CLOCK[1]
            worlds=[sample_tasks(w,clock,seed,new_draw,x) for x in range(SAMPLES)]
            behavior=[]
            for old in started["routes"]:
                fork=copy_at(root,prefix)
                trace_segment(fork,clock,old["initial"])
                fork.begin()
                assert stamp(fork.snapshot())==old["prefix"]
                assert fork.records==old["before_second"]
                paths=continue_options(fork,worlds,w)
                behavior.append({"initial":old["initial"],"prefix":old["prefix"],
                                 "suffix":paths})
            cases.append({"t":clock,"first":started["rule_first"],"routes":behavior})
        root.move()
    assert len(cases)==EPOCHS and root.records==reference["rule"]["records"]
    return {"seed":seed,"cohort":"fresh-suffix","error_count":errors,"cases":cases}


def prepare(root,source):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    root.mkdir()
    plan=read(source/"plan.json")
    audit=read(source/"frontier-audit.json")
    assert audit["tranches"]["program"]["both-paid"]["new_layout"]["joint_possible"]
    spec={"protocol":"held-second-suffix-v1","source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
          "parent":sha(source/"input.json"),"files":{f:sha(Path(f)) for f in FILES},
          "rows":{f"program-{s}.json":sha(source/f"program-{s}.json") for s in plan["seeds"]},
          "replicates":SAMPLES,"bootstrap":65970751}
    store(root/"plan.json",spec)
    store(root/"draw.json",{"nonce":token_hex(20)})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{f:sha(root/f) for f in ("plan.json","draw.json")})
    print("New untouched public suffixes registered",sha(root/"input.json"),flush=True)


def run(root,source,shard):
    p=read(root/"plan.json")
    assert sha(source/"input.json")==p["parent"]
    for f,h in read(root/"input.json").items():
        assert sha(root/f)==h
    for f,h in p["files"].items():
        assert sha(Path(f))==h
    cfg=read(source/"plan.json")
    seed0=read(source/"draw.json")["nonce"]
    draw=read(root/"draw.json")["nonce"]
    for index,seed in enumerate(cfg["seeds"]):
        if shard is not None and index%3!=shard:
            continue
        key=f"program-{seed}.json"
        assert sha(source/key)==p["rows"][key]
        errors=cfg["faults"][str(seed)]
        start=monotonic()
        raw=readings(seed,errors,seed0,None)
        output=reconstruct(seed,errors,seed0,draw,cfg["method"],raw,read(source/key))
        store(root/key,output)
        print("Matched second states",seed,len(output["cases"])*4,round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("prepare","run"))
    p.add_argument("root",type=Path)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--shard",type=int,choices=range(3))
    a=p.parse_args()
    if a.mode=="prepare":
        prepare(a.root,a.source)
    else:
        run(a.root,a.source,a.shard)
