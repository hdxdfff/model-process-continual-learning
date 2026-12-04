"""Register, run and preserve legal first-certificate comparisons."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random, SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic
import json

from scripts.autonomy_composed_acquisition import CLOCK, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_joint_prior import pack_history, summary_source
from scripts.autonomy_composed_rank import canonical, make_world, stamp
from scripts.autonomy_composed_sign_selection import ARMS, BELIEF, BOTH, ENTROPY, FIXED, RANDOM, REFERENCE, ROUTING, SignStream, eligible
from scripts.run_autonomy_composed_feedback import ARCHIVES
from scripts.run_autonomy_composed_joint_prior import FILES as SHARED_FILES
from scripts.run_autonomy_composed_posterior_qwen import calls, committed, layout
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


FILES = (*SHARED_FILES,"scripts/autonomy_composed_sign_selection.py","scripts/run_autonomy_composed_sign_selection.py",
         "docs/autonomy-composed-sign-selection.md")
PROGRAM_COUNT = 12
COMPARATORS = REFERENCE, ENTROPY, FIXED, RANDOM


def restore_stream(engine, mode, snapshot):
    replacement=SignStream(engine.seed,mode,engine.world,engine.hidden,engine.actor.recipe,engine.readouts)
    restored=json.loads(canonical(snapshot))
    replacement.restore(restored)
    assert replacement.snapshot()==snapshot
    replacement.records=engine.records.copy()
    replacement.selection_log=engine.selection_log.copy()
    replacement.phase_evidence=engine.phase_evidence.copy()
    return replacement


def branch(origin, before, method, mode, option):
    instance=SignStream(origin.seed,mode,origin.world,origin.hidden,method,origin.readouts)
    instance.restore(before)
    assert instance.snapshot()==before
    start=instance.t
    stop=start-CLOCK[0]+PERIOD
    panels=[]
    checkpoint=None
    for time in range(start,stop):
        if time>start:
            instance.begin()
        _, panel,_=instance.move(option if time==start else None)
        panels.append(panel)
        if time==start+3 and mode==BOTH:
            held=instance.snapshot()
            checkpoint=stamp(held)
            instance=restore_stream(instance,mode,held)
    assert len(instance.selection_log)==1
    assert instance.records[0][4]==option and instance.records[0][5] is not None
    return {"records":instance.records,"panel":panels,"attainment":instance.milestones[start//PERIOD],
            "decision":instance.selection_log[0],"evidence":instance.phase_evidence[-1][1],
            "checkpoint":checkpoint,"end":stamp(instance.actor.save())}


def counterfactuals(engine, worlds, method):
    prior=engine.snapshot()
    ticket=engine.t
    assert prior["ready"] and ticket%PERIOD==CLOCK[0]
    shared=prior | {"actor":prior["actor"] | {"lawful":pack_history(worlds)}}
    fixed=[branch(engine,prior,method,REFERENCE,action) for action in range(4)]
    filtered=[branch(engine,shared,method,BOTH,action) for action in range(4)]
    raw=filtered[0]["decision"]
    assert all(c["decision"]==raw for c in filtered)
    assert raw["baseline"]==fixed[0]["decision"]["baseline"]
    choices={
        REFERENCE:raw["baseline"],ENTROPY:max(range(4),key=lambda i:raw["base_entropy"][i]),
        FIXED:(ticket//2)%4,RANDOM:Random(f"sign-matched-first:{engine.seed}:{ticket}").randrange(4),
        ROUTING:raw["selected"],BELIEF:raw["baseline"], BOTH:raw["selected"]}
    return {"clock":ticket,"start":stamp(prior),"readable":stamp(shared["actor"]["lawful"]),
            "plain":fixed,"posterior":filtered,"choices":choices}


def base(seed,world,truth,method,raw):
    engine=SignStream(seed,REFERENCE,world,truth,method,raw)
    cases=[]
    evidence={}
    for t in range(STEPS):
        engine.begin()
        step=t%PERIOD
        if step==CLOCK[0] and eligible(engine.actor.bank,engine.actor.scope):
            cases.append(counterfactuals(engine,evidence,method))
        engine.move()
        if step==PERIOD-1:
            evidence[engine.actor.epoch]=summary_source(engine.actor.scope,engine.actor.samples)
    outcome=engine.finish()
    assert len(cases)==4
    for entry in cases:
        clock=entry["clock"]
        control=entry["plain"][entry["choices"][REFERENCE]]
        assert engine.records[clock:clock-CLOCK[0]+PERIOD]==control["records"]
        assert control["attainment"]==outcome["attainment"][clock//PERIOD]
    return outcome,cases


def closed(seed,name,world,truth,method,raw):
    engine=SignStream(seed,name,world,truth,method,raw)
    marks={}
    for t in range(STEPS):
        engine.begin()
        engine.move()
        live_oscillation = (t%PERIOD==CLOCK[0]+3 and engine.actor.hypotheses is not None)
        if t+1==PART or live_oscillation:
            state=engine.snapshot()
            marks[str(t+1)]=stamp(state)
            engine=restore_stream(engine,name,state)
    result=engine.finish()
    result["restarts"]=marks
    return result


def evaluate(seed,errors,secret,method,raw,source=None):
    world,truth=make_world(seed,secret,errors)
    ref,cases=base(seed,world,truth,method,raw)
    if source is not None:
        observed=[]
        for half in ("first","last"):
            observed.extend(read(source/f"{seed}-{half}.json")["arms"][REFERENCE]["records"])
        assert ref["records"]==observed
    arms={REFERENCE:ref}
    for name in ARMS[1:]:
        arms[name]=closed(seed,name,world,truth,method,raw)
    return {"seed":seed,"error_count":errors,"arms":arms,"cases":cases,
            "layouts":[k for k in range(EPOCHS) if k>0 and k%2==0]}


def prepare(root,archives):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    true={f:sha(Path(f)) for f in FILES}
    spec={tag:{f:sha(path/f) for f in ("main-audit.json","input.json")}
          for tag,path in zip(ARCHIVES,archives,strict=True)}
    previous=committed(archives[-1])[0]
    method={k:previous[k] for k in ("price","rate","margin","fit")}
    seeds=SystemRandom().sample(range(4_281_000_000,4_282_000_000),PROGRAM_COUNT)
    manifest={"files":true,"parents":spec,"commit":check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "protocol":"sign-informative-first-certificate-v1","seeds":seeds,"bootstrap":83146251,
              "faults":{str(s):16*(i%3) for i,s in enumerate(seeds)},"method":method}
    root.mkdir()
    store(root/"design.json",manifest)
    store(root/"draw.json",{"nonce":token_hex(20)})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{f:sha(root/f) for f in ("design.json","draw.json")})
    print("Frozen candidate, controls and new program histories",sha(root/"input.json"),flush=True)


def run(root,archives,cohort,shard):
    for f,h in read(root/"input.json").items():
        assert sha(root/f)==h
    d=read(root/"design.json")
    for f,h in d["files"].items():
        assert sha(Path(f))==h
    if cohort=="program":
        source=None
        seeds=d["seeds"]
        errors=d["faults"]
        method=d["method"]
        secret=read(root/"draw.json")["nonce"]
    else:
        source=archives[ARCHIVES.index(cohort)]
        for f,h in d["parents"][cohort].items():
            assert sha(source/f)==h
        method,secret=committed(source)
        seeds=method["seeds"]
        errors=method["errors"]
    for i,seed in enumerate(seeds):
        if shard is not None and i%3!=shard:
            continue
        start=monotonic()
        errors_here=errors[str(seed)]
        if source is None:
            world,_=make_world(seed,secret,errors_here)
            raw={name:{"logits":[0.]*6} for name in layout(world,0,STEPS)}
        else:
            raw=calls(source,seed,PART)|calls(source,seed,STEPS)
        row=evaluate(seed,errors_here,secret,method,raw,source)
        store(root/f"{cohort}-{seed}.json",row | {"cohort":cohort})
        print(cohort,seed,[row["arms"][name]["scores"]["first"] for name in ARMS],
              "seconds",round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("prepare","run"))
    p.add_argument("root",type=Path)
    p.add_argument("--archive",action="append",type=Path,required=True)
    p.add_argument("--cohort",choices=("program",*ARCHIVES))
    p.add_argument("--shard",type=int,choices=range(3))
    args=p.parse_args()
    if args.mode=="prepare":
        prepare(args.root,args.archive)
    else:
        run(args.root,args.archive,args.cohort,args.shard)
