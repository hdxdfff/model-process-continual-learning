"""Run first and second certificate interventions at every lawful period start."""

from argparse import ArgumentParser
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_acquisition import CLOCK, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART, CertificateCalibration
from scripts.autonomy_composed_passage import PassageLearner, PassageStream
from scripts.autonomy_composed_rank import make_world, stamp
from scripts.run_autonomy_composed_feedback import ARCHIVES
from scripts.run_autonomy_composed_posterior_qwen import calls, committed, layout
from scripts.run_autonomy_composed_rank import store
from scripts.run_autonomy_composed_sign_selection import FILES as PAST_FILES
from scripts.verify_autonomy_verified_value_replay import read, sha


REFERENCE="passage-rule"
FRESH=12
CODE=(*PAST_FILES,"scripts/run_autonomy_composed_full_frontier.py","docs/autonomy-composed-full-frontier.md")
CHOICES=(0,1,2,3)
SECOND=(-1,*CHOICES)


def copy_at(source, saved, learner=None):
    """Reuse public arrays and copy mutable policy and evaluator state."""
    obj=object.__new__(type(source))
    obj.__dict__.update(source.__dict__)
    obj.samples=source.samples.copy()
    obj.offers=source.offers.copy()
    obj.filter=CertificateCalibration()
    obj.actor=learner(source.seed,source.actor.recipe) if learner is not None else PassageLearner(
        source.seed,REFERENCE,source.actor.recipe)
    obj.records=[]
    obj.first_passage=[]
    obj.exact_forecasts=[]
    obj.calibration_log=[]
    obj.query_log=[]
    obj.restore(saved)
    assert obj.snapshot()==saved
    return obj


def trace_segment(engine, stop, force=None):
    panels=[]
    first=True
    while engine.t<stop:
        if not engine.ready:
            engine.begin()
        _,panel,_=engine.move(force if first else None)
        panels.append(panel)
        first=False
    return panels


def suffix_table(fork):
    start=fork.t
    assert start%PERIOD==CLOCK[1] and fork.ready
    saved=fork.snapshot()
    end=start-CLOCK[1]+PERIOD
    rows=[]
    for next_choice in SECOND:
        run=copy_at(fork,saved)
        panels=trace_segment(run,end,next_choice)
        select=run.first_passage[0]
        rows.append({"choice":next_choice,"records":run.records,"panels":panels,
                    "attainment":run.milestones[start//PERIOD],"rule":select[1],
                    "features":select[2],"private_end":stamp(run.actor.save())})
    x=rows[0]["features"]
    assert all(v["features"]==x and v["rule"]==rows[0]["rule"] for v in rows)
    for v in rows:
        del v["features"]
        del v["rule"]
    return x,rows


def interventions(origin):
    t=origin.t
    assert origin.ready and t%PERIOD==CLOCK[0]
    state=origin.snapshot()
    next_clock=t-CLOCK[0]+CLOCK[1]
    routes=[]
    values=None
    best=None
    for action in CHOICES:
        actor=copy_at(origin,state)
        panels=trace_segment(actor,next_clock,action)
        if values is None:
            values=actor.first_passage[0][2]
            best=actor.first_passage[0][1]
        else:
            assert values==actor.first_passage[0][2] and best==actor.first_passage[0][1]
        active=actor.records.copy()
        actor.begin()
        snapshot=actor.snapshot()
        later,branches=suffix_table(actor)
        score_rule=int(min(CHOICES,key=lambda i:later[i+1][-2]))
        routes.append({"initial":action,"before_second":active,"panels":panels,"prefix":stamp(snapshot),
                       "rule_second":score_rule,"second_features":later,"branches":branches})
    return {"clock":t,"root":stamp(state),"rule_first":best,"first_features":values,"routes":routes}


def evaluate(seed,error,nonce,method,raw,source=None,with_branches=True,learner=None):
    world,truth=make_world(seed,nonce,error)
    main=PassageStream(seed,REFERENCE,world,truth,method,raw)
    if learner is not None:
        main.actor=learner(seed,method)
    examples=[]
    restored=None
    for t in range(STEPS):
        main.begin()
        if with_branches and t%PERIOD==CLOCK[0]:
            examples.append(interventions(main))
        main.move()
        if t+1==PART and learner is not None:
            snapshot=main.snapshot()
            replica=copy_at(main,snapshot,learner)
            replica.records=main.records.copy()
            replica.first_passage=main.first_passage.copy()
            replica.exact_forecasts=main.exact_forecasts.copy()
            replica.calibration_log=main.calibration_log.copy()
            replica.query_log=main.query_log.copy()
            restored=stamp(snapshot)
            main=replica
    base=main.finish()
    if source is not None:
        earlier=[]
        for part in ("first","last"):
            earlier.extend(read(source/f"{seed}-{part}.json")["arms"][REFERENCE]["records"])
        assert base["records"]==earlier
    for case in examples:
        t=case["clock"]
        data=case["routes"][case["rule_first"]]
        selected=data["branches"][data["rule_second"]+1]
        records=data["before_second"]+selected["records"]
        assert records==base["records"][t:t-CLOCK[0]+PERIOD]
        assert selected["attainment"]==base["attainment"][t//PERIOD]
    assert len(examples)==(EPOCHS if with_branches else 0)
    return {"seed":seed,"error_count":error,"rule":base,"cases":examples,"cold":restored,
            "layout":[e for e in range(EPOCHS) if e>0 and e%2==0]}


def prepare(root,archives):
    assert not check_output(["git","status","--porcelain","--",*CODE],text=True).strip()
    prior=committed(archives[-1])[0]
    method={k:prior[k] for k in ("price","fit","rate","margin")}
    samples=SystemRandom().sample(range(4_284_000_000,4_285_000_000),FRESH)
    plan={"source": check_output(["git","rev-parse","HEAD"],text=True).strip(),
          "files":{f:sha(Path(f)) for f in CODE},"protocol":"all-period-first-and-second-certificate-frontiers-v1",
          "parents":{label:{f:sha(p/f) for f in ("input.json","main-audit.json")}
                     for label,p in zip(ARCHIVES,archives,strict=True)},
          "method":method,"seeds":samples,"faults":{str(s):16*(i%3) for i,s in enumerate(samples)},
          "bootstrap":7611085,"clocks":list(CLOCK),"first":list(CHOICES),"second":list(SECOND)}
    root.mkdir()
    store(root/"plan.json",plan)
    store(root/"draw.json",{"nonce":token_hex(20)})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{f:sha(root/f) for f in ("plan.json","draw.json")})
    print("Registered every period",sha(root/"input.json"),flush=True)


def inputs(root,archives,label):
    p=read(root/"plan.json")
    if label=="program":
        return p["seeds"],p["faults"],p["method"],read(root/"draw.json")["nonce"],None
    src=archives[ARCHIVES.index(label)]
    for f,d in p["parents"][label].items():
        assert sha(src/f)==d
    m,nonce=committed(src)
    return m["seeds"],m["errors"],m,nonce,src


def readings(seed,error,nonce,source):
    if source is not None:
        return calls(source,seed,PART)|calls(source,seed,STEPS)
    world,_=make_world(seed,nonce,error)
    return {k:{"logits":[0.]*6} for k in layout(world,0,STEPS)}


def execute(root,archives,label,shard):
    for f,d in read(root/"input.json").items():
        assert sha(root/f)==d
    for f,d in read(root/"plan.json")["files"].items():
        assert sha(Path(f))==d
    seeds,errors,m,nonce,source=inputs(root,archives,label)
    for i,s in enumerate(seeds):
        if shard is not None and i%3!=shard:
            continue
        pre=monotonic()
        error=errors[str(s)]
        out=evaluate(s,error,nonce,m,readings(s,error,nonce,source),source)
        store(root/f"{label}-{s}.json",out|{"cohort":label})
        print(label,s,out["rule"]["scores"]["first"],len(out["cases"]),round(monotonic()-pre,3),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("prepare","run"))
    p.add_argument("root",type=Path)
    p.add_argument("--archive",action="append",type=Path,required=True)
    p.add_argument("--cohort",choices=("program",*ARCHIVES))
    p.add_argument("--shard",type=int,choices=range(3))
    a=p.parse_args()
    if a.mode=="prepare":
        prepare(a.root,a.archive)
    else:
        execute(a.root,a.archive,a.cohort,a.shard)
