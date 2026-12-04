"""Fit and freeze a transition-aware first decision, then run fresh physical histories."""

from argparse import ArgumentParser
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic
import os

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_coupled import MODES as COUPLED, features as previous_features
from scripts.autonomy_composed_feasible import MODES as EXACT, certified_value
from scripts.autonomy_composed_passage import POLICIES, PREVIOUS, attributes
from scripts.autonomy_composed_preview import CANDIDATE, MODES, PreviewStream, preview, score, transition_key
from scripts.autonomy_composed_rank import example, make_world, stamp
from scripts.diagnose_autonomy_composed_feasible import scheduled
from scripts.run_autonomy_composed_calibrated import track
from scripts.run_autonomy_composed_coupled import ARCHIVES, ARMS as OLD_ARMS, FILES as OLD_FILES, PRICE, fit_group, targets
from scripts.run_autonomy_composed_coupled import stream as previous
from scripts.run_autonomy_composed_passage import fork_period
from scripts.run_autonomy_composed_posterior_qwen import BATCH, QWEN2, calls, capture, committed
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


RANGE = (4_272_100_000,4_272_900_000)
HISTORIES = 6
PARENT_AUDIT = "68e508f188bc029ea7060b18441cc29398de1816ff65e7a497f2f22009c01851"
FITS = (CANDIDATE,"conditioned-learned","descriptor-refit")
RATES = (0.,.10,.25,.50)
MARGINS = (0.,.20,.50)
ARMS = (*OLD_ARMS,*MODES)
FILES = (*OLD_FILES,"scripts/autonomy_composed_preview.py","scripts/run_autonomy_composed_preview.py",
         "docs/autonomy-composed-preview.md")


def stream(seed,arm,w,h,m,raw):
    return PreviewStream(seed,arm,w,h,m,raw) if arm in MODES else previous(seed,arm,w,h,m,raw)


def descriptors(engine):
    t = engine.t
    raw = [example(x) for x in engine.world["offer"][str(t)]]
    law = certified_value(engine.actor,raw,t,0.)
    base = previous_features(engine.actor,raw,t,law)
    return raw,base


def observations(root,archive,cohort,known):
    m,seal = committed(archive)
    for seed in m["seeds"]:
        original = known[seed]
        assert original["cohort"] == cohort
        w,h = make_world(seed,seal,m["errors"][str(seed)])
        raw = calls(archive,seed,PART)|calls(archive,seed,STEPS)
        baseline = {"price":PRICE,"target_weight":0.}
        engine = stream(seed,"exact-fixed",w,h,baseline,raw)
        old = {c["clock"]:c for c in original["cases"]}
        captured = []
        for t in range(STEPS):
            engine.begin()
            if t in old:
                case = old[t]
                assert stamp(engine.snapshot()) == case["prefix"]
                menu,base = descriptors(engine)
                assert base.tolist() == case["initial"]
                live,_,ops = preview(engine.actor,menu,True)
                conditional,_,_ = preview(engine.actor,menu,False)
                rows = {}
                outcome = []
                for r in case["rolls"]:
                    # The continuation is the strongest previously measured
                    # attainment rule, facing its actual observed second menu.
                    slot = min(range(4),key=lambda i:r["second"][i+1][11])
                    tail = r["results"][slot+1]
                    outcome.append(tail | {"correct":tail["correct"]+r["correct_before_second"]})
                rows["descriptor-refit"] = base[1:].tolist()
                rows[CANDIDATE] = np.column_stack((base[1:],live)).tolist()
                rows["conditioned-learned"] = np.column_stack((base[1:],conditional)).tolist()
                captured.append({"clock":t,"prefix":case["prefix"],"features":rows,"outcomes":outcome,
                                 "transition_work":ops})
            engine.move()
        assert len(captured)==8
        print("Recreated old same-state transition features",cohort,seed,flush=True)
        yield {"seed":seed,"cohort":cohort,"cases":captured}


def fit(rows,arm):
    data = [k for r in rows for k in r["cases"]]
    return fit_group([k["features"][arm] for k in data],[[targets(v) for v in k["outcomes"]] for k in data])


def evaluate(rows,arm,models,rate,margin):
    chosen = []
    for story in rows:
        cfg = {"preview_recipe":{arm:{"terms":models[story["cohort"]],"rate":rate,"margin":margin}}}
        for case in story["cases"]:
            table = np.asarray(case["features"][arm])
            best = int(score(table,cfg,arm).argmax())
            chosen.append(case["outcomes"][best])
    return {"correct":sum(x["correct"] for x in chosen),"penalty":sum(-targets(x)[1] for x in chosen),
            "attained":sum(x["attained"] is not None for x in chosen)}


def refit(data):
    models = {}
    for a in FITS:
        training = {g:fit([r for r in data if r["cohort"]!=g],a) for g in ARCHIVES}
        arranged = []
        for w in RATES:
            for margin in MARGINS:
                arranged.append({"rate":w,"margin":margin,"assessment":evaluate(data,a,training,w,margin)})
        acc=max(q["assessment"]["correct"] for q in arranged)
        keep=[v for v in arranged if v["assessment"]["correct"]>=acc-len(data)]
        selected=min(keep,key=lambda q:(q["assessment"]["penalty"],-q["assessment"]["attained"],
                                        -q["assessment"]["correct"],q["margin"],q["rate"]))
        models[a]=selected|{"terms":fit(data,a),"alternatives":arranged}
    return models


def collect(root,past):
    cases=read(root/"development.json")
    found={v["seed"]:v for v in cases}
    assert len(found)==len(cases)==18
    return [r for cohort,archive in zip(ARCHIVES,past,strict=True)
            for r in observations(root,archive,cohort,found)]


def prepare(root,parent,past):
    assert len(past)==3 and sha(parent/"main-audit.json")==PARENT_AUDIT
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    m0,_=committed(parent)
    dataset=collect(parent,past)
    fit=refit(dataset)
    root.mkdir()
    store(root/"development.json",dataset)
    store(root/"fit.json",fit)
    seeds=SystemRandom().sample(range(*RANGE),HISTORIES)
    assert not set(seeds).intersection(r["seed"] for r in dataset)
    method = {k:m0[k] for k in ("price","target_weight","rank_recipe","fit","rate","margin","coupled_recipe")}
    method |= {"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
               "protocol":"actual-virtual-updates-v1","files":{x:sha(Path(x)) for x in FILES},
               "arms":list(ARMS),"seeds":seeds,"revision":QWEN2,"tasks":STEPS,"cycles":EPOCHS,
               "max_batch":BATCH,"bootstrap":4538191,"errors":{str(s):16*(i%3) for i,s in enumerate(seeds)},
               "preview_recipe":fit,"parent_audit":PARENT_AUDIT,"parent_development":sha(parent/"development.json"),
               "development_seeds":[r["seed"] for r in dataset]}
    store(root/"method.json",method)
    store(root/"draw.json",{"nonce":token_hex(20)})
    (root/"draw.json").chmod(0o600)
    store(root/"input.json",{s:sha(root/s) for s in ("method.json","draw.json","development.json","fit.json")})
    print("Frozen update-aware choices", {a:{k:q[k] for k in ("rate","margin","assessment")} for a,q in fit.items()},
          flush=True)


def half(root,seed,w,h,m,stop):
    raw=calls(root,seed,PART)
    if stop==STEPS:
        raw|=calls(root,seed,STEPS)
        before=read(root/f"{seed}-first.json")["arms"]
    rows={}
    for arm in ARMS:
        a=stream(seed,arm,w,h,m,raw)
        if stop==STEPS:
            checkpoint=before[arm]["checkpoint"]
            a.restore(checkpoint)
            assert a.snapshot()==checkpoint
        began=monotonic()
        track(a,stop)
        elapsed=round(monotonic()-began,6)
        if stop==PART:
            s={"checkpoint":a.snapshot(),"records":a.records,"queries":a.query_log,"calibration":a.calibration_log}
            if arm in (*EXACT,*POLICIES,*PREVIOUS,*COUPLED,*MODES):
                s["exact_forecasts"]=a.exact_forecasts
            if arm in POLICIES:
                s["passage"]=a.first_passage
            if arm in COUPLED:
                s["coupled"]=a.coupled
            if arm in MODES:
                s["previews"]=a.previews
        else:
            s=a.finish()|{"restored":stamp(checkpoint)}
        rows[arm]=s|{"policy_seconds":elapsed}
    return rows


def execute(root,stop):
    m,secret=committed(root)
    suffix="first" if stop==PART else "last"
    for seed in m["seeds"]:
        target=root/f"{seed}-{suffix}.json"
        if target.exists():
            continue
        w,h=make_world(seed,secret,m["errors"][str(seed)])
        tmp=target.with_suffix(".next")
        store(tmp,{"pid":os.getpid(),"arms":half(root,seed,w,h,m,stop)})
        tmp.replace(target)
        print("Completed preview physical history",seed,stop,flush=True)


def paired_cases(seed,w,h,method,raw):
    baseline=stream(seed,"exact-fixed",w,h,method,raw)
    chosen=scheduled(seed,"first-actual-update-new")
    table=[]
    for t in range(STEPS):
        baseline.begin()
        if t%PERIOD==CLOCK[0] and t//PERIOD in chosen:
            prefix=baseline.snapshot()
            menu,base=descriptors(baseline)
            live,worlds,ops=preview(baseline.actor,menu,True)
            stat,control,_=preview(baseline.actor,menu,False)
            outcomes=[]
            for option in range(4):
                fork=stream(seed,"exact-fixed",w,h,method,raw)
                fork.restore(prefix)
                assert fork.snapshot()==prefix
                first=fork.move(option)[0]
                observed=fork.records[0][5]
                value=next((v for v in worlds[option] if v[0]==observed),None)
                key=transition_key(fork.actor)
                if value is not None:
                    assert value[-1]==key
                end=t-CLOCK[0]+CLOCK[1]
                for _ in range(t+1,end):
                    fork.begin()
                    first+=fork.move()[0]
                fork.begin()
                cards=[example(x) for x in w["offer"][str(end)]]
                model=certified_value(fork.actor,cards,end,0.)
                fields=attributes(fork.actor,cards,end,model)
                orient=int((-fields[1:,11]).argmax())
                s=fork_period(fork,fork.snapshot(),method,orient,detail=True)
                outcomes.append({"correct":first+s["correct"],"attained":s["attained"],"records":fork.records+s["records"],
                                 "actual":[observed,key,value is not None],"second":orient,"second_scores":fields[:,11].tolist()})
            table.append({"clock":t,"prefix":stamp(prefix),"base":base[1:].tolist(),"actual_update":live.tolist(),
                          "conditional":stat.tolist(),"paths":outcomes,"simulated":worlds,"without_update":control,
                          "transition_work":ops})
        baseline.move()
    assert len(table)==8
    return table


def diagnose(root):
    m,seal=committed(root)
    output=[]
    for seed in m["seeds"]:
        w,h=make_world(seed,seal,m["errors"][str(seed)])
        raw=calls(root,seed,PART)|calls(root,seed,STEPS)
        output.append({"seed":seed,"cases":paired_cases(seed,w,h,m,raw)})
        print("Completed matched transition checkpoints",seed,flush=True)
    store(root/"paired.json",output)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","capture","execute","diagnose"))
    for label in ("root","parent","source","model","launcher"):
        p.add_argument("--"+label,type=Path)
    p.add_argument("--past",type=Path,action="append",default=[])
    p.add_argument("--site",type=Path,action="append",default=[])
    p.add_argument("--stop",type=int,choices=(PART,STEPS))
    a=p.parse_args()
    if a.mode=="prepare":
        prepare(a.root,a.parent,a.past)
    elif a.mode=="capture":
        capture(a)
    elif a.mode=="execute":
        execute(a.root,a.stop)
    else:
        diagnose(a.root)
