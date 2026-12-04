"""Fit prospective purchase scores on disjoint histories of receipted causal branches."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np

from scripts.autonomy_composed_causal_refresh import FIXED, PARENT_ARM, predicted, regress, transplant
from scripts.autonomy_composed_finite_prior import FiniteLearner
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_prospective_planner import METRICS, possible, prospects
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, example, independent_answer
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_rank import store
from scripts.run_autonomy_hidden_rank_bank import FullDriver, MID, STEPS, binding, inputs
from scripts.verify_autonomy_composed_scoped_ordinal import verify_replayed_record
from scripts.verify_autonomy_hidden_rank_bank import Replay
from scripts.verify_autonomy_verified_value_replay import read, sha


RIDGES=(4.,16.,64.)
MARGINS=(.10,.25,.50,.75)
COST_WEIGHT=.25
FEATURES=("ref_cost","ref_accuracy",*("normal_"+x for x in METRICS),*("discrete_"+x for x in METRICS),
          *("delta_"+m for m in ("current","immediate","queued","continuation")))


def matrix(actor, finite, cards, public, clock):
    lane,mix = finite.view()
    normal,c0 = prospects(actor,cards,public,clock)
    structured,c1 = prospects(lane,cards,public,clock)
    rule = first_passage(actor,cards,clock)[1:]
    ref=int(rule[:,-2].argmin())
    features=np.column_stack((rule[:,-2],rule[:,-3],normal,structured,structured[:,:4]-normal[:,:4]))
    return ref,np.round(features,9),[c0,c1,mix]


def collect(root):
    cfg,draw=inputs(root)
    output=[]
    files={}
    for seed in draw["seeds"]:
        world,truth,faults=binding(draw,seed)
        shadow=FiniteLearner(seed,cfg["price"])
        old=None
        for part,start,end in ((0,0,MID),(1,MID,STEPS)):
            path=root/f"run-{seed}-{PARENT_ARM}-{part}.json.gz"
            archive=load_gzip(path)
            files[path.name]=sha(path)
            replay=Replay(archive["rpcs"])
            actual=FullDriver(seed,PARENT_ARM,world,truth,faults,cfg,replay)
            if old is None:
                assert actual.call("reset") is True
            else:
                actual.restore(old["state"])
                assert actual.call("restore",name=f"{seed}-{PARENT_ARM}-{start}")==actual.coefficients
            for clock in range(start,end):
                era,step=divmod(clock,PERIOD)
                card=world["tasks"][clock]
                item=example(card) if card["date"]>=0 else None
                arrived=actual.pending.get(clock)
                if arrived is not None:
                    shadow.observe(clock-DELAY,arrived)
                if step==0:
                    shadow.open(era,card["selectors"])
                if step in CLOCK:
                    source=transplant(actual).learner
                    if arrived is not None:
                        source.observe(clock-DELAY,arrived)
                    offer=world["offer"][str(clock)]
                    cases=[example(q) for q in offer]
                    rule,x,used=matrix(source,shadow,cases,card,clock)
                    lane,_=shadow.view()
                    answers=[independent_answer(q,truth) for q in offer]
                    winners=[int(np.flatnonzero(d[4]==a)[0]) for d,a in zip(cases,answers,strict=True)]
                    base=(possible(source.points,cases)*source.weights()).sum(axis=-1)
                    fused=(possible(lane.points,cases)*lane.weights()).sum(axis=-1)
                    output.append({"seed":seed,"clock":clock,"rule":rule,"features":x.tolist(),"budget":used,
                                   "winning":winners,"probabilities":np.round([base,fused],9).tolist()})
                actual.step(clock)
                row=actual.rows[-1]
                if step in CLOCK:
                    assert output[-1]["clock"]==clock and output[-1]["rule"]==row[4]
                    shadow.certify_raw(example(world["offer"][str(clock)][row[4]]),row[5])
                shadow.store(clock,item,row[1])
                if step==PERIOD-1:
                    shadow.publish()
            state=actual.checkpoint()
            tensors=actual.call("save",name=f"{seed}-{PARENT_ARM}-{end}")
            assert actual.call("audit",erase=False)==actual.coefficients
            assert all(not np.count_nonzero(v) for v in actual.call("audit",erase=True).values())
            panels=[actual.panel(e,closed=True) for e in range(end//PERIOD)]
            replay.consumed()
            measured={"seed":seed,"arm":PARENT_ARM,"part":part,"rows":actual.rows,"events":actual.events,"rpcs":actual.rpcs,
                      "state":state,"weights":tensors,"panel":panels,"peak":actual.peak}
            verify_replayed_record(measured,archive)
            old=archive
        print("Audited prior and both legal purchase clocks",seed,flush=True)
    return {"parent":sha(root/"input.json"),"files":files,"features":list(FEATURES),"rows":output}


def calibration(visits):
    out={}
    for slot in CLOCK:
        rows=[r for r in visits["rows"] if r["clock"]%PERIOD==slot]
        y=np.vstack([r["winning"] for r in rows]).reshape(-1)
        probability=np.transpose(np.asarray([r["probabilities"] for r in rows]),(1,0,2,3)).reshape(2,-1,6)
        truth=np.eye(6)[y]
        credited=(probability*truth).sum(axis=-1)
        out[str(slot)]={"predictions":len(y),"top1":(probability.argmax(axis=-1)==y).sum(axis=-1).tolist(),
                        "log_loss":np.round((-np.log(np.maximum(.005,credited))).mean(axis=-1),8).tolist(),
                        "brier":np.round(((probability-truth)**2).sum(axis=2).mean(axis=-1),8).tolist()}
    return out


def join(visits,causal):
    assert visits["parent"]==causal["parent"]
    left={(r["seed"],r["clock"]):r for r in visits["rows"]}
    right={(r["seed"],r["clock"]):r for r in causal["rows"]}
    assert left.keys()==right.keys()
    rows=[]
    for index,view in left.items():
        case=right[index]
        rule=case["rule"]
        assert view["rule"]==rule
        scores=np.asarray([d["first"] for d in case["labels"]])
        cost=np.asarray([d["cost"] for d in case["labels"]])
        features=np.asarray(view["features"])
        rows.append((index,rule,features-features[rule],scores-scores[rule],cost[rule]-cost))
    return rows


def fit(visits,causal):
    data=join(visits,causal)
    stages={}
    for offset in CLOCK:
        batch=[r for r in data if r[0][1]%PERIOD==offset]
        ids=np.asarray([a[0][0] for a in batch])
        reference=np.asarray([a[1] for a in batch])
        x=np.stack([a[2] for a in batch])
        first=np.stack([a[3] for a in batch])
        saving=np.stack([a[4] for a in batch])
        utility=first+COST_WEIGHT*saving
        sample=np.arange(len(ids))
        judges=[]
        for ridge in RIDGES:
            out=np.empty(x.shape[:2])
            for seed in np.unique(ids):
                held=ids==seed
                learned=regress(x[~held].reshape(-1,x.shape[-1]),utility[~held].reshape(-1),ridge)
                out[held]=predicted(learned,x[held])
            out=np.round(out-out[sample,reference,None],8)
            target=out.argmax(axis=1)
            for margin in MARGINS:
                chosen=np.where(out[sample,target]>=margin,target,reference)
                judges.append((float(utility[sample,chosen].sum()),int(first[sample,chosen].sum()),
                               int(saving[sample,chosen].sum()),int((chosen!=reference).sum()),ridge,margin))
        ready,correct,feedback,changed,ridge,margin=max(judges)
        stages[str(offset)]={"ridge":ridge,"margin":margin,"cv_utility":ready,"cv_first":correct,"cv_feedback":feedback,
                             "cv_changes":changed,"folds":len(set(ids.tolist())),"cases":len(ids),
                             "regression":regress(x.reshape(-1,x.shape[-1]),utility.reshape(-1),ridge)}
    return {"parent":visits["parent"],"features":list(FEATURES),"calibration":calibration(visits),"stages":stages,
            "feedback_weight":COST_WEIGHT}


def choose(profile, clock, rule, features):
    shift=profile["stages"][str(clock%PERIOD)]
    estimate=predicted(shift["regression"],features-features[rule])
    estimate=np.round(estimate-estimate[rule],8)
    best=int(estimate.argmax())
    chosen=best if shift["cv_utility"]>0 and estimate[best]>=shift["margin"] else rule
    return chosen,estimate.tolist()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for f in ("parent","causal","views","out"):
        p.add_argument("--"+f,type=Path,required=f!="parent")
    p.add_argument("--replay",action="store_true")
    arg=p.parse_args()
    started=monotonic()
    if arg.parent is not None:
        observed=collect(arg.parent)
        if arg.replay:
            assert observed==read(arg.views)
        else:
            store(arg.views,observed)
    result=fit(read(arg.views),read(arg.causal))
    store(arg.out,result)
    print(result["calibration"],flush=True)
    print({k:{f:v for f,v in p.items() if f!="regression"} for k,p in result["stages"].items()},
          "wall_seconds",round(monotonic()-started,4),flush=True)
