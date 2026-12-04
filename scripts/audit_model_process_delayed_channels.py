"""Audit information channels and whether immediate signs persist over learning."""

from argparse import ArgumentParser
from copy import deepcopy
from math import fsum
from pathlib import Path

from scripts.analyze_model_process_cycle_study import paired
from scripts.model_process_cycle_workload import TASKS, file_hash, put
from scripts.model_process_delayed_utility import ANCHORS, FEATURES, HORIZONS, predict
from scripts.verify_model_process_cycle_study import read
from scripts.verify_model_process_delayed_utility import estimate


OPTIONS = ("history_and_phase","rotated_targets")
HORIZON=str(HORIZONS[-1])


def reduced(payload):
    return {**payload,"inputs":[0.]*4+payload["inputs"][4:]}


def fit_masks(development, protocol):
    plan=read(protocol)
    assert plan["masks"]==list(OPTIONS)
    initial=read(development)
    models={}
    for name in OPTIONS:
        changed=deepcopy(initial)
        for entry in changed["histories"]:
            cases=entry["rows"]
            if name=="history_and_phase":
                for row in cases:
                    row["features"]=reduced(row["features"])
            else:
                shifted=[row["effects"][HORIZON] for row in cases]
                assert len(shifted)==6
                for idx,row in enumerate(cases):
                    row["effects"][HORIZON]=shifted[(idx+3)%len(shifted)]
        fitted=estimate(changed,development)
        if name=="history_and_phase":
            assert fitted["features"]==list(FEATURES)
            assert fitted["weight"][:4]==[0.]*4
        models[name]=fitted
    return {"protocol":file_hash(protocol),"development":file_hash(development),"fits":models}


def sign(value):
    return (value>0)-(value<0)


def relation(rows, begin, finish):
    return {"same":sum(a==b for a,b in zip(begin,finish,strict=True) if a and b),
            "opposite":sum(a!=b for a,b in zip(begin,finish,strict=True) if a and b),
            "ties":sum(not a or not b for a,b in zip(begin,finish,strict=True)),
            "total":len(rows)}


def horizons(result):
    rows=[row for history in result["histories"] for row in history["rows"]]
    directional = [sign(row["effects"][HORIZON]) for row in rows]
    early=[sign(row["effects"]["1"]) for row in rows]
    first=[sign(row["arms"]["retain"]["panel"]["0"]["all"]["nll"]-
                row["arms"]["submit"]["panel"]["0"]["all"]["nll"])
           for row in rows]
    return {"one_cycle_vs_twelve":relation(rows,early,directional),
            "immediate_nll_vs_twelve":relation(rows,first,directional),
            "aggregate_arm_difference":{h:sum(row["effects"][h] for row in rows) for h in ("1","4",HORIZON)}}


def audit(development, qualification, masks, protocol, primary):
    fitted=read(masks)
    assert fitted["protocol"]==file_hash(protocol) and fitted["development"]==file_hash(development)
    held=read(qualification)
    main=read(primary)
    assert held["method"]==main["method"] and len(held["histories"])==3
    details={}
    for branch,recipe in fitted["fits"].items():
        totals={}
        errors=[]
        for history in held["histories"]:
            seed=str(history["seed"])
            guesses=[predict(reduced(item["features"]) if branch=="history_and_phase"
                             else item["features"],recipe) for item in history["rows"]]
            by_case=list(zip(guesses,history["rows"],strict=True))
            earned=sum(row["arms"]["submit" if p>0 else "retain"]["correct"][HORIZON] for p,row in by_case)
            errors.extend((p-row["effects"][HORIZON])**2 for p,row in by_case)
            totals[seed]={"correct":earned,"submitted":sum(x>0 for x in guesses),"value_predictions":guesses}
        n=len(ANCHORS)*TASKS*HORIZONS[-1]
        contrast=paired([x["correct"] for x in totals.values()],
                        [main["history"][seed]["delayed"]["correct"][HORIZON] for seed in totals],n)
        details[branch]={"correct":sum(row["correct"] for row in totals.values()),
                         "mse":round(fsum(errors)/len(errors),12),
                         "against_full":contrast,"by_seed":totals,
                         "submitted":sum(row["submitted"] for row in totals.values())}
    oracle=main["totals"]["oracle"]["correct"][HORIZON]
    return {"protocol":file_hash(protocol),"masks":file_hash(masks),
            "development":horizons(read(development)),"qualification":horizons(held),
            "ablation":details,
            "oracle_gain_correct_vs_always":oracle-main["totals"]["always"]["correct"][HORIZON]}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fit","audit"))
    parser.add_argument("--development",required=True,type=Path)
    parser.add_argument("--qualification",type=Path)
    parser.add_argument("--protocol",required=True,type=Path)
    parser.add_argument("--primary",type=Path)
    parser.add_argument("--masks",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    a=parser.parse_args()
    result=(fit_masks(a.development,a.protocol) if a.phase=="fit" else
            audit(a.development,a.qualification,a.masks,a.protocol,a.primary))
    put(a.output,result)
