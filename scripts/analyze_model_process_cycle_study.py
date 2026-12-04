"""Aggregate the predeclared paired metrics after blinded scoring has closed."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from json import loads
from math import fsum
from pathlib import Path

from scripts.model_process_cycle_workload import ARMS, LABELS, put


def read(path):
    return loads(path.read_bytes())


def paired(left, right, n):
    delta=[100.*(x-y)/n for x,y in zip(left,right,strict=True)]
    means=sorted(fsum(sample)/len(delta) for sample in product(delta,repeat=len(delta)))
    cut=int(len(means)*.025)
    return {"pp":round(fsum(delta)/len(delta),8),
            "interval":[round(means[cut],8),round(means[-cut-1],8)],
            "by_seed":list(map(lambda x:round(x,8),delta))}


def audit_choices(arms):
    for arm in arms:
        choices=arms[arm].get("candidate_held",[])
        for row in choices:
            yield row


def swap_confidence(left,right,answers):
    cells=[]
    for answer,own,sibling in zip(answers,left,right,strict=True):
        prediction=LABELS[max(range(4),key=own.__getitem__)]
        hit=prediction==answer
        cells.append((max(sibling)-hit)**2-(max(own)-hit)**2)
    return fsum(cells)/len(cells)


def analyze(root, score):
    assert score["held"]
    items=score["results"]
    cycles=str(score["cycles"])
    groups=list(items.values())
    assert all(set(g)==set(ARMS) for g in groups)
    n=groups[0]["process"]["n"]
    totals={}
    for name in ARMS:
        entries=[x[name] for x in groups]
        totals[name]={
            "correct":sum(e["correct"] for e in entries),"questions":sum(e["n"] for e in entries),
            "retention":sum(e["held"][cycles]["retention"]["correct"] for e in entries),
            "transfer":sum(e["held"][cycles]["transfer"]["correct"] for e in entries),
            "costs":dict(sum((Counter(e["cost"]) for e in entries),Counter())),
            "confidence_brier":round(fsum(e["confidence_brier"] for e in entries)/len(entries),10),
        }
    candidate=Counter()
    for group in groups:
        for row in audit_choices({"process":group["process"]}):
            prediction=row["accepted"]
            safe=row["held_nll_delta"]<=0.
            candidate.update({"accept_safe":int(prediction and safe),"accept_harm":int(prediction and not safe),
                              "reject_safe":int(not prediction and safe),"reject_harm":int(not prediction and not safe)})
    own=[]
    for seed in items:
        folder=root/"runs"/seed
        terminal=[read(folder/arm/"audit-capture.json")["predictions"][cycles]["forecasts"]
                  for arm in ("process","online-lora")]
        targets=[x["label"] for x in read(root/"cohorts"/seed/"audit-private.json")["audit"]]
        own.append(.5*(swap_confidence(*terminal,targets)+swap_confidence(*reversed(terminal),targets)))
    comparisons={arm:paired([g["process"]["correct"] for g in groups],[g[arm]["correct"] for g in groups],n)
                 for arm in ARMS if arm!="process"}
    strongest=max((name for name in totals if name!="process"),key=lambda name:totals[name]["correct"])
    return {"study":score["study"],"seeds":list(items),"cycles":int(cycles),"totals":totals,
            "paired":comparisons,"strongest_control":strongest,"candidate_decisions":dict(candidate),
            "sibling_swap_brier_by_seed":[round(x,10) for x in own]}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--score",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    put(a.output,analyze(a.study,read(a.score)))
