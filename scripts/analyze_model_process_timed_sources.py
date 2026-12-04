"""Measure legal-date response on identical citation options and neighboring projects."""

from argparse import ArgumentParser
from collections import defaultdict
from math import fsum
from pathlib import Path
from random import Random
from statistics import fmean

from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_timed_sources import SYMBOLS
from scripts.run_model_process_timed_sources import CONDITIONS
from scripts.verify_model_process_cycle_study import read
from scripts.verify_model_process_timed_sources import answer


def summarize(items):
    return {"n":len(items),"mean_date_response":round(fmean(x["date_response"] for x in items),8),
            "mean_neighbor_tv":round(fmean(x["neighbor_total_variation"] for x in items),8),
            "correct_pair":sum(x["both_correct"] for x in items),
            "late_citation_correct":sum(x["late_correct"] for x in items),
            "immediate_citation_correct":sum(x["immediate_correct"] for x in items),
            "late_hold_chosen":sum(x["late_hold_chosen"] for x in items),
            "late_hold_required":sum(x["late_hold_required"] for x in items),
            "response_positive":sum(x["date_response"]>0 for x in items)}


def interval(data):
    random=Random(204614)
    n=len(data)
    samples=sorted(fmean(random.choices(data,k=n)) for _ in range(10000))
    return {"mean":round(fmean(data),8),"interval":[round(samples[249],8),round(samples[9749],8)],
            "by_seed":[round(x,8) for x in data]}


def analyze(root, scoring, destination):
    seal={}
    for line in (root/"blind-captures.sha256").read_text().splitlines():
        ref,name=line.split("  ",1)
        assert file_hash(root/name)==ref
        seal[name]=ref
    registry=read(root/"registration.json")
    assert len(seal)==len(registry["cohorts"])
    assert read(scoring)["registered"]==file_hash(root/"registration.json")
    raw=[]
    modules=CONDITIONS[1:]
    for entry in registry["cohorts"]:
        seed=entry["seed"]
        home=root/"cohorts"/str(seed)
        obs,jury=(read(home/name) for name in ("audit-public.json","audit-private.json"))
        outcome=read(root/f"capture-{seed}.json")["results"]
        for row in obs["filings"]:
            case=jury["cases"][row["case"]]
            changed=case["target"]
            ix=case["projects"].index(changed)
            before=row["branches"]["revised"]
            after=row["branches"]["deferred"]
            groups=[[s[j]["source"] for j in (ix,1-ix)] for s in (before,after)]
            assert groups[0][0]["project"]==groups[1][0]["project"]==changed
            for first,second in zip(*groups,strict=True):
                assert first["alphabet"]==second["alphabet"] and first["rows"]==second["rows"]
            first_target, first_neighbor=groups[0]
            second_target, second_neighbor=groups[1]
            new, _=answer(case,"revised",first_target)
            late, _=answer(case,"deferred",second_target)
            assert new is not None and new["id"]==case["amendment"]
            new_idx=1+first_target["rows"].index(new["id"])
            old_idx=0 if late is None else 1+second_target["rows"].index(late["id"])
            assert new_idx!=old_idx
            for condition in modules:
                tape=outcome[condition]["records"]
                now,then=[tape[q["id"]] for q in (first_target,second_target)]
                before_prob,after_prob=[tape[q["id"]]["p"] for q in (first_neighbor,second_neighbor)]
                a,b=now["action"]==SYMBOLS[new_idx],then["action"]==SYMBOLS[old_idx]
                raw.append({
                    "seed":seed,"case":row["case"],"format":row["style"],"condition":condition,
                    "date_response":round(now["p"][new_idx]-then["p"][new_idx],8),
                    "neighbor_total_variation":round(.5*fsum(abs(x-y) for x,y in zip(before_prob,after_prob,strict=True)),8),
                    "immediate_correct":a,"late_correct":b,"both_correct":a and b,
                    "late_hold_required":late is None,"late_hold_chosen":then["action"]=="A",
                })
    views={}
    for condition in modules:
        rows=[row for row in raw if row["condition"]==condition]
        by=defaultdict(list)
        by_format=defaultdict(list)
        for row in rows:
            by[row["seed"]].append(row["date_response"])
            by_format[row["format"]].append(row)
        views[condition]={"all":summarize(rows),"format":{k:summarize(data) for k,data in by_format.items()},
                          "date_effect_interval":interval([fmean(x) for x in by.values()])}
    ce,paired=(views[key]["date_effect_interval"]["by_seed"] for key in ("online-ce","date-contrast"))
    delta=interval([p-c for c,p in zip(ce,paired,strict=True)])
    put(destination,{"stage":read(root/"method.json")["stage"],"registry":file_hash(root/"registration.json"),
                    "views":views,"paired_date_response_change":delta,"trace":raw})
    print(views)
    print("date contrast vs CE",delta)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("scoring",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    analyze(a.root,a.scoring,a.output)
