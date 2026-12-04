"""Compare own and swapped confidence on the same prompts in true sibling paths."""

from argparse import ArgumentParser
from math import fsum
from pathlib import Path

from scripts.analyze_model_process_cycle_study import paired
from scripts.model_process_cycle_workload import TASKS,file_hash,put
from scripts.verify_model_process_cycle_study import chosen,read,validate_dataset


GROUPS=("stream","held","retention","transfer")


def measurements(left,right,truth):
    rows=[]
    for a,b,target in zip(left,right,truth,strict=True):
        first=chosen(a)==target
        second=chosen(b)==target
        x,y=max(a),max(b)
        pooled=(x+y)/2
        rows.append({
            "own":((x-first)**2+(y-second)**2)/2,
            "swap":((y-first)**2+(x-second)**2)/2,
            "shared":((pooled-first)**2+(pooled-second)**2)/2,
            "different_correctness":first!=second,
        })
    return rows


def aggregate(rows):
    own=fsum(row["own"] for row in rows)/len(rows)
    swap=fsum(row["swap"] for row in rows)/len(rows)
    shared=fsum(row["shared"] for row in rows)/len(rows)
    return {"pairs":len(rows),"different_correctness":sum(row["different_correctness"] for row in rows),
            "own_brier":round(own,12),"swapped_brier":round(swap,12),"shared_brier":round(shared,12),
            "swap_minus_own":round(swap-own,12),"shared_minus_own":round(shared-own,12)}


def run(qualification,reference,score,protocol):
    plan=read(protocol)
    assert plan["code"]==file_hash(Path(__file__)) and plan["groups"]==list(GROUPS)
    method=read(qualification/"method.json")
    substantial=read(score)
    assert file_hash(qualification/"method.json")==substantial["method"]
    formal=read(reference/"registration.json")
    assert len(formal["cohorts"])==3
    results={}
    pooled={name:[] for name in GROUPS}
    initial_count=0
    for item in formal["cohorts"]:
        seed=str(item["seed"])
        _,released,_,held=validate_dataset(reference/"cohorts"/seed,item)
        labels=[row["label"] for row in held]
        slices={name:[i for i,row in enumerate(held) if row["lane"]==name] for name in ("retention","transfer")}
        tape=read(qualification/f"fork-novel-{seed}.json")
        assert tape["method"]==substantial["method"] and [r["anchor"] for r in tape["cases"]]==method["anchors"]
        raw={name:[] for name in GROUPS}
        for case in tape["cases"]:
            a,b=(case["trajectories"][name] for name in ("submit","retain"))
            assert a[0]["predictions"]==b[0]["predictions"]
            initial_count+=len(a[0]["predictions"])
            for left,right in zip(a[1:],b[1:],strict=True):
                i=left["cycle"]
                assert i==right["cycle"]
                gold=[row["label"] for row in released[(i-1)*TASKS:i*TASKS]]
                raw["stream"].extend(measurements(left["predictions"],right["predictions"],gold))
            cells=measurements(a[-1]["probes"],b[-1]["probes"],labels)
            raw["held"].extend(cells)
            for name,indices in slices.items():
                raw[name].extend(cells[j] for j in indices)
        results[seed]={name:aggregate(value) for name,value in raw.items()}
        for name in GROUPS:
            pooled[name].extend(raw[name])
    assert initial_count==90
    same_seed={name:paired([r[name]["swapped_brier"] for r in results.values()],
                           [r[name]["own_brier"] for r in results.values()],1)
               for name in GROUPS}
    return {"qualification":file_hash(score),"protocol":file_hash(protocol),
            "same_candidate_initial_control":initial_count,
            "totals":{name:aggregate(value) for name,value in pooled.items()},
            "swap_penalty_times_100":same_seed,"histories":results}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--qualification",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--score",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    put(args.output,run(args.qualification,args.reference,args.score,args.protocol))
