"""Trace how the registered primary review actually changes paid checks and filings."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.capture_autonomy_v2_authored_filings import EXPERTS, CLOCKS, CHECK_BUDGET
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.verify_autonomy_v2_receipt_factorial import PRIMARY


CONTROLS=("public","frozen","external","external-random","peer")


def load_trace(folder, correctness):
    rows=read(folder/"events.json")
    end=read(folder/"end.json")
    accepted=set(end["accepted"])
    positive={}
    checks=[]
    seen={}
    for i,r in enumerate(rows):
        step=r["operation"]
        action=step["operation"]
        assert step["clock"]==i
        if action["kind"]=="check":
            job=action["id"]
            assert job not in seen and end["checks"][job]["visible"]==i+1
            seen[job]=i
            checks.append(job)
            if not correctness[job]:
                positive[job]=i
    assert len(rows)==CLOCKS and len(checks)==len(end["checks"])<=end["used"]<=CHECK_BUDGET
    return rows,accepted,set(checks),positive


def effects(root):
    score=root/"filings"/"summary.json"
    summary=read(score)
    results={arm:[] for arm in CONTROLS}
    for h in summary["history"]:
        name=h["history"]
        for a in EXPERTS:
            truth={x["job"]:x["correct"] for x in summary["forecasts"] if (x["history"],x["actor"])==(name,a)}
            primary,ok,paid,errors=load_trace(root/"filings"/f"{name}-{a}-{PRIMARY}",truth)
            for arm in CONTROLS:
                trace,other,spent,other_errors=load_trace(root/"filings"/f"{name}-{a}-{arm}",truth)
                changes=[i for i,(l,r) in enumerate(zip(primary,trace,strict=True))
                         if l["operation"]["operation"]!=r["operation"]["operation"]]
                row={"history":name,"author":a,"action_clock_changes":len(changes),
                     "primary_only_paid":len(paid-spent),"control_only_paid":len(spent-paid),
                     "primary_only_caught_wrong_first":len(errors.keys()-other_errors.keys()),
                     "control_only_caught_wrong_first":len(other_errors.keys()-errors.keys()),
                     "primary_only_filed":len(ok-other),"control_only_filed":len(other-ok)}
                if changes:
                    idx=changes[0]
                    left,right=primary[idx],trace[idx]
                    assert left["view"]==right["view"] and left["quality"]!=right["quality"]
                    row["first_difference"]={"clock":idx,"view":left["view"],
                      "primary":left["operation"]["operation"],"control":right["operation"]["operation"]}
                results[arm].append(row)
    totals={}
    for arm,records in results.items():
        counts=Counter()
        for record in records:
            counts.update({k:v for k,v in record.items() if isinstance(v,int)})
        total=sum(summary["delivery"][f"{a}-{PRIMARY}"]["accepted"]-summary["delivery"][f"{a}-{arm}"]["accepted"] for a in EXPERTS)
        assert total==counts["primary_only_filed"]-counts["control_only_filed"]
        totals[arm]=dict(counts)
    return {"summary":digest(score),"totals":totals,"histories":results}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--replay",action="store_true")
    a=parser.parse_args()
    result=effects(a.root)
    out=a.root/"action-effects.json"
    if a.replay:
        assert read(out)==result
    else:
        save(out,result)
    print(result["totals"],flush=True)
