"""Recompute the matched publication test from its durable ledgers and blind forecasts."""

from argparse import ArgumentParser
from itertools import combinations
from math import fsum, isclose, log
from pathlib import Path

from scripts.analyze_model_process_cycle_study import paired
from scripts.model_process_cycle_workload import LABELS, TASKS, file_hash, put
from scripts.verify_model_process_cycle_study import check_run, read, statistics, validate_dataset


MODES=("all","sentinel","calibrated")


def change(left,right):
    return [log(max(a,1.e-9))-log(max(b,1.e-9)) for a,b in zip(left,right,strict=True)]


def approval(arm,update,due,formula):
    gates=list(update["gates"].values())
    before,after=[row["probabilities"] for row in update["gate"]]
    vectors=[change(a,b) for a,b in zip(before,after,strict=True)]
    witness=[v[LABELS.index(due[k]["label"])] for k,v in zip(gates,vectors,strict=True)]
    trained=LABELS.index(due[update["source"]]["label"])
    features=[witness[0],witness[-1],fsum(x for row in vectors for x in row)/(4*len(gates)),
              fsum(abs(p-q) for a,b in zip(before,after,strict=True) for p,q in zip(a,b,strict=True))/(2*len(gates)),
              fsum(v[trained] for v in vectors)/len(gates),int(len(gates)>1)]
    assert all(isclose(x,y,rel_tol=0.,abs_tol=1.e-12)
               for x,y in zip(features,update["decision"]["features"],strict=True))
    if arm=="all":
        risk=None
    elif arm=="sentinel":
        risk=max(witness)-.03
    else:
        risk=formula["intercept"]+fsum((x-m)/s*w for x,m,s,w in
                       zip(features,formula["mean"],formula["scale"],formula["weight"],strict=True))
    stored=update["decision"]["risk"]
    if risk is None:
        assert stored is None
    else:
        assert isclose(risk,stored,rel_tol=0.,abs_tol=1.e-12)
    accept=risk is None or risk<=0.
    assert update["decision"]["publish"]==accept==update["result"]["accepted"]


def insight(folder,method,entry,query,truth,stream,updates,arm):
    artifact=read(folder/"audit-capture.json")
    assert artifact["seed"]==entry["seed"] and artifact["arm"]==arm
    assert artifact["input"]==entry["objects"]["audit-public"]
    assert artifact["blocked_direct_reads"]==["audit-private.json","evaluator.json"]
    assert artifact["pid"] not in {read(folder/f"session-{x:03d}.json")["pid"] for x in method["boundaries"]}
    label=[x["label"] for x in truth]
    report={}
    all_predictions=artifact["predictions"]
    for s,info in all_predictions.items():
        cycle=int(s)
        if cycle==0:
            expected=read(folder/"initial.json")["head"]
        elif cycle in method["boundaries"]:
            expected=read(folder/f"session-{cycle:03d}.json")["head"]
        else:
            expected=updates[cycle-1]["head"]
        assert expected==info["head"]
        assert all(not sources for sources in info["sources"])
        panel=info["forecasts"]
        subsets={}
        for lane in ("retention","transfer"):
            positions=[i for i,x in enumerate(truth) if x["lane"]==lane]
            subsets[lane]=statistics([panel[i] for i in positions],[label[i] for i in positions])
        report[s]=statistics(panel,label)|subsets
    assert artifact["erasure"]["erased"]==all_predictions["0"]["forecasts"]
    result=[]
    for key,data in sorted(artifact["candidates"].items(),key=lambda row:int(row[0])):
        index=int(key)-1
        outcome=updates[index]["update"]
        assert data["objects"]==outcome["candidates_for_audit"]
        before,after=data["predictions"]
        a,b=statistics(before,label),statistics(after,label)
        spread=[change(x,y) for x,y in zip(before,after,strict=True)]
        differences=[p[LABELS.index(t)] for p,t in zip(spread,label,strict=True)]
        mean=fsum(differences)/len(differences)
        old=None
        if "revisit" in outcome["gates"]:
            protocol=stream[outcome["gates"]["revisit"]]["protocol"]
            old=[value for value,row in zip(differences,query,strict=True) if row["protocol"]==protocol]
        worst=max(mean,fsum(old)/len(old)) if old else mean
        result.append({"cycle":index+1,"approved":outcome["result"]["accepted"],"delta_correct":b["correct"]-a["correct"],
                       "delta_nll":round(mean,12),"risk":round(worst,12)})
    assert len(result)==sum(x<=method["cycles"] for x in method["candidate_marks"])
    return report,result


def common_state(rows):
    count=0
    for a,b in zip(*rows,strict=True):
        x,y=a["update"],b["update"]
        if x["before"]==y["before"]:
            assert a["predictions"]==b["predictions"] and x["gate"]==y["gate"]
            assert x["candidates_for_audit"]==y["candidates_for_audit"]
            assert x["result"]["metrics"]==y["result"]["metrics"]
            assert x["decision"]["candidate"]==y["decision"]["candidate"]
            count+=1
    assert count>0
    return count


def score(root,output):
    proto=read(root/"method.json")
    registered=read(root/"registration.json")
    assert file_hash(root/"method.json")==registered["method"]
    assert file_hash(root/"calibration.json")==proto["calibration"]
    calibration=read(root/"calibration.json")
    formula=calibration["coefficients"]
    cohorts=registered["cohorts"]
    assert {row["seed"] for row in cohorts}.isdisjoint(calibration["seeds"])
    # Every private label stays sealed until all controller forecasts have landed.
    assert all((root/"runs"/str(row["seed"])/arm/"audit-capture.json").is_file()
               for row in cohorts for arm in MODES)
    run_score={}
    for entry in cohorts:
        seed=str(entry["seed"])
        stream,due,query,truth=validate_dataset(root/"cohorts"/seed,entry)
        folders={arm:root/"runs"/seed/arm for arm in MODES}
        cycles={arm:[read(folder/f"cycle-{i:03d}.json") for i in range(1,proto["cycles"]+1)]
                for arm,folder in folders.items()}
        shared={a+"-"+b:common_state([cycles[a],cycles[b]]) for a,b in combinations(MODES,2)}
        group={}
        start=[]
        for arm,folder in folders.items():
            report=check_run(folder,proto,stream,due,arm,learning_arm=True)
            initial=read(folder/"initial.json")["snapshot"]
            start.append(initial)
            carried=initial
            for i,row in enumerate(cycles[arm]):
                update=row["update"]
                assert update["source"]==i*TASKS+1
                assert update["before"]==carried
                carried=update["after"]
                approval(arm,update,due,formula)
                if update["result"]["accepted"]:
                    assert update["decision"]["candidate"]==carried
                if update["candidates_for_audit"]:
                    assert update["candidates_for_audit"][1]==update["decision"]["candidate"]["adapters.safetensors"]
            report["independent"],report["candidate_held"]=insight(
                folder,proto,entry,query,truth,stream,cycles[arm],arm)
            group[arm]=report
        assert start.count(start[0])==len(start)
        assert len({tuple(sorted(report["cost"].items())) for report in group.values()})==1
        run_score[seed]={"arms":group,"common_candidate_states":shared}
        print("Verified",seed,{arm:r["correct"] for arm,r in group.items()},flush=True)
    count=TASKS*proto["cycles"]
    blocks=[row["arms"] for row in run_score.values()]
    end=str(proto["cycles"])
    totals={}
    for arm in MODES:
        rows=[x[arm] for x in blocks]
        audits=[r for source in rows for r in source["candidate_held"]]
        totals[arm]={
            "correct":sum(r["correct"] for r in rows),"questions":count*len(rows),
            "approved":sum(r["learner"]["accepted"] for r in rows),"updates":proto["cycles"]*len(rows),
            "erased":sum(r["independent"]["0"]["correct"] for r in rows),
            "private":sum(r["independent"][end]["correct"] for r in rows),
            "retention":sum(r["independent"][end]["retention"]["correct"] for r in rows),
            "transfer":sum(r["independent"][end]["transfer"]["correct"] for r in rows),
            "brier":round(fsum(r["confidence_brier"] for r in rows)/len(rows),10),
            "accepted_harmful":sum(r["approved"] and r["risk"]>0. for r in audits),
            "rejected_safe":sum(not r["approved"] and r["risk"]<=0. for r in audits),
            "safe_candidates":sum(r["risk"]<=0. for r in audits),"audited_candidates":len(audits),
            "work":{key:sum(r["cost"][key] for r in rows) for key in rows[0]["cost"]},
        }
    effects={arm+"-"+control:paired([r[arm]["correct"] for r in blocks],
                                     [r[control]["correct"] for r in blocks],count)
             for arm,control in (("sentinel","all"),("calibrated","all"),("calibrated","sentinel"))}
    put(output,{"registration":file_hash(root/"registration.json"),"score":run_score,"totals":totals,"effects":effects})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    score(args.study,args.output)
