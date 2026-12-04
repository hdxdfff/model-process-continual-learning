"""Independently score two real continuations and train a transferable value estimate."""

from argparse import ArgumentParser
from math import fsum, isclose, sqrt
from pathlib import Path

from scripts.analyze_model_process_cycle_study import paired
from scripts.calibrate_model_process_gate import log_loss
from scripts.model_process_cycle_workload import TASKS, file_hash, put
from scripts.model_process_delayed_utility import (
    ANCHORS, ARMS, FEATURES, HORIZONS, PANEL_CLOCKS, POLICIES, RIDGE, VERSION, actions,
    features, interval, legal_receipt, predict, witness_code,
)
from scripts.verify_model_process_cycle_study import chosen, read, validate_dataset


def close_rows(left, right):
    return all(isclose(a,b,rel_tol=0.,abs_tol=1.01e-12) for a,b in zip(left,right,strict=True))


def panel_score(scores, audit, truth):
    labels = [item["label"] for item in truth]
    groups = {"all":list(range(len(labels)))}
    for lane in ("retention","transfer"):
        groups[lane]=[i for i,item in enumerate(truth) if item["lane"]==lane]
    for protocol in sorted({row["protocol"] for row in audit}):
        groups[protocol]=[i for i,item in enumerate(audit) if item["protocol"]==protocol]
    guessed = [chosen(p) for p in scores]
    return {name:{"correct":sum(guessed[i]==labels[i] for i in ids),
                  "n":len(ids),
                  "nll":round(fsum(log_loss(scores[i],labels[i]) for i in ids)/len(ids),12)}
            for name,ids in groups.items()}


def verify_case(case, marker, known, ledger, due, audit, truth, calibration, recipe):
    anchor=case["anchor"]
    assert case["isolated_parent"] and case["original_parent"]==known[anchor-1]["head"]
    assert case["snapshot"]==known[anchor]["update"]["before"]
    assert marker["anchor"]==anchor and marker["candidate"]==case["trajectories"]["submit"][0]["candidate"]
    assert set(case["trajectories"])==set(ARMS)
    arms={}
    for arm in ARMS:
        trajectory=case["trajectories"][arm]
        assert [row["cycle"] for row in trajectory]==list(interval(anchor))
        current=case["snapshot"]
        panels={}
        hits=[]
        losses=[]
        for index,step in enumerate(trajectory):
            cycle=step["cycle"]
            factual=known[cycle]
            expected=factual["update"]
            assert len(step["predictions"])==TASKS
            assert step["before"]==current and step["source"]==expected["source"]
            release=legal_receipt(ledger,step["source"],cycle)
            assert release["receipt"]["verified_target"]==due[step["source"]]["label"]
            assert step["accepted"]==(arm=="submit" or index>0)
            assert step["current"]==(step["candidate"] if step["accepted"] else step["before"])
            current=step["current"]
            assert step["metrics"]["steps"]==step["metrics"]["examples"]==1
            if arm=="submit":
                assert step["predictions"]==[p["probability"] for p in factual["predictions"]]
                assert step["metrics"]==expected["result"]["metrics"] and current==expected["after"]
            expected_gate=len(expected["gates"]) if index==0 else 0
            assert len(step["gate"])==(2 if expected_gate else 0)
            before=step["work"]
            assert before["forward_sequences"]==TASKS+2+2*expected_gate+(len(audit) if index in PANEL_CLOCKS else 0)
            assert before["forward_padded"]==320*before["forward_sequences"]
            assert before["backward_sequences"]==1 and before["backward_padded"]==320
            if index in PANEL_CLOCKS:
                assert len(step["probes"])==len(audit)
                panels[str(index)]=panel_score(step["probes"],audit,truth)
            else:
                assert step["probes"] is None
            if index:
                targets=[row["label"] for row in due[(cycle-1)*TASKS:cycle*TASKS]]
                for p,target in zip(step["predictions"],targets,strict=True):
                    hits.append(chosen(p)==target)
                    losses.append(log_loss(p,target))
        arms[arm]={"correct":{str(h):sum(hits[:h*TASKS]) for h in HORIZONS},
                   "nll":{str(h):round(fsum(losses[:h*TASKS])/(h*TASKS),12) for h in HORIZONS},"panel":panels}
    left,right=(case["trajectories"][arm] for arm in ARMS)
    assert all(a["work"]==b["work"] for a,b in zip(left,right,strict=True))
    for field in ("predictions","before","candidate","metrics","gate","source"):
        assert left[0][field]==right[0][field]
    factual=known[anchor]["update"]
    assert left[0]["gate"]==[sample["probabilities"] for sample in factual["gate"]]
    prior=(anchor-1)*TASKS
    history=[legal_receipt(ledger,j,anchor)["receipt"]["correct"] for j in range(prior-20,prior)]
    g=[due[j]["label"] for j in factual["gates"].values()]
    source=due[factual["source"]]["label"]
    computed=features(left[0]["gate"],left[0]["metrics"],g,source,history,anchor,calibration)
    sealed=marker["features"]
    assert close_rows(computed["inputs"],sealed["inputs"])
    assert close_rows([computed[key] for key in ("sentinel_risk","immediate_risk")],
                      [sealed[key] for key in ("sentinel_risk","immediate_risk")])
    selection=actions(sealed,recipe) if recipe else None
    assert marker.get("actions")==selection
    return {"anchor":anchor,"features":sealed,"decision":selection,"arms":arms,
            "effects":{str(h):arms["submit"]["correct"][str(h)]-arms["retain"]["correct"][str(h)] for h in HORIZONS}}


def score(output, roots, calibration, recipe_path):
    method=read(output/"method.json")
    formula=read(calibration)["coefficients"]
    assert method["version"]==VERSION and method["features"]==list(FEATURES)
    assert method["frozen"]==witness_code(method["frozen"])
    assert method["calibration"]==file_hash(calibration)
    assert method["recipe"]==(file_hash(recipe_path) if recipe_path else None)
    recipe=read(recipe_path) if recipe_path else None
    assert method["horizons"]==list(HORIZONS) and method["panel_clocks"]==list(PANEL_CLOCKS)
    assert method["anchors"]==list(ANCHORS[:1] if method["kind"]=="pilot" else ANCHORS)
    references=method["histories"]
    assert len({row["seed"] for row in references})==len(references)
    assert len(references)=={"pilot":1,"development":6,"qualification":3}[method["kind"]]
    assert all((output/f"fork-{item['tag']}-{item['seed']}.json").is_file() for item in references)
    if recipe:
        assert not set(recipe["histories"]) & {row["seed"] for row in references}
    completed=[]
    for source in references:
        tag,seed,arm=(source[k] for k in ("tag","seed","arm"))
        key=f"{tag}-{seed}"
        root=roots[tag]
        reference=root/"registration.json"
        assert source["source"]==file_hash(reference) and source["entry"] in read(reference)["cohorts"]
        home=root/"cohorts"/str(seed)
        _,due,audit,truth=validate_dataset(home,source["entry"])
        folder=root/"runs"/str(seed)/arm
        ledger=read(folder/"ledger.json")["submissions"]
        saved=read(output/f"fork-{key}.json")
        assert saved["method"]==file_hash(output/"method.json") and saved["source"]==source["source"]
        assert saved["guard"]==["audit-private.json","evaluator.json"] and saved["seed"]==seed
        assert [case["anchor"] for case in saved["cases"]]==method["anchors"]
        rows=[]
        for case in saved["cases"]:
            anchor=case["anchor"]
            marker=output/f"decision-{key}-{anchor:03d}.json"
            assert file_hash(marker)==case["decision"] and read(marker)["seed"]==seed
            known={i:read(folder/f"cycle-{i:03d}.json") for i in range(anchor-1,anchor+HORIZONS[-1]+1)}
            rows.append(verify_case(case,read(marker),known,ledger,due,audit,truth,formula,recipe))
        from_tape={k:sum(step["work"][k] for case in saved["cases"] for arm in ARMS for step in case["trajectories"][arm])
                   for k in saved["cost"]}
        assert from_tape==saved["cost"] and from_tape["backward_sequences"]==2*len(rows)*(HORIZONS[-1]+1)
        completed.append({"key":key,"seed":seed,"rows":rows,"work":saved["cost"],
                          "seconds":saved["seconds"],"peak_cuda_bytes":saved["peak_cuda_bytes"]})
        print("Verified causal history",key,len(rows),flush=True)
    return {"kind":method["kind"],"method":file_hash(output/"method.json"),"horizons":list(HORIZONS),
            "histories":completed}


def solve(matrix, response):
    block = [row+[y] for row,y in zip(matrix,response,strict=True)]
    width=len(block)
    for pivot in range(width):
        index=max(range(pivot,width),key=lambda i:abs(block[i][pivot]))
        block[pivot],block[index]=block[index],block[pivot]
        magnitude=block[pivot][pivot]
        assert abs(magnitude)>1e-12
        block[pivot]=[value/magnitude for value in block[pivot]]
        diagonal=block[pivot]
        for i,row in enumerate(block):
            if i!=pivot:
                amount=row[pivot]
                block[i]=[a-amount*b for a,b in zip(row,diagonal,strict=True)]
    return [row[-1] for row in block]


def fit(rows, strength):
    values=[r["features"]["inputs"] for r in rows]
    truths=[r["effects"][str(HORIZONS[-1])] for r in rows]
    count=len(rows)
    n=len(FEATURES)
    mean=[fsum(row[j] for row in values)/count for j in range(n)]
    scale=[max(sqrt(fsum((row[j]-mean[j])**2 for row in values)/count),1e-6) for j in range(n)]
    components=[[(row[j]-mean[j])/scale[j] for j in range(n)] for row in values]
    intercept=fsum(truths)/count
    matrix=[[fsum(row[j]*row[k] for row in components)/count + (strength if j==k else 0)
             for k in range(n)] for j in range(n)]
    response=[fsum(row[j]*(p-intercept) for row,p in zip(components,truths,strict=True))/count for j in range(n)]
    weights=solve(matrix,response)
    return {"features":list(FEATURES),"strength":strength,"intercept":round(intercept,12),
            "mean":[round(m,12) for m in mean],"scale":[round(s,12) for s in scale],
            "weight":[round(w,12) for w in weights]}


def estimate(outcome, source):
    assert outcome["kind"]=="development"
    histories=outcome["histories"]
    assert len(histories)==6 and all(len(row["rows"])==len(ANCHORS) for row in histories)
    losses=[]
    horizon=str(HORIZONS[-1])
    for strength in RIDGE:
        retained=[]
        for omitted in histories:
            data=[sample for entry in histories if entry is not omitted for sample in entry["rows"]]
            model=fit(data,strength)
            cases=omitted["rows"]
            pairs=[(predict(r["features"],model),r["effects"][horizon]) for r in cases]
            mse=fsum((p-y)**2 for p,y in pairs)/len(pairs)
            constant=fsum((model["intercept"]-y)**2 for _,y in pairs)/len(pairs)
            retained.append({"seed":omitted["seed"],"mse":round(mse,12),"constant_mse":round(constant,12),
                             "values":[[p,y] for p,y in pairs]})
        losses.append({"strength":strength,"mse":round(fsum(r["mse"] for r in retained)/len(retained),12),
                       "constant_mse":round(fsum(r["constant_mse"] for r in retained)/len(retained),12),
                       "by_history":retained})
    best=min(losses,key=lambda block:(block["mse"],-block["strength"]))
    full=fit([row for entry in histories for row in entry["rows"]],best["strength"])
    return {**full,"horizon":HORIZONS[-1],"training_score":file_hash(source),
            "histories":[row["seed"] for row in histories],"leave_history_out":losses}


def evaluate(outcome,recipe):
    assert outcome["kind"]=="qualification"
    cells=outcome["histories"]
    horizon=str(HORIZONS[-1])
    result={}
    for entry in cells:
        assert len(entry["rows"])==len(ANCHORS)
        selected={k:{"correct":dict.fromkeys(map(str,HORIZONS),0),"submitted":0,"harmful":0,"helpful":0,
                     "closed_retention":0,"closed_transfer":0}
                  for k in (*POLICIES,"oracle")}
        for row in entry["rows"]:
            signal=row["decision"]
            assert signal==actions(row["features"],recipe)
            known=row["effects"][horizon]
            for policy,act in (signal["submit"]|{"oracle":known>0}).items():
                key="submit" if act else "retain"
                disposition=selected[policy]
                for h in map(str,HORIZONS):
                    disposition["correct"][h]+=row["arms"][key]["correct"][h]
                disposition["submitted"]+=act
                disposition["harmful"]+=act and known<0
                disposition["helpful"]+=act and known>0
                disposition["closed_retention"]+=row["arms"][key]["panel"][horizon]["retention"]["correct"]
                disposition["closed_transfer"]+=row["arms"][key]["panel"][horizon]["transfer"]["correct"]
        result[str(entry["seed"])]=selected
    all_rows=[r for item in cells for r in item["rows"]]
    capacity=TASKS*len(ANCHORS)*HORIZONS[-1]
    totals={policy:{"correct":{str(h):sum(item[policy]["correct"][str(h)] for item in result.values()) for h in HORIZONS},
                    **{k:sum(item[policy][k] for item in result.values())
                       for k in ("submitted","harmful","helpful","closed_retention","closed_transfer")}}
            for policy in (*POLICIES,"oracle")}
    contrast={f"delayed-{policy}":paired([x["delayed"]["correct"][horizon] for x in result.values()],
                                        [x[policy]["correct"][horizon] for x in result.values()],capacity)
              for policy in POLICIES if policy!="delayed"}
    error=lambda label:round(fsum((r["effects"][horizon]-(r["decision"]["utility"] if label else recipe["intercept"]))**2
                                  for r in all_rows)/len(all_rows),12)
    signs={f"{name}_{'positive' if positive else 'negative'}":
           sum((r["decision"]["utility"]>0)==(r["effects"][horizon]>0)
               for r in all_rows if (r["effects"][horizon]>0 if positive else r["effects"][horizon]<0))
           for name,positive in (("delayed",True),("delayed",False))}
    assert len(result)==3
    return {"method":outcome["method"],"rows":len(all_rows),"question_pairs":capacity*len(result),
            "utility_mse":error(True),"constant_mse":error(False),
            "outcome_signs":{name:sum((r["effects"][horizon]>0)-(r["effects"][horizon]<0)==value for r in all_rows)
                             for name,value in (("positive",1),("negative",-1),("equal",0))},
            "signs":signs,"contrast":contrast,"totals":totals,"history":result}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("score","fit","evaluate"))
    parser.add_argument("--study",type=Path)
    parser.add_argument("--cycle",type=Path)
    parser.add_argument("--quota",type=Path)
    parser.add_argument("--novel",type=Path)
    parser.add_argument("--calibration",type=Path)
    parser.add_argument("--recipe",type=Path)
    parser.add_argument("--input",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.phase=="score":
        value=score(args.study,{"cycle":args.cycle,"quota":args.quota,"novel":args.novel},args.calibration,args.recipe)
    elif args.phase=="fit":
        value=estimate(read(args.input),args.input)
    else:
        value=evaluate(read(args.input),read(args.recipe))
    put(args.output,value)


if __name__=="__main__":
    main()
