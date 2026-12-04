"""Recompute all reported numeric-study scores on any Python 3.12 host."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from json import loads
from pathlib import Path

from model_process.store import canonical
from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import DELAY, file_hash
from scripts.model_process_protocol_factor import compose, mapping
from scripts.verify_model_process_cycle_study import read, semantics


SHEETS = ("public", "evaluator", "audit-public", "audit-private")


def truth_sets(root, entry, used):
    folder = root/"cohorts"/str(entry["seed"])
    for kind in SHEETS:
        assert file_hash(folder/f"{kind}.json")==entry["objects"][kind]
    stream, tickets = (read(folder/f"{name}.json")["stream"] for name in SHEETS[:2])
    held, truth = (read(folder/f"{name}.json")["audit"] for name in SHEETS[2:])
    for tasks, expected in ((stream,tickets),(held,truth)):
        for row,target in zip(tasks,expected,strict=True):
            digit,signature,group=semantics(row["task"])
            assert (digit,signature,group)==(target["digit"],target["shape"],target["family"])
            assert row["task"]["task_id"]==target["task_id"] and row["scope"]==target["scope"]
            assert target["label"] in LABELS and signature not in used
            used.add(signature)
    return stream,tickets,held,truth


def pick(values):
    return max(range(len(values)),key=values.__getitem__)


def points(answer, actual, field="digit"):
    return {"n":1,"digit":int(pick(answer[field])==actual["digit"]),
            "code":int(LABELS[pick(answer["code"])]==actual["label"])}


def simple(tasks, labels, forecast, groups, field="digit"):
    result=defaultdict(Counter)
    for task,gold,prediction in zip(tasks,labels,forecast,strict=True):
        score=points(prediction,gold,field)
        for category in groups(task,gold):
            result[category].update(score)
    return loads(canonical(result))


def numeric_rollout(root, method, entry, truth):
    tasks, released, held, audit = truth
    decks={}
    for arm in method["arms"]:
        raw=root/"runs"/str(entry["seed"])/arm
        seal=read(raw/"sealed.json")
        assert seal["predictions"]==file_hash(raw/"forecasts.json")
        decks[arm]=read(raw/"forecasts.json")
    totals, errors, known=defaultdict(Counter),defaultdict(Counter),defaultdict(dict)

    def available(row):
        known[row["scope"]][row["digit"]]=LABELS.index(row["label"])

    def grade(answer,target,label):
        totals[label]["n"]+=1
        legal=mapping(known[target["scope"]])
        symbol=LABELS.index(target["label"])
        for arm,row in answer.items():
            result=points(row,target)
            for kind in ("digit","code"):
                totals[label][arm+"/"+kind]+=result[kind]
            totals[label][arm+"/legal-code"]+=int(pick(compose(row["digit"],legal))==symbol)
            totals[label][arm+"/binding"]+=int(pick(row["binding"][target["digit"]])==symbol)
            errors[label][arm+"/digit-brier"]+=(max(row["digit"])-result["digit"])**2
            if arm=="frozen":
                recall=points(row["rag"],target)
                for kind in ("digit","code"):
                    totals[label]["rag/"+kind]+=recall[kind]

    for index,target in enumerate(released):
        if index>DELAY:
            available(released[index-DELAY-1])
        predictions={arm:rows["stream"][index]["answer"] for arm,rows in decks.items()}
        for lane in ("all",tasks[index]["task"]["domain"],target["lane"]):
            grade(predictions,target,"stream/"+lane)
    for row in released[-DELAY-1:]:
        available(row)
    for index,target in enumerate(audit):
        predictions={arm:rows["audit"][index] for arm,rows in decks.items()}
        lane,domain=target["lane"],held[index]["task"]["domain"]
        for label in ("all",lane,lane+"/"+domain,"family/"+target["family"]):
            grade(predictions,target,"audit/"+label)
    return loads(canonical({"counts":totals,"confidence_brier":{
        group:{arm:round(value/totals[group]["n"],9) for arm,value in stat.items()} for group,stat in errors.items()
    }}))


def policy_rollout(root, method, entry, truth, published):
    tasks,released,held,audit=truth
    for policy in method["policies"]:
        raw=root/"runs"/str(entry["seed"])/policy
        assert read(raw/"sealed.json")["forecasts.json"]==file_hash(raw/"forecasts.json")
        data=read(raw/"forecasts.json")
        stream=simple(tasks,released,[row["answer"] for row in data["stream"]],
                      lambda t,r:("stream/all","stream/"+t["task"]["domain"],"stream/"+r["lane"]))
        ending=simple(held,audit,data["audit"],
                      lambda t,r:("audit/all","audit/"+r["lane"],"audit/"+r["lane"]+"/"+t["task"]["domain"]))
        expect=published["policies"][policy]
        assert stream|ending==expect["scores"] and len(data["decisions"])==expect["attempts"]
        assert sum(row["accepted"] for row in data["decisions"])==expect["accepted"]
        assert sum(row["chosen"]%5==2 for row in data["decisions"])==expect["third_slot"]


def qwen_rollout(root, method, entry, truth):
    tasks,released,held,audit=truth
    raw=root/"runs"/str(entry["seed"])/"flat"
    stream=[p["forecast"] for cycle in range(1,method["cycles"]+1)
            for p in read(raw/f"cycle-{cycle:03d}.json")["predictions"]]
    terminal=read(raw/"held.json")["results"]
    return {"stream":simple(tasks,released,stream,lambda t,r:(r["lane"],"all",t["task"]["domain"]),"semantic"),
            "held":simple(held,audit,terminal,lambda t,r:(r["lane"],"all",r["lane"]+"/"+t["task"]["domain"]),"semantic")}



def counterfactual(root, registration):
    home=root/"counterfactual"
    if not home.is_dir():
        return
    scored=read(home/"effects.json")
    predictions=home/"predictions.json"
    capture=read(predictions)
    assert scored["capture"]==file_hash(predictions) and scored["registration"]==capture["input"]
    index={cohort["seed"]:cohort for cohort in registration["cohorts"]}
    totals=defaultdict(Counter)
    for row,expected in zip(capture["replays"],scored["reports"],strict=True):
        seed=row["seed"]
        assert (seed,row["policy"])==(expected["seed"],expected["policy"])
        path=root/"cohorts"/str(seed)/"evaluator.json"
        assert file_hash(path)==index[seed]["objects"]["evaluator"]
        labels={item["task_id"]:item for item in read(path)["stream"]}
        effects=defaultdict(Counter)
        for block in row["outputs"]:
            kind="accepted" if block["released"] else "rejected"
            outcome=effects[kind]
            outcome["blocks"]+=1
            delta=0
            for ident,before,after in zip(block["input_ids"],block["before"],block["after"],strict=True):
                a,b=(points(p,labels[ident]) for p in (before,after))
                outcome.update({"tasks":1,"before_digit":a["digit"],"after_digit":b["digit"],
                                "before_code":a["code"],"after_code":b["code"]})
                delta+=b["digit"]-a["digit"]
            outcome.update({"beneficial":int(delta>0),"harmful":int(delta<0),"tied":int(delta==0)})
        assert effects==expected["effects"]
        for kind,value in effects.items():
            totals[kind].update(value)
    assert totals==scored["totals"]
    print("COUNTERFACTUAL MATCH",root.name,len(capture["replays"]),flush=True)


def verify(root):
    method, index, published=(read(root/name) for name in ("method.json","registration.json","verification.json"))
    assert published["verified"] and published["registration"]==file_hash(root/"registration.json")
    assert index["method"]==file_hash(root/"method.json")
    assert method["exclusion"]==file_hash(root/"excluded.json")
    assert all(file_hash(root/"source"/name)==value for name,value in method["files"].items())
    used=set(read(root/"excluded.json"))
    evidence=published.get("cohorts",published.get("histories"))
    for entry,expected in zip(index["cohorts"],evidence,strict=True):
        assert entry["seed"]==expected["seed"]
        values=truth_sets(root,entry,used)
        if "reference_implementation" in method:
            assert qwen_rollout(root,method,entry,values)==expected["counts"]
        elif "policies" in method:
            policy_rollout(root,method,entry,values,expected)
        else:
            assert numeric_rollout(root,method,entry,values)==expected["metrics"]
        print("SCORE MATCH",root.name,entry["seed"],flush=True)
    counterfactual(root,index)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",nargs="+",type=Path)
    for study in cli.parse_args().root:
        verify(study)
