"""Exchange only peer activations to ablate the frozen instance forecaster."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from scripts.audit_model_process_semantic_transfer import bootstrap
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_instance_forecast import ROLES, VIEWS, load_split, probability
from scripts.verify_model_process_cycle_study import read


METHOD = "hidden-exchange-method.json"
INPUTS = ("held-far","held-v2")
OPERATIONS = ("own","peer_hidden","mean_hidden")


def register(root):
    assert not (root/"score.json").exists()
    put(root/METHOD,{"primary_method":file_hash(root/"method.json"),"analysis":file_hash(Path(__file__)),
                     "exchange":OPERATIONS,"same":"own output probabilities, chosen labels, public view and trained head",
                     "before_held_score":True,
                     "diagnostic_endpoints":["verbal Brier","two-view action","measured union"]})


def effects(root,split,weights,primary):
    histories={}
    for group,rows,truth in load_split(root,split,scoring=True):
        table={role:{(r["id"],r["view"]):r for r in rows[role]} for role in ROLES}
        losses={key:[] for key in OPERATIONS}
        selected=dict.fromkeys(OPERATIONS,0)
        capacity = compared=0
        for position,role in enumerate(ROLES):
            other=ROLES[1-position]
            for identity,target in truth.items():
                answers = {view:table[role][identity,view]["action"]==target for view in VIEWS}
                capacity+=int(any(answers.values()))
                compared+=1
                expected = primary["pairs"][group["id"]][role][identity]
                candidate={mode:{} for mode in OPERATIONS}
                for view in VIEWS:
                    original=table[role][identity,view]
                    actual=original["h"]
                    opposite=table[other][identity,view]["h"]
                    middle=[(a+b)/2 for a,b in zip(actual,opposite,strict=True)]
                    for mode,h in zip(OPERATIONS,(actual,opposite,middle),strict=True):
                        p=probability(weights,dict(original,h=h),"internal")
                        candidate[mode][view]=p
                        if view=="verbal":
                            losses[mode].append((p-int(answers[view]))**2)
                    assert candidate["own"][view]==expected["views"][view]["internal"]
                for mode,options in candidate.items():
                    selected[mode]+=int(answers[max(VIEWS,key=options.__getitem__)])
                assert max(VIEWS,key=candidate["own"].__getitem__)==expected["selected"]["internal"]
        histories[group["id"]]={"count":compared,"brier":{k:round(mean(v),11) for k,v in losses.items()},
                                "choice":selected,"union":capacity}
    all_rows=list(histories.values())
    pooled={mode:{"brier":round(mean(r["brier"][mode] for r in all_rows),10),
                  "choice":sum(r["choice"][mode] for r in all_rows)} for mode in OPERATIONS}
    context = {}
    for mode in OPERATIONS[1:]:
        difference = [r["brier"][mode]-r["brier"]["own"] for r in all_rows]
        action = [100*(r["choice"]["own"]-r["choice"][mode])/r["count"] for r in all_rows]
        context[mode]={"other_minus_own_brier":round(mean(difference),10),"brier_ci":bootstrap(difference),
                       "own_minus_other_action_pp":round(mean(action),8),"action_ci":bootstrap(action)}
    return {"by_history":histories,"pooled":pooled,"component":context,
            "union":sum(row["union"] for row in all_rows),"n":sum(row["count"] for row in all_rows)}


def score(root,output):
    method=read(root/METHOD)
    assert method["analysis"]==file_hash(Path(__file__)) and method["primary_method"]==file_hash(root/"method.json")
    assert method["before_held_score"] and method["exchange"]==list(OPERATIONS)
    calibrator=read(root/"calibration.json")["arms"]["internal"]["weights"]
    original=read(root/"score.json")["results"]
    outcomes={}
    for split in INPUTS:
        choices = root/split/"decisions.json"
        assert original[split]["decisions_sha256"]==file_hash(choices)
        value=effects(root,split,calibrator,read(choices))
        assert value["pooled"]["own"]["choice"]==original[split]["choice"]["correct"]["internal"]
        outcomes[split]=value
    put(output,{"results":outcomes,"scorer_method":file_hash(root/METHOD),
                "source":file_hash(root/"score.json"),"extra_forwards":0})
    for split,result in outcomes.items():
        print(split,result["n"],result["pooled"],"union",result["union"],result["component"],flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="operation",required=True)
    for mode in ("register","score"):
        options=sub.add_parser(mode)
        options.add_argument("--study",type=Path,required=True)
        if mode=="score":
            options.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.operation=="register":
        register(args.study)
    else:
        score(args.study,args.output)


if __name__=="__main__":
    main()
