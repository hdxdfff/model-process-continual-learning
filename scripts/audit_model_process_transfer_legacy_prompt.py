"""Replay archived prompt bytes and test that exact phrasing on the new near panel."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean
from subprocess import check_output

from scripts.audit_model_process_semantic_transfer import TARGET, bootstrap, forecast, inputs, near_answer, snapshots
from scripts.model_process_cycle_workload import file_hash, put, seal_reads
from scripts.verify_model_process_cycle_study import read


PROMPT = "\nReturn the task result as a single digit."
ARMS = ("initial", "learned")


def history_queries(locked, seed):
    pool = [row for row in locked["records"] if row["seed"] == int(seed)]
    assert len(pool)==2
    views = [[item for item in batch["queries"] if item["domain"]=="table"] for batch in pool]
    assert all(len(items)==16 for items in views)
    assert {row["normalized"] for row in views[0]}=={row["normalized"] for row in views[1]}
    return views[0]


def method(root, source):
    plan=read(root/"legacy-method.json")
    assert plan["code"]==file_hash(Path(__file__)) and plan["after_primary_reveal"]
    assert plan["primary"]==file_hash(root/"score.json")
    assert plan["old_requests"]==file_hash(source/"sealed"/"public.json")
    assert plan["old_predictions"]==file_hash(source/"blind"/"predictions.json")
    return plan


def register(root, source):
    script=Path(__file__).relative_to(Path.cwd())
    assert not check_output(["git","status","--porcelain","--",str(script)],text=True).strip()
    assert (root/"score.json").is_file()
    put(root/"legacy-method.json",{"code":file_hash(script),"primary":file_hash(root/"score.json"),
        "old_requests":file_hash(source/"sealed"/"public.json"),
        "old_predictions":file_hash(source/"blind"/"predictions.json"),
        "after_primary_reveal":True,"selection":"all unique normalized historical tables and all fresh near rows"})


def capture(root, source, model):
    import torch
    from scripts.run_targeted_table_development import backend

    plan=method(root,source)
    _, registration=inputs(root)
    assert model.resolve().name==TARGET
    guarded=seal_reads(root/"cohorts"/str(row["seed"])/"truth.json" for row in registration["cohorts"])
    torch.manual_seed(96401)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    net=backend(model)
    metadata=read(root/"donor-manifest.json")["streams"]
    prior=read(source/"sealed"/"public.json")
    captures={}
    for item in registration["cohorts"]:
        seed=str(item["seed"])
        state=item["donor"]
        frame=snapshots(net,source/"snapshots"/state,metadata[state])
        public=root/"cohorts"/seed/"public.json"
        assert file_hash(public)==item["public"]
        panels={"old":history_queries(prior,state),"new":read(public)["near"]}
        outcomes={}
        for arm in ARMS:
            net.restore(frame[arm])
            cell={}
            for kind, candidates in panels.items():
                requests=[(case["id"],case["normalized"]+PROMPT) for case in candidates]
                cell[kind]=forecast(net,requests,320)
            assert {name:sha256(blob).hexdigest() for name,blob in net.snapshot().items()}==metadata[state]["arms"][arm]["objects"]
            outcomes[arm]=cell
        captures[seed]=outcomes
        print("legacy prompt tape in memory",seed,flush=True)
    put(root/"legacy-capture.json",{"source":file_hash(root/"legacy-method.json"),
        "registration":file_hash(root/"registration.json"),"guarded":guarded,"records":captures})


def selected(scores):
    return max(range(4),key=scores.__getitem__)


def score(root, source, output):
    method(root,source)
    _, registry=inputs(root)
    predictions=read(source/"blind"/"predictions.json")
    public=read(source/"sealed"/"public.json")
    indexed={(str(row["seed"]),row["arm"],row["query_id"]):row for row in predictions["predictions"]}
    assert len(indexed)==1536
    sealed=read(root/"legacy-capture.json")
    assert sealed["registration"]==file_hash(root/"registration.json")
    assert sealed["source"]==file_hash(root/"legacy-method.json") and sealed["guarded"]==["truth.json"]*12
    outcomes={}
    for entry in registry["cohorts"]:
        seed,old=str(entry["seed"]),entry["donor"]
        cohort=root/"cohorts"/seed
        assert file_hash(cohort/"public.json")==entry["public"] and file_hash(cohort/"truth.json")==entry["truth"]
        rows=read(cohort/"public.json")["near"]
        labels=read(cohort/"truth.json")["near"]
        cases={}
        for task,label in zip(rows,labels,strict=True):
            assert task["id"]==label["id"] and near_answer(task["rows"],task["family"],task["largest"])==label["digit"]
            cases[task["id"]]=label["digit"]
        old_queries={q["id"] for q in history_queries(public,old)}
        summary={}
        for arm, two in sealed["records"][seed].items():
            legacy, fresh = (two[name] for name in ("old","new"))
            assert {r["id"] for r in legacy}==old_queries and {r["id"] for r in fresh}==set(cases)
            assert len(legacy)==len(fresh)==16
            visible=0
            for record in legacy:
                before=indexed[(old,arm,record["id"])]
                assert record["prompt"]==before["prompt_sha256"] and record["tokens"]==before["actual_tokens"]
                visible+=selected(record["p"])==int(before["intermediate"])
            summary[arm]={"matched_historical_digits":visible,"new_correct":
                sum(selected(p["p"])==cases[p["id"]] for p in fresh)}
        outcomes[seed]=summary
    totals={arm:{name:sum(x[arm][name] for x in outcomes.values())
                   for name in ("matched_historical_digits","new_correct")} for arm in ARMS}
    effects=[100*(x["learned"]["new_correct"]-x["initial"]["new_correct"])/16 for x in outcomes.values()]
    put(output,{"totals":totals,"new_and_old_per_arm":192,"forwards":768,"by_history":outcomes,
                "new_delta_pp":round(mean(effects),6),"interval_pp":bootstrap(effects),
                "capture":file_hash(root/"legacy-capture.json"),"after_primary_reveal":True})
    print(totals, round(mean(effects),6),bootstrap(effects),flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","capture","score"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.phase=="register":
        register(args.study,args.source)
    elif args.phase=="capture":
        capture(args.study,args.source,args.model)
    else:
        score(args.study,args.source,args.output)


if __name__=="__main__":
    main()
