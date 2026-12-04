"""Verify the independent family split and the complete real reference paths."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_delayed_utility import witness_code
from scripts.verify_model_process_candidate_gate import insight
from scripts.verify_model_process_cycle_study import check_run, read, semantics, validate_dataset


def public_check(root, recipe):
    register=read(root/"registration.json")
    method=read(root/"method.json")
    assert register["method"]==file_hash(root/"method.json")
    assert method["recipe"]==file_hash(recipe)
    assert method["exclusion"]==file_hash(root/"excluded.json")
    assert method["files"]==witness_code(method["files"])
    assert not {row["seed"] for row in register["cohorts"]} & set(read(recipe)["histories"])
    assert len(register["cohorts"])==3
    past=set(read(root/"excluded.json"))
    previous=len(past)
    details={}
    for row in register["cohorts"]:
        seed=row["seed"]
        home=root/"cohorts"/str(seed)
        public=[]
        for key,lane in (("public","stream"),("audit-public","audit")):
            path=home/f"{key}.json"
            assert row["objects"][key]==file_hash(path)
            prompts=read(path)[lane]
            labels=Counter()
            for item in prompts:
                _,signature,name=semantics(item)
                assert signature not in past
                past.add(signature)
                labels[name]+=1
            public.append(dict(labels))
        first,last=public
        assert len(first)==3 and set(last)==set(method["novel_families"])
        assert sum(first.values())==500 and sum(last.values())==48
        details[str(seed)]={"stream":first,"probes":last}
    return {"registration":file_hash(root/"registration.json"),"recipe":file_hash(recipe),
            "existing_shapes":previous,"new_shapes":len(past)-previous,"histories":details,
            "private_files_opened":False}


def references(root, recipe, qualification):
    proof=public_check(root,recipe)
    method=read(root/"method.json")
    entries=read(root/"registration.json")["cohorts"]
    signed=read(qualification)
    assert {r["seed"] for r in signed["histories"]}=={r["seed"] for r in entries}
    outcomes={}
    for entry in entries:
        seed=str(entry["seed"])
        folder=root/"runs"/seed/"online-lora"
        public,dues,panel,truth=validate_dataset(root/"cohorts"/seed,entry)
        days=[read(folder/f"cycle-{i:03d}.json") for i in range(1,101)]
        assert all(day["update"]["result"]["accepted"] for day in days)
        trajectory=check_run(folder,method,public,dues,"online-lora",learning_arm=True)
        probes,_=insight(folder,method,entry,panel,truth,public,days,"online-lora")
        assert trajectory["cost"]["backward_sequences"]==100 and trajectory["cost"]["retrieved_examples"]==0
        outcomes[seed]={**trajectory,"held":probes}
        print("Fresh reference verified",seed,trajectory["correct"],flush=True)
    return proof | {"qualification_score_sha":file_hash(qualification),"outcomes":outcomes}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("public","reference"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--qualification",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    data=(public_check(args.study,args.recipe) if args.phase=="public"
          else references(args.study,args.recipe,args.qualification))
    put(args.output,data)
