"""Register a new prospective holdout after a public-only isomorphism audit."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import SystemRandom
from shutil import copyfile

from scripts.audit_model_process_timed_sources_overlap import cohort_public, geometry, scopes
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_timed_sources import LANES, audit_queries, make_audit
from scripts.verify_model_process_cycle_study import read, semantics


def sources(filing):
    return [row["source"] for records in filing["branches"].values() for row in records]


def check_novel(qs,seen):
    keys={geometry(q,True) for q in qs}
    hits=bool(keys&seen)
    if not hits:
        seen.update(keys)
    return not hits


def register(pilot,formal,previous,root,revision):
    old=set(read(previous/"excluded.json"))
    for seed,locks in scopes(read(previous/"registration.json")):
        for column,path in (("stream","public.json"),("audit","audit-public.json")):
            assert path.endswith(".json")
            records=cohort_public(previous,seed,{path:locks[path.removesuffix(".json")]},path)
            old.update(semantics(x)[1] for x in records[column])
    geometry_seen=set()
    primary_cases=set()
    for parent in (pilot,formal):
        old_registry=read(parent/"registration.json")
        for seed,locks in scopes(old_registry):
            training=cohort_public(parent,seed,locks,"stream.json")
            panel=cohort_public(parent,seed,locks,"audit-public.json")
            geometry_seen.update(geometry(q,True) for q in training)
            for fixture in panel["filings"]:
                geometry_seen.update(geometry(q,True) for q in sources(fixture))
                primary_cases.add(fixture["case"])
            for fixture in panel["transfer"]:
                geometry_seen.update(geometry(q,True) for q in fixture["queries"])
                primary_cases.add(fixture["case"])
            old.update(x["geometry"] for x in panel["retention"])
    excluded=dict(authority=len(geometry_seen),retention=len(old))
    spec=read(formal/"method.json")
    parts=spec["plan"]
    assert parts["filings"]%2==0
    root.mkdir()
    spec.update(stage="novel",shared_learning=file_hash(formal/"registration.json"),
                prospective_geometry_code=revision,excluded=excluded)
    put(root/"method.json",spec)
    inputs={}
    entries=[]
    donors=SystemRandom()
    for seed,original in scopes(read(formal/"registration.json")):
        output=root/"cohorts"/str(seed)
        output.mkdir(parents=True)
        source=formal/"cohorts"/str(seed)
        for filename in ("stream.json","evaluator.json"):
            assert file_hash(source/filename)==original[filename]
            copyfile(source/filename,output/filename)
        public={"filings":[],"transfer":[],"retention":[]}
        private={"cases":{},"older":{}}
        sizes=Counter()
        used_draws=[]
        for _ in range(80):
            draw=donors.randrange(2**46,2**47)
            too_many=len(public["retention"])==parts["retention"]
            portion={**parts,"retention":0 if too_many else parts["retention"]}
            candidate,answers=make_audit(draw,portion,old)
            used_draws.append(draw)
            if not too_many:
                public["retention"].extend(candidate["retention"])
                private["older"].update(answers["older"])
            for case in candidate["filings"]:
                if sizes[case["style"]]>=parts["filings"]//2 or case["case"] in primary_cases:
                    continue
                if not check_novel(sources(case),geometry_seen):
                    continue
                sizes[case["style"]]+=1
                primary_cases.add(case["case"])
                public["filings"].append(case)
                private["cases"][case["case"]]=answers["cases"][case["case"]]
            for case in candidate["transfer"]:
                if len(public["transfer"])>=parts["filings"] or case["case"] in primary_cases:
                    continue
                if not check_novel(case["queries"],geometry_seen):
                    continue
                primary_cases.add(case["case"])
                public["transfer"].append(case)
                private["cases"][case["case"]]=answers["cases"][case["case"]]
            if len(public["filings"])==len(public["transfer"])==parts["filings"]:
                break
        else:
            raise RuntimeError("the fixed-size geometry-disjoint panel could not be drawn")
        assert sizes=={key:parts["filings"]//2 for key in LANES[:2]}
        assert len(public["retention"])==parts["retention"]
        assert len({q["text"] for q in audit_queries(public)})==len(list(audit_queries(public)))
        put(output/"audit-public.json",public)
        put(output/"audit-private.json",private)
        inputs[str(seed)]=used_draws
        entries.append({"seed":seed,"objects":{name.name:file_hash(name) for name in output.iterdir()}})
    (root/"runs").symlink_to(formal/"runs",target_is_directory=True)
    put(root/"registration.json",{"method":file_hash(root/"method.json"),"cohorts":entries,
                                 "draws":inputs,"labels_opened":False,"shared_training":spec["shared_learning"]})
    print(file_hash(root/"registration.json"),excluded,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("pilot","formal","previous","out"):
        p.add_argument(name,type=Path)
    p.add_argument("code")
    a=p.parse_args()
    register(a.pilot.resolve(),a.formal.resolve(),a.previous.resolve(),a.out.resolve(),a.code)
