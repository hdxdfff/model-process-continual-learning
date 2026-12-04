"""Describe paired representation effects and budget-matched view selection after reveal."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from scripts.audit_model_process_semantic_transfer import ARMS, bootstrap, inputs
from scripts.model_process_cycle_workload import file_hash, put
from scripts.verify_model_process_cycle_study import read, semantics


STRATEGIES = ("raw","verbal","wrong_if_both_wrong","agreement","confidence","whole_vocabulary","mean")


def choice(probability):
    return max(range(4),key=probability.__getitem__)


def analyze(root):
    _, registration=inputs(root)
    primary=read(root/"score.json")
    released={arm:read(root/f"{arm}.json")["results"] for arm in ("small","paired")}
    assert primary["registration"]==file_hash(root/"registration.json")
    assert primary["capture_files"]=={name:file_hash(root/f"{name}.json") for name in released}
    strata=defaultdict(list)
    for entry in registration["cohorts"]:
        seed=str(entry["seed"])
        public=root/"cohorts"/seed/"public.json"
        assert file_hash(public)==entry["public"]
        records=read(public)["far"]
        truth={row["task_id"]:(semantics(row)[0],row["domain"]) for row in records}
        for arm in ARMS:
            stacked=defaultdict(Counter)
            tape=released["small" if arm=="small" else "paired"][seed][arm]
            for first,second in zip(tape["far_raw"],tape["far_verbal"],strict=True):
                assert first["id"]==second["id"]
                answer,domain=truth[first["id"]]
                r,v=first["p"],second["p"]
                rix,vix=choice(r),choice(v)
                high_raw=r[rix]>=v[vix]
                high_mass=r[rix]*first["mass"]>=v[vix]*second["mass"]
                mixture=[(a+b)*.5 for a,b in zip(r,v,strict=True)]
                stat=stacked[domain]
                stat.update({
                    "raw":rix==answer,"verbal":vix==answer,"wrong_if_both_wrong":rix==answer or vix==answer,
                    "agreement":rix==vix,"confidence":(rix if high_raw else vix)==answer,
                    "whole_vocabulary":(rix if high_mass else vix)==answer,"mean":choice(mixture)==answer,
                    "chosen_raw_confidence":high_raw,"chosen_raw_mass":high_mass,
                    "both_right":rix==vix==answer,"n":1,
                })
            for domain,stats in stacked.items():
                strata[arm,domain].append({"seed":seed,**stats})
    results={}
    for (arm,domain), cells in strata.items():
        count=Counter()
        for cell in cells:
            count.update({k:v for k,v in cell.items() if k!="seed"})
        assert count["n"]==(192 if domain=="table" else 384)
        stem=f"{arm}/{domain}"
        assert count["raw"]==primary["compared"][f"far_raw/far_{domain}"]["total"][arm]["correct"]
        assert count["verbal"]==primary["compared"][f"far_verbal/far_{domain}"]["total"][arm]["correct"]
        deltas={}
        for key in ("verbal","confidence","whole_vocabulary","mean"):
            change=[100*(value[key]-value["raw"])/value["n"] for value in cells]
            deltas[key]={"versus_raw_pp":round(mean(change),6),"interval_pp":bootstrap(change)}
        results[stem]={"correct":{key:count[key] for key in STRATEGIES if key!="agreement"},
                       "selection":{key:count[key] for key in ("agreement","chosen_raw_confidence","chosen_raw_mass","both_right")},
                       "n":count["n"],"deltas":deltas,"by_history":cells}
    return {"readout":"same arithmetic tasks and held parameters, both views already computed",
            "scope":"exploratory after blind scoring, no additional forwards",
            "primary":file_hash(root/"score.json"),"cells":results}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result=analyze(args.study)
    put(args.output,result)
    for key,c in result["cells"].items():
        print(key,c["correct"],c["n"],c["deltas"]["verbal"],flush=True)


if __name__=="__main__":
    main()
