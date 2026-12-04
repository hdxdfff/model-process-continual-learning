#!/usr/bin/env python3
"""Intervene on duplicate purchases and period coverage in fresh physical trajectories."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import subprocess

from scripts import run_autonomy_isolated_real_closed_loop as body
from scripts.run_targeted_table_schedule import read,sha
from scripts.train_h1_audit_histories import save_json

SEEDS=(107281,107282,107283)
ARMS=("physical-raw","physical-unique","physical-reserve","physical-both","strong")
FILES=("scripts/run_autonomy_support_identity.py","docs/autonomy-support-identity.md",*body.FILES)
MODULE="scripts.run_autonomy_support_identity"


class PurchaseControl:
    """Record only receipts this policy has already requested."""
    def __init__(self,arm):
        self.unique=arm in ("physical-unique","physical-both")
        self.reserve=arm in ("physical-reserve","physical-both")
        self.period=-1
        self.keys=set()

    def step(self,clock,spent,proposal,fallback):
        period=clock//25
        if period!=self.period:
            self.period=period
            self.keys.clear()

        def permitted(action):
            if action==9:
                return True
            if self.unique and action in self.keys:
                return False
            remaining=3-period%4
            still_uncovered=int(0 not in self.keys and action!=0)
            return not self.reserve or spent+1+remaining+still_uncovered<=5

        decision=proposal if permitted(proposal) else fallback if permitted(fallback) else 9
        if decision!=9:
            self.keys.add(decision)
        return decision


def commitment(seed):
    if subprocess.check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("freeze the experiment before preparing new closed histories")
    return {"files":{f:sha(Path(f).read_bytes()) for f in FILES},"cycles":20,"public_seed":seed,
            "arms":list(ARMS),"restart_clocks":[],"bad_receipt_count":16}


def raw_stats(item):
    purchases=item["submission"]["purchases"]
    signatures={(clock//25,choice) for clock,choice in purchases}
    return {"duplicates":len(purchases)-len(signatures),
            "code_coverage":len({clock//25 for clock,action in purchases if action==0}),
            "interventions":sum(r.get("raw_action",r["action"])!=r["action"] for r in item["physical"]),
            "forwards":len(item["physical"])}


def execute(args):
    base=args.folder
    if base.is_relative_to(Path.cwd()):
        raise ValueError("the scoring fixture must be outside the allowed detached checkout")
    all_runs={}
    for seed in SEEDS:
        args.folder=base/str(seed)
        method=read(args.folder/"method.json")
        if (method["frozen"]!=commitment(seed) or
                any(sha((args.folder/file).read_bytes())!=method[key]
                    for file,key in (("public.json","public_sha"),("verifier.json","verifier_sha")))):
            raise ValueError("registered comparator/data changed")
        public=read(args.folder/"public.json")
        private=read(args.folder/"verifier.json")
        ledger={}
        command,env=body.worker_launch(args,MODULE)
        for arm in ARMS:
            result_path=args.folder/f"{arm}.json"
            if result_path.exists():
                result=read(result_path)
                if result["commitment"]!=sha((args.folder/"method.json").read_bytes()):
                    raise ValueError("resume lawfully from the original frozen cohort")
            else:
                validator=body.Verifier(public,private)
                with subprocess.Popen([*command,"--arm",arm],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      bufsize=1,text=True,env=env) as subject:
                    try:
                        if body.receive(subject.stdout)!={"isolated":True}:
                            raise ValueError("learner could open private assessment data")
                        while "submission" not in (message:=body.receive(subject.stdout)):
                            body.send(subject.stdin,validator.receipt(message))
                        score=validator.finish(message["submission"])
                    except BaseException:
                        subject.terminate()
                        raise
                    finally:
                        subject.stdin.close()
                    if subject.wait(timeout=30):
                        raise RuntimeError("the isolated model did not finish")
                measured=raw_stats(message)
                if arm.startswith("physical") and not measured["forwards"]:
                    raise ValueError("no physical inference")
                if arm in ("physical-unique","physical-both") and measured["duplicates"]:
                    raise ValueError("duplicate verification crossed the configured arm")
                result={"commitment":sha((args.folder/"method.json").read_bytes()),
                        "score":score,"meter":measured,"raw":message}
                save_json(result_path,result)
            ledger[arm]=result
            print(seed,arm,result["score"],result["meter"],flush=True)
        all_runs[str(seed)]=ledger
    totals={a:dict(sum((Counter({**x[a]["score"],**x[a]["meter"]}) for x in all_runs.values()),Counter()))
            for a in ARMS}
    save_json(base/"result.json",{"phase":"paired-physical-support-identity-development",
                                  "cohorts":all_runs,"totals":totals})
    print(totals,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("prepare","worker","execute"))
    for key in ("folder","model","adapter","launcher","wheels","nvidia","torch","scratch"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--arm",choices=ARMS)
    args=cli.parse_args()
    args.folder=args.folder.resolve()
    args.cycles=20
    if args.mode=="prepare":
        target=args.folder
        for seed in SEEDS:
            args.folder=target/str(seed)
            body.prepare(args,commitment(seed))
    elif args.mode=="worker":
        args.stop_at=None
        args.resume=None
        body.worker(args,PurchaseControl(args.arm).step if args.arm.startswith("physical") else None)
    else:
        execute(args)


if __name__=="__main__":
    main()
