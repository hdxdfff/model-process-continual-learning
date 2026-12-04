#!/usr/bin/env python3
"""Use privileged retrospective schedule search only to diagnose available control headroom."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import numpy as np

from scripts.run_autonomy_delayed_skill_return import run,world
from scripts.train_h1_audit_histories import save_json

SEEDS=tuple(range(101901,101909))
ATTEMPTS=150
FILES=("docs/autonomy-offline-budget-diagnostic.md","scripts/run_autonomy_offline_budget_diagnostic.py",
       "scripts/run_autonomy_delayed_skill_return.py")


def diagnosis(seed,cycles=20,attempts=ATTEMPTS):
    task=world(seed,cycles)
    rng=np.random.default_rng(seed)
    fixed=run(task,"phase-rule",(.35,.25,.17))
    entries=sorted(task[3])
    present=dict(fixed["purchases"])
    current=fixed
    visited=[]
    for attempt in range(attempts):
        substitute=dict(present)
        chosen=int(rng.choice(entries))
        block=chosen//100
        living=[step for step in present if step//100==block]
        if chosen in present:
            if rng.random()<.25:
                del substitute[chosen]
            else:
                substitute[chosen]=int(rng.integers(9))
        else:
            if len(living)==5:
                del substitute[int(rng.choice(living))]
            substitute[chosen]=int(rng.integers(9))
        measured=run(task,"phase-rule",(.35,.25,.17),substitute)
        visited.append({"attempt":attempt,"first_correct":measured["correct"],"paid":measured["paid"],
                        "changed":sum(present.get(k)!=substitute.get(k) for k in set(present)|set(substitute))})
        if measured["correct"]-.01*measured["paid"]>current["correct"]-.01*current["paid"]:
            current=measured
            present=substitute
    return {"baseline":fixed,"privileged":current,"search_records":visited,
            "privileged_schedule":present,"simulation_first_answers":25*cycles*(1+attempts)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if subprocess.check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("freeze the privileged diagnostic separately")
    history={str(seed):diagnosis(seed) for seed in SEEDS}
    hits={arm:sum(row[arm]["correct"] for row in history.values()) for arm in ("baseline","privileged")}
    total_cost=sum(row["simulation_first_answers"] for row in history.values())
    save_json(args.output,{"phase":"privileged-development-diagnostic","results":hits,"simulation_steps":total_cost,"runs":history})
    print(hits,total_cost)


if __name__=="__main__":
    main()
