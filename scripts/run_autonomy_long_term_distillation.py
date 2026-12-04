#!/usr/bin/env python3
"""Turn retrospective training supervision into a lawful prospective policy."""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import subprocess

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts.run_autonomy_delayed_skill_return import OPS,SIGN,choose,run,world
from scripts.run_autonomy_offline_budget_diagnostic import diagnosis
from scripts.train_h1_audit_histories import save_json

FIT=tuple(range(101941,101973))
TUNE=tuple(range(101981,101993))
VALID=tuple(range(102001,102021))
WEIGHTS=(0.,.15,.25,.4,.65,.85)
ARM=("phase-rule","expected","direct-learned","hybrid")
FILES=("docs/autonomy-learned-long-term-distillation.md","scripts/run_autonomy_long_term_distillation.py",
       "scripts/run_autonomy_delayed_skill_return.py","scripts/run_autonomy_offline_budget_diagnostic.py")


def descriptor(clock,params,used,context):
    usage,delay=context
    p=params.sum(axis=1)
    conditional=((SIGN+1)/2).T@p
    encoding=params.sum(axis=0)
    entropy=-np.sum(encoding*np.log(np.maximum(encoding,1e-12)))
    phase=np.eye(4)[clock//25%4]
    vector=np.r_[clock%25/25,clock%100/100,used/5,delay/9,phase,encoding.max(),entropy,
                 conditional,usage,conditional*usage,(1-conditional)*usage]
    return vector


def program(learner,alpha,clock,params,used,context):
    dtype=descriptor(clock,params,used,context)
    raw=learner.predict_proba(dtype[None,:])[0]
    model=np.zeros(10)
    model[learner.classes_.astype(int)]=raw
    fallback=choose(clock,params,used,"phase-rule",context,(.35,.25,.17))
    mixed=alpha*model
    mixed[9 if fallback is None else fallback]+=1-alpha
    selected=int(mixed.argmax())
    return None if selected==9 else selected


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if subprocess.check_output(["git","status","--porcelain","--",*FILES],text=True).strip():
        raise ValueError("freeze the chronology of development schedules")
    features=[]
    targets=[]
    cost=0
    for seed in FIT:
        dataset=world(seed,8)
        lesson=diagnosis(seed,cycles=8,attempts=110)
        cost+=lesson["simulation_first_answers"]
        def observe(clock,beta,paid,load,action):
            features.append(descriptor(clock,beta,paid,load).tolist())
            targets.append(9 if action is None else action)
        journey=run(dataset,"phase-rule",(.35,.25,.17),preset=lesson["privileged_schedule"],observe=observe)
        if journey["first"]!=lesson["privileged"]["first"]:
            raise ValueError("training rollout differs from the designated supported trace")
    model=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=11,min_samples_leaf=18,l2_regularization=4,
                                         random_state=101940).fit(np.asarray(features),np.asarray(targets))
    tuning=[world(seed,8) for seed in TUNE]
    metrics=[]
    for alpha in WEIGHTS:
        results=[run(t,"phase-rule",(.35,.25,.17),policy=partial(program,model,alpha)) for t in tuning]
        metrics.append(sum(r["correct"]-.11*r["paid"] for r in results))
    mixture=WEIGHTS[int(np.argmax(metrics))]
    report={}
    for seed in VALID:
        t=world(seed,20)
        report[str(seed)]={"phase-rule":run(t,"phase-rule",(.35,.25,.17)),
                           "expected":run(t,"expected",(.35,.25,.17)),
                           "direct-learned":run(t,"phase-rule",(.35,.25,.17),policy=partial(program,model,1.)),
                           "hybrid":run(t,"phase-rule",(.35,.25,.17),policy=partial(program,model,mixture))}
    totals={arm:{key:sum(record[arm][key] for record in report.values()) for key in ("correct","old","paid")} for arm in ARM}
    save_json(args.output,{"learned_features":features,"learned_actions":targets,"offline_dev_cost":cost,"weights":WEIGHTS,
                           "tune":metrics,"selected_weight":mixture,"totals":totals,"runs":report})
    print(len(features),cost,mixture,totals)


if __name__=="__main__":
    main()
