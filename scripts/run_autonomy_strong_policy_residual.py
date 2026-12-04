#!/usr/bin/env python3
"""Learn when to improve on the highest-performing short-risk reference."""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import subprocess

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts.run_autonomy_delayed_skill_return import CODE, OPS, SIGN, run, world
from scripts.run_autonomy_long_term_distillation import descriptor
from scripts.run_autonomy_predictive_budget import CUTS, MASKS, future_guidance, plan
from scripts.train_h1_audit_histories import save_json

FIT = range(105501, 105511)
TUNE = range(105521, 105527)
VALID = range(105531, 105543)
THRESHOLDS = (.00, .25, .60, 1.20, 2.00)
ARMS = ("short", "balanced", "unconditional", "learned")
SOURCES = ("docs/autonomy-strong-policy-residual.md", "scripts/run_autonomy_strong_policy_residual.py",
           "scripts/run_autonomy_delayed_skill_return.py", "scripts/run_autonomy_predictive_budget.py")


def exposed(age, params, used, context, action, control):
    phase = descriptor(age, params, used, context)
    option = 9 if action is None else action
    reference = 9 if control is None else control
    possible = np.zeros(OPS + 2)
    fallback = np.zeros(OPS + 2)
    possible[option] = 1.
    fallback[reference] = 1.
    success = params.sum(axis=1)
    if 1 <= option <= OPS:
        yes = ((SIGN[:, option - 1] + 1) // 2) @ success
        choice = (context[0][option-1], abs(yes - .5), params.max())
    else:
        choice = (0., 0., params.max())
    return np.r_[phase, possible, fallback, choice]


def current_values(current, clock, weights):
    phase = clock // 25 % 4
    responses = [weights[None] * np.where(mask,.999,.001) for mask in MASKS]
    shapes = np.concatenate(responses,axis=0)
    distribution = shapes.reshape(len(shapes), -1) @ current[phase]
    best = distribution.reshape(len(distribution), -1, CODE).max(axis=-1).mean(axis=1)
    return np.asarray([best[k:n].sum() for k, n in zip(CUTS[:-1],CUTS[1:],strict=True)])


def inspect(current, later, tape):
    ordinary = partial(plan, current, later, (.0,.06), "short")
    visited = {}

    def state(clock, params, used, context, selected):
        utility = current_values(current,clock,params)
        strongest = np.argsort(-utility,kind="stable")
        options = tuple(dict.fromkeys([selected,None,0,*map(int,strongest[:3])]))
        visited[clock] = (options, [exposed(clock,params,used,context,choice,selected) for choice in options])
    base = run(tape,"phase-rule",(.35,.25,.17),policy=ordinary,observe=state)
    labels = tape[1]
    wins = np.equal(base["first"],labels).astype(int)
    observations = []
    rewards = []
    simulations = 1
    for gate, (options, vectors) in visited.items():
        for decision, features in zip(options,vectors,strict=True):
            if decision == options[0]:
                effect = 0.
            else:
                def override(step, params, used, load):
                    if step == gate:
                        return decision
                    return ordinary(step,params,used,load)
                case = run(tape,"phase-rule",(.35,.25,.17),policy=override)
                delta = np.equal(case["first"],labels).astype(int) - wins
                onward = min(len(delta),gate+100)
                effect = float(delta[gate:onward].sum() + .25 * delta[onward:].sum()
                               - .20 * (case["paid"]-base["paid"]))
                simulations += 1
            observations.append(features)
            rewards.append(effect)
    return observations,rewards,simulations*len(labels)


def strategy(current,later,model,threshold,clock,params,used,context):
    baseline = plan(current,later,(0.,.06),"short",clock,params,used,context)
    strength = current_values(current,clock,params)
    moves = np.argsort(-strength,kind="stable")[:3]
    options = list(dict.fromkeys([baseline,None,0,*map(int,moves)]))
    known = np.stack([exposed(clock,params,used,context,chosen,baseline) for chosen in options])
    advantage = model.predict(known)
    winner = int(advantage.argmax())
    return options[winner] if advantage[winner] - advantage[0] > threshold else baseline


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if subprocess.check_output(["git","status","--porcelain","--",*SOURCES],text=True).strip():
        raise ValueError("freeze strongest control and prospective comparison")
    current,later=future_guidance()
    states,goals,cost=[],[],0
    for key in FIT:
        inputs,reward,work=inspect(current,later,world(key,8))
        states.extend(inputs)
        goals.extend(reward)
        cost+=work
        print(key,len(inputs),work,flush=True)
    boosted=HistGradientBoostingRegressor(max_iter=105,max_leaf_nodes=12,min_samples_leaf=22,
                                          l2_regularization=4.,random_state=105500)
    boosted.fit(np.asarray(states),np.asarray(goals))
    tuning=[]
    for boundary in THRESHOLDS:
        arm=partial(strategy,current,later,boosted,boundary)
        score=[run(world(k,12),"phase-rule",(.35,.25,.17),policy=arm) for k in TUNE]
        tuning.append(sum(r["correct"]-.20*r["paid"] for r in score))
    boundary=THRESHOLDS[int(np.argmax(tuning))]
    modes={
        "short":partial(plan,current,later,(0.,.06),"short"),
        "balanced":partial(plan,current,later,(.6,.12),"balanced"),
        "unconditional":partial(strategy,current,later,boosted,0.),
        "learned":partial(strategy,current,later,boosted,boundary),
    }
    report={}
    for key in VALID:
        data=world(key,20)
        report[str(key)]={a:run(data,"phase-rule",(.35,.25,.17),policy=fn) for a,fn in modes.items()}
        print(key,{a:r["correct"] for a,r in report[str(key)].items()},flush=True)
    totals={a:{k:sum(r[a][k] for r in report.values()) for k in ("correct","old","paid")} for a in ARMS}
    save_json(args.output,{"phase":"strong-reference-residual-development","fit_cost_task_equivalents":cost,
                           "tuning":tuning,"decision_threshold":boundary,"observations":len(goals),
                           "positive_counterfactuals":sum(v>0 for v in goals),"summary":totals,"runs":report})
    print(boundary,totals)


if __name__=="__main__":
    main()
