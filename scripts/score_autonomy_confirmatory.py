#!/usr/bin/env python3
"""Aggregate independently scored autonomy histories under frozen paired endpoints."""
from __future__ import annotations

import argparse
import hashlib
from math import isfinite
from pathlib import Path

import numpy as np

from scripts.run_targeted_table_schedule import read
from scripts.train_h1_audit_histories import save_json

ENDPOINTS=("first","warmed_closed_book","reset_closed_book","old_at_stable","old_at_end",
           "protocol_candidate","protocol_controls")
CONTROL_CLASSES={"fixed","random","rule","strong"}
TOLERANCE=1e-12
EXPANSION={"cycle_count":40,"tasks_per_cycle":25,"first_answer_count":1000}
RESOURCE_KINDS={"verifier_requests","inference_tokens","training_tokens","gate_queries",
                "gpu_seconds","private_params","archive_bytes"}


def checked_proportion(num,denom):
    if type(num) is not int or type(denom) is not int or not 0<=num<=denom or denom<=0:
        raise ValueError("counts must be integer successes over positive exposures")
    return num/denom


def one_history(row,leader,comparisons,quota):
    counts=row["endpoints"]
    if set(counts)!=set(ENDPOINTS):
        raise ValueError("audit did not return all predeclared endpoints")
    arms=counts["first"]
    if set(arms)!={leader,*comparisons}:
        raise ValueError("audit lost a candidate or predeclared comparator")
    for int_count in arms.values():
        checked_proportion(int_count,quota)
    retention={family:row for family,row in counts["old_at_stable"].items()}
    old=counts["old_at_end"]
    if set(old)!=set(retention) or not old:
        raise ValueError("missing before/after retention family")
    if any(old[k][1]!=retention[k][1] for k in old):
        raise ValueError("old skill retention exposures differ")
    deterioration={family:checked_proportion(*retention[family])-checked_proportion(*old[family]) for family in old}
    if counts["warmed_closed_book"][1]!=counts["reset_closed_book"][1]:
        raise ValueError("parameter intervention exposures differ")
    causal=checked_proportion(*counts["warmed_closed_book"])-checked_proportion(*counts["reset_closed_book"])
    return [(arms[leader]-arms[c])/quota for c in comparisons],causal,deterioration


def paired_matrix_interval(data,seed,draws):
    if draws<1000:
        raise ValueError("insufficient prespecified bootstrap draws")
    rng=np.random.default_rng(seed)
    sample=rng.integers(0,len(data),size=(draws,len(data)))
    observed=data.mean(axis=0)
    distribution=data[sample].mean(axis=1).min(axis=1)
    return observed,np.quantile(distribution,[.025,.975]).tolist()


def evaluate(plan,evidence):
    if plan["phase"]!="confirmation" or evidence["phase"]!="independent-confirmation":
        raise ValueError("development must not be scored as confirmation")
    if evidence["locked_plan_sha256"]!=plan["plan_sha256"]:
        raise ValueError("audit did not bind to this plan")
    if plan["frozen_at_unix"]>=evidence["generated_at_unix"]:
        raise ValueError("audit stimuli predate the method freeze")
    if plan["first_answer_count"]!=500 or plan["support_counts"]!=[0,1,2,4,8,16]:
        raise ValueError("main audit has an invalid task or q-shot contract")
    if plan["cycle_count"]!=20 or plan["expansion"]!=EXPANSION:
        raise ValueError("freeze the specified 20-cycle primary and 40-cycle expansion before evaluation")
    minimum_savings=plan["required_protocol_savings"]
    if type(minimum_savings) not in (int,float) or not .20<=minimum_savings<=1:
        raise ValueError("the frozen protocol saving threshold must be at least 20 percent")
    history=plan["history_ids"]
    if len(history)<10 or len(set(history))!=len(history):
        raise ValueError("planned independent histories are incomplete or duplicated")
    results=evidence["histories"]
    if set(results)!=set(history):
        raise ValueError("cannot substitute or drop planned histories")
    leader=plan["candidate"]
    comparisons=plan["comparators"]
    if len(comparisons)<5 or set(comparisons.values())!=CONTROL_CLASSES or leader in comparisons:
        raise ValueError("predeclared primary comparator classes or conditions incomplete")
    baseline_list=list(comparisons)
    protocol_list=plan["support_comparators"]
    if not protocol_list or len(set(protocol_list))!=len(protocol_list) or leader in protocol_list:
        raise ValueError("freeze a complete unique set of new-protocol comparator names")
    caps=plan["per_history_caps"]
    if not RESOURCE_KINDS<=caps.keys() or any(type(limit) not in (int,float) or not isfinite(limit) or limit<0 for limit in caps.values()):
        raise ValueError("matching requires a nonempty and finite resource contract")
    effects=[]
    causal=[]
    retained={}
    feedback=[]
    for item in history:
        row=results[item]
        if row["human_model_interventions"]!=0:
            raise ValueError("independent learner had manual evaluation interventions")
        for arm,ledger in row["cost"].items():
            if arm not in {leader,*baseline_list} or not caps.keys()<=ledger.keys():
                raise ValueError("audit ledger lost a frozen arm or shared resource")
            for key,limit in caps.items():
                measured=ledger[key]
                if type(measured) not in (int,float) or not isfinite(measured) or not 0<=measured<=limit:
                    raise ValueError("audit exceeded a matched cap")
        if set(row["cost"])!={leader,*baseline_list}:
            raise ValueError("budget ledger lacks an arm")
        pairs,benefit,deterioration=one_history(row,leader,baseline_list,plan["first_answer_count"])
        effects.append(pairs)
        causal.append(benefit)
        for group,delta in deterioration.items():
            retained.setdefault(group,[]).append(delta)
        rowq=row["endpoints"]
        support=max(plan["support_counts"])
        reference_q=rowq["protocol_controls"]
        if set(reference_q)!=set(protocol_list):
            raise ValueError("new protocol lost a predeclared feedback comparator")
        fees=[rowq["protocol_candidate"],*(reference_q[name] for name in protocol_list)]
        valid_fees={*plan["support_counts"],support+1}
        if any(type(k) is not int or k not in valid_fees for k in fees):
            raise ValueError("q estimates do not use the frozen censor rule")
        feedback.append(fees)
    diff,ci=paired_matrix_interval(np.asarray(effects),plan["bootstrap_seed"],plan["bootstrap_draws"])
    states={k:float(np.mean(values)) for k,values in retained.items()}
    old_mean=float(np.mean([item for values in retained.values() for item in values]))
    feedback_matrix=np.asarray(feedback,dtype=float)
    costs=feedback_matrix.mean(axis=0)
    reached=(feedback_matrix<=support).sum(axis=0)
    relative={name:(1-float(costs[0]/costs[i]) if costs[i] else None)
              for i,name in enumerate(protocol_list,1)}
    best_column=1+int(np.argmin(costs[1:]))
    best_protocol=protocol_list[best_column-1]
    minimum_cost=costs[best_column]
    saved=1-float(costs[0]/minimum_cost) if minimum_cost else None
    joint=(feedback_matrix[:,0]<=support)&(feedback_matrix[:,best_column]<=support)
    both_reached=int(joint.sum())
    attained_saved=None
    if both_reached:
        actual_candidate,actual_control=feedback_matrix[joint][:,[0,best_column]].sum(axis=0)
        if actual_control:
            attained_saved=1-float(actual_candidate/actual_control)
    comparable=reached[0]>=reached[best_column] and both_reached>0
    support_met=(comparable and attained_saved is not None and attained_saved>=minimum_savings-TOLERANCE
                 and saved is not None and saved>=minimum_savings-TOLERANCE)
    parameter=float(np.mean(causal))
    gates={"cumulative":float(diff.min())>=.05-TOLERANCE and ci[0]>0,"closed_book":parameter>0,
           "retention":old_mean<=.03+TOLERANCE,"support":bool(support_met)}
    return {"difference_pp":{k:100*float(v) for k,v in zip(baseline_list,diff,strict=True)},
            "per_history_effect_pp":(100*np.asarray(effects)).tolist(),
            "worst_comparator_interval_pp":[100*v for v in ci],"closed_book_delta_pp":100*parameter,
            "old_mean_drop_pp":100*old_mean,"old_family_drop_pp":{k:100*v for k,v in states.items()},
            "worst_old_family":max(states,key=states.__getitem__),
            "mean_restricted_feedback":{"candidate":float(costs[0]),"controls":{name:float(costs[i]) for i,name in enumerate(protocol_list,1)}},
            "protocol_histories_reached":{"candidate":int(reached[0]),"controls":{
                name:int(reached[i]) for i,name in enumerate(protocol_list,1)}},
            "protocol_total_histories":len(history),
            "strongest_protocol_control":best_protocol,"feedback_fraction_saved_by_control":relative,
            "feedback_fraction_saved":saved,"jointly_attained_histories":both_reached,
            "feedback_fraction_saved_when_both_attain":attained_saved,
            "comparable_attainment":bool(comparable),"gates":gates,
            "metric_gates_passed":all(gates.values()),
            "expansion":{"design":EXPANSION,"primary_metric_gates_met":all(gates.values())}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--independent-ledger",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    plan=read(args.plan)
    plan["plan_sha256"]=hashlib.sha256(args.plan.read_bytes()).hexdigest()
    result=evaluate(plan,read(args.independent_ledger))
    save_json(args.output,result)
    print(result["gates"])


if __name__=="__main__":
    main()
