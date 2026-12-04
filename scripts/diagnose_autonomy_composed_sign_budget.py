"""Construction of the offline feedback frontier for the four fixed first choices."""

from argparse import ArgumentParser
from pathlib import Path

from scripts.autonomy_composed_acquisition import EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_sign_selection import REFERENCE
from scripts.run_autonomy_composed_feedback import ARCHIVES
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


def stop_at(path):
    attained=path["attainment"]
    return None if attained is None else attained[1]


def correct(path):
    return sum(r[1]==r[2] for r in path["records"])


def combine(frontier, choices):
    joined={}
    for a,b in frontier:
        for next_fee,next_correct in choices:
            cost=a+next_fee
            joined[cost]=max(joined.get(cost,-1),b+next_correct)
    best=-1
    result=[]
    for cost,score in sorted(joined.items()):
        if score>best:
            result.append((cost,score))
            best=score
    return result


def calculate(rows, layout_only):
    baseline_fee,baseline_correct,eligible_count,delta_local=0,0,0,0
    frontier=[(0,0)]
    outside=0
    for history in rows:
        original=history["arms"][REFERENCE]["attainment"]
        assert len(original)==EPOCHS
        chosen={e for e in (history["layouts"] if layout_only else range(EPOCHS)) if original[e] is not None}
        baseline_fee+=sum(original[j][1] for j in chosen)
        unseen=chosen.copy()
        for case in history["cases"]:
            phase=case["clock"]//PERIOD
            if phase not in chosen:
                continue
            chosen_path=case["plain"][case["choices"][REFERENCE]]
            choices=[(stop_at(path),correct(path)) for path in case["plain"] if stop_at(path) is not None]
            cost,score=stop_at(chosen_path),correct(chosen_path)
            assert cost==original[phase][1] and (cost,score) in choices
            delta_local+=cost-min(next_fee for next_fee,next_score in choices if next_score>=score)
            frontier=combine(frontier,choices)
            baseline_correct+=score
            eligible_count+=1
            unseen.remove(phase)
        outside+=sum(original[e][1] for e in unseen)
    best_fee=min(c for c,s in frontier if s>=baseline_correct)+outside
    hard_min=min(c for c,_ in frontier)+outside
    budget=4*baseline_fee//5
    maximal_at_budget=max((s for c,s in frontier if c+outside<=budget),default=None)
    return {"layout_only":layout_only,"cases":eligible_count,"baseline_all_attained_feedback":baseline_fee,
            "baseline_count_on_modified_periods":baseline_correct,"outside_fixed_feedback":outside,
            "per_period_no_loss_feedback_saved":delta_local,
            "least_feedback_no_total_accuracy_loss":best_fee,
            "relative_saving_no_accuracy_loss":round(100*(baseline_fee-best_fee)/baseline_fee,8),
            "least_feedback_any_first":hard_min,"twenty_percent_feedback_budget":budget,
            "at_twenty_percent_maximum_correct":maximal_at_budget,
            "frontier":[[c+outside,s] for c,s in frontier],"whole_flow_task_denominator":STEPS*len(rows)}


def evaluate(root,archives):
    definition=read(root/"design.json")
    prior=[]
    for name,path in zip(ARCHIVES,archives,strict=True):
        assert sha(path/"input.json")==definition["parents"][name]["input.json"]
        prior.extend(read(root/f"{name}-{seed}.json") for seed in read(path/"method.json")["seeds"])
    fresh=[read(root/f"program-{seed}.json") for seed in definition["seeds"]]
    return {stage:{"all":calculate(rows,False),"layout":calculate(rows,True)}
            for stage,rows in (("physical",prior),("program",fresh))}


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--archive",action="append",type=Path,required=True)
    a=p.parse_args()
    result=evaluate(a.study,a.archive)
    store(a.out,result)
    for stage,sets in result.items():
        for name,result in sets.items():
            print(stage,name,{k:v for k,v in result.items() if k!="frontier"},flush=True)
