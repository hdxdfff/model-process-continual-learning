"""Audit every paired response and find fixed-prefix attainable outcomes."""

from argparse import ArgumentParser
from pathlib import Path

from scripts.autonomy_composed_acquisition import CLOCK, DELAY, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_rank import TARGET, independent_answer, make_world
from scripts.diagnose_autonomy_composed_sign_budget import combine
from scripts.run_autonomy_composed_feedback import ARCHIVES
from scripts.run_autonomy_composed_full_frontier import CHOICES, SECOND
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_composed_feedback import causal_rows
from scripts.verify_autonomy_verified_value_replay import read, sha


MODES=("fixed-first", "fixed-second-rule","both-paid","optional-second")


def combine_window(case, route, last):
    return route["before_second"]+last["records"],route["panels"]+last["panels"]


def choices_for(case, mode):
    for route in case["routes"]:
        if mode=="fixed-first" and route["initial"]!=case["rule_first"]:
            continue
        for last in route["branches"]:
            if mode in MODES[:3] and last["choice"]<0:
                continue
            if mode=="fixed-second-rule" and last["choice"]!=route["rule_second"]:
                continue
            yield route,last


def current(case):
    r=case["routes"][case["rule_first"]]
    return r,r["branches"][r["rule_second"]+1]


def correct(records):
    return sum(row[1]==row[2] for row in records)


def check_case(base, case, gold, cert, weak_errors):
    begin=case["clock"]
    e=begin//PERIOD
    assert begin%PERIOD==CLOCK[0]
    assert [r["initial"] for r in case["routes"]]==list(CHOICES)
    assert len(case["first_features"])==5
    assert case["rule_first"]==min(CHOICES,key=lambda v:case["first_features"][v+1][-2])
    ref=base["attainment"][e]
    cnt=0
    for r in case["routes"]:
        assert [b["choice"] for b in r["branches"]]==list(SECOND)
        assert len(r["before_second"])==CLOCK[1]-CLOCK[0]
        assert r["rule_second"]==min(CHOICES,key=lambda v:r["second_features"][v+1][-2])
        for b in r["branches"]:
            records,panels=combine_window(case,r,b)
            assert len(records)==len(panels)==PERIOD-CLOCK[0]
            a={row[0]:row[1] for row in records}
            held=ref if ref is not None and ref[0]<begin else None
            paid=0
            for j,record in enumerate(records):
                t,ans,ok,bit,choice,label=record
                assert t==begin+j and ok==gold[t]
                clock=t%PERIOD
                previous=t-DELAY
                expected=(None if previous<0 else
                          ((a.get(previous,base["records"][previous][1])==gold[previous]) ^
                           (previous in weak_errors)))
                assert bit==expected
                if clock in CLOCK:
                    expected_choice=r["initial"] if clock==CLOCK[0] else b["choice"]
                    assert choice==expected_choice
                    assert label==(None if choice<0 else cert[str(t)][choice])
                    paid+=int(choice>=0)
                else:
                    assert choice is None and label is None
                if held is None and panels[j]>=TARGET:
                    received=t-max(e*PERIOD,DELAY)+1
                    held=[t,max(0,received)+paid]
                cnt+=1
            assert held==b["attainment"]
            assert paid==2-int(b["choice"]<0)
    r,l=current(case)
    assert len(case["root"])==64 and r["prefix"]
    path,_=combine_window(case,r,l)
    assert path==base["records"][begin:begin-CLOCK[0]+PERIOD] and l["attainment"]==ref
    return cnt


def frontier(rows, mode, layout):
    anchors=0
    before=0
    cnt_cert_options=0
    baseline_fee=0
    options=[]
    physical_upper=0
    attained_reference=0
    for history in rows:
        baseline=history["rule"]
        before+=baseline["scores"]["first"]
        fee_periods=set(history["layout"] if layout else range(EPOCHS))
        for case in history["cases"]:
            e=case["clock"]//PERIOD
            ref=baseline["attainment"][e]
            required=ref is not None
            attained_reference+=int(required)
            costed=required and e in fee_periods
            baseline_fee+=ref[1] if costed else 0
            bestable=[]
            for r,row in choices_for(case,mode):
                hit=correct(r["before_second"])+correct(row["records"])
                attained=row["attainment"]
                if required and attained is None:
                    continue
                charge=attained[1] if costed else 0
                bestable.append((charge,hit))
            cnt_cert_options+=len(bestable)
            assert bestable
            default_path,_=combine_window(case,*current(case))
            anchors+=correct(default_path)
            if costed:
                options.append(bestable)
            else:
                physical_upper+=max(h for _,h in bestable)
    fixed_outside=before-anchors
    points=[(0,fixed_outside+physical_upper)]
    for branch in options:
        points=combine(points,branch)
    budget=4*baseline_fee//5
    all_tasks=len(rows)*STEPS
    target=before+(5*all_tasks+99)//100
    with_budget=max((hit for fee,hit in points if fee<=budget),default=None)
    needed=min((fee for fee,hit in points if hit>=target),default=None)
    lowest=min((fee for fee,hit in points if hit>=before),default=None)
    maximum=points[-1][1]
    return {"histories":len(rows),"positions":len(rows)*EPOCHS,"admissible_branches":cnt_cert_options,
            "required_attainment":attained_reference,"baseline":[before,all_tasks],
            "fixed_opening_and_other_answers":fixed_outside,"baseline_feedback":baseline_fee,
            "max_correct":maximum,"max_gain_pp":round(100*(maximum-before)/all_tasks,8),
            "equal_accuracy_min_feedback":lowest,
            "equal_accuracy_saving_pct":round(100*(1-lowest/baseline_fee),8),
            "target_correct":target,"twenty_percent_feedback_cap":budget,
            "max_correct_on_cap":with_budget,"min_feedback_at_target":needed,
            "joint_possible":bool(with_budget is not None and with_budget>=target),
            "attainable_frontier":points}


def strata(study, archives):
    cfg=read(study/"plan.json")
    for f,h in read(study/"input.json").items():
        assert sha(study/f)==h
    histories= {"physical":[],"program":[]}
    for cohort,p in (*zip(ARCHIVES,archives,strict=True),("program",study)):
        if cohort=="program":
            seeds=cfg["seeds"]
            errors=cfg["faults"]
        else:
            origin=read(p/"method.json")
            seeds=origin["seeds"]; errors=origin["errors"]
            for f,h in cfg["parents"][cohort].items():
                assert sha(p/f)==h
        nonce=read(p/"draw.json")["nonce"]
        for seed in seeds:
            r=read(study/f"{cohort}-{seed}.json")
            assert seed==r["seed"] and r["cohort"]==cohort and r["error_count"]==errors[str(seed)]
            yield cohort,r,nonce


def audit(study,archives):
    h={"physical":[],"program":[]}
    checks=0
    for kind,row,nonce in strata(study,archives):
        w,truth=make_world(row["seed"],nonce,row["error_count"])
        expected=[independent_answer(x,truth) for x in w["tasks"]]
        cert={t:[independent_answer(x,truth) for x in cards] for t,cards in w["offer"].items()}
        faults=set(truth["flipped"])
        causal_rows(row["rule"],expected,faults,cert)
        assert [case["clock"] for case in row["cases"]]==[n*PERIOD+CLOCK[0] for n in range(EPOCHS)]
        for case in row["cases"]:
            checks+=check_case(row["rule"],case,expected,cert,faults)
        h["program" if kind=="program" else "physical"].append(row)
    outputs={}
    for batch,rows in h.items():
        outputs[batch]={mode:{"new_layout":frontier(rows,mode,True),"all":frontier(rows,mode,False)}
                        for mode in MODES}
    return {"commitment":sha(study/"input.json"),"checked_path_records":checks,
            "tranches":outputs,"roles":{"primarily_same_purchases":"both-paid","wait_cap":"optional-second",
                                        "relative_to":"passage-rule"}}


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("study",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--archive",action="append",type=Path,required=True)
    p=a.parse_args()
    result=audit(p.study,p.archive)
    store(p.out,result)
    for cohort, rows in result["tranches"].items():
        for arm,old in rows.items():
            for which,s in old.items():
                print(cohort,arm,which,{k:s[k] for k in ("baseline","baseline_feedback","max_correct","max_gain_pp",
                                                       "equal_accuracy_min_feedback","equal_accuracy_saving_pct",
                                                       "max_correct_on_cap","min_feedback_at_target","joint_possible")},
                      flush=True)
