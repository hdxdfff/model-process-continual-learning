"""Recompute the lawful feedback, storage, and scoring ledgers from raw study traces."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random


from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

CAPACITY=8
OLD_SLOTS={0,4,8}


def compute(form, x, actual):
    for slot in form:
        scale,offset=actual[int(slot)]
        x=(scale*x+offset)%5
    return x


def public_input(row, allowed):
    task=row["task"]
    form="".join(str(allowed.index(letter)) for letter in task["program"])
    if task["domain"]=="tool":
        return form,task["value"]
    assert task["domain"]=="table"
    return form,dict(task["rows"])[task["target_row"]]


def update(items,stamp,key,value,evicted):
    if key not in items and len(items)==CAPACITY:
        assert evicted in items and evicted not in OLD_SLOTS
        del items[evicted]
    else:
        assert evicted is None
    items[key]=list(value),stamp
    assert len(items)<=CAPACITY


def recompute(seed, frames, trace):
    carry, stored, repeated={}, {}, []
    certainty={}
    aggregate=Counter()
    for p,(frame,row) in enumerate(zip(frames,trace["cycles"],strict=True)):
        awaiting=None
        state=Counter()
        for t,(task,event) in enumerate(zip(frame["tasks"],row["ticks"],strict=True)):
            clock=25*p+t
            expected=carry.pop(clock,None)
            arrivals=event["arrivals"]
            assert arrivals==([expected] if expected is not None else [])
            form,x=public_input(task,frame["aliases"])
            outcome=compute(form,x,frame["legacy"] if task["old"] else frame["current"])
            assert outcome==task["gold"]
            assert isinstance(event["answer"],int) and 0<=event["answer"]<5
            hit=int(event["answer"]==outcome)
            state.update(first=hit,old=int(task["old"])*hit,bad=int(task["bad"]),released=len(arrivals))
            if task["notice"] is not None:
                carry[clock+5]=[p,task["old"],form,x,task["notice"]]
            proof=event.get("proof")
            if proof is None:
                assert awaiting is None
                continue
            port,kind,value=proof
            key=frame["slots"][port]
            scale,offset=frame["current"][port]
            if kind=="slope":
                assert awaiting is None and t in (0,7,14) and value==scale
                awaiting=port,scale
                continue
            assert kind=="sum" and awaiting==(port,scale) and value==(scale+2*offset)%5
            awaiting=None
            update(stored,p,key,(scale,offset),event["evicted"])
            state["certificates"]+=1
            if key in certainty:
                prior,values=certainty[key]
                repeated.append([key,prior,p,values==(scale,offset)])
            certainty[key]=p,(scale,offset)
        assert awaiting is None
        panel=tuple((form,x) for form in DEV for x in range(5))
        ids=Random((seed^0x176311)+p).sample(range(len(panel)),24)
        wins=sum(row["end_panel"][i]==compute(*panel[i],frame["current"]) for i in ids)
        state.update(qualified=int(wins>=18),panel_correct=wins)
        assert wins==row["qualification"]
        proposal=row.get("ordinary_write")
        if proposal is not None:
            key=frame["slots"][proposal["role"]]
            assert key not in OLD_SLOTS
            update(stored,p,key,proposal["atom"],proposal["evicted"])
            state["ordinary_writes"]+=1
        assert [[part,*stored[part]] for part in sorted(stored)]==row["stored"]
        assert all(row["counts"].get(k,0)==v for k,v in state.items())
        aggregate.update(state)
    assert aggregate["certificates"]==16
    aggregate.update(paid=2*aggregate["certificates"],primitives=4*aggregate["certificates"])
    assert all(trace["scores"].get(k,0)==v for k,v in aggregate.items())
    return aggregate,repeated


def groups(scope,path):
    result=read(path)
    entries=result["runs"]
    if scope=="recurrence":
        return result["evaluation_seeds"],[p["arms"] for p in entries],result["totals"]
    if scope=="survival":
        return result["seeds"],[p["simulation"] for p in entries],result["totals"]
    if scope=="calibration":
        return result["seeds"],[{"calibration":p["run"]} for p in entries],None
    return result["seeds"],entries,result["totals"]


def summarize(scope,path):
    cases,entries,expected=groups(scope,path)
    assert len(cases)==len(set(cases))
    result=read(path)
    totals={}
    matches=0
    for index,(seed,roster) in enumerate(zip(cases,entries,strict=True)):
        scenes=fixture_forms(seed,DEV)
        assert len(scenes)==20
        for label,trace in roster.items():
            state,repeated=recompute(seed,scenes,trace)
            if scope=="survival" and label=="reserve":
                assert result["runs"][index]["repeat"]==repeated
            if scope=="calibration":
                assert result["runs"][index]["seed"]==seed
                assert result["runs"][index]["pairs"]==repeated
                matches+=len(repeated)
            aggregate=totals.setdefault(label,Counter())
            aggregate.update(state)
            aggregate["attained"]+=int(state["qualified"]>=18)
    if expected is not None:
        assert set(totals)==set(expected)
        assert all(all(expected[label].get(k,0)==v for k,v in state.items()) for label,state in totals.items())
    return {"sha":digest(path),"histories":len(cases),"cohorts":len(totals),
            "paid_repeat_training":matches,"totals":totals}


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("recurrence","temporal","calibration","survival","online","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    checked={k:summarize(k,getattr(a,k)) for k in ("recurrence","temporal","calibration","survival","online")}
    save_json(a.output,checked)
    print({k:(v["histories"],v["cohorts"],v["paid_repeat_training"]) for k,v in checked.items()})


if __name__=="__main__":
    main()
