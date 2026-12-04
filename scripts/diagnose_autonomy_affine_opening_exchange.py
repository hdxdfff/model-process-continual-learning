"""Exchange a cycle's receipts and opening memory without changing its legal feedback."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.run_autonomy_affine_recombined_factors import HELD
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_partial_proofs import REPLIES
from scripts.verify_autonomy_affine_panel_policy import panel
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_physical_affine_capacity import decode, task_scope
from scripts.verify_autonomy_protected_affine_control import apply_notice, condition, old_response, qualified, response, start_p

ARMS=("learned-launch:16","screened-panel:16")


def play(seed,cycle,scene,opening,source,earlier,paid_override=None,beliefs=None,return_beliefs=False,
         forms=HELD, delayed=None):
    p=start_p(scene["slots"],opening) if beliefs is None else beliefs.copy()
    state=opening.copy()
    paid={i:e["proof"] for i,e in enumerate(source["ticks"]) if "proof" in e}
    if paid_override is not None:
        paid=paid_override
    if earlier:
        paid=dict(zip((0,1,7,8),paid.values()))
    pending={}
    counts=Counter()
    for i,(row,e) in enumerate(zip(scene["tasks"],source["ticks"],strict=True)):
        apply_notice(p,cycle,e["arrivals"])
        if delayed is not None:
            delayed(p,e["arrivals"])
        form,x=task_scope(row["task"],scene["aliases"])
        prediction=old_response(state,form,x) if row["old"] else response(p,form,x)
        correct=prediction==row["gold"]
        counts.update(first=int(correct),old=int(row["old"] and correct),
                      early=int(i<7 and not row["old"] and correct))
        if i in paid:
            role,kind,value=paid[i]
            condition(p,REPLIES[kind][:,role]==value,0.)
            if kind=="slope":
                pending[role]=value
            else:
                gain=pending.pop(role)
                state[scene["slots"][role]]=(gain,3*(value-gain)%5)
    assert not pending
    score=qualified(seed,cycle,forms,panel(p,forms),scene["current"])
    counts.update(qualified=int(score>=18),paid=len(paid))
    return (counts,p) if return_beliefs else counts


def evaluate(results,truth):
    fixture=read(truth)
    actual=read(results)["runs"]
    memory=[{},{}]
    totals={}
    per_cycle=[]
    for i,scene in enumerate(fixture["data"]):
        logged=[actual[k]["cycles"][i] for k in ARMS]
        assert [e["arrivals"] for e in logged[0]["ticks"]]==[e["arrivals"] for e in logged[1]["ticks"]]
        scores={}
        for m,stored in enumerate(memory):
            for p,tape in enumerate(logged):
                for advance in (False,True):
                    tag=f"memory{m}/receipts{p}/"+("earliest" if advance else "actual")
                    local=play(fixture["seed"],i,scene,stored,tape,advance)
                    if m==p and not advance:
                        assert local["first"]==sum(a["answer"]==b["gold"] for a,b in zip(tape["ticks"],scene["tasks"]))
                    totals.setdefault(tag,Counter()).update(local)
                    scores[tag]=local
        per_cycle.append(scores)
        memory=[{int(k):v for k,v in decode(t["end"]).items()} for t in logged]
    return {"truth_sha":digest(truth),"result_sha":digest(results),"totals":totals,"by_cycle":per_cycle}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("results","truth","output"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    outcome=evaluate(a.results,a.truth)
    save_json(a.output,outcome)
    print({k:(v["first"],v["qualified"]) for k,v in outcome["totals"].items()})


if __name__=="__main__":
    main()
