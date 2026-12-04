"""Replay the physical receipts and rescore the fixed-capacity development study."""

from argparse import ArgumentParser
from collections import Counter
from math import isfinite
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_scoped_ordinal import ARMS, STEPS as BACKWARD
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, TARGET, independent_answer
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_scoped_ordinal import (
    KEEP, NUMERICAL, PART, PHASES, STEPS, STUDY, develop_hazard, numerical_run,
    physical_half, protocol, scope, world_for,
)
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


CAPTURE_FILES = {"adapters.safetensors","config.json","optimizer.json","optimizer.safetensors"}


class RecordedWorker:
    def __init__(self, rows, mid_slots=None, end_slots=None):
        self.entries = iter(rows)
        self.mid_slots = mid_slots
        self.end_slots = end_slots

    def __call__(self, incoming):
        request, reply = next(self.entries)
        if request["cmd"] == "restore":
            # The captured Python list reference was serialized after later
            # writes. The first subprocess request used the saved midpoint.
            assert request["slots"] == self.end_slots and self.mid_slots is not None
            request = request | {"slots": self.mid_slots}
        assert request == incoming, (request["cmd"], incoming["cmd"])
        assert set(reply)=={"peak","bill","value"} and type(reply["peak"]) is int and reply["peak"] > 0
        return reply

    def consumed(self):
        assert next(self.entries,None) is None


def trajectory_costs(rows,world,faults):
    assert [r[0] for r in rows]==list(range(STEPS))
    cycle_cost=0
    qual=[None]*PHASES
    tally=Counter()
    for clock,chosen,truth,bit,option,ticket,panel,route,matched in rows:
        era,pos=divmod(clock,PERIOD)
        cycle_cost=0 if pos==0 else cycle_cost
        assert type(panel) is int and 0<=panel<=24
        assert bit==(None if clock<DELAY else (
            (rows[clock-DELAY][1]==rows[clock-DELAY][2])^((clock-DELAY) in faults)))
        if bit is not None:
            cycle_cost+=1
        if pos in CLOCK:
            assert 0<=option<4 and type(ticket) is int
            tally["paid"]+=1
            cycle_cost+=1
        else:
            assert option is None and ticket is None
        here=world["tasks"][clock]["date"]
        family = "dsl" if here<0 else "old" if here<era else "current"
        if panel>=TARGET and qual[era] is None:
            qual[era]=[clock,cycle_cost]
        tally["first"]+=int(chosen==truth)
        tally[f"{family}_tasks"]+=1
        tally[f"{family}_correct"]+=int(chosen==truth)
        tally["same_state_numeric"]+=int(matched==truth)
        tally[f"route_{route}"]+=1
    assert tally["paid"]==PHASES*len(CLOCK)
    tally["ordinary_scheduled"] = STEPS
    tally["ordinary_by_last_answer"] = STEPS-DELAY
    return dict(tally),qual


def verify_replayed_record(measured, record):
    if measured == record:
        return
    # NumPy and platform math libraries can round continuous posterior updates
    # differently. Decisions and the complete recorded worker dialogue are exact.
    posterior = measured["state"]["agent"]
    captured_posterior = record["state"]["agent"]
    continuous = ("chol", "log", "likelihood")
    for field in continuous:
        left = np.asarray(posterior[field])
        right = np.asarray(captured_posterior[field])
        assert left.shape == right.shape
        assert np.isfinite(left).all() and np.isfinite(right).all()
        np.testing.assert_allclose(left, right, rtol=0.0, atol=1e-12, equal_nan=False)
    state = measured["state"] | {
        "agent": posterior | {field: captured_posterior[field] for field in continuous}
    }
    assert (measured | {"state": state}) == record


def physical(root,world,truth,faults,cfg,devices,seed,arm):
    paths=[root/f"run-{seed}-{arm}-{k}.json.gz" for k in (0,1)]
    halves=[load_gzip(f) for f in paths]
    hashes={}
    bill=np.zeros(4,dtype=np.int64)
    positive=0
    size=0
    exposures=[]
    for k,(path,record) in enumerate(zip(paths,halves,strict=True)):
        assert (record["seed"],record["arm"],record["part"])==(seed,arm,k)
        replay=RecordedWorker(
            record["rpcs"],halves[0]["state"]["slots"] if k else None,record["state"]["slots"],
        )
        measured=physical_half(seed,arm,world,truth,faults,cfg,replay,k,halves[0] if k else None)
        replay.consumed()
        verify_replayed_record(measured, record)
        weights=root/"snapshots"/f"{seed}-{arm}-{(k+1)*PART}"
        assert set(record["snapshot"])==CAPTURE_FILES
        assert set(record["snapshot"])=={f.name for f in weights.iterdir()}
        for name,expected in record["snapshot"].items():
            assert sha(weights/name)==expected
        size=max(size,sum(f.stat().st_size for f in weights.iterdir()))
        bill+=np.asarray(record["rpcs"][-1][1]["bill"],dtype=np.int64)
        hashes[path.name]=sha(path)
        for event in record["events"]:
            if "loss" in event:
                assert all(isfinite(x) for row in event["loss"] for x in row)
                positive+=sum(row[2]>0 for row in event["loss"])
            else:
                exposures.append(event)
    assert int(bill[2])==PHASES*len(CLOCK)*BACKWARD
    a,b=halves
    cold=devices["cold"][str(seed)][arm]
    assert cold["value"]==b["state"]["readout"]
    frozen_score=b["state"]["released"]
    stored={phase:key for key in b["state"]["slots"] if key is not None for phase in [int(key.rsplit(":",1)[1])]}
    matched=Counter()
    skips=0
    same_decision=0
    for e in exposures:
        if e["slot"] is None:
            skips+=1
        if None not in e["prior"]:
            fifo=min(range(len(e["prior"])),key=lambda i:int(e["prior"][i].rsplit(":",1)[1]))
            same_decision+=int(e["slot"]!=fifo)
        previous={k for k in e["prior"] if k is not None}
        kept={k for k in e["slots"] if k is not None}
        matched["writes"]+=int(e["slot"] is not None)
        matched["carried_equal"]+=len(previous & kept)
        matched["evicted"]+=len(previous-kept)
    rows=a["rows"]+b["rows"]
    score,qual=trajectory_costs(rows,world,faults)
    assert qual==b["state"]["milestones"]
    return {"tally":score,"milestone":qual,"end":b["end"],"erase":b["erasure"],
            "published":[frozen_score[str(j)] for j in range(PHASES)],
            "stored":[[phase,key] for phase,key in sorted(stored.items())],"bill":bill.tolist(),
            "cold_bill":cold["bill"],"snap_peak":size,"cuda_peak":max(a["peak"],b["peak"],cold["peak"]),
            "skip":skips,"choice_vs_fifo":same_decision,"positive_gradient":positive,
            "retention_actions":dict(matched),"snapshots":hashes}


def feedback(compared,reference,index,eras):
    a=np.array([[r["milestone"][i][-1] if r["milestone"][i] is not None else -1 for i in eras] for r in compared])
    b=np.array([[r["milestone"][i][-1] if r["milestone"][i] is not None else -1 for i in eras] for r in reference])
    mask=(a>=0)&(b>=0)
    asums=np.where(mask,a,0).sum(axis=1)
    bsums=np.where(mask,b,0).sum(axis=1)
    delta=None
    if bsums.sum()>0 and np.all(bsums[index].sum(axis=1)>0):
        ratios=100*(1-asums[index].sum(axis=1)/bsums[index].sum(axis=1))
        delta=ci(ratios,100*(1-asums.sum()/bsums.sum()))
    return {"attained":[int((a>=0).sum()),int((b>=0).sum())],"common":int(mask.sum()),
            "feedback":[int(asums.sum()),int(bsums.sum())],"savings":delta}


def score(root,previous,output):
    cfg,draw=protocol(root)
    assert sha(previous/"audit.json")==cfg["history_parent"]
    assert develop_hazard(previous)==cfg["hazard"]
    devices=read(root/"devices.json")
    assert len(devices["workers"])==len({d["pid"] for d in devices["workers"]})==3
    assert all(d["info"]=={"base":cfg["base"],"parameters":cfg["parameters"],"denied":2}
               for d in devices["workers"])
    rows=[]
    data={arm:[] for arm in cfg["arms"]}
    for seed in draw["seeds"]:
        w,truth,faults=world_for(seed,draw)
        rows.append({"cohort":STUDY,"seed":seed,"error_count":len(faults)})
        for arm in ARMS:
            data[arm].append(physical(root,w,truth,faults,cfg,devices,seed,arm))
        for arm in NUMERICAL:
            r=numerical_run(seed,arm,w,truth,faults,cfg)
            tally,qual=trajectory_costs(r["rows"],w,faults)
            assert qual==r["milestones"]
            data[arm].append({"tally":tally,"milestone":qual})
    index=samples_by_history(rows,178537280)
    tallies={k:np.asarray([r["tally"]["first"] for r in traces]) for k,traces in data.items()}
    refs=[a for a in cfg["arms"] if a!=KEEP]
    control=max(refs,key=lambda a:int(tallies[a].sum()))
    stable_numeric=max(NUMERICAL,key=lambda a:int(tallies[a].sum()))
    pace=np.maximum.reduce([tallies[a][index].sum(axis=1) for a in refs])
    nh=len(rows)
    denom=nh*STEPS
    study={}
    for arm,traces in data.items():
        totals=np.array([r["tally"]["first"] for r in traces])
        peers=pace if arm==KEEP else tallies[stable_numeric][index].sum(axis=1)
        ref=control if arm==KEEP else stable_numeric
        item={"first":[int(totals.sum()),denom],"reference":ref,
              "accuracy_effect":ci(100*(totals[index].sum(axis=1)-peers)/denom,
                                   100*(totals.sum()-tallies[ref].sum())/denom),
              "all_feedback":feedback(traces,data[ref],index,range(PHASES)),
              "switch_feedback":feedback(traces,data[ref],index,(2,))}
        stats=Counter()
        for t in traces:
            stats.update(t["tally"])
        item["tally"]=dict(stats)
        if arm in ARMS:
            old=np.asarray([sum(r["end"][:-1])-sum(r["published"][:-1]) for r in traces])
            erase=np.asarray([sum(r["end"])-sum(r["erase"]) for r in traces])
            matched=totals-np.array([r["tally"]["same_state_numeric"] for r in traces])
            item |= {
                "old_retention":ci(100*old[index].mean(axis=1)/((PHASES-1)*24),
                                   100*old.mean()/((PHASES-1)*24)),
                "physical_erasure":ci(100*erase[index].mean(axis=1)/(PHASES*24),
                                      100*erase.mean()/(PHASES*24)),
                "same_state_numeric_delta":ci(matched[index].mean(axis=1),matched.mean()),
                "worst_old":list(min((r["end"][e]-r["published"][e],s["seed"],e)
                    for s,r in zip(rows,traces,strict=True) for e in range(PHASES-1))),
                "actual_bill":np.sum([r["bill"] for r in traces],axis=0).tolist(),
                "final_cold_bill":np.sum([r["cold_bill"] for r in traces],axis=0).tolist(),
                "positive_gradient_steps":sum(r["positive_gradient"] for r in traces),
                "choice_vs_fifo":sum(r["choice_vs_fifo"] for r in traces),
                "skip":sum(r["skip"] for r in traces),
                "peak_checkpoint":max(r["snap_peak"] for r in traces),
                "cuda_peak":max(r["cuda_peak"] for r in traces),
            }
        study[arm]=item
    paired={}
    for a,b in ((ARMS[1],ARMS[0]),(KEEP,ARMS[1])):
        delta=tallies[a]-tallies[b]
        paired[f"{a}_minus_{b}"]={
            "first_pp":ci(100*delta[index].sum(axis=1)/denom,100*delta.sum()/denom),
            "feedback":feedback(data[a],data[b],index,range(PHASES)),
            "same_layout_switch_feedback":feedback(data[a],data[b],index,(2,)),
        }
    identical=0
    loss_comparison=[]
    for seed,x,y in zip(draw["seeds"],data[KEEP],data["predictive-fifo"],strict=True):
        for half in (0,1):
            counters=[]
            for name in (KEEP,"predictive-fifo"):
                record=load_gzip(root/f"run-{seed}-{name}-{half}.json.gz")
                counters.append([(request,turn["value"]) for request,turn in record["rpcs"]
                                 if request["cmd"]=="learn"])
            assert counters[0]==counters[1]
            identical+=len(counters[0])
        loss_comparison.append(
            sum(x["end"][:-1])-sum(x["published"][:-1])
            -sum(y["end"][:-1])+sum(y["published"][:-1])
        )
    loss_comparison=np.asarray(loss_comparison)
    pareto=100/((PHASES-1)*24)
    matched={"identical_update_calls":identical,"paired_old_retention_pp":ci(
        pareto*loss_comparison[index].mean(axis=1),pareto*loss_comparison.mean()),
        "retained_readouts_unchanged":{arm:sum(r["retention_actions"]["carried_equal"] for r in data[arm])
                                       for arm in ARMS}}
    result={"study":sha(root/"input.json"),"detailed_histories":rows,"metrics":study,"ledger":data,
            "paired":paired,"matched_retention":matched,
            "strongest":control,"strongest_numeric":stable_numeric,
            "devices":devices["workers"],"elapsed_seconds":devices["seconds"]}
    store(output,result)
    for arm,detail in study.items():
        print(arm,detail,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--previous",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    score(args.root,args.previous,args.out)
