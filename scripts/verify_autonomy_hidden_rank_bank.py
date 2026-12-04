"""Replay physical responses, certify cold state, and score all long-flow controls."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, independent_answer
from scripts.autonomy_composed_refresh_schedule import WINDOWS, fit
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_rank import store
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL, scope
from scripts.run_autonomy_hidden_rank_bank import (
    ARMS, CANDIDATE, MID, PARAMETERS, SLOTS, STEPS, ZERO,
    answer_with_support, binding, inputs, numeric_run, run_part,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_composed_scoped_ordinal import feedback, verify_replayed_record
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


SHIFTS = tuple(range(2,EPOCHS,2))


class Replay:
    def __init__(self, calls):
        self.entries = iter(calls)
        self.cost = np.zeros(4,dtype=int)

    def __call__(self, request):
        original, result = next(self.entries)
        assert request==original and set(result)=={"peak","cost","reply"}
        cost = np.asarray(result["cost"],dtype=int)
        assert np.all(cost>=self.cost)
        assert type(result["peak"]) is int and result["peak"]>0
        increments = cost-self.cost
        op = request["op"]
        if op == "fit":
            expected = np.asarray(request["support"])
            actual = np.asarray(result["reply"]["support"])
            assert round(float(np.max(np.abs(expected-actual))),8) == result["reply"]["max_error"]
            assert increments.tolist() == [0,0,1,1]
        elif op in ("commit","start"):
            assert increments[0] == 2 * int(op=="start") and increments[2:].tolist() == [0,1]
        elif op == "audit":
            assert increments.tolist() == [0,0,0,len(result["reply"])]
        self.cost = cost
        return result

    def consumed(self):
        assert next(self.entries,None) is None


def weights(root, name, record, metadata):
    directory = root/"weights"/name
    assert set(record["weights"]) == {p.name for p in directory.iterdir()} == {"route.json","adapter.safetensors"}
    assert all(sha(directory/key)==digest for key,digest in record["weights"].items())
    assert read(directory/"route.json") == {"base":metadata["base"],"slots":record["state"]["slots"],
                                            "optimizer":"closed-form"}
    raw = (directory/"adapter.safetensors").read_bytes()
    size = int.from_bytes(raw[:8],"little")
    header = json.loads(raw[8:8+size])
    assert set(header) == {"input","output","cpu_rng","cuda_rng"}
    result = {}
    for key in ("input","output"):
        item = header[key]
        left,right = item["data_offsets"]
        assert item["dtype"] == "F32"
        array = np.frombuffer(raw[8+size+left:8+size+right],dtype="<f4").reshape(item["shape"])
        assert np.isfinite(array).all() and array.shape[:2] == (SLOTS+1,2) and not array[-1].any()
        result[key] = array
    assert sum(value.size for value in result.values()) == PARAMETERS
    return result


def tally(rows, world, truth, faults):
    assert [r[0] for r in rows]==list(range(STEPS))
    received = {}
    result = Counter()
    reached = [None] * EPOCHS
    for clock, answer, recorded, event, choice, ticket, level, route, matched in rows:
        epoch,offset=divmod(clock,PERIOD)
        card=world["tasks"][clock]
        if offset==0:
            total=0
        assert independent_answer(card,truth)==recorded
        assert received.pop(clock,None) is event
        total+=int(event is not None)
        if offset in CLOCK:
            assert choice in range(4)
            assert ticket==independent_answer(world["offer"][str(clock)][choice],truth)
            total+=1
            result["paid"]+=1
        else:
            assert choice is None and ticket is None
        if level>=TARGET and reached[epoch] is None:
            reached[epoch]=[clock,total]
        received[clock+DELAY]=(answer==recorded) ^ (clock in faults)
        family="dsl" if card["date"]<0 else "current" if card["date"]==epoch else "old"
        result[f"{family}_tasks"]+=1
        result[f"{family}_correct"]+=int(answer==recorded)
        result[f"{route}_routes"]+=1
        result["first"]+=int(answer==recorded)
        result["same_state_numeric"]+=int(matched==recorded)
    assert sorted(received)==list(range(STEPS,STEPS+DELAY))
    assert result["paid"] == EPOCHS*len(CLOCK)
    return dict(result),reached


def physical(root,cfg,draw,seed,arm,cold,world,truth,faults):
    records,arrays = [],[]
    files={}
    costs=[]
    for part,end in ((0,MID),(1,STEPS)):
        path = root/f"run-{seed}-{arm}-{part}.json.gz"
        original = load_gzip(path)
        adapter = Replay(original["rpcs"])
        check = run_part(cfg,draw,seed,arm,adapter,part,records[0] if records else None)
        adapter.consumed()
        verify_replayed_record(check,original)
        arrays.append(weights(root,f"{seed}-{arm}-{end}",original,cfg))
        costs.append(adapter.cost.tolist())
        files[path.name]=sha(path)
        records.append(original)
    mid, final = records
    assert costs[0][0] == EPOCHS and costs[1][0] == 2*EPOCHS
    end = final["state"]
    actual = cold["reply"]
    assert actual==end["readout"]
    assert cold["cost"][0] == 2*SLOTS and cold["cost"][2:] == [0,SLOTS]
    common = set(mid["state"]["readout"]) & set(actual)
    assert len(common)==SLOTS-(EPOCHS-MID//PERIOD)
    for contract in common:
        old = mid["state"]["slots"].index(contract)
        pos = end["slots"].index(contract)
        assert old==pos
        assert mid["state"]["readout"][contract]==actual[contract]
        assert all(np.array_equal(arrays[0][key][old],arrays[1][key][pos]) for key in arrays[0])

    totals,milestones = tally(mid["rows"]+final["rows"],world,truth,faults)
    assert milestones == end["milestones"]
    end_all=[]
    clear=[]
    stored=[]
    evicted=[]
    for era, cards in enumerate(world["panel"]):
        contract = scope(cards[0])
        def points(support):
            return sum(answer_with_support(q,support)==independent_answer(q,truth) for q in cards)
        before = end["released"][str(era)]
        erased = points(ZERO)
        after = points(actual[contract]) if contract in actual else erased
        assert after==final["panel"][era]
        end_all.append([contract,before,after,erased])
        clear.append(after-erased)
        if contract in actual:
            assert after==before
            stored.append(era)
        else:
            evicted.append(era)
    assert stored==list(range(EPOCHS-SLOTS,EPOCHS))
    assert evicted==list(range(EPOCHS-SLOTS))

    events=mid["events"]+final["events"]
    paid=[e for e in events if e.get("write")=="certificate"]
    ordinary=[e for e in events if e.get("write")=="ordinary"]
    commits=[e for e in events if "evicted" in e]
    assert len(commits)==EPOCHS and sum(e["evicted"] is not None for e in commits)==EPOCHS-SLOTS
    assert len(paid)==totals["paid"]
    assert len(ordinary) == (0 if arm==ARMS[0] else EPOCHS*len(WINDOWS))
    assert sum(c[2] for c in costs) == len(paid)+len(ordinary)
    return {"tally":totals,"milestone":milestones,"old":end_all[:-1],"current_final":end_all[-1],
            "phys_effect_all":sum(clear),"retained":stored,"evicted":evicted,"bytes_equal_slow_slots":len(common),
            "gpu_costs":[*costs,cold["cost"]],"peak":max(r["peak"] for r in (*records,cold)),
            "first_agreement_max_error":max(e["error"] for e in paid+ordinary),"files":files,
            "ordinary_clocks":[[e["clock"],e["disagreement"],e["forced"]] for e in ordinary]}


def audit(root, previous, output):
    cfg,draw=inputs(root)
    assert fit(previous)==read(root/"fit.json")
    device=read(root/"devices.json")
    assert len({d["pid"] for d in device["processes"]})==3
    assert all(d["info"]=={"base":cfg["base"],"parameters":PARAMETERS,"denied":3} for d in device["processes"])
    traces={arm:[] for arm in cfg["arms"]}
    rows=[]
    for seed in draw["seeds"]:
        world,truth,faults=binding(draw,seed)
        rows.append({"cohort":cfg["name"],"seed":seed,"error_count":len(faults)})
        for arm in ARMS:
            traces[arm].append(physical(root,cfg,draw,seed,arm,device["restored"][str(seed)][arm],world,truth,faults))
        for arm in NUMERICAL:
            run=numeric_run(cfg,draw,seed,arm)
            totals,reached=tally(run["rows"],world,truth,faults)
            assert reached==run["milestones"]
            traces[arm].append({"tally":totals,"milestone":reached})
        print("Replayed complete matched history",seed,flush=True)
    indexes=samples_by_history(rows,cfg["bootstrap"])
    first={arm:np.array([row["tally"]["first"] for row in value]) for arm,value in traces.items()}
    controls=[arm for arm in traces if arm!=CANDIDATE]
    best=max(controls,key=lambda arm:int(first[arm].sum()))
    point_best=first[best]
    strongest=np.maximum.reduce([first[arm][indexes].sum(axis=1) for arm in controls])
    denom=len(rows)*STEPS
    comparisons={}
    study={}
    for arm,value in traces.items():
        scores=first[arm]
        totals=Counter()
        for row in value:
            totals.update(row["tally"])
        boots=strongest if arm==CANDIDATE else point_best[indexes].sum(axis=1)
        d=ci(100*(scores[indexes].sum(axis=1)-boots)/denom,100*(scores.sum()-point_best.sum())/denom)
        a={"first":[int(scores.sum()),denom],"vs_strongest":d,"tally":dict(totals),
           "all_feedback":feedback(value,traces[best],indexes,range(EPOCHS)),
           "layout_feedback":feedback(value,traces[best],indexes,SHIFTS)}
        if arm in ARMS:
            delta=np.array([sum(after-before for _,before,after,_ in t["old"]) for t in value])
            phy=np.array([t["phys_effect_all"] for t in value])
            same=np.array([t["tally"]["first"]-t["tally"]["same_state_numeric"] for t in value])
            n_old=(EPOCHS-1)*24
            a |= {
                "old_terminal_pp":ci(100*delta[indexes].mean(axis=1)/n_old,100*delta.mean()/n_old),
                "old_worst":list(min((after-before,meta["seed"],contract)
                                    for meta,t in zip(rows,value,strict=True) for contract,before,after,_ in t["old"])),
                "erasure_pp":ci(100*phy[indexes].mean(axis=1)/(EPOCHS*24),100*phy.mean()/(EPOCHS*24)),
                "same_state_numeric_pp":ci(100*same[indexes].mean(axis=1)/STEPS,100*same.mean()/STEPS),
                "gpu_cost":np.sum([t["gpu_costs"] for t in value],axis=(0,1)).tolist(),
                "gpu_peak":max(t["peak"] for t in value),
                "max_readout_error":max(t["first_agreement_max_error"] for t in value),
                "ordinary_writes":sum(len(t["ordinary_clocks"]) for t in value),
                "ordinary_forced":sum(sum(forced for _,_,forced in t["ordinary_clocks"]) for t in value),
            }
        study[arm]=a
    for arm in controls:
        delta=first[CANDIDATE]-first[arm]
        comparisons[arm]={"first_pp":ci(100*delta[indexes].mean(axis=1)/STEPS,100*delta.mean()/STEPS),
                          "layout_feedback":feedback(traces[CANDIDATE],traces[arm],indexes,SHIFTS)}
        if arm in ARMS[1:]:
            x,y=traces[CANDIDATE],traces[arm]
            comparisons[arm]["write_timing_differs"] = sum(
                aa[0]!=bb[0] for xx,yy in zip(x,y,strict=True)
                for aa,bb in zip(xx["ordinary_clocks"],yy["ordinary_clocks"],strict=True)
            )
    result={"seal":sha(root/"input.json"),"best":best,"rows":rows,"metrics":study,"matched":comparisons,
            "trace":traces,"devices":device["processes"],"elapsed":device["seconds"]}
    store(output,result)
    for name,value in study.items():
        print(name,{k:v for k,v in value.items() if k!="tally"},flush=True)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    for field in ("root","previous","out"):
        parser.add_argument("--"+field,type=Path,required=True)
    args=parser.parse_args()
    audit(args.root,args.previous,args.out)
