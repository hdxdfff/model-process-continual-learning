"""Recompute actual CUDA votes, delayed updates, and physical checkpoint contrasts."""

from argparse import ArgumentParser
from json import loads
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_output_factors import CAPACITY, RANK, WIDTH
from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_composed_receipt_model import LEVELS, WEIGHT
from scripts.autonomy_composed_refresh_schedule import FIXED, MASS
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, ZERO, binding
from scripts.run_autonomy_physical_late_receipts import ARMS, PRIMARY, check_physical, fields, inputs, part
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_composed_scoped_ordinal import feedback
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS, tally
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess, posterior_for


def check_tensor_checkpoint(root, record):
    key = f"{record['seed']}-{record['arm']}-{(record['part']+1)*MID}"
    folder = root/"weights"/key
    assert set(record["weights"])=={"weighted.safetensors","route.json"}
    assert all(sha(folder/f)==h for f,h in record["weights"].items())
    assert read(folder/"route.json")["slots"]==record["state"]["slots"]
    binary = (folder/"weighted.safetensors").read_bytes()
    header = 8 + int.from_bytes(binary[:8],"little")
    metadata = loads(binary[8:header])
    assert set(metadata)=={"output","mass","cpu_rng","cuda_rng"}
    arrays = {}
    for key, row in metadata.items():
        lo,hi = row["data_offsets"]
        dtype = {"F64":"<f8","F32":"<f4","U8":"<u1"}[row["dtype"]]
        arrays[key] = np.frombuffer(binary[header+lo:header+hi],dtype=dtype).reshape(row["shape"])
    output, weight = arrays["output"],arrays["mass"]
    assert output.shape==(CAPACITY+1,RANK,WIDTH*7) and weight.shape==(CAPACITY+1,WIDTH)
    assert not output[-1].any() and np.array_equal(weight[-1],MASS)
    for slot, contract in enumerate(record["state"]["slots"]):
        if contract is None:
            assert not output[slot].any() and np.array_equal(weight[slot],MASS)
        else:
            assert np.array_equal(weight[slot],record["audit"]["mass"][contract])
    assert all(arrays[key].size>0 for key in ("cpu_rng","cuda_rng"))
    return output,weight


class Trace:
    def __init__(self, record):
        self.calls = iter(record["rpcs"])
        self.peak = 0
        self.bill = [0]*10

    def __call__(self, packet):
        request,response = next(self.calls)
        expected=packet.copy()
        command=expected["op"]
        if command=="observe":
            expected_rate=expected.pop("error")
            for_rate=request.copy()
            actual_rate=for_rate.pop("error")
            assert abs(expected_rate-actual_rate)<=5e-16
            assert for_rate==expected,(for_rate,command)
        else:
            assert request==expected,(request,command)
        self.peak = max(self.peak,response["peak"])
        assert len(response["cost"])==len(self.bill) and all(a<=b for a,b in zip(self.bill,response["cost"],strict=True))
        self.bill=response["cost"]
        return response

    def use(self, command, **fields):
        return self({"op":command,**fields})["reply"]

    def complete(self):
        assert next(self.calls,None) is None


def follow(record, previous, world, truth, log, noise):
    audit = Trace(record)
    index = record["part"]
    seed, arm = record["seed"], record["arm"]
    enabled = arm==PRIMARY
    start = MID*index
    if previous is None:
        assert audit.use("reset") is True
        bank = {}
    else:
        assert audit.use("restore",name=f"{seed}-{arm}-{MID}")==previous["state"]["slots"]
        assert audit.use("audit")==previous["audit"]
        bank = {key:(np.asarray(vector),np.asarray(previous["audit"]["mass"][key]))
                for key,vector in previous["audit"]["readouts"].items()}
    updates = {e["clock"]:e for e in record["events"] if "older" in e}
    writes = {e["clock"]:e for e in record["events"] if "write" in e}
    releases = {e["clock"]:e for e in record["events"] if "slot" in e}
    assert set(writes)=={t for t in range(start,start+MID) if t%PERIOD in (*CLOCK,*FIXED)}
    old, active, changed, fast, checked = {}, None, 0, 0, 0
    examined = set()
    publication = []
    for t in range(start,start+MID):
        current = world["tasks"][t]
        era,clock = divmod(t,PERIOD)
        if log[t][3] is not None:
            past = world["tasks"][t-DELAY]
            if past["date"]>=0:
                key=scope(past)
                working = past["date"]==era and clock>CLOCK[0]
                stored = key in bank
                if working or stored:
                    geometry,mass = active if working else bank[key]
                    error = float(noise[era]@LEVELS)
                    power = 1. if working else .5
                    answer,bit = log[t-DELAY][1],log[t][3]
                    result = audit.use("observe",scope=key,**fields(example(past)),answer=answer,bit=bit,
                                       error=error,power=power,enable=bool(working or enabled))
                    corrected,useful,prob = posterior_for(past,geometry,answer,bit,mass,error,power)
                    assert result["informative"]==useful and abs(result["posterior_probability"]-prob)<2e-12
                    applied = np.asarray(result["mass"])
                    expected = corrected if working or enabled and useful else mass
                    np.testing.assert_allclose(applied,expected,atol=2e-12,rtol=0.)
                    if working:
                        active = geometry,applied
                        fast += 1
                    else:
                        bank[key] = geometry,applied
                        examined.add(t)
                        checked += 1
                        changed += int(enabled and useful)
                        assert updates[t]=={"clock":t,"older":key,"sample":t-DELAY,"informative":bool(useful),
                                            "before":stamp(mass.tolist()),"after":stamp(result["mass"])}
        if clock==0:
            assert audit.use("start",scope=scope(current))==ZERO
            active = np.asarray(ZERO),MASS.copy()
        if t in writes:
            tick= writes[t]
            request,_ = next_pair(audit)
            support = request["support"]
            assert stamp(support)==tick["support_sha"]
            result = audit.use("fit",support=support)
            assert tick["prediction_sha"]==stamp(result["support"]) and result["max_error"]<=2e-5
            np.testing.assert_allclose(result["support"],support,atol=2e-5,rtol=0.)
            active = np.asarray(result["support"]),MASS.copy()
        if log[t][7]=="parameters":
            key=scope(current)
            item=example(current)
            geometry,mass = bank[key] if key in bank else active
            got = audit.use("vote",scope=key,**fields(item))
            assert got==log[t][1]==int(score_set(geometry,mass,item[3],item[-1],item[4]))
        if clock>=CLOCK[0]:
            assert log[t][6]==assess(world["panel"][era],*active,truth)
        if clock==PERIOD-1:
            event = releases[t]
            value = audit.use("commit",slot=era)
            key = event["scope"]
            assert key==scope(world["panel"][era][0]) and not value["evicted"]
            assert value["support"]==active[0].tolist() and value["mass"]==active[1].tolist()
            assert stamp(value["support"])==event["published_sha"]
            bank[key] = active
            old[key] = active[1].tolist()
            publication.append(log[t][6])
            active = None
    assert examined==set(updates)
    assert len(releases)==len(publication)==MID//PERIOD
    state = audit.use("audit")
    assert state==record["audit"]
    check_physical(record["state"],state)
    assert {k:v[0].tolist() for k,v in bank.items()}==state["readouts"]
    assert {k:v[1].tolist() for k,v in bank.items()}==state["mass"]
    assert audit.use("save",name=f"{seed}-{arm}-{start+MID}")==record["weights"]
    audit.complete()
    assert list(audit.bill[-3:])==[checked+fast,fast,changed]
    return {"bill":audit.bill,"peak":audit.peak,"publication":publication,"published_mass":old,
            "updates":changed,"checks":checked}


def next_pair(trace):
    """Peek at the physically recorded fitted target without advancing the audit."""
    from itertools import chain
    pair=next(trace.calls)
    trace.calls=chain((pair,),trace.calls)
    return pair


def matched_audit(root,cfg,draw,capture,seed,replay):
    world,truth,errors=binding(draw,seed)
    histories, metrics, tensors = {},{},{}
    for arm in ARMS:
        pair = []
        for i in range(2):
            path = root/f"run-{seed}-{arm}-{i}.json.gz"
            assert sha(path)==capture["records"][path.name]
            data=load_gzip(path)
            if replay:
                engine=Trace(data)
                rebuilt=part(cfg,draw,seed,arm,i,engine,None if not pair else pair[-1])
                engine.complete()
                assert rebuilt==data
            pair.append(data)
        histories[arm]=pair
        previous,final = pair
        noise = np.asarray([WEIGHT.tolist(),*final["state"]["agent"]["receipt_model"]["trace"]])
        log = previous["rows"]+final["rows"]
        counts,targets=tally(log,world,truth,errors)
        assert targets==final["state"]["milestones"]
        halves = [follow(previous,None,world,truth,log,noise),follow(final,previous,world,truth,log,noise)]
        publication = halves[0]["publication"]+halves[1]["publication"]
        recent = final["audit"]
        cold = capture["cold"][f"{seed}-{arm}-{STEPS}"]
        assert cold["reply"]==recent
        mid_output,_ = check_tensor_checkpoint(root,previous)
        end_output,end_mass = check_tensor_checkpoint(root,final)
        assert np.array_equal(mid_output[:EPOCHS//2],end_output[:EPOCHS//2])
        tensors[arm] = end_output
        passed, erased = [],[]
        for cards in world["panel"]:
            key=scope(cards[0])
            passed.append(assess(cards,np.asarray(recent["readouts"][key]),np.asarray(recent["mass"][key]),truth))
            erased.append(assess(cards,np.asarray(recent["erased"][key]),np.asarray(recent["mass"][key]),truth))
        if arm==ARMS[0]:
            assert publication==passed and np.array_equal(end_mass[:EPOCHS],np.array(
                [(halves[0]["published_mass"]|halves[1]["published_mass"])[scope(cards[0])] for cards in world["panel"]]))
        metrics[arm]={"tally":counts,"milestone":targets,"publication":publication,"final":passed,"erased":erased,
                      "key":[scope(p[0]) for p in world["panel"]],"bill":np.add(halves[0]["bill"],halves[1]["bill"]).tolist(),
                      "peak":max(a["peak"] for a in halves),"restored_bill":cold["cost"]}
    assert np.array_equal(tensors[ARMS[0]],tensors[ARMS[1]])
    left,right = (histories[a][0]["rows"]+histories[a][1]["rows"] for a in ARMS)
    for t,(u,v) in enumerate(zip(left,right,strict=True)):
        # Match all purchases and all current/DSL answers. Old receipts retain each branch's actual answer.
        assert (u[0],u[4],u[5],u[6],u[7])==(v[0],v[4],v[5],v[6],v[7])
        if world["tasks"][t]["date"] in (-1,t//PERIOD):
            assert u[1]==v[1]
    assert metrics[ARMS[0]]["milestone"]==metrics[ARMS[1]]["milestone"]
    assert metrics[ARMS[0]]["bill"][:-1]==metrics[ARMS[1]]["bill"][:-1]
    numeric=root/f"numeric-{seed}.json.gz"
    assert sha(numeric)==capture["records"][numeric.name]
    for arm,data in load_gzip(numeric).items():
        totals,targets=tally(data["rows"],world,truth,errors)
        assert targets==data["milestones"]
        metrics[arm]={"tally":totals,"milestone":targets}
    assert set(metrics)==set((*ARMS,*cfg["controls"]))
    for arm in ARMS:
        log = histories[arm][0]["rows"]+histories[arm][1]["rows"]
        metrics[arm]["old_visits"]=sum(r[1]==r[2] and 0<=card["date"]<r[0]//PERIOD
                                       for r,card in zip(log,world["tasks"],strict=True))
    print("Independently verified CUDA weights, feedback and vote ledger",seed,flush=True)
    return {"seed":seed,"cohort":cfg["name"],"error_count":len(errors),"arms":metrics}


def summarize(root,out,replay):
    cfg,draw=inputs(root)
    capture=read(root/"capture.json")
    assert len(set(w["pid"] for w in capture["workers"]))==3
    assert all(w["identity"]=={"base":cfg["base"],"parameters":cfg["parameters"],"denied":3} for w in capture["workers"])
    rows=[matched_audit(root,cfg,draw,capture,seed,replay) for seed in draw["seeds"]]
    samples=samples_by_history(rows,cfg["bootstrap"])
    totals={a:np.asarray([r["arms"][a]["tally"]["first"] for r in rows]) for a in (*ARMS,*cfg["controls"])}
    baseline={k:v for k,v in totals.items() if k!=PRIMARY}
    best=max(baseline,key=lambda k:int(baseline[k].sum()))
    denom=len(rows)*STEPS
    summaries={}
    for a,x in totals.items():
        difference=x-totals[best]
        summaries[a]={"first":[int(x.sum()),denom],
                      "against_best":ci(100*difference[samples].sum(axis=1)/denom,100*difference.sum()/denom),
                      "layout":feedback([r["arms"][a] for r in rows],[r["arms"][best] for r in rows],samples,SHIFTS)}
        if a in ARMS:
            h=[r["arms"][a] for r in rows]
            first=np.asarray([v["publication"] for v in h])[:,:-1]
            last=np.asarray([v["final"] for v in h])[:,:-1]
            d=last-first
            i,j=map(int,np.unravel_index(d.argmin(),d.shape))
            retained=24*d.size
            score=np.asarray([v["final"] for v in h]).sum(axis=1)
            erase=np.asarray([v["erased"] for v in h]).sum(axis=1)
            probe=24*EPOCHS*len(rows)
            summaries[a]|={"old_visits":sum(v["old_visits"] for v in h),"old_final":int(last.sum()),
                           "old_publication":int(first.sum()),"old_total":retained,
                           "old_change":ci(100*d[samples].sum(axis=(1,2))/retained,100*d.sum()/retained),
                           "worst":{"seed":rows[i]["seed"],"key":h[i]["key"][j],"scores":[int(first[i,j]),int(last[i,j])]},
                           "erasure":[int(score.sum()),int(erase.sum()),probe],
                           "no_retrieval_gain":ci(100*(score-erase)[samples].sum(axis=1)/probe,
                                                   100*(score-erase).sum()/probe),
                           "bills":np.asarray([v["bill"] for v in h]).sum(axis=0).tolist(),
                           "third_worker_bill":np.asarray([v["restored_bill"] for v in h]).sum(axis=0).tolist(),
                           "peak_allocated":max(v["peak"] for v in h)}
    d=totals[PRIMARY]-totals[ARMS[0]]
    result={"input":sha(root/"input.json"),"strongest":best,"conditions":summaries,"histories":rows,
            "paired":ci(100*d[samples].sum(axis=1)/denom,100*d.sum()/denom),
            "same_geometry_versions":len(rows)*EPOCHS,"cold_restarts":len(rows)*len(ARMS),
            "wall_seconds":capture["wall_seconds"]}
    durable(out,result)
    for a,row in summaries.items():
        print(a,row,flush=True)
    print("Matched effect and wall time",result["paired"],result["wall_seconds"],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=lambda q:Path(q).resolve())
    p.add_argument("--out",type=lambda q:Path(q).resolve(),required=True)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    summarize(a.root,a.out,a.replay)
