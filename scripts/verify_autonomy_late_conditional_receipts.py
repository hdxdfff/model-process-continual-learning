"""Verify forecast inputs, revealed receipts, matched outcomes and final parameters."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import (
    CLOCK, DELAY, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp,
)
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_late_conditional_receipts import CURRENT, PRIMARY, REFERENCE, context, group, pick, portfolio
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.autonomy_second_proof_readout import MODES, advance, answer, decoder_weights, observed
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_late_conditional_receipts import (
    CAP, COMPARATORS, CONTROLS, MID, STEPS, TAPES, arguments, binding, eligible, fit_saved, inputs,
    physical_part, records, scope, selected, simulate, trace, values,
)
from scripts.run_autonomy_late_numeric_long import check_physical
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_certified_support import measure as old_score, physical as old_device
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import checked_map, grade_bank
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def check_choice(record, opinion, world, base, arm, seed, fit):
    t = record["clock"]
    start = t//PERIOD*PERIOD
    assert record["base"] == base and eligible(t, world["tasks"][t])
    expected = [k for k in range(max(start,t-DELAY+1),t) if world["tasks"][k]["date"] == t//PERIOD]
    assert record["waiting"] == expected and len(expected)<=DELAY-1
    parents, legal, law = portfolio(opinion)
    assert record["roots"] == parents and record["legal"] == legal and set(legal).issubset(set(example(world["tasks"][t])[4]))
    chart = np.asarray(record["forecast"])
    assert chart.shape == (4,6) and np.isfinite(chart).all()
    assert (chart>=0.).all() and (chart<=1.).all() and abs(chart[0].sum()-1.)<5e-10
    if not expected:
        np.testing.assert_array_equal(chart[1],chart[2])
        np.testing.assert_allclose(chart[3],0.,atol=1e-10,rtol=0.)
    original, live, n, upper = record["work"]
    assert original == 24 and 0<live<=1024 and n==len(expected) and upper>0
    stable = context(opinion,base,parents,legal,law,chart,record["work"],expected)
    np.testing.assert_allclose(record["features"],stable["features"],atol=1.1e-10,rtol=0.)
    choice, debug = pick(arm,record,opinion,seed,fit)
    assert record["chosen"] == choice
    np.testing.assert_allclose(record["scores"],debug,atol=1.1e-9,rtol=0.)


def check_tape(raw, world, cfg, seed, arm):
    rows = raw["rows"]
    views, settled, plans, records = (checked_map(raw[k]) for k in ("opinions","settled","plans","answer_values"))
    counted = np.zeros((2,7),dtype=int)
    clock_sets = [set() for _ in range(4)]
    for t,row in enumerate(rows):
        era, off = divmod(t,PERIOD)
        card = world["tasks"][t]
        if not off:
            base, odds = 0, 0.
        prior = views.get(t-DELAY)
        if prior is not None and (t-DELAY)//PERIOD==era:
            likelihood = observed(prior["laws"],rows[t-DELAY][1],prior["error"],row[3])
            then = advance(odds,likelihood)
            assert settled[t] == {"clock":t,"source":t-DELAY,"submitted":prior["submitted"],"bit":row[3],
                                  "likelihood":likelihood.round(12).tolist(),"prior":odds,"later":then}
            odds=then
            clock_sets[0].add(t)
        if off==CLOCK[1]:
            oc=plans[t]
            assert oc["selected"]==oc["base"]==row[4] and oc["label"]==row[5] and oc["decoder"]==2
            assert oc["prior"]==oc["design"]["odds"]==odds
            odds=advance(odds,observed(oc["design"]["law"][oc["selected"]],row[5],oc["design"]["error"]))
            assert oc["later"]==odds
            base=oc["decoder"]
            clock_sets[1].add(t)
        if off<CLOCK[0] or card["date"]!=era:
            continue
        opinion=views[t]
        clock_sets[2].add(t)
        assert opinion["clock"]==t and opinion["readout"]==base and opinion["scope"]==scope(card)
        assert opinion["odds"]==odds and opinion["live_weight"]==round(float(decoder_weights(odds)[base]),12)
        law=np.asarray(opinion["laws"])
        allowed=np.isin(np.arange(6),example(card)[4])
        assert (law[:,~allowed]==0.).all() and (law>=0.).all() and 0.<opinion["error"]<.5
        np.testing.assert_allclose(law.sum(axis=1),1.,atol=8e-12,rtol=0.)
        c=[answer(law,i,odds) for i in range(len(MODES))]
        assert opinion["candidates"] == c and opinion["bank"]==c[0] and row[-1]==c[1]
        choice, route = c[base], ("parameters","numeric-active","mixed-active","mixed-active")[base]
        if eligible(t,card):
            rec=records[t]
            clock_sets[3].add(t)
            check_choice(rec,opinion,world,choice,arm,seed,cfg.get("late_fit"))
            alt=rec["chosen"]
            subgroup=int(len(rec["roots"])>1)
            counted[subgroup] += [1, int(len(rec["legal"])>1), int(alt!=choice),
                                  int(alt not in rec["roots"]), int(alt==row[2]), int(choice==row[2]),
                                  int(row[2] in rec["legal"])]
            choice, route = alt, "mixed-active" if alt!=choice else route
        assert opinion["submitted"]==row[1]==choice and row[7]==route
    assert clock_sets == list(map(set,(settled,plans,views,records)))
    return counted.tolist()


def measure(raw, cfg, world, truth, faults, draw, seed, arm, bank=None):
    if arm in (*CONTROLS,*COMPARATORS):
        return old_score(raw,cfg,world,truth,faults,draw,seed,arm,bank)
    totals, arrival=tally(raw["rows"],world,truth,faults)
    assert arrival==raw["milestones"] and sum(r[3] is not None for r in raw["rows"])==STEPS-DELAY
    if bank is None:
        bank={}
        grade_bank(raw,world,PARENT,bank,(0,STEPS))
    final=assess_bank(raw,bank,draw,seed,world,truth)
    assert final["writes"]==EPOCHS*len(SCHEDULE)
    decisions=check_tape(raw,world,cfg,seed,arm)
    assert sum(d[0] for d in decisions)==len(raw["answer_values"])
    return final | {"tally": totals, "milestone":arrival,
                    "late":sum(r[1]==r[2] for r in raw["rows"] if r[0]%PERIOD>=CLOCK[1]),
                    "selections":decisions, "memory":max(q["work"][-1] for q in raw["answer_values"])}


def matched(raw, world, truth, faults, draw, seed):
    rows=raw["rows"]
    records=checked_map(raw["answer_values"])
    anchors=raw["anchors"]
    wanted=[t for e in range(EPOCHS)
            for t in selected([q for k,q in records.items() if k//PERIOD==e],seed)]
    assert [a["record"]["clock"] for a in anchors]==wanted
    stats=np.zeros((2,9),dtype=int)
    for case in anchors:
        entry=case["record"]
        t=entry["clock"]
        era=t//PERIOD
        start,end=era*PERIOD,(era+1)*PERIOD
        assert entry==records[t] and entry["base"]==rows[t][1]
        key=scope(world["tasks"][start])
        probe=witness(draw,seed,era,world["tasks"][start])
        bank=raw["terminal"]
        base=values(rows[t:end],raw["milestones"][era],
                    [bank["simulated_output"][key],bank["published_mass"][key]],probe,truth)
        actions=case["alternatives"]
        assert set(actions)=={str(a) for a in entry["legal"] if a!=entry["base"]}
        assert case["values"]=={str(entry["base"]):base} | {a:f["value"] for a,f in actions.items()}
        g=group(entry)
        stats[g,0]+=1
        for name, leaf in actions.items():
            alt=leaf["rows"]
            assert [r[0] for r in alt]==list(range(t,end)) and alt[0][1]==int(name)
            assert alt[0][3:6]==rows[t][3:6]
            path=rows[:t]+alt
            fee, mark=0,None
            for now in range(start,end):
                step=path[now]
                fee += int(step[3] is not None)+int(step[4] is not None)
                if mark is None and step[6]>=TARGET:
                    mark=[now,fee]
                if now<t:
                    continue
                past=now-DELAY
                prev=path[past] if past>=0 else None
                bit=None if prev is None else (prev[1]==prev[2]) ^ (past in faults)
                assert step[2]==independent_answer(world["tasks"][now],truth) and step[3] is bit
            assert mark==leaf["mark"] and fee==CAP-(DELAY if not era else 0)
            pts,mass=map(np.asarray,leaf["head"])
            assert pts.shape==(24,7) and mass.shape==(24,) and min(mass)>0.
            assert assess(world["panel"][era],pts,mass,truth)==alt[-1][6]
            observed=values(alt,mark,leaf["head"],probe,truth)
            assert observed==leaf["value"]
            diff=np.asarray(observed)-base
            flips=int(t+DELAY<end and alt[DELAY][3] is not rows[t+DELAY][3])
            stats[g,1:]+=[1,*diff.tolist(),flips,int(int(name) not in entry["roots"])]
    return stats.tolist()


def physical(root, cfg, draw, seed, arm, world, catalog, replay):
    if arm in COMPARATORS:
        return old_device(root,cfg,draw,seed,arm,world,catalog,replay)
    prefix=f"{seed}-{arm}"

    def load(suffix):
        path=root / f"{prefix}-{suffix}.json.gz"
        assert sha(path)==catalog[path.name]
        return load_gzip(path)

    first,last,cold=map(load,(0,1,"readback"))
    raw={k:first[k]+last[k] for k in TAPES}
    end=last["state"]
    raw|={"mid":stamp(first["state"]),"terminal":end,"milestones":end["milestones"],
          "closed":[end["released"][str(i)] for i in range(EPOCHS)]}
    bank,bill,calls={},[],0
    for j, slab in enumerate((first,last)):
        check_tensor_checkpoint(root,slab)
        if replay:
            order=Trace(slab)
            assert canonical(physical_part(cfg,draw,seed,arm,j,order,first if j else None))==canonical(slab)
            order.complete()
        work=Trace(slab)
        if j:
            assert work.use("restore",name=f"{prefix}-{MID}")==first["state"]["slots"]
            assert work.use("audit")==first["audit"]
        else:
            assert work.use("reset") is True
        record={k:slab[k] for k in ("events","opinions","receipts","first_writes","rpcs")} | {"rows":raw["rows"]}
        _,used=grade_bank(record,world,PARENT,bank,(j*MID,(j+1)*MID),work)
        calls+=used
        audit=work.use("audit")
        state=slab["state"]
        assert audit==slab["audit"]
        check_physical({"slots":state["slots"],"published_hashes":state["published_hashes"],
                        "mass_hashes":{k:stamp(v) for k,v in state["published_mass"].items()}},audit)
        assert work.use("save",name=f"{prefix}-{(j+1)*MID}")==slab["weights"]
        work.complete()
        bill.append((work.bill,work.peak))
    n,tail,peak=check_readback(cold,last,draw,seed,arm,world)
    bill.append((tail,peak))
    total=np.asarray([b[0] for b in bill]).sum(axis=0)
    assert total[2]==EPOCHS*len(SCHEDULE) and total[7]==len(raw["receipts"]) and total[6]==calls+n
    return raw,bank,last,{"bill":total.tolist(),"cold":n,"peak":max(x[1] for x in bill)}


def verify_history(root, cfg, draw, seed, method, raw, catalog, replay):
    world,truth,faults=binding(draw,seed)
    stage=method["stage"]
    status={"seed":seed,"error_count":len(faults),"cohort":stage}
    if stage=="development":
        if replay:
            assert canonical(raw)==canonical(simulate(cfg,draw,seed,REFERENCE,True))
        status|={"matched":matched(raw,world,truth,faults,draw,seed),
                 "arms":{REFERENCE:measure(raw,cfg,world,truth,faults,draw,seed,REFERENCE)}}
    else:
        result={}
        for arm,data in raw.items():
            if replay:
                assert canonical(data)==canonical(trace(cfg,draw,seed,arm))
            result[arm]=measure(data,cfg,world,truth,faults,draw,seed,arm)
        for arm in method["physical_arms"]:
            data,bank,end,cost=physical(root,cfg,draw,seed,arm,world,catalog,replay)
            result[arm]=measure(data,cfg,world,truth,faults,draw,seed,arm,bank) | {"physical":cost}
            if arm==PRIMARY:
                path=root / f"{seed}-pressure.json.gz"
                assert sha(path)==catalog[path.name]
                status["pressure"]=pressure_grade(draw,seed,load_gzip(path),end)
        assert set(result)==set(method["arms"])
        status["arms"]=result
    print("Verified late-receipt history",stage,seed,flush=True)
    return status


def mechanism(rows, method, score, digest):
    strongest, policy=(score["arms"][name] for name in (score["best"],PRIMARY))
    effect,cost=score["first_joint"],policy["strongest_fees"]
    ready=(effect["effect_pp"]>=1. and effect["interval_95_pp"][0]>0. and cost["common"]>0
           and cost["feedback"][0]<=cost["feedback"][1] and policy["censored_fees"]<=strongest["censored_fees"]
           and policy["old_effect"]["effect_pp"]>=-3. and policy["erasure"]["effect_pp"]>0.)
    counts={}
    for name in method["arms"]:
        if name not in CURRENT:
            continue
        cells=[r["arms"][name] for r in rows]
        counts[name]={"selections":np.asarray([q["selections"] for q in cells]).sum(axis=0).tolist(),
                      "memory":max(q["memory"] for q in cells)}
    families=defaultdict(lambda:[0,0,0])
    for h in rows:
        stock, option=(h["arms"][a] for a in (REFERENCE,PRIMARY))
        for key,a,b in zip(stock["keys"][:-1],stock["probes"][:-1],option["probes"][:-1],strict=True):
            values=families[key.rsplit(":",1)[0]]
            values[0]+=a
            values[1]+=b
            values[2]+=AUDIT_SIZE
    data={"input":digest,"cuda_entry":bool(ready),"counts":counts,"families":dict(families)}
    if method["stage"]=="cuda":
        data["pressure"]=[r["pressure"] for r in rows]
    return data


def attest_fit(fresh, old):
    assert fresh.keys()==old.keys()
    for name,f in fresh.items():
        saved=old[name]
        assert f.keys()==saved.keys()
        assert canonical({k:v for k,v in f.items() if k!="coefficients"})==canonical(
                          {k:v for k,v in saved.items() if k!="coefficients"})
        np.testing.assert_allclose(f["coefficients"],saved["coefficients"],atol=1.1e-9,rtol=0.)


def audit(args):
    root=args.root
    method,draw,cfg=inputs(root,args)
    stage=method["stage"]
    capture=read(root / "capture.json")
    catalog, workers=capture["physical"],capture["workers"]
    if stage=="cuda":
        expected={f"{s}-{a}-{j}.json.gz" for s in draw["seeds"] for a in method["physical_arms"]
                  for j in (0,1,"readback")} | {f"{s}-pressure.json.gz" for s in draw["seeds"]}
        assert set(catalog)==expected and len(workers)==len({w["pid"] for w in workers})==3
        assert all(w["identity"]=={"base":method["base"],"parameters":TOTAL_SCALARS,"denied":3} for w in workers)
    else:
        assert not (catalog or workers)
    dev=root if stage=="development" else args.development
    proof, sample,_=inputs(dev,args)
    assert proof["stage"]=="development"
    fitted=fit_saved(dev,sample)
    if (dev / "fit.json").exists():
        old=read(dev / "fit.json")
        attest_fit(fitted,old)
        fitted=old
    digest=sha(root / "input.json")
    if stage!="development":
        assert set(sample["seeds"]).isdisjoint(draw["seeds"]) and fitted==cfg["late_fit"]
        assert method["development"]==sha(dev / "input.json") and method["training"]==sha(dev / "capture.json")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        watches=[pool.submit(verify_history,root,cfg,draw,seed,method,raw,catalog,not args.recorded_only)
                 for seed,raw in records(root,draw,stage)]
        graded=[task.result() for task in watches]
    if stage=="development":
        durable(args.out,{"input":digest,"fit":fitted,"histories":graded,
                          "matched":np.asarray([h["matched"] for h in graded]).sum(axis=0).tolist()})
        if args.seal_fit:
            path=root / "fit.json"
            durable(path,fitted)
            durable(root / "fit-verified.json",{"input":digest,"capture":sha(root / "capture.json"),"fit":sha(path)})
    else:
        report(root,method,graded,args.out,arms=method["arms"],primary=PRIMARY,reference=REFERENCE)
        durable(args.mechanism,mechanism(graded,method,read(args.out),digest))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mechanism",type=Path)
    p.add_argument("--recorded-only",action="store_true")
    p.add_argument("--seal-fit",action="store_true")
    audit(p.parse_args())
