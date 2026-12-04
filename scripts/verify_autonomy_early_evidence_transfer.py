"""Independently grade forecasts, legal state transfer, matched branches and device traces."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, DIM, EPOCHS, PERIOD, TARGET, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_evidence_transfer import (
    ACTIONS, CURRENT, MIN_SEEN, PRIMARY, REFERENCE, TransferState, correction, feature_matrix, laws, select,
)
from scripts.autonomy_receipt_support_pressure import grade as pressure_grade
from scripts.replay_autonomy_late_device_audit import frozen as prior_audit
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_early_evidence_transfer import (
    CAP, COMPARATORS, CONTROLS, LATE, MID, STEPS, TAPES, arguments, binding, fit_saved, inputs, physical_part,
    records, scope, simulate, trace, value,
)
from scripts.run_autonomy_late_numeric_long import check_physical
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_late_numeric_long import check_readback
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_physical_late_receipts import Trace, check_tensor_checkpoint
from scripts.verify_autonomy_second_proof_readout import checked_map, grade_bank
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def legal_samples(rows, world, era):
    start=era*PERIOD
    results=[]
    for t in range(start,start+PERIOD):
        row=rows[t]
        source=t-DELAY
        if source>=start and world["tasks"][source]["date"]==era:
            q=example(world["tasks"][source])
            assert row[3] is True or row[3] is False
            mask=(q[4]==rows[source][1])==row[3]
            if mask.any() and not mask.all():
                results.append((q,mask,False))
        if t%PERIOD in CLOCK:
            q=example(world["offer"][str(t)][row[4]])
            mask=q[4]==row[5]
            results.append((q,mask,True))
    return results


def check_transfer(raw,world,cfg,seed,arm):
    history=TransferState(seed)
    choices=checked_map(raw["transfer_open"])
    offers=checked_map(raw["transfer_proof"])
    updates=checked_map(raw["transfer_updates"])
    has=set()
    publications=set()
    rows=raw["rows"]
    selections=np.zeros((len(ACTIONS),7),dtype=int)
    visits=0
    for era in range(EPOCHS):
        t=era*PERIOD
        card=world["tasks"][t]
        key=scope(card).rsplit(":",1)[0]
        fresh=key not in has
        has.add(key)
        rec=choices[t]
        assert rec["fresh"] is fresh and rec["seen"]==history.seen and rec["eligible"] is (fresh and history.seen>=MIN_SEEN)
        assert rec["trust"]==history.trust.tolist()
        a=np.asarray(rec["shapes"])
        assert a.shape==(len(ACTIONS),DIM,DIM) and np.isfinite(a).all()
        np.testing.assert_allclose(a,a.transpose(0,2,1),atol=1.1e-10,rtol=0.)
        np.testing.assert_allclose(np.trace(a,axis1=1,axis2=2),DIM,atol=7e-10,rtol=0.)
        assert np.linalg.eigvalsh(a).min()>0.
        expected=[correction(a[0],history.cert),correction(a[0],history.joint),np.eye(DIM)]
        np.testing.assert_allclose(a[1:],expected,atol=1.5e-10,rtol=0.)
        assert rec["prior_laws"]==laws(a,example(card),seed,era,8703)
        v=feature_matrix(a,rec["trust"],rec["prior_laws"],history.seen,era)
        np.testing.assert_allclose(rec["features"],v,atol=1.1e-9,rtol=0.)
        mode,prediction=select(arm,rec,seed,cfg.get("early_fit"))
        assert mode==rec["selected"] and len(rec["installed"])==64
        np.testing.assert_allclose(rec["scores"],prediction,atol=1.1e-9,rtol=0.)
        index=t+CLOCK[0]
        offered=offers[index]
        assert offered["law"]==[laws(a,example(w),seed,era,17275+i)
                                for i,w in enumerate(world["offer"][str(index)])]
        assert [offered["purchase"],offered["label"]]==rows[index][4:6]
        votes=[r[1]==r[2] for r in rows[t:t+PERIOD]]
        fee=raw["milestones"][era]
        selections[mode]+=[1,int(rec["eligible"]),sum(votes[:2]),sum(votes[2:7]),sum(votes[7:]),
                           CAP if fee is None else fee[1],int(fee is not None and fee[0]-t<=6)]
        if rec["eligible"]:
            visits+=1
        end=t+PERIOD-1
        if fresh:
            z=updates[end]
            assert z["old"]==history.stamp()
            rate=np.asarray(z["rate"])
            assert rate.ndim==1 and (rate>0.).all() and abs(float(rate.sum())-1.)<2e-12
            p=[r[offered["label"]] for r in offered["law"][offered["purchase"]]]
            new=history.seal(SimpleNamespace(samples=legal_samples(rows,world,era)),era,True,p,rate)
            np.testing.assert_allclose(new["cost"],z["cost"],atol=2.1e-7,rtol=0.)
            assert new["new"]["seen"]==z["new"]["seen"]
            for k in ("cert","joint","trust"):
                np.testing.assert_allclose(new["new"][k],z["new"][k],atol=1.1e-9,rtol=0.)
            history.restore(z["new"])
            publications.add(end)
    assert set(choices)=={e*PERIOD for e in range(EPOCHS)}
    assert set(offers)=={e*PERIOD+CLOCK[0] for e in range(EPOCHS)}
    assert set(updates)==publications and history.stamp()==raw["terminal"]["transfer"]
    return {"decisions":selections.tolist(),"visits":visits,"publication":len(updates),
            "retained_matrix_bytes":2*DIM*DIM*8+(len(ACTIONS)+1)*8,
            "integration_points":sum(int(q["cost"][0][0]+q["cost"][1][0]) for q in updates.values())}


def measure(raw,cfg,world,truth,faults,draw,seed,arm,bank=None):
    if arm not in CURRENT:
        return prior_audit.measure(raw,cfg,world,truth,faults,draw,seed,arm,bank)
    grade=prior_audit.measure(raw,cfg,world,truth,faults,draw,seed,LATE,bank)
    return grade|{"transfer":check_transfer(raw,world,cfg,seed,arm)}


def matched(raw,world,truth,faults,draw,seed):
    base=raw["rows"]
    opens=checked_map(raw["transfer_open"])
    suite=raw["interventions"]
    assert [r["record"]["clock"] for r in suite]==[t for t,o in opens.items() if o["eligible"]]
    totals=np.zeros((5,8),dtype=int)
    for entry in suite:
        t=entry["record"]["clock"]
        era=t//PERIOD
        end=t+PERIOD
        stock=base[t:end]
        key=scope(world["tasks"][t])
        probe=witness(draw,seed,era,world["tasks"][t])
        doc=raw["terminal"]
        state=[doc["simulated_output"][key],doc["published_mass"][key]]
        benchmark=value(stock,raw["milestones"][era],state,probe,truth)
        assert entry["record"]==opens[t] and entry["values"][0]==benchmark and len(entry["alternatives"])==4
        totals[0]+= [1,*benchmark,0,int(raw["milestones"][era] is not None and raw["milestones"][era][0]<=t+6)]
        for i,leaf in enumerate(entry["alternatives"],1):
            rows=leaf["rows"]
            assert [r[0] for r in rows]==list(range(t,end))
            altered=leaf["opening"]
            assert altered==opens[t]|{"selected":1+(i-1)%2,"installed":altered["installed"]}
            forced=i>=3
            left,right=(row[1] for row in stock[:2])
            if forced:
                assert [row[1] for row in rows[:2]]==[left,right]
                assert rows[CLOCK[0]][4:6]==stock[CLOCK[0]][4:6]
                assert [r[3] for r in rows[DELAY:DELAY+2]]==[r[3] for r in stock[DELAY:DELAY+2]]
            total,mark=0,None
            path=base[:t]+rows
            for row in rows:
                clock=row[0]
                behind=clock-DELAY
                earlier=path[behind] if behind>=0 else None
                received=None if earlier is None else (earlier[1]==earlier[2])^(behind in faults)
                assert row[3] is received and row[2]==independent_answer(world["tasks"][clock],truth)
                if clock%PERIOD in CLOCK:
                    assert row[5]==independent_answer(world["offer"][str(clock)][row[4]],truth)
                else:
                    assert row[4] is row[5] is None
                total+=int(received is not None)+int(row[4] is not None)
                if mark is None and row[6]>=TARGET:
                    mark=[clock,total]
            assert total==CAP-(DELAY if not era else 0) and mark==leaf["mark"]
            pts,mass=map(np.asarray,leaf["head"])
            assert pts.shape==(24,DIM) and mass.shape==(24,) and min(mass)>0.
            assert assess(world["panel"][era],pts,mass,truth)==rows[-1][6]
            result=value(rows,mark,leaf["head"],probe,truth)
            assert result==leaf["value"]==entry["values"][i]
            changed=rows[CLOCK[0]][4]!=stock[CLOCK[0]][4]
            totals[i]+=[1,*result,int(changed),int(mark is not None and mark[0]<=t+6)]
    return totals.tolist()


def physical(root,cfg,draw,seed,arm,world,catalog,replay):
    if arm in COMPARATORS:
        return prior_audit.physical(root,cfg,draw,seed,arm,world,catalog,replay)
    prefix=f"{seed}-{arm}"

    def check(tag):
        path=root/f"{prefix}-{tag}.json.gz"
        assert sha(path)==catalog[path.name]
        return load_gzip(path)

    first,last,cold=map(check,(0,1,"readback"))
    end=last["state"]
    raw={k:first[k]+last[k] for k in TAPES}|{
        "mid":stamp(first["state"]),"terminal":end,"milestones":end["milestones"],
        "closed":[end["released"][str(i)] for i in range(EPOCHS)]
    }
    bank,bills,calls={},[],0
    for j,part in enumerate((first,last)):
        check_tensor_checkpoint(root,part)
        if replay:
            recorded=Trace(part)
            assert canonical(physical_part(cfg,draw,seed,arm,j,recorded,first if j else None))==canonical(part)
            recorded.complete()
        work=Trace(part)
        if j:
            assert work.use("restore",name=f"{prefix}-{MID}")==first["state"]["slots"]
            assert work.use("audit")==first["audit"]
        else:
            assert work.use("reset") is True
        cell={k:part[k] for k in ("events","opinions","receipts","first_writes","rpcs")}|{"rows":raw["rows"]}
        _,use=grade_bank(cell,world,PARENT,bank,(j*MID,(j+1)*MID),work)
        calls+=use
        outcome=work.use("audit")
        assert outcome==part["audit"]
        state=part["state"]
        check_physical({"slots":state["slots"],"published_hashes":state["published_hashes"],
                        "mass_hashes":{k:stamp(v) for k,v in state["published_mass"].items()}},outcome)
        assert work.use("save",name=f"{prefix}-{(j+1)*MID}")==part["weights"]
        work.complete()
        bills.append((work.bill,work.peak))
    count,total,peak=check_readback(cold,last,draw,seed,arm,world)
    bills.append((total,peak))
    pay=np.asarray([x[0] for x in bills]).sum(axis=0)
    assert pay[2]==EPOCHS*len(SCHEDULE) and pay[7]==len(raw["receipts"]) and pay[6]==calls+count
    return raw,bank,last,{"bill":pay.tolist(),"cold":count,"peak":max(x[1] for x in bills)}


def review_history(root,cfg,draw,seed,method,raw,catalog,replay):
    world,truth,faults=binding(draw,seed)
    stage=method["stage"]
    result={"seed":seed,"cohort":stage,"error_count":len(faults)}
    if stage=="development":
        if replay:
            assert canonical(raw)==canonical(simulate(cfg,draw,seed,REFERENCE,True))
        result|={"arms":{REFERENCE:measure(raw,cfg,world,truth,faults,draw,seed,REFERENCE)},
                 "matched":matched(raw,world,truth,faults,draw,seed)}
    else:
        cells={}
        for arm,tape in raw.items():
            if replay:
                assert canonical(tape)==canonical(trace(cfg,draw,seed,arm))
            cells[arm]=measure(tape,cfg,world,truth,faults,draw,seed,arm)
        for arm in method["physical_arms"]:
            tape,bank,end,cost=physical(root,cfg,draw,seed,arm,world,catalog,replay)
            cells[arm]=measure(tape,cfg,world,truth,faults,draw,seed,arm,bank)|{"physical":cost}
            if arm==PRIMARY:
                file=root/f"{seed}-pressure.json.gz"
                assert sha(file)==catalog[file.name]
                result["pressure"]=pressure_grade(draw,seed,load_gzip(file),end)
        assert set(cells)==set(method["arms"])
        result["arms"]=cells
    print("Verified opening transfer",stage,seed,flush=True)
    return result


def mechanism(histories,method,score,tag):
    a=score["arms"][PRIMARY]
    before=score["arms"][score["best"]]
    early=score["first_joint"]
    costs=a["strongest_fees"]
    qualified=bool(early["effect_pp"]>=1. and early["interval_95_pp"][0]>0. and costs["common"]>0
              and costs["feedback"][0]<=costs["feedback"][1] and a["censored_fees"]<=before["censored_fees"]
              and a["old_effect"]["effect_pp"]>=-3. and a["erasure"]["effect_pp"]>0.)
    groups=defaultdict(lambda:[0,0,0])
    for h in histories:
        stock,trial=(h["arms"][k] for k in (REFERENCE,PRIMARY))
        for key,x,y in zip(stock["keys"][:-1],stock["probes"][:-1],trial["probes"][:-1],strict=True):
            m=groups[key.rsplit(":",1)[0]]
            m[0]+=x
            m[1]+=y
            m[2]+=AUDIT_SIZE
    counts={}
    for arm in method["arms"]:
        if arm in CURRENT:
            captures=[h["arms"][arm]["transfer"] for h in histories]
            counts[arm]={"choices":np.asarray([a["decisions"] for a in captures]).sum(axis=0).tolist(),
                         **{k:sum(x[k] for x in captures) for k in ("visits","publication","integration_points")},
                         "retained_matrix_bytes":max(x["retained_matrix_bytes"] for x in captures)}
    output={"input":tag,"cuda_entry":qualified,"families":dict(groups),"transfer":counts}
    if method["stage"]=="cuda":
        output["pressure"]=[x["pressure"] for x in histories]
    return output


def audit(args):
    root=args.root
    method,draw,cfg=inputs(root,args)
    stage=method["stage"]
    capture=read(root/"capture.json")
    catalog,workers=capture["physical"],capture["workers"]
    if stage=="cuda":
        wanted={f"{s}-{a}-{p}.json.gz" for s in draw["seeds"] for a in method["physical_arms"]
                for p in (0,1,"readback")}|{f"{s}-pressure.json.gz" for s in draw["seeds"]}
        assert set(catalog)==wanted and len(workers)==len({w["pid"] for w in workers})==3
        assert all(w["identity"]=={"base":method["base"],"parameters":TOTAL_SCALARS,"denied":3} for w in workers)
    else:
        assert not (catalog or workers)
    dev=root if stage=="development" else args.development
    d,sample,_=inputs(dev,args)
    assert d["stage"]=="development"
    frozen=fit_saved(dev,sample)
    if (dev/"fit.json").exists():
        recorded=read(dev/"fit.json")
        assert canonical({k:v for k,v in recorded.items() if k!="coef"})==canonical(
                         {k:v for k,v in frozen.items() if k!="coef"})
        np.testing.assert_allclose(recorded["coef"],frozen["coef"],atol=1.1e-9,rtol=0.)
        frozen=recorded
    digest=sha(root/"input.json")
    if stage!="development":
        assert frozen==cfg["early_fit"] and set(draw["seeds"]).isdisjoint(sample["seeds"])
        assert method["development"]==sha(dev/"input.json") and method["training"]==sha(dev/"capture.json")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        batch=[pool.submit(review_history,root,cfg,draw,s,method,tape,catalog,not args.recorded_only)
               for s,tape in records(root,draw,stage)]
        reports=[f.result() for f in batch]
    if stage=="development":
        durable(args.out,{"input":digest,"fit":frozen,"histories":reports,
                          "matched":np.asarray([h["matched"] for h in reports]).sum(axis=0).tolist()})
        if args.seal_fit:
            file=root/"fit.json"
            durable(file,frozen)
            durable(root/"fit-verified.json",{"input":digest,"capture":sha(root/"capture.json"),"fit":sha(file)})
    else:
        report(root,method,reports,args.out,arms=method["arms"],primary=PRIMARY,reference=REFERENCE)
        durable(args.mechanism,mechanism(reports,method,read(args.out),digest))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mechanism",type=Path)
    p.add_argument("--recorded-only",action="store_true")
    p.add_argument("--seal-fit",action="store_true")
    audit(p.parse_args())
