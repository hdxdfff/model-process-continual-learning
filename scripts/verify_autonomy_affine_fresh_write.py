"""Audit paired promotion effects and rebuild the new-only evidence from raw receipts."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, LOOKUP, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_temporal_studies import recompute, summarize
from scripts.verify_autonomy_packed_verdict import digest, read


def fresh(phase, trace, descriptor):
    current=Counter()
    gain={}
    factors=[]
    for tick in trace["ticks"]:
        factors.extend((word,x,value) for stamp,old,word,x,value in tick["arrivals"]
                       if stamp==phase and not old)
        if "proof" in tick:
            pos,kind,value=tick["proof"]
            if kind=="slope":
                gain[pos]=value
            else:
                slope=gain.pop(pos)
                current[pos]=ATOMS.index((slope,(3*(value-slope))%5))
    assert not gain and factors
    role, atom=descriptor["role"],ATOMS.index(tuple(descriptor["atom"]))
    assert role not in current
    errors=np.array([LOOKUP[word,x]!=target for word,x,target in factors])
    likelihood=(.002 if phase<10 else .18)/(4*(1-(.002 if phase<10 else .18)))
    viable=np.ones(len(STATES),dtype=bool)
    for pos,prop in current.items():
        viable&=STATES[:,pos]==prop
    missing=errors.sum(axis=0)
    rows=np.vstack((missing,missing-errors))*1.
    weights=(likelihood**rows)*viable
    shares=weights[:,STATES[:,role]==atom].sum(axis=1)/weights.sum(axis=1)
    return float(shares[0]),float(min(shares[1:]))


def score_record(seed,frames,record):
    scores,_=recompute(seed,frames,record)
    return scores


def assemble(prefix,suffix):
    counts=Counter()
    for row in prefix:
        counts.update(row["counts"])
    counts.update(paid=2*counts["certificates"],primitives=4*counts["certificates"])
    counts.update(suffix["scores"])
    return {"cycles":prefix+suffix["cycles"],"scores":counts}


def check(args):
    collection, results=map(read,(args.collection,args.dev))
    assert results["fit_sha"]==digest(args.collection)
    totals={}
    total=Counter()
    x,y=[],[]
    windows=((1,4),(4,8),(8,20))
    for run in collection["runs"]:
        seed=run["seed"]
        scenes=fixture_forms(seed,DEV)
        actual=run["factual"]
        score_record(seed,scenes,actual)
        for fork in run["forks"]:
            phase=fork["phase"]
            no,yes=fork["branches"]
            assert no["cycles"][0]["ordinary_write"] is None
            assert yes["cycles"][0]["ordinary_write"]["atom"]==fork["proposal"]["atom"]
            assert fork["proposal"]["mass"]>=.90 and fork["proposal"]["omitted"]>=.80
            assert fork["parts"]==scenes[phase]["slots"]
            measured=fresh(phase,yes["cycles"][0],fork["proposal"])
            assert np.allclose(measured,fork["x"][7:9],rtol=0,atol=1e-12)
            label="fresh" if measured[0]>=.90 and measured[1]>=.80 else "history-dependent"
            slice_=totals.setdefault(label,Counter())
            slice_["opportunities"]+=1
            total["accepted_on_factual"]+=int(fork["approve"])
            for branch,out in enumerate((no,yes)):
                assert actual["cycles"][phase]["ticks"]==out["cycles"][0]["ticks"]
                assert actual["cycles"][phase]["start_panel"]==out["cycles"][0]["start_panel"]
                assert actual["cycles"][phase]["end_panel"]==out["cycles"][0]["end_panel"]
                if branch==int(fork["approve"]):
                    assert actual["cycles"][phase:]==out["cycles"]
                score_record(seed,scenes,assemble(actual["cycles"][:phase],out))
                assert fork["prefix_paid"]+out["scores"]["paid"]==32
                assert fork["prefix_writes"]+out["scores"].get("ordinary_writes",0)<=4
            first=yes["scores"]["first"]-no["scores"]["first"]
            qualifying=yes["scores"]["qualified"]-no["scores"]["qualified"]
            slice_.update(first=first,qualification=qualifying,helped=int(first>0),hurt=int(first<0),
                          ordinary=yes["scores"].get("ordinary_writes",0)-no["scores"].get("ordinary_writes",0))
            for start,stop in windows:
                key=f"first_{start}_{stop-1}"
                slice_[key]+=sum(a["counts"]["first"]-b["counts"]["first"]
                                 for a,b in zip(yes["cycles"][start:stop],no["cycles"][start:stop],strict=True))
            x.append(fork["x"])
            y.append(first+8*qualifying)
    design=np.asarray(x)
    mean=np.average(design,axis=0)
    scale=np.maximum(.10,design.std(axis=0))
    matrix=np.c_[np.ones(len(x)),(design-mean)/scale]
    regular=np.diag([0.]+[4.]*design.shape[1])
    beta=np.linalg.lstsq(np.vstack((matrix,regular)),y+[0.]*regular.shape[0],rcond=None)[0]
    assert all(np.allclose(left,right,rtol=0,atol=1e-10)
               for left,right in zip((mean,scale,beta),collection["parameters"],strict=True))
    independent=summarize("fresh-write",args.dev)
    for seed,arms in zip(results["seeds"],results["runs"],strict=True):
        scenes=fixture_forms(seed,DEV)
        for label,trace in arms.items():
            for event in trace["candidates"]:
                p=event["phase"]
                row=trace["cycles"][p]
                actual=row["ordinary_write"]
                assert event["approve"]==(actual is not None)
                assert event["part"]==scenes[p]["slots"][event["proposal"]["role"]]
                assert np.allclose(fresh(p,row,event["proposal"]),event["x"][7:9],
                                   rtol=0,atol=1e-12)
    report={"collection_sha":digest(args.collection),"dev":independent,
            "samples":len(x),"training":totals,"decisions":total}
    save_json(args.output,report)
    print(len(x),totals,flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("collection","dev","output"):
        p.add_argument(name,type=Path)
    check(p.parse_args())


if __name__=="__main__":
    main()
