"""Audit realized continuation targets, selection and paid-receipt ledgers."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_fresh_write import assemble
from scripts.verify_autonomy_affine_temporal_studies import recompute, summarize
from scripts.verify_autonomy_packed_verdict import digest, read


def option(tick):
    item=tick.get("proof")
    return None if item is None else item[0]


def compare(result,left,known):
    labels=tuple(result["totals"])
    rivals=[k for k in labels if k!=left]
    scores=np.asarray([[series[k]["scores"]["first"] for k in (left,*rivals)]
                       for series in result["runs"]])
    samples=np.random.default_rng(981268).integers(len(scores),size=(30000,len(scores)))
    boot=scores[samples].sum(axis=1)
    values=(boot[:,0]-boot[:,1:].max(axis=1))*.2/len(scores)
    total=scores.sum(axis=0)
    assert np.allclose(known["ci95_pp"],np.percentile(values,[2.5,97.5]),rtol=0,atol=1e-12)
    assert abs((total[0]-max(total[1:]))*.2/len(scores)-known["delta_pp"])<1e-12


def check_pick(arms):
    for label,record in arms.items():
        count=0
        for phase,clock,remaining,actual,rivals in record.get("forecast",[]):
            step=record["cycles"][phase]["ticks"][clock]
            assert option(step)==actual
            before=sum(tile["counts"].get("certificates",0) for tile in record["cycles"][:phase])
            if clock==7:
                before+=sum(item.get("proof",[None,""])[1]=="sum" for item in record["cycles"][phase]["ticks"][:7])
                count+=actual is not None
            assert remaining==16-before
            assert step["decision"]==( "lookahead-buy" if actual is not None else "lookahead-wait")
            assert actual==max(rivals,key=lambda a:a[1])[0]
        if record.get("forecast"):
            assert 0<=count<=16


def training(locked):
    stats=Counter()
    groups,values=[],[]
    for track in locked["runs"]:
        seed=track["seed"]
        frames=fixture_forms(seed,DEV)
        factual=track["source"]
        recompute(seed,frames,factual)
        for point in track["same_state"]:
            p=point["phase"]
            base_cases=factual["cycles"]
            scope=base_cases[p:]
            root=scope[0]["ticks"][0]
            baseline=sum(c["counts"]["first"] for c in scope)
            qualified=sum(c["counts"]["qualified"] for c in scope)
            stats["openings"]+=1
            stats["branches"]+=len(point["branches"])
            assert point["spent"]==sum(c["counts"].get("certificates",0) for c in base_cases[:p])
            best=[]
            for cell in point["branches"]:
                variant=cell["trace"]
                recompute(seed,frames,assemble(base_cases[:p],variant))
                revised=variant["cycles"][0]["ticks"][0]
                assert revised["answer"]==root["answer"] and revised["arrivals"]==root["arrivals"]
                assert option(revised)==cell["option"]
                outcome=variant["scores"]
                assert outcome["paid"]+2*point["spent"]==32
                best.append((outcome["first"]-baseline,outcome["qualified"]-qualified))
            actual=np.asarray(best)
            val=actual @ [1,8]
            values.extend(val-val.mean())
            x=np.asarray(point["features"])
            groups.extend(x-x.mean(axis=0))
            idx=int(np.argmax([g for acting,g in point["scores"]]))
            stats["first_from_proxy_choice"]+=int(actual[idx,0])
            stats["quality_from_proxy_choice"]+=int(actual[idx,1])
            tie_free=int(np.argmax(val))
            stats["first_from_hindsight_single_fork"]+=int(actual[tie_free,0])
            stats["quality_from_hindsight_single_fork"]+=int(actual[tie_free,1])
            stats["positive_proxy_gain"]+=int(val[idx]>0)
            stats["negative_proxy_gain"]+=int(val[idx]<0)
            stats["some_positive_counterfactual"]+=int(max(val)>0)
    x=np.asarray(groups)
    normal=np.maximum(.10,x.std(axis=0))
    assert np.allclose(normal,locked["model"][0],rtol=0,atol=1e-12)
    row=np.vstack((x/normal,np.eye(len(normal))*np.sqrt(24.)))
    fit=np.linalg.lstsq(row,np.r_[values,np.zeros(len(normal))],rcond=None)[0]
    assert np.allclose(fit,locked["model"][1],rtol=0,atol=1e-10)
    return stats


def check_guard(raw,ref):
    opportunities=Counter()
    for record in raw["runs"]:
        for label,quantile in (("guarded-lower",.25),("guarded-median",.5)):
            arm=record[label]
            for phase,baseline,second,selected,used,lower in arm["guard"]:
                observed=arm["cycles"][phase]["ticks"]
                assert option(observed[0])==selected
                assert used==(round(max(lower),8)>0.)
                if not used:
                    assert selected==baseline and option(observed[7])==second
                opportunities[label]+=int(used)
    assert all(v==raw["totals"][k]["interventions"] for k,v in opportunities.items())
    assert raw["training"]==digest(ref)
    return opportunities


def ensembles(records):
    bases,goals=[],[]
    lookup=[]
    periods=(4,7,10,13,16)
    for src in records:
        rows,labels=[],[]
        boundaries=[]
        for case in src["same_state"]:
            begin=case["phase"]
            recorded=src["source"]["cycles"][begin]
            early,second=(option(recorded["ticks"][t]) for t in (0,7))
            reference=sum(v["counts"]["first"]+8*v["counts"]["qualified"] for v in src["source"]["cycles"][begin:])
            start=len(rows)
            for branch,controls in zip(case["branches"],case["features"],strict=True):
                chosen=branch["option"]
                verdict=branch["trace"]["scores"]
                goals_here=verdict["first"]+8*verdict["qualified"]-reference
                rows.append([1.,*controls,int(chosen==early),int(second is not None),
                             int(early is None),int(chosen is not None and chosen==second)])
                labels.append(goals_here)
            boundaries.append((periods.index(begin),start,len(rows)))
        bases.append(np.asarray(rows))
        goals.append(np.asarray(labels))
        lookup.append(boundaries)

    def sampled(indices):
        scaled=np.maximum(.10,np.vstack([bases[i] for i in indices]).std(axis=0))
        scaled[0]=1.
        ridge=np.diag([0.]+[6.]*(len(scaled)-1))
        generator=np.random.default_rng(562133)
        fit=[]
        for members in generator.integers(len(indices),size=(192,len(indices))):
            ids=[indices[j] for j in members]
            matrix=np.vstack([bases[i] for i in ids])/scaled
            target=np.concatenate([goals[i] for i in ids])
            fit.append(np.linalg.lstsq(np.vstack([matrix,ridge]),np.r_[target,np.zeros(len(scaled))],
                                      rcond=None)[0])
        return scaled,np.array(fit).T

    all_ids=list(range(len(records)))
    results=sampled(all_ids)
    risk=np.zeros((len(records),len(periods)))
    for i in all_ids:
        scales,model=sampled([k for k in all_ids if k!=i])
        predictions=bases[i]/scales @ model
        values=np.percentile(predictions,25,axis=1)
        for period,lo,hi in lookup[i]:
            risk[i,period]=max(0.,values[lo:hi].max())
    planned=np.zeros((len(periods)+1,5))
    for k in reversed(range(len(periods))):
        for n in range(1,5):
            planned[k,n]=np.mean([max(r+planned[k+1,n-1],planned[k+1,n])
                                  for r in risk[:,k]])
    return results,risk,planned


def check_sparse(sparse,source,curves):
    periods=(4,7,10,13,16)
    counts=Counter()
    assert sparse["training_sha"]==digest(source)
    for record in sparse["runs"]:
        for maximum in (1,2,4):
            arm=record[f"cap-{maximum}"]
            left=maximum
            for phase,base,late,selected,remaining,advice,price,applied in arm["policy_cap"]:
                assert remaining==left and phase in periods
                nxt=curves[periods.index(phase)+1]
                assert abs(price-nxt[left]+nxt[left-1])<=1e-9
                assert applied==(round(advice,8)>round(price,8))
                active=arm["cycles"][phase]["ticks"]
                assert option(active[0])==selected
                if not applied:
                    assert (option(active[0]),option(active[7]))==(base,late)
                left-=int(applied)
                assert left>=0
            counts[f"cap-{maximum}"]+=maximum-left
    assert all(v==sparse["totals"][k]["chosen"] for k,v in counts.items())
    return counts


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("analytical","training","learned","guarded","sparse","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    initial,source,trained,guarded,sparse=map(read,(a.analytical,a.training,a.learned,a.guarded,a.sparse))
    assert trained["fit_sha"]==digest(a.training)
    for arms in initial["runs"]:
        check_pick(arms)
    for arms in trained["runs"]:
        record=arms["learned-return"]
        for phase,decision,x,offers,effect in record["transcript"]:
            assert option(record["cycles"][phase]["ticks"][0])==decision
            assert np.allclose(effect,(np.asarray(x)-np.mean(x,axis=0))/source["model"][0] @ source["model"][1],
                               rtol=0,atol=1e-10)
            assert decision==offers[int(np.argmax(np.round(effect,8)))][0]
    fits,risk,planned=ensembles(source["runs"])
    for value,expected in zip(fits,guarded["model"],strict=True):
        assert np.allclose(value,expected,rtol=0,atol=1e-10)
    assert np.allclose(risk,sparse["folds"],rtol=0,atol=1e-10)
    assert np.allclose(planned,sparse["price"],rtol=0,atol=1e-10)
    limits=check_sparse(sparse,a.training,planned)
    counts=training(source)
    guard=check_guard(guarded,a.training)
    compare(initial,"forecast-durable",initial["contrast"])
    compare(trained,"learned-return",trained["paired"])
    compare(guarded,"guarded-lower",guarded["stats"])
    compare(sparse,"cap-2",sparse["contrast"])
    checked={k:summarize(k,getattr(a,k)) for k in ("analytical","learned","guarded","sparse")}
    save_json(a.output,{"runs":checked,"same_state":counts,"guard":guard,"caps":limits})
    print("Same state",counts,"guard",guard,flush=True)
    print({k:(v["histories"],v["cohorts"]) for k,v in checked.items()},flush=True)


if __name__=="__main__":
    main()
