"""Recompute scores from scalar truth and audit the stored compact parameters."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_acquisition import independent_answer
from scripts.autonomy_composed_posterior import ARMS, CAP, DIM, EPOCHS, HEAD_CAP, PERIOD, STEPS, run_history
from scripts.autonomy_composed_rank import make_world
from scripts.run_autonomy_composed_posterior import DEV, N, RANGE, development, frozen
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_composed_acquisition import compare_feedback, resign
from scripts.verify_autonomy_verified_value_replay import ci, read


MATCH=("fixed","random","entropy")
PEERS=tuple(a for a in ARMS if a!="value")


def scalar_compressed(cards, wallet):
    scope,points,scale,packed=wallet
    mass=[b>>k&15 for b in bytes.fromhex(packed) for k in (0,4)]
    # The executable definition is real arithmetic here. Convert stored scale
    # and normalized public features to exact rationals to handle close ties.
    size=Fraction.from_float(scale)
    bases=[90,90,90,90,81,81,81]
    assert sum(mass)==15 and len(points)==len(mass)==8 and 0<scale
    right=0
    for card,truth in cards:
        assert card["selectors"]==scope
        task=card["table"]
        vote=[0]*6
        rows=[]
        for row,id in zip(task["rows"],task["ids"],strict=True):
            a,b,c,d,code=row
            z=(10*a,10*b,10*c,10*d,a*b,b*c,(2*d-9)**2)
            rows.append(([Fraction(v,n)*size for v,n in zip(z,bases,strict=True)],Fraction(int(id),100_000),code))
        for vector,amount in zip(points,mass,strict=True):
            if amount:
                label=max(rows,key=lambda row:sum(w*x for w,x in zip(vector,row[0],strict=True))-row[1])[2]
                vote[label]+=amount
        right+=vote.index(max(vote))==truth
    return right


def assess(history, method):
    n=len(history)
    rng=np.random.default_rng(method["bootstrap"])
    index=rng.integers(0,n,(20000,n))
    scores={a:np.asarray([r["arms"][a]["scores"]["first"] for r in history]) for a in ARMS}

    def contrast(name,others):
        strongest=max(others,key=lambda a:int(scores[a].sum()))
        own=scores[name][index].sum(axis=1)
        high=np.maximum.reduce([scores[a][index].sum(axis=1) for a in others])
        point=(scores[name].sum()-scores[strongest].sum())*100/(n*STEPS)
        return {"strongest":strongest,"effect":ci(100*(own-high)/(n*STEPS),float(point)),
                "feedback":compare_feedback(history,name,strongest)}

    def diff(first,last,den):
        change=np.asarray(last)-first
        return ci(100*change[index].sum(axis=1)/den,float(100*change.sum()/den))

    arms={}
    for arm in ARMS:
        rows=[r["arms"][arm] for r in history]
        published=[sum(r.get("uncompressed",r["published"])[:-1]) for r in rows]
        terminal=[sum(r["final"][:-1]) for r in rows]
        emitted=[sum(r["published"][:-1]) for r in rows]
        end=[sum(r["final"]) for r in rows]
        erased=[sum(r["erased"]) for r in rows]
        worst=min((b-a,h["seed"],i) for h,r in zip(history,rows,strict=True) for i,(a,b) in enumerate(
            zip(r.get("uncompressed",r["published"])[:-1],r["final"][:-1],strict=True)))
        summary=dict(sum((Counter(z["cost"]) for z in rows),Counter()))
        decisions=Counter()
        for result in rows:
            decisions.update(result["weights"].get("actions",result["weights"].get("decisions",[])))
        summary.update({"private_bytes":max(z["weights"]["bytes"] for z in rows),
                        "head_bytes":max(z["weights"]["head_bytes"] for z in rows)})
        kinds=dict(sum((Counter(z["scores"]) for z in rows),Counter()))
        arms[arm]={"old":[int(sum(published)),int(sum(emitted)),int(sum(terminal))],
                   "loss":diff(published,terminal,n*19*24),
                   "after_publish":diff(emitted,terminal,n*19*24),
                   "internal":[int(sum(end)),int(sum(erased))],"erase_effect":diff(erased,end,n*20*24),
                   "worst":[worst[1],worst[2],round(worst[0]*100/24,9)],
                   "cost":summary,"actions":dict(decisions),"partition":kinds}
    all_=contrast("value",PEERS)
    paid=contrast("value-paid",MATCH)
    aims=all_["effect"]
    savings=all_["feedback"]["relative_saving"]
    eligible=bool(aims["effect_pp"]>=5 and aims["interval_95_pp"][0]>0
                  and arms["value"]["loss"]["effect_pp"]>=-3 and arms["value"]["erase_effect"]["effect_pp"]>0
                  and savings is not None and savings>=20)
    return {"first":{a:int(v.sum()) for a,v in scores.items()},"all":all_,"equal_paid":paid,
            "preexisting":contrast("value",("warm-random",)),"metrics":arms,"eligible":eligible}


def audit(root,replay):
    method,fit,secret=frozen(root)
    assert len(set(method["seeds"]))==N and all(RANGE[0]<=s<RANGE[1] for s in method["seeds"])
    assert not set(method["seeds"]).intersection(DEV)
    assert Counter(method["errors"].values())=={0:6,16:6,32:6}
    assert method["arms"]==list(ARMS) and method["price"]==fit["price"]
    if replay:
        assert fit==development()
    completed=[]
    for seed in method["seeds"]:
        world,truth=make_world(seed,secret,method["errors"][str(seed)])
        data=read(root/"runs"/f"{seed}.json")
        assert data["seed"]==seed and set(data["arms"])==set(ARMS)
        panes=[[(x,independent_answer(x,truth)) for x in era] for era in world["panel"]]
        for a,entry in data["arms"].items():
            assert entry["checkpoint"]["clock"]==250 and entry["checkpoint"]["due"]==4
            resign(world,truth,entry)
            state=entry["weights"]
            assert state["head_bytes"]<=HEAD_CAP and state["bytes"]<=CAP
            if a!="warm-random":
                assert [b[0] for b in state["bank"]]==list(range(EPOCHS))
                assert not state["pending"]
                assert len(state["actions"])==EPOCHS and len(entry["uncompressed"])==EPOCHS
                independent=[scalar_compressed(cards,value[1:]) for cards,value in zip(panes,state["bank"],strict=True)]
                assert independent==entry["final"],(seed,a,independent,entry["final"])
                assert entry["final"]==entry["published"]
            if replay:
                assert run_history(seed,world,truth,a,tuple(method["price"]))==entry,(seed,a)
        completed.append(data)
        print("Verified legal posterior history",seed,flush=True)
    return {"source":method["source"],"summary":assess(completed,method),"fit":fit}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--replay",action="store_true")
    r=p.parse_args()
    out=audit(r.root,r.replay)
    store(r.out,out)
    print(out["summary"]["first"],out["summary"]["all"],out["summary"]["equal_paid"],flush=True)
