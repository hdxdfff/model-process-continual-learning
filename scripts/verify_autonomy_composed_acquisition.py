"""Independently check causal receipts, matched learning, and history-level effects."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_acquisition import (
    ARCHIVE, ARMS, CAP, CHOICES, CLOCK, DELAY, EPOCHS, HEAD_CAP, PERIOD, STEPS,
    independent_answer, independent_panels, one_history, stamp,
)
from scripts.autonomy_composed_rank import make_world
from scripts.run_autonomy_composed_acquisition import (
    DRAW, N, TRAIN, VALID, frozen, label_prefixes, select_on_new_development, solve_coefficients,
)
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import ci, read


PAID_CONTROLS = ("warm-rule","fixed","random","entropy")
CONTROL = (*PAID_CONTROLS,"threshold")
PRECISION = ("original","precision","retained","warm-rule")


def resign(world, hidden, observation):
    """Ledger facts use scalar gold, with one receipt exactly four steps after each answer."""
    queued = {}
    first, budget, passed = Counter(), Counter(), Counter()
    timeline = {}
    received = set(hidden["flipped"])
    assert len(observation["records"])==STEPS
    for t, (now,answer,gold,available,selection,code) in enumerate(observation["records"]):
        card = world["tasks"][t]
        expected = independent_answer(card,hidden)
        assert (now,gold,available)==(t,expected,queued.pop(t,None))
        assert type(answer) is int and 0<=answer<6
        era, offset = divmod(now,PERIOD)
        clock = str(t)
        if clock in world["offer"]:
            assert offset in CLOCK and selection in CHOICES
            if selection < 0:
                assert code is None
                passed[era] += 1
            else:
                assert code == independent_answer(world["offer"][clock][selection],hidden)
                budget[era] += 1
        else:
            assert offset not in CLOCK and selection is None and code is None
        correct = answer == expected
        tag = ("dsl" if card["date"]<0 else
               ("repeat" if hidden["repeat"][era] else "novel") if card["date"]==era else
               "old-1-4" if era-card["date"]<=4 else "old-5-12")
        first.update({"first":int(correct),tag+":n":1,tag+":ok":int(correct)})
        queued[t+DELAY] = correct ^ (t in received)
        timeline[t] = min(offset+1,max(0,t-DELAY+1)) + budget[era]
    assert len(queued)==DELAY
    assert dict(first)==observation["scores"]
    for era, item in enumerate(observation["attainment"]):
        if item is not None:
            assert item[0]//PERIOD == era and item[1]==timeline[item[0]]
    assert all(budget[i]+passed[i]==len(CLOCK) for i in range(EPOCHS))
    assert observation["cost"].get("paid",0)==sum(budget.values())
    assert observation["cost"].get("passes",0)==sum(passed.values())


def shape(value):
    return (value["theta"],value["live"],value["retired"])


def compare_numeric(predicted, readout, seed, arm):
    assert set(predicted)==set(readout)
    assert {k:v for k,v in predicted.items() if k!="weights"} == {
        k:v for k,v in readout.items() if k!="weights"
    }, (seed,arm,"observations")
    observed, replay = (x["weights"] for x in (readout,predicted))
    assert {k:v for k,v in observed.items() if k not in ("theta","live","retired")} == {
        k:v for k,v in replay.items() if k not in ("theta","live","retired")
    }, (seed,arm,"state")
    a,b=shape(observed),shape(replay)
    assert a[0].keys()==b[0].keys()
    coordinates = [(a[0][k],b[0][k]) for k in a[0]]
    for prefix, values in enumerate(a[1:],1):
        for x,y in zip(values,b[prefix],strict=True):
            assert x[:2]==y[:2]
            coordinates.extend(zip(x[2:],y[2:],strict=True))
    deviation = 0.
    for x,y in coordinates:
        one,two = np.asarray(x),np.asarray(y)
        assert one.shape==two.shape
        deviation=max(deviation,float(np.max(np.abs(one-two))))
    assert deviation <= 2.01e-10, (seed,arm,deviation)
    return deviation


def compare_feedback(data,x,y):
    pairs = []
    max_saved = [0,0]
    for h in data:
        a,b=(h["arms"][k]["attainment"] for k in (x,y))
        for i,j in zip(a,b,strict=True):
            if i is not None and j is not None:
                pairs.append((i,j))
            max_saved[0] += i is not None
            max_saved[1] += j is not None
    cost = [sum(z[side][1] for z in pairs) for side in (0,1)]
    return {"attained":max_saved,"joint":len(pairs),"confirmations":cost,
            "relative_saving":round(100*(cost[1]-cost[0])/cost[1],9) if cost[1] else None,
            "arrival_clock":[sum(z[side][0]%PERIOD for z in pairs) for side in (0,1)]}


def measure(data, method):
    n=len(data)
    boot=np.random.default_rng(method["bootstrap"]).integers(0,n,(20_000,n))
    histories={arm:np.array([h["arms"][arm]["scores"]["first"] for h in data]) for arm in ARMS}

    def test(value, opponents):
        actual = max(opponents,key=lambda k:int(histories[k].sum()))
        others = np.maximum.reduce([histories[a][boot].sum(axis=1) for a in opponents])
        winner = histories[value][boot].sum(axis=1)
        gap = histories[value].sum() - histories[actual].sum()
        return {"comparator":actual,"difference":ci(100*(winner-others)/(n*STEPS),float(100*gap/(n*STEPS))),
                "attainment":compare_feedback(data,value,actual)}

    def paired(diff,total):
        values = np.asarray(diff,dtype=float)
        return ci(100*values[boot].sum(axis=1)/total,float(100*values.sum()/total))

    stages = {}
    totals = {}
    panels = {}
    buckets = {}
    old_suffix = {}
    for arm in ARMS:
        runs = [r["arms"][arm] for r in data]
        at_release = [sum(r["published"][:-1]) for r in runs]
        at_end = [sum(r["final"][:-1]) for r in runs]
        late = [sum(r["final"]) for r in runs]
        erased = [sum(r["erased"]) for r in runs]
        oldest = [0,0,0]
        for story in runs:
            for a,b in zip(story["published"][:10],story["final"][:10],strict=True):
                oldest[0]+=a
                oldest[1]+=b
                oldest[2]+=24
        worst = min((b-a,h["seed"],i) for h,r in zip(data,runs,strict=True)
                    for i,(a,b) in enumerate(zip(r["published"][:-1],r["final"][:-1],strict=True)))
        panels[arm] = {"before":sum(at_release),"after":sum(at_end),
                       "forgetting":paired(np.array(at_end)-at_release,n*(EPOCHS-1)*24),
                       "overall":[sum(late),sum(erased)],
                       "no_retrieval":paired(np.array(late)-erased,n*EPOCHS*24),
                       "worst":[worst[1],worst[2],round(100*worst[0]/24,9)],"oldest":oldest}
        totals[arm] = dict(sum((Counter(r["cost"]) for r in runs),Counter()))
        totals[arm]["head_peak"]=max(r["weights"]["head_bytes"] for r in runs)
        totals[arm]["private_peak"]=max(r["weights"]["bytes"] for r in runs)
        categories = Counter()
        for item in runs:
            categories.update(item["scores"])
        buckets[arm]=dict(categories)
        old_suffix[arm]=sum(x["scores"].get("old-5-12:ok",0) for x in runs)
        stages[arm]=sum(x is not None for z in runs for x in z["attainment"])
    full = test("learned",(*CONTROL,*PRECISION[:-1],"learned-paid"))
    matched = test("learned-paid",PAID_CONTROLS)
    actions = {}
    for arm in ("learned-paid","learned"):
        differing = []
        for h in data:
            for i,j in zip(h["arms"][arm]["records"],h["arms"]["warm-rule"]["records"],strict=True):
                if i[4] is not None:
                    differing.append((i[4],j[4]))
        actions[arm]={"disagree":sum(i!=j for i,j in differing),"passes":sum(i<0 for i,j in differing),
                      "total_options":len(differing)}
    retention = {"precision_vs_original":paired(histories["precision"]-histories["original"],n*STEPS),
                 "retained_vs_precision":paired(histories["retained"]-histories["precision"],n*STEPS),
                 "warm_vs_retained":paired(histories["warm-rule"]-histories["retained"],n*STEPS)}
    requirements = panels["learned"]
    outcome = full["difference"]
    passed = bool(outcome["effect_pp"]>=5 and outcome["interval_95_pp"][0]>0 and
                  requirements["forgetting"]["effect_pp"]>=-3 and requirements["no_retrieval"]["effect_pp"]>0 and
                  full["attainment"]["relative_saving"] is not None and full["attainment"]["relative_saving"]>=20)
    return {"first":{k:int(v.sum()) for k,v in histories.items()},"all":full,"paid":matched,
            "parameter":panels,"cost":totals,"target":stages,"kinds":buckets,
            "old_suffix":old_suffix,"actions":actions,"retention":retention,"eligible":passed}


def audit(root, deep):
    method, config, secret = frozen(root)
    ids = method["seeds"]
    assert len(set(ids))==N and all(DRAW[0]<=seed<DRAW[1] for seed in ids)
    assert not set(ids).intersection((*TRAIN,*VALID))
    assert method["train"]==list(TRAIN) and method["selection"]==list(VALID)
    assert method["arms"]==list(ARMS) and method["clock"]==list(CLOCK)
    assert method["private_bytes"]==CAP and method["slots_bytes"]==HEAD_CAP
    assert method["tasks"]==STEPS and method["cycles"]==EPOCHS
    assert Counter(method["errors"].values())=={0:6,16:6,32:6}
    training = read(root/"development.json")
    if deep:
        assert label_prefixes()==training
    computed = solve_coefficients(training)
    assert all(np.max(np.abs(np.asarray(config[k])-v))<=1.01e-10 for k,v in computed.items())
    if deep:
        assert config==select_on_new_development(computed)
    verified = []
    biggest = 0.
    for seed in ids:
        world, hidden = make_world(seed,secret,method["errors"][str(seed)])
        panels = independent_panels(world,hidden)
        actual = read(root/"runs"/f"{seed}.json")
        assert actual["seed"]==seed and actual["autodiff"]=="torch-cpu"
        assert actual["methods"]==stamp({k:method[k] for k in ("source","profile","arms","slots_bytes")})
        assert set(actual["arms"])==set(ARMS)
        for name in ARMS:
            evidence = actual["arms"][name]
            resign(world,hidden,evidence)
            assert evidence["checkpoint"]["clock"]==250 and evidence["checkpoint"]["due"]==DELAY
            assert evidence["weights"]["head_bytes"]<=HEAD_CAP and evidence["weights"]["bytes"]<=CAP
            assert len(evidence["weights"]["retired"])==(10 if name in ARCHIVE else 0)
            fixture = one_history(seed,world,hidden,name,config,panels=panels)
            biggest=max(biggest,compare_numeric(fixture,evidence,seed,name))
        verified.append(actual)
        print("Independently checked",seed,flush=True)
    return {"source":method["source"],"summary":measure(verified,method),"fit":config,
            "prefix_states":len(training),"tolerance_observed":biggest}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--deep",action="store_true")
    args=p.parse_args()
    results=audit(args.root,args.deep)
    store(args.out,results)
    print(results["summary"]["first"],results["summary"]["all"],results["summary"]["paid"],flush=True)
