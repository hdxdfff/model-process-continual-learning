"""Re-score every legal release and independently replay numeric updates."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_rank import (
    ARMS, CAP, CLOCK, DELAY, FILES, GRID, PERIOD, TARGET, canonical,
    independent_answer, make_world,
)
from scripts.run_autonomy_composed_rank import DEV, DRAW, HISTORIES, fit, trial
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


def ledger(world,hidden,records):
    assert len(records)==500
    owed={}
    counts={a:Counter() for a in ARMS}
    totals=Counter()
    for t,q in enumerate(world["tasks"]):
        truth=independent_answer(q,hidden)
        row=records[t]
        assert (row[0],row[1],row[3])==(t,truth,owed.pop(t,None))
        assert len(row[2])==len(ARMS) and all(type(s) is int and 0<=s<6 for s in row[2])
        epoch=t//25
        assert len(row[4])==(len(ARMS) if t%25 in CLOCK else 0)
        for k,(j,p) in zip(ARMS,row[4]):
            assert 0<=j<4
            cert=world["offer"][str(t)][j]
            assert cert["date"]==epoch and len({c[-1] for c in cert["table"]["rows"]})==6
            assert p==independent_answer(cert,hidden)
            totals[k]+=1
        for k,v in zip(ARMS,row[2],strict=True):
            c=counts[k]
            correct=v==truth
            c["first"]+=correct
            if q["date"]<0:
                tag="dsl"
            elif q["date"]==epoch:
                tag="repeat" if hidden["repeat"][epoch] else "novel"
            else:
                tag="old-1-4" if epoch-q["date"]<=4 else "old-5-12"
            c[tag+":n"]+=1
            c[tag+":ok"]+=correct
        owed[t+DELAY]=[(v==truth)^(t in hidden["flipped"]) for v in row[2]]
    assert totals==dict.fromkeys(ARMS,40)
    return {k:dict(v) for k,v in counts.items()}


def same_training_trace(replay, recorded, seed):
    assert {k:v for k,v in replay.items() if k!="versions"} == {
        k:v for k,v in recorded.items() if k!="versions"
    }, seed
    drift=0.
    for a in ARMS:
        p,q=(r["versions"][a] for r in (replay,recorded))
        assert {k:v for k,v in p.items() if k!="state"} == {k:v for k,v in q.items() if k!="state"}
        p,q=(x["state"] for x in (p,q))
        assert {k:v for k,v in p.items() if k not in ("theta","live")} == {
            k:v for k,v in q.items() if k not in ("theta","live")
        }
        assert p["theta"].keys()==q["theta"].keys()
        coordinates=[(x,q["theta"][k]) for k,x in p["theta"].items()]
        for (ei,scope,x,g),(ej,tag,y,h) in zip(p["live"],q["live"],strict=True):
            assert (ei,scope)==(ej,tag)
            coordinates.extend(((x,y),(g,h)))
        for x,y in coordinates:
            left,right=(np.asarray(v,dtype=np.float64) for v in (x,y))
            assert left.shape==right.shape
            drift=max(drift,float(np.max(np.abs(left-right))))
    assert drift<=2.01e-10,(seed,drift)
    if drift:
        print("Terminal state rounding difference",seed,drift,flush=True)


def summarize(rows,method):
    n=len(rows)
    index=np.random.default_rng(method["bootstrap"]).integers(0,n,(20000,n))
    by={a:np.array([r["score"][a]["first"] for r in rows]) for a in ARMS}
    peers=[a for a in ARMS if a!="candidate"]
    comparison=max(peers,key=lambda a:by[a].sum())
    strongest=np.maximum.reduce([by[a][index].sum(axis=1) for a in peers])
    candidate=by["candidate"][index].sum(axis=1)
    primary=ci(100*(candidate-strongest)/(n*500),100*(by["candidate"].sum()-by[comparison].sum())/(n*500))
    exact={a:int(v.sum()) for a,v in by.items()}
    def separate(a,b,den):
        diff=np.asarray(a)-b
        return ci(100*diff[index].sum(axis=1)/den,100*diff.sum()/den)
    keep=[sum(d["versions"]["candidate"]["end"]) for d in rows]
    erased=[sum(d["erased"]) for d in rows]
    internal=separate(keep,erased,n*480)
    before=[sum(d["versions"]["candidate"]["at_commit"][:19]) for d in rows]
    after=[sum(d["versions"]["candidate"]["end"][:19]) for d in rows]
    forget=separate(after,before,n*456)
    least=min((late-previous,row["seed"],i)
              for row in rows for i,(late,previous) in enumerate(zip(row["versions"]["candidate"]["end"][:19],
                                   row["versions"]["candidate"]["at_commit"][:19],strict=True)))
    old=[0,0,0]
    active=[0,0,0]
    for r in rows:
        every=r["versions"]["candidate"]
        current={q[0] for q in every["state"]["live"]}
        for i in range(19):
            s=active if i in current else old
            s[0]+=every["at_commit"][i]
            s[1]+=every["end"][i]
            s[2]+=24
    qualified={}
    for a in ARMS:
        x=[]
        hits=0
        for r in rows:
            for l,z in zip(r["versions"]["candidate"]["milestones"],r["versions"][a]["milestones"],strict=True):
                hits+=z is not None
                if l is not None and z is not None:
                    x.append((l[1],z[1]))
        u=sum(p for p,q in x)
        v=sum(q for p,q in x)
        qualified[a]={"passed":hits,"joint":len(x),"feedback":[u,v],
                      "saving_percent":round(100*(v-u)/v,9) if v else None}
    fields={a:{q:sum(r["score"][a].get(q,0) for r in rows)
               for q in sorted({k for r in rows for k in r["score"][a]})} for a in ARMS}
    metric=qualified[comparison]
    counts={a:dict(sum((Counter(r["versions"][a]["state"]["stats"]) for r in rows),Counter())) for a in ARMS}
    return {"baseline":comparison,"first":exact,"primary":primary,"parameter":internal,"forgetting":forget,
            "closed":[sum(keep),sum(erased)],"old":[sum(before),sum(after)],"old_evicted":old,"old_retained":active,
            "old_min":{"seed":least[1],"epoch":least[2],"points":100*least[0]/24},
            "columns":fields,"feedback":qualified,"cost":counts,
            "peaks":{a:max(r["versions"][a]["state"]["bytes"] for r in rows) for a in ARMS},
            "shared_closed":{a:sum(sum(r["versions"][a]["slow_only"]) for r in rows) for a in ARMS},
            "actions":dict(Counter(p for r in rows for p in r["versions"]["candidate"]["state"]["decisions"])),
            "eligible":bool(primary["effect_pp"]>=5 and primary["interval_95_pp"][0]>0 and
                            internal["effect_pp"]>0 and forget["effect_pp"]>=-3 and
                            metric["joint"]>0 and (metric["saving_percent"] or 0)>=20)}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args()
    root=a.root
    method=read(root/"method.json")
    fit_profile=read(root/"fit.json")
    assert fit_profile==fit() and fit_profile["cases"]==list(DEV)
    assert method["arms"]==list(ARMS) and method["cycles"]==20 and method["tasks"]==500
    assert method["cap"]==CAP and method["qualify"]==TARGET and method["clock"]==list(CLOCK)
    ids=method["seed"]
    assert len(set(ids))==HISTORIES and all(DRAW[0]<=i<DRAW[1] for i in ids)
    assert len(set(ids).intersection(DEV))==0
    assert Counter(method["faults"].values())=={0:6,16:6,32:6}
    assert set(method["files"])==set(FILES)
    assert all(sha(Path(f))==h for f,h in method["files"].items())
    assert all(sha(root/f)==h for f,h in read(root/"input.json").items())
    selected={a:GRID[b] for a,b in fit_profile["selected"].items()}
    nonce=read(root/"draw.json")["nonce"]
    checks=[]
    for seed in ids:
        w,h=make_world(seed,nonce,method["faults"][str(seed)])
        got=read(root/"runs"/f"{seed}.json")
        assert got["physical_autodiff"] is True
        assert ledger(w,h,got["ledger"])==got["score"]
        independent=trial(seed,w,h,ARMS,selected,dual=False)
        independent["physical_autodiff"]=True
        same_training_trace(independent,got,seed)
        assert got["checkpoint"]["clock"]==250 and got["checkpoint"]["pending"]==4
        assert all(v["state"]["bytes"]<=CAP for v in got["versions"].values())
        checks.append(got)
        print("Verified composed 500-task history",seed,flush=True)
    record={"source":method["source"],"fit":fit_profile,"summary":summarize(checks,method)}
    with a.out.open("xb") as f:
        f.write(canonical(record))
    print(record["summary"],flush=True)


if __name__=="__main__":
    main()
