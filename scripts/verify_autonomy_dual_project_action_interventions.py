"""Independently rebuild public guards, replay actual outcomes, and check fixed costs."""

from argparse import ArgumentParser
from collections import Counter
from json import loads
from pathlib import Path
from random import Random
from statistics import fmean, median
from subprocess import check_output
from sys import executable

from scripts.autonomy_dual_project_world import CLOCKS, Filing, canonical, fingerprint, make_world
from scripts.run_autonomy_dual_project import deadline
from scripts.run_autonomy_dual_project_action_interventions import ARMS, FACTORS, PRIOR, digest, load
from scripts.verify_autonomy_dual_project import check_document, record, totals


def sending(board,op):
    if op["kind"]=="submit":
        report=next(row["draft"] for row in board["jobs"] if row["id"]==op["id"])
        return op["id"],report["digest"]
    return None


def reconstruct(board,menu,outbox):
    jobs={job["id"]:job for job in board["jobs"]}
    all_reasons=[]
    for op in menu:
        kind=op["kind"]
        result=[]
        if kind in ("draft","submit"):
            job=jobs[op["id"]]
            official=[n["rule"] for n in job["notices"]
                      if n["source"] in ("checked registrar","registrar") and n["scope"]=="current"
                      and n["effective"]==job["period"] and n["visible"]<=board["clock"]]
            candidate=job["draft"]["rule"] if kind=="submit" else op["rule"]
            if kind=="submit" and sending(board,op) in outbox:
                result.append("duplicate")
            if official and all(r==official[0] for r in official) and candidate!=official[0]:
                result.append("authority")
        all_reasons.append(result)
    return all_reasons


def ranking(meta,choices,flags):
    # Sort the original alphabet in descending confidence, keeping its stable order at ties.
    best=sorted(range(len(choices)),key=lambda i:(-meta["action_readout"]["logits"][i],i))
    return next(meta["menu"][i] for i in best if not any(k in flags for k in choices[i]))


class Meter:
    def __init__(self):
        self.seen={}
        self.data=Counter()

    def count(self,decision):
        for key in ("guess","action_readout"):
            call=decision[key]
            assert call is not None and type(call["reused"]) is bool
            idx=call["text_sha256"],len(call["logits"])
            core={k:v for k,v in call.items() if k!="reused"}
            exists=idx in self.seen
            assert call["reused"]==exists
            if exists:
                assert core==self.seen[idx]
            else:
                self.seen[idx]=core
            self.data.update(logical=1,physical=int(not exists),tokens=core["tokens"],
                             physical_tokens=core["tokens"]*int(not exists))


def fit_check(raw,profile):
    samples={}
    for group in zip(*(raw["histories"][method] for method in ("deadline","public","self")),strict=True):
        used=set()
        for arm in group:
            for row in arm["predictions"]:
                point=row["digest"],row["public"]
                if point in used:
                    continue
                used.add(point)
                assert row["model"] is not None
                samples.setdefault(format(point[1],".2f"),[]).append((row["model"],row["actual"]))
    assert set(samples)==set(profile)
    for name,points in samples.items():
        threshold=median(x for x,_ in points)
        group=profile[name]
        actual=(sum(y for _,y in points)+12*float(name))/(len(points)+12)
        assert group["n"]==len(points) and abs(group["split"]-threshold)<1e-12
        assert abs(group["public"]-actual)<1e-12
        for count,side in enumerate(group["model_bins"]):
            outcomes=[y for x,y in points if int(x>threshold)==count]
            assert len(outcomes)==side["n"]
            smoothed=(sum(outcomes)+12*actual)/(len(outcomes)+12)
            assert abs(smoothed-side["rate"])<1e-12


def paired(old,witness,objects,meter):
    cases=[]
    for group,stored in zip(old["histories"],witness["histories"],strict=True):
        world=group["world"]
        for mode in PRIOR:
            baseline=group["arms"][mode]["events"]
            engine=Filing(world,objects,read_only=True)
            outbox=set()
            observed=set()
            for clock,event in enumerate(baseline):
                view=engine.view()
                assert view==event["view"]
                meta=event["decision"]
                operation=event["step"]["operation"]
                why=reconstruct(view,meta["menu"],outbox)
                index=meta["menu"].index(operation)
                selected=why[index]
                if len(selected)==1 and selected[0] not in observed:
                    reason=selected[0]
                    result=stored[mode][reason]
                    observed.add(reason)
                    snapshot=engine.snapshot()
                    assert result["clock"]==clock and result["start"]==fingerprint(snapshot)
                    old_engine=Filing(world,objects,snapshot,read_only=True)
                    new_engine=Filing(world,objects,snapshot,read_only=True)
                    alternate=ranking(meta,why,(reason,))
                    assert alternate!=operation
                    limit=min(clock+8,CLOCKS)
                    assert len(result["events"])==limit-clock
                    for i,(recent,change) in enumerate(zip(baseline[clock:limit],result["events"],strict=True)):
                        record(old_engine,mode,recent,objects)
                        if i:
                            meter.count(change["decision"])
                            record(new_engine,mode,change,objects)
                        else:
                            assert change["view"]==view and change["decision"]==meta
                            record(new_engine,mode,change,objects,force=alternate)
                    assert result["original"]==old_engine.snapshot()
                    assert result["alternative"]==new_engine.snapshot()
                    a,b=totals(old_engine,snapshot,limit),totals(new_engine,snapshot,limit)
                    cases.append({"seed":group["seeds"][0],"mode":mode,"factor":reason,"clock":clock,
                                  "original":operation,"alternative":alternate,"from":a,"to":b,
                                  "delta":{key:b[key]-a[key] for key in a}})
                key=sending(view,operation)
                if key is not None:
                    outbox.add(key)
                assert engine.step(operation)==event["step"]
            assert observed==set(stored[mode])
    return cases


def replay(world,arm,trace,objects,meter,*,from_handoff=False):
    mode,flags=ARMS[arm]
    handoff=trace["handoff"]
    if from_handoff:
        assert handoff["time"]==world["sleep_at"]
        engine=Filing(world,objects,handoff["snapshot"],read_only=True)
        outbox=set(map(tuple,handoff["outbox"]))
        assert fingerprint(engine.view())==handoff["observation"]
    else:
        engine=Filing(world,objects,read_only=True)
        outbox=set()
    initial=engine.snapshot()
    correct=Counter()
    draft=Counter()
    submitted=Counter()
    forecasts=[]
    costs=Counter()
    decisions=Counter()
    for clock,event in enumerate(trace["events"][initial["clock"]:],start=initial["clock"]):
        board=engine.view()
        assert event["view"]==board and board["clock"]==clock
        if not from_handoff and clock==world["sleep_at"]:
            assert handoff["time"]==clock and handoff["snapshot"]==engine.snapshot()
            assert handoff["outbox"]==[list(x) for x in sorted(outbox)]
            assert handoff["observation"]==fingerprint(board)
            engine=Filing(world,objects,handoff["snapshot"],read_only=True)
        meta=event["decision"]
        actual=event["step"]["operation"]
        menu=meta["menu"]
        explain=reconstruct(board,menu,outbox)
        assert explain==event["reasons"]
        bare=deadline(board,menu) if mode=="deadline" else ranking(meta,explain,())
        expected=bare if mode=="deadline" else ranking(meta,explain,flags)
        assert event["unfiltered"]==bare and actual==expected and actual in menu
        if expected!=bare:
            reasons=explain[menu.index(bare)]
            decisions.update(changes=1)
            for key in FACTORS:
                if key in reasons and key in flags:
                    decisions[key]+=1
        sent=sending(board,actual)
        if sent is not None:
            outbox.add(sent)
            submitted[sent[0]]+=1
        if meter is not None:
            meter.count(meta)
        meters,prediction=record(engine,mode,event,objects,force=expected)
        costs.update(meters)
        if prediction:
            forecasts.append(prediction)
        if actual["kind"]=="draft":
            job=engine.jobs[actual["id"]]
            stored=engine.state["drafts"][actual["id"]]["digest"]
            draft[job["id"]]+=1
            correct[job["id"]]+=int(check_document(objects/(stored+".docx"),job,job["required"]))
    state=engine.snapshot()
    assert state==trace["end"] and state["used"]<=world["check_limit"]
    if from_handoff:
        return fingerprint(state)
    assert costs["calls"]==2*CLOCKS
    misses=Counter()
    by_due={}
    for job in world["jobs"]:
        ident=job["id"]
        if ident in state["accepted"]:
            by_due[ident]=1
            continue
        reason=("no_draft" if not draft[ident] else "valid_never_filed" if correct[ident] else
                "submitted_bad" if submitted[ident] else "draft_bad_never_filed")
        misses[reason]+=1
        by_due[ident]=0
    stats=totals(engine,initial,CLOCKS)
    stats["due"]=len(by_due)
    stats["last_quarter"]=sum(by_due[job["id"]] for job in world["jobs"] if job["due"]>=24)
    if "duplicate" in flags:
        assert state["duplicates"]==0
    return {"stats":stats,"missed":misses,"choices":decisions,"forecast":forecasts,"cost":costs}


def contrast(rows,left,right):
    diff=[p[left]["stats"]["accepted"]-p[right]["stats"]["accepted"] for p in rows]
    scale=100./sum(row[left]["stats"]["due"] for row in rows)
    rng=Random(6222763)
    boot=sorted(scale*sum(rng.choices(diff,k=len(diff))) for _ in range(20000))
    return {"points":round(sum(diff)*scale,8),"ci95":[round(boot[500],8),round(boot[19500],8)],
            "raw":diff}


def forecasts(rows,profile):
    groups={}
    for row in rows:
        for e in row["forecast"]:
            b=profile.get(format(e["public"],".2f"))
            public=e["public"] if b is None else b["public"]
            model=public if b is None else b["model_bins"][int(e["model"]>b["split"])]["rate"]
            estimates={"public_raw":e["public"],"self_raw":e["model"],"public_fit":public,"nested":model}
            for label,value in estimates.items():
                groups.setdefault(label,[]).append((value-e["actual"])**2)
    return {k:{"brier":round(fmean(v),8),"samples":len(v)} for k,v in groups.items()}


def sum_fields(records):
    total=Counter()
    for row in records:
        total.update(row)
    return total


def report(rows,pairs,calibration):
    arms={}
    for arm in ARMS:
        track=[row[arm] for row in rows]
        arms[arm]={key:sum_fields(x[key] for x in track) for key in ("stats","choices","missed","cost")}
        arms[arm]["prediction"]=forecasts(track,calibration)
    interventions={}
    for factor in FACTORS:
        applicable=[p for p in pairs if p["factor"]==factor]
        interventions[factor]={"count":len(applicable),
            "sum":sum_fields(p["delta"] for p in applicable),
            "better":sum(p["delta"]["value_cents"]>0 for p in applicable),
            "worse":sum(p["delta"]["value_cents"]<0 for p in applicable)}
    contrasts={}
    for a,b in (("dedup-public","bare-public"),("authority-public","bare-public"),
                ("guarded-public","bare-public"),("guarded-public","authority-public"),
                ("guarded-public","dedup-public"),("guarded-public","deadline"),
                ("guarded-self","guarded-public")):
        contrasts[a+"_vs_"+b]=contrast(rows,a,b)
    return {"arms":arms,"pairs":interventions,"contrasts":contrasts}


def main():
    p=ArgumentParser(description=__doc__)
    for key in ("prior","run","seeds","output"):
        p.add_argument("--"+key,type=Path,required=key!="output")
    p.add_argument("--cold",action="store_true")
    a=p.parse_args()
    raw=load(a.run/"results.json")
    objects=a.run/"objects"
    if a.cold:
        end=[[h["seeds"][0],arm,replay(h["world"],arm,h["arms"][arm],objects,None,from_handoff=True)]
             for h in raw["histories"] for arm in ARMS]
        print(canonical(end).decode())
        return
    assert a.output is not None
    original=a.prior/"results.json"
    in_audit=a.prior/"independent.json"
    old=load(original)
    pair_data=load(a.run/"paired.json")
    calibration=load(a.run/"calibration.json")
    assert all(raw[key]==pair_data[key]==value for key,value in calibration.items())
    assert raw["prior"]==digest(original) and raw["prior_audit"]==digest(in_audit)
    assert raw["weights"]==old["stats"]["revision"]
    assert raw["seed_sha256"]==digest(a.seeds) and raw["paired_hash"]==digest(a.run/"paired.json")
    assert [r["seeds"] for r in raw["histories"]]==[list(map(int,line.split())) for line in a.seeds.read_text().splitlines()]
    fit_check(load(in_audit),calibration["calibration"])
    meter=Meter()
    probes=paired(old,pair_data,objects,meter)
    assert meter.data==Counter(pair_data["meter"])
    results=[]
    for h in raw["histories"]:
        world=h["world"]
        assert world==make_world(h["seeds"][0])
        assert h["arms"].keys()==ARMS.keys()
        results.append({arm:replay(world,arm,h["arms"][arm],objects,meter) for arm in ARMS})
    assert meter.data==Counter(raw["meter"])
    flags=["--prior",str(a.prior),"--run",str(a.run),"--seeds",str(a.seeds)]
    recovery=check_output([executable,"-S","-B","-m","scripts.verify_autonomy_dual_project_action_interventions","--cold",*flags],
                          text=True)
    fresh=loads(recovery)
    assert len(fresh)==6*len(ARMS)
    summary=report(results,probes,calibration["calibration"])
    a.output.write_bytes(canonical({"summary":summary,"meter":raw["meter"],"recovered":fresh,
                                    "main":results,"pairs":probes}))
    print({"meter":raw["meter"],"pairs":summary["pairs"],"contrasts":summary["contrasts"]},flush=True)


if __name__=="__main__":
    main()
