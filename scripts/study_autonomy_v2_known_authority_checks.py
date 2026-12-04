"""Replay one check of an already visible authority with a read-isolated actual model."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.autonomy_dual_project_isolated import isolated_worker, receive, send
from scripts.autonomy_dual_project_world import CLOCKS, Filing, fingerprint
from scripts.run_autonomy_dual_project import decide
from scripts.run_autonomy_dual_project_action_interventions import (
    FACTORS, digest, load, notices, rules_for, save, select, sent_key,
)
from scripts.verify_autonomy_dual_project import record, totals
from scripts.verify_autonomy_dual_project_action_interventions import reconstruct, ranking, sending, sum_fields

ARM = "guarded-public"


class RemoteReadout:
    def __init__(self,worker):
        self.worker=worker

    def read(self,text,options):
        send(self.worker.stdin,{"prompt":text,"options":options})
        return receive(self.worker.stdout)


def positions(study):
    for entry in study["histories"]:
        rows=entry["arms"][ARM]["events"]
        for index,row in enumerate(rows):
            action=row["step"]["operation"]
            if action["kind"]=="check" and action["id"] in rules_for(row["view"]):
                yield entry,index
                break


def start_prefix(rows,index,engine):
    outbox=set()
    for row in rows[:index]:
        view=engine.view()
        operation=row["step"]["operation"]
        key=sending(view,operation)
        if key is not None:
            outbox.add(key)
        assert view==row["view"] and engine.step(operation)==row["step"]
    return outbox


def prepare_case(entry,index,objects,reader):
    world=entry["world"]
    rows=entry["arms"][ARM]["events"]
    engine=Filing(world,objects)
    outbox=start_prefix(rows,index,engine)
    initial=engine.snapshot()
    views=[]
    ending=min(CLOCKS,index+8)
    for clock in range(index,ending):
        if clock==index:
            board=engine.view()
            meta=rows[clock]["decision"]
            assert board==rows[clock]["view"]
            held=rows[clock]["step"]["operation"]
            options=notices(board,meta["menu"],outbox)
            choice=[r+["first-check"] if a==held else r for a,r in zip(meta["menu"],options,strict=True)]
            op=select(meta,choice,(*FACTORS,"first-check"))
            assert op!=held
        else:
            board,_,meta=decide(engine,"public",reader)
            op=select(meta,notices(board,meta["menu"],outbox),FACTORS)
        key=sent_key(board,op)
        if key is not None:
            outbox.add(key)
        views.append({"view":board,"decision":meta,"step":engine.step(op)})
    return {"seed":entry["seeds"][0],"clock":index,"start":fingerprint(initial),
            "events":views,"end":engine.snapshot()}


def independent_locations(study):
    for h in study["histories"]:
        clock=None
        for row in h["arms"][ARM]["events"]:
            op=row["step"]["operation"]
            if op["kind"]!="check":
                continue
            job=next(x for x in row["view"]["jobs"] if x["id"]==op["id"])
            authority=[n["rule"] for n in job["notices"] if n["source"] in ("registrar","checked registrar")
                       and n["scope"]=="current" and n["effective"]==job["period"]
                       and n["visible"]<=row["view"]["clock"]]
            if authority and all(candidate==authority[0] for candidate in authority):
                clock=row["view"]["clock"]
                break
        if clock is not None:
            yield h,clock


def assess(entry,clock,expected,objects):
    world=entry["world"]
    events=entry["arms"][ARM]["events"]
    before=Filing(world,objects,read_only=True)
    sent=start_prefix(events,clock,before)
    state=before.snapshot()
    assert fingerprint(state)==expected["start"] and entry["seeds"][0]==expected["seed"]
    assert clock==expected["clock"]
    original=Filing(world,objects,state,read_only=True)
    alternative=Filing(world,objects,state,read_only=True)
    end=min(CLOCKS,clock+8)
    cpu_cost=Counter()
    assert len(expected["events"])==end-clock
    for i,(old,new) in enumerate(zip(events[clock:end],expected["events"],strict=True)):
        actual=old["step"]["operation"]
        record(original,"public",old,objects,force=actual)
        board=alternative.view()
        meta=new["decision"]
        reasons=reconstruct(board,meta["menu"],sent)
        if i==0:
            assert old["view"]==new["view"] and old["decision"]==new["decision"]
            reasons[meta["menu"].index(actual)].append("first-check")
        option=ranking(meta,reasons,(*FACTORS,"first-check"))
        cost,_=record(alternative,"public",new,objects,force=option)
        if i:
            cpu_cost.update(cost)
        key=sending(board,option)
        if key is not None:
            sent.add(key)
    assert alternative.snapshot()==expected["end"]
    a,b=totals(original,state,end),totals(alternative,state,end)
    return {"seed":expected["seed"],"clock":clock,"from":a,"to":b,
            "delta":{k:b[k]-a[k] for k in a},"meter":cpu_cost}


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("run","audit"))
    for name in ("source","prior","launcher","model","folder","runs","output"):
        a.add_argument("--"+name,type=Path)
    a.add_argument("--site",type=Path,action="append",default=[])
    p=a.parse_args()
    p.private=p.prior/"results.json"
    study=load(p.private)
    if p.mode=="run":
        from shutil import copytree
        p.folder.mkdir()
        objects=p.folder/"objects"
        copytree(p.prior/"objects",objects)
        registered=[[entry["seeds"][0],clock] for entry,clock in positions(study)]
        assert registered
        save(p.folder/"commitment.json",{"source":digest(p.private),"locations":registered})
        with isolated_worker(p,p.folder/"scratch",p.folder/"isolated.log") as (worker,ready):
            assert ready["revision"]==study["weights"]
            reader=RemoteReadout(worker)
            scenarios=[prepare_case(entry,clock,objects,reader) for entry,clock in positions(study)]
        save(p.runs,{"source":digest(p.private),"commitment":digest(p.folder/"commitment.json"),
                     "isolated":True,"cases":scenarios})
        print("Read-isolated verification interventions:",len(scenarios),flush=True)
    else:
        rows=load(p.runs)
        commit=load(p.folder/"commitment.json")
        assert rows["source"]==digest(p.private)==commit["source"]
        assert rows["commitment"]==digest(p.folder/"commitment.json")
        locations=list(independent_locations(study))
        assert commit["locations"]==[[entry["seeds"][0],clock] for entry,clock in locations]
        assert rows["isolated"] is True
        report=[assess(entry,clock,case,p.folder/"objects")
                for (entry,clock),case in zip(locations,rows["cases"],strict=True)]
        combined={"cases":len(report),"total":sum_fields(row["delta"] for row in report),
                  "meter":sum_fields(row["meter"] for row in report),
                  "individual":report}
        save(p.output,combined)
        print({k:v for k,v in combined.items() if k!="individual"},flush=True)


if __name__=="__main__":
    main()
