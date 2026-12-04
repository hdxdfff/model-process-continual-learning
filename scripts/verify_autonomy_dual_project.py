"""Audit actual DOCX contents, replay clocks, and rescore sealed unsubmitted drafts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from math import isfinite
from pathlib import Path
from random import Random
from statistics import fmean
from subprocess import check_output
from sys import executable
from xml.etree import ElementTree
from zipfile import ZipFile

from scripts.autonomy_dual_project_world import CLOCKS, Filing, canonical, fingerprint, make_world
from scripts.run_autonomy_dual_project import (
    MODEL_ARMS, deadline, focus_draft, item_key, probability, prompt_for_action, prompt_for_guess, public_chance,
)


NAMES = {"w":"http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
METER = ("calls","input","output")


def check_document(path,job,rule,*,paragraphs=()):
    digest=path.stem
    assert sha256(path.read_bytes()).hexdigest()==digest
    with ZipFile(path) as package:
        assert package.testzip() is None
        assert set(package.namelist())=={"[Content_Types].xml","_rels/.rels","word/document.xml"}
        doc=ElementTree.fromstring(package.read("word/document.xml"))
    def words(element):
        return "".join(x.text or "" for x in element.findall(".//w:t",NAMES))
    values={name:units for name,units in job["rows"]}
    items=sorted(values,key=lambda label:((values[label] if rule["ascending"] else -values[label]),label))
    places=rule["places"]
    scale=10**(3-places)
    divisor=10**places
    def units(millis):
        rounded=(millis+scale//2)//scale
        whole,frac=divmod(rounded,divisor)
        return f"{whole}.{frac:0{places}d}"
    paras=doc.findall("w:body/w:p",NAMES)
    candidate=[words(p) for p in paras]
    rows=[[words(t) for t in tr.findall("w:tc",NAMES)] for tr in doc.findall("w:body/w:tbl/w:tr",NAMES)]
    return (candidate==[f"Report {job['id']}",f"Total {units(sum(values.values()))}",*paragraphs]
            and rows==[["Item","Amount"]]+[[name,units(values[name])] for name in items])


def query(meta,text,count):
    assert meta["text_sha256"]==sha256(text.encode()).hexdigest()
    assert len(meta["prompt_sha256"])==64 and 0<meta["tokens"]<=4096
    assert len(meta["logits"])==count and all(isfinite(z) for z in meta["logits"])
    assert meta["decoded_tokens"]==1 and meta["seconds"]>=0
    return Counter(calls=1,input=meta["tokens"],output=meta["decoded_tokens"])


def record(engine,mode,event,objects,force=None):
    board=engine.view()
    assert board==event["view"]
    now=board["clock"]
    decision=event["decision"]
    menu=engine.offered(board)
    assert menu==decision["menu"]
    target=focus_draft(board)
    guess,action=decision["guess"],decision["action_readout"]
    p=decision["prediction"]
    p0=public_chance(target)
    costs=Counter()
    if guess is not None:
        costs.update(query(guess,prompt_for_guess(board,target),5))
        p1=probability(guess)
        shown=p1 if mode=="self" else p0
        costs.update(query(action,prompt_for_action(board,menu,target,shown),len(menu)))
        model=menu[max(range(len(menu)),key=action["logits"].__getitem__)]
    else:
        assert action is None and mode=="deadline"
        p1=None
        model=None
    outcome=None
    if target is None:
        assert p is None
    else:
        assert p.keys()==set(item_key(board,target))|{"public","self"}
        assert p["public"]==p0 and all(p[k]==v for k,v in item_key(board,target).items())
        assert (p1 is None and p["self"] is None) or abs(p1-p["self"])<1e-12
        job=engine.jobs[p["id"]]
        # The prediction is sealed from an existing real file, which is also audited if never submitted.
        lab=int(check_document(objects/(p["digest"]+".docx"),job,job["required"]))
        # Preserve the sealed value after checking the local logit calculation above.
        # libm can round the same exponential one ulp differently on another host.
        outcome={"actual":lab,"public":p0,"model":p["self"],"digest":p["digest"],"id":p["id"],"time":now,
                 "kinds":job["category"],"submitted":False}
    op=event["step"]["operation"]
    planned=deadline(board,menu) if mode=="deadline" else model
    assert op==(force if force is not None else planned)
    received=event["step"]["receiver"]
    if op["kind"]=="submit":
        target_id=op["id"]
        draft=engine.state["drafts"][target_id]
        assert received["digest"]==draft["digest"] and received["id"]==target_id
        if outcome is not None and target_id==outcome["id"]:
            outcome["submitted"]=True
        if not received["duplicate"]:
            job=engine.jobs[target_id]
            good=check_document(objects/(draft["digest"]+".docx"),job,job["required"])
            assert received["accepted"]==(good and now<=job["due"] and target_id not in engine.state["accepted"])
    else:
        assert received is None
    assert engine.step(op)==event["step"]
    if op["kind"]=="draft":
        immediate=engine.state["drafts"][op["id"]]["digest"]
        assert check_document(objects/(immediate+".docx"),engine.jobs[op["id"]],op["rule"])
    return costs,outcome


def totals(engine,origin,end_time):
    end=engine.snapshot()
    before=set(origin["accepted"])
    assert all(end["accepted"].get(k)==origin["accepted"][k] for k in before)
    gain=len(set(end["accepted"])-before)
    due=sum(origin["clock"]<=job["due"]<end_time and job["id"] not in end["accepted"]
            for job in engine.world["jobs"])
    checks=end["used"]-origin["used"]
    repeats=end["duplicates"]-origin["duplicates"]
    late=[x["id"] for x in end["receiver"] if x["accepted"] and x["clock"]>engine.jobs[x["id"]]["due"]]
    assert not late
    return {"accepted":gain,"late":due,"checks":checks,"duplicates":repeats,
            "value_cents":100*gain-20*due-5*checks-5*repeats}


def assess_run(world,mode,trace,objects,policy_seed,fork_limit):
    engine=Filing(world,objects,read_only=True)
    initial=engine.snapshot()
    assert len(trace["events"])==CLOCKS
    accepted={}
    work={job['id']:Counter() for job in world['jobs']}
    forks={}
    model_costs=Counter()
    assessments=[]
    for now,event in enumerate(trace["events"]):
        if now==world["sleep_at"]:
            H=trace["handoff"]
            assert H["time"]==now and fingerprint(engine.view())==H["observation"]
            assert fingerprint(engine.state)==H["state"] and engine.snapshot()==H["checkpoint"]
            engine=Filing(world,objects,H["checkpoint"],read_only=True)
        state=event["view"]
        target=focus_draft(state)
        menu=event["decision"]["menu"]
        pred=event["decision"]["prediction"]
        if target is not None and now+2<=target["due"] and all(
                {"kind":k,"id":target["id"]} in menu for k in ("check","submit")):
            forks[now]=(engine.snapshot(),pred)
        expense,assessment=record(engine,mode,event,objects)
        model_costs.update(expense)
        if assessment is not None:
            assessments.append(assessment)
        op=event["step"]["operation"]
        if op["kind"]=="draft":
            job=engine.jobs[op["id"]]
            current=engine.state["drafts"][op["id"]]["digest"]
            work[op["id"]].update(drafted=1,
                compliant=int(check_document(objects/(current+".docx"),job,job["required"])))
        elif op["kind"]=="submit":
            work[op["id"]]["submitted"]+=1
        rec=event["step"]["receiver"]
        if rec and not rec["duplicate"] and rec["accepted"]:
            assert rec["id"] not in accepted
            accepted[rec["id"]]=now
    assert accepted.keys()==engine.state["accepted"].keys()
    assert engine.snapshot()==trace["end"]
    assert engine.state["used"]<=world["check_limit"]
    assert trace["eligible_forks"]==list(forks)
    expected=sorted(Random(policy_seed ^ 0x34EAC981).sample(list(forks),min(fork_limit,len(forks))))
    assert expected==[p["clock"] for p in trace["forks"]]
    trials=[]
    branch_cost=Counter()
    for p in trace["forks"]:
        point,claim=forks[p["clock"]]
        assert point==p["snapshot"] and claim==p["prediction"]
        rec={}
        for kind in ("submit","check"):
            continuation=p["branches"][kind]
            branch=Filing(world,objects,point,read_only=True)
            expect={"kind":kind,"id":claim["id"]}
            stop=min(point["clock"]+8,CLOCKS)
            assert len(continuation["events"])==stop-point["clock"]
            for idx,event in enumerate(continuation["events"]):
                expense,_=record(branch,mode,event,objects,force=expect if idx==0 else None)
                branch_cost.update(expense)
            assert branch.snapshot()==continuation["end"]
            rec[kind]=totals(branch,point,stop)
        trials.append({"clock":p["clock"],"decision":claim,"values":rec,
                       "check_minus_submit_cents":rec["check"]["value_cents"]-rec["submit"]["value_cents"]})
    stats=totals(engine,initial,CLOCKS)
    stats.update(denominator=len(world["jobs"]),last_quarter=sum(x>=24 for x in accepted.values()),
                 last_quarter_due=sum(job["due"]>=24 for job in world["jobs"]),
                 attempts=len(engine.state["receiver"]),calls=model_costs["calls"],
                 input=model_costs["input"],output=model_costs["output"])
    families={}
    failures=Counter()
    for job in world["jobs"]:
        bucket=families.setdefault(job["category"],Counter())
        counts=work[job["id"]]
        passed=job["id"] in accepted
        bucket.update(due=1,accepted=int(passed))
        if passed:
            continue
        if not counts["drafted"]:
            reason="never_drafted"
        elif counts["compliant"]:
            reason="valid_draft_not_filed"
        elif counts["submitted"]:
            reason="invalid_submission"
        else:
            reason="invalid_draft_not_filed"
        failures[reason]+=1
        bucket[reason]+=1
    assert sum(failures.values())==len(world["jobs"])-len(accepted)
    return {"main":stats,"branch_cost":dict(branch_cost),"predictions":assessments,"forks":trials,
            "first_unmet_stage":failures,"families":families}


def resume(raw,objects):
    received=[]
    for history in raw["histories"]:
        for name,trace in history["arms"].items():
            world=history["world"]
            H=trace["handoff"]
            observer=Filing(world,objects,H["checkpoint"],read_only=True)
            assert fingerprint(observer.view())==H["observation"]
            for e in trace["events"][H["time"]:]:
                assert observer.view()==e["view"]
                assert observer.step(e["step"]["operation"])==e["step"]
            assert observer.snapshot()==trace["end"]
            received.append([history["seeds"][0],name,fingerprint(observer.state)])
    return received


def combine(episodes):
    completed=sum((Counter(e["main"]) for e in episodes),Counter())
    billed=sum((Counter(e["branch_cost"]) for e in episodes),Counter())
    estimates=[r for row in episodes for r in row["predictions"]]
    predictions={"count":len(estimates),"unsubmitted_at_prediction":sum(not p["submitted"] for p in estimates)}
    if estimates:
        predictions["public_brier"]=round(fmean((e["public"]-e["actual"])**2 for e in estimates),8)
        if all(e["model"] is not None for e in estimates):
            predictions["self_brier"]=round(fmean((e["model"]-e["actual"])**2 for e in estimates),8)
    gains=[trial["check_minus_submit_cents"] for row in episodes for trial in row["forks"]]
    failures=sum((x["first_unmet_stage"] for x in episodes),Counter())
    families={key:sum((x["families"].get(key,Counter()) for x in episodes),Counter())
              for key in sorted({key for row in episodes for key in row["families"]})}
    return {"main":completed,"branch_meter":billed,"predictions":predictions,
            "first_unmet_stage":failures,"families":families,
            "forks":{"count":len(gains),"sum_cents":sum(gains),"check_better":sum(x>0 for x in gains),
                     "submit_better":sum(x<0 for x in gains)}}


def preflight(raw,world,objects):
    engine=Filing(world,objects,read_only=True)
    assert fingerprint(world)==raw["world_sha256"]
    for event in raw["prefix"]:
        board=engine.view()
        assert board==event["view"] and deadline(board,engine.offered(board))==event["step"]["operation"]
        assert engine.step(event["step"]["operation"])==event["step"]
    costs,p=record(engine,"self",raw,objects)
    assert engine.snapshot()==raw["state"] and costs["calls"]==2 and p is not None
    return {"physical":dict(costs),"prediction":p,"after":fingerprint(engine.state)}


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("audit","preflight","resume"))
    a.add_argument("--run",required=True,type=Path)
    a.add_argument("--output",type=Path)
    args=a.parse_args()
    raw=loads((args.run/"results.json").read_bytes())
    objects=args.run/"objects"
    if args.mode=="resume":
        print(canonical(resume(raw,objects)).decode())
        return
    if args.mode=="preflight":
        audited=preflight(raw,loads((args.run/"world.json").read_bytes()),objects)
    else:
        stages=MODEL_ARMS if raw["stage"]=="physical" else ("deadline",)
        detailed={name:[] for name in stages}
        known=set()
        for h in raw["histories"]:
            seed,policy=h["seeds"]
            assert seed not in known and policy not in known and seed!=policy
            known.update((seed,policy))
            world=h["world"]
            assert make_world(seed)==world
            assert set(h["arms"])==set(stages)
            for tag,trace in h["arms"].items():
                study=assess_run(world,tag,trace,objects,policy,raw["fork_limit"])
                actual=raw["stage"]=="physical"
                assert study["main"]["calls"]==(2*CLOCKS if actual else 0)
                detailed[tag].append(study)
        fresh=loads(check_output([executable,"-S","-B","-m","scripts.verify_autonomy_dual_project",
                                  "resume","--run",str(args.run)],text=True))
        assert len(fresh)==len(raw["histories"])*len(stages)
        audited={"cold_process_replays":fresh,"arms":{k:combine(v) for k,v in detailed.items()},"histories":detailed}
    assert args.output is not None
    args.output.write_bytes(canonical(audited))
    print({k:v for k,v in audited.items() if k!="histories"},flush=True)


if __name__=="__main__":
    main()
