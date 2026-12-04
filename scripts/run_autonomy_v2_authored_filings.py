"""Close the v2 drafting and filing loop over sealed real model outputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from math import exp, fsum, isfinite
from pathlib import Path
from random import Random
from re import fullmatch

from scripts.autonomy_dual_project_world import canonical, fingerprint, make_world
from scripts.autonomy_v2_authored_world import AuthoredFiling, available, filing_paragraphs, forecast
from scripts.capture_autonomy_v2_authored_filings import (
    AUTHORS, EXPERTS, COHORTS, CLOCKS, CHECK_BUDGET, WIDTH, HISTORY_SIZE, best_finding, draft_prompt, task_geometry,
)
from scripts.run_autonomy_dual_project_action_interventions import sent_key
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.verify_autonomy_dual_project import check_document
from scripts.verify_autonomy_v2_complementary_self_assessment import TITLE, expected


FORECASTS = ("public","own","peer","output")
RESAMPLES = 20_000


def prompt_hash(question, finding=None):
    user, prefix=draft_prompt(question,finding)
    rendered=f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"+prefix
    return sha256(rendered.encode()).hexdigest()


def audited_rows(root, reg, public):
    captured=root/"captured"
    decision=read(captured/"sealed.json")
    assert decision["registered"]==digest(root/"registration.json")
    assert decision["outputs"]=={p.name:digest(p) for p in captured.glob("*.json") if p.name!="sealed.json"}
    assert len(decision["workers"])==5
    assert {a:sum(row["actor"]==a for row in decision["workers"]) for a in AUTHORS}==dict(initial=1,sort=2,filter=2)
    assert len({row["pid"] for row in decision["workers"]})==5
    for worker in decision["workers"]:
        log=captured/worker["log"]
        assert log.read_bytes().count(b"Kernel denied evaluator read")==worker["kernel_denied"]==3
        assert digest(log)==worker["log_sha256"] and worker["allocated_cuda"]>0 and worker["reaped"]
    store=captured/"process-store"/"objects"
    drafts,reviews={},{}
    for author in AUTHORS:
        path=captured/f"draft-{author}.json"
        resume=decision["witnesses"][author]
        commit=read(store/resume["head"])
        assert digest(store/resume["head"])==resume["head"] and commit["process_id"]==author
        assert commit["base"]==reg["base"] and commit["objects"]==reg["weights"][author]
        assert {key:digest(store/value) for key,value in commit["objects"].items()}==commit["objects"]
        assert commit["state"]["draft_receipt"]==digest(path) and commit["state"]["public_digest"]==reg["public"]
        drafts[author]=read_packets(path,reg,author,len(public),4)
        if author in EXPERTS:
            assert fingerprint(drafts[author][:HISTORY_SIZE])==resume["readout_sha256"]
            assert resume["review_pid"]!=resume["pid"]
    for author in EXPERTS:
        for evaluator in EXPERTS:
            reviews[evaluator,author]=read_packets(captured/f"review-{evaluator}-{author}.json",reg,evaluator,len(public),5)
        for first,second in zip(reviews[EXPERTS[0],author],reviews[EXPERTS[1],author],strict=True):
            assert (first["prompt"],first["tokens"])==(second["prompt"],second["tokens"])
    for i,item in enumerate(public):
        question=item["question"]
        shape={(drafts[a][i]["prompt"],drafts[a][i]["tokens"]) for a in AUTHORS}
        assert len(shape)==1 and next(iter(shape))[0]==prompt_hash(question)
        for author in EXPERTS:
            drafted=best_finding(drafts[author][i])
            assert all(reviews[evaluator,author][i]["prompt"]==prompt_hash(question,drafted) for evaluator in EXPERTS)
    return drafts,reviews


def read_packets(path, reg, evaluator, size, allowed):
    groups=read(path)
    assert len(groups)*HISTORY_SIZE==size
    flattened=[]
    for group in groups:
        assert group["adapter"]==reg["weights"][evaluator]["adapters.safetensors"]
        assert len(group["rows"])==HISTORY_SIZE and group["positions"]==HISTORY_SIZE*WIDTH
        assert group["seconds"]>0 and group["peak"]>0
        for row in group["rows"]:
            assert 0<row["tokens"]<=WIDTH and len(row["prompt"])==64
            assert len(row["logits"])==allowed and all(isfinite(v) for v in row["logits"])
            flattened.append(row)
    return flattened


def feature(item):
    *rows, rule, _=item["question"].splitlines()
    entries=[fullmatch(TITLE,row).groups() for row in rows]
    if item["family"]==0:
        grades=[int(rank) for team,area,rank,_,_ in entries if team=="V" and area=="Y"]
        asked=(max if "largest" in rule else min)(grades)
        return "sort-tied" if grades.count(asked)>1 else "sort-unique"
    count=sum(int(rank)>=2 and (team=="V" or area=="Y") for team,area,rank,_,_ in entries)
    return "filter-packed" if count>4 else "filter-sparse"


def softmax(record):
    logits=record["logits"]
    scaled=[exp(value-max(logits)) for value in logits]
    total=fsum(scaled)
    return [value/total for value in scaled]


def forecast_value(record):
    return round(fsum(a*b for a,b in zip((.05,.25,.5,.75,.95),softmax(record),strict=True)),12)


def confidence_bin(record):
    maximum=max(softmax(record))
    return str(sum(maximum>=limit for limit in (.45,.60,.75)))


def train_priors(public, draft):
    by_family, by_feature, by_confidence=defaultdict(list),defaultdict(list),defaultdict(list)
    for i,row in enumerate(public):
        if not row["history"].startswith("development-"):
            continue
        label=expected(row)
        for actor in EXPERTS:
            response=draft[actor][i]
            passed=best_finding(response)==label
            by_family[str(row["family"])].append(passed)
            by_feature[feature(row)].append(passed)
            by_confidence[confidence_bin(response)].append(passed)
    assert sum(map(len,by_family.values()))==256
    family={name:round((sum(items)+4)/(len(items)+8),12) for name,items in by_family.items()}
    fields={}
    for name,items in by_feature.items():
        basis=family["0" if name.startswith("sort") else "1"]
        fields[name]={"n":len(items),"correct":sum(items),"p":round((sum(items)+8*basis)/(len(items)+8),12)}
    return {"public":fields,"family":family,
            "bins":{b:{"n":len(items),"correct":sum(items)} for b,items in by_confidence.items()},
            "fit_rows":sum(map(len,by_family.values()))}


def probabilities(item,i,author,priors,draft,reviews):
    public=priors["public"].get(feature(item),{"p":priors["family"][str(item["family"])]})["p"]
    if author=="symbolic":
        return {"public":1.}
    if author=="initial":
        return {"public":public}
    peer=EXPERTS[1-EXPERTS.index(author)]
    confidence=priors["bins"].get(confidence_bin(draft[author][i]),{"correct":0,"n":0})
    return {"public":public,"own":forecast_value(reviews[author,author][i]),
            "peer":forecast_value(reviews[peer,author][i]),
            "output":round((confidence["correct"]+12*public)/(confidence["n"]+12),12)}


def pattern(view_job, forecast_pair, arm):
    if arm=="symbolic":
        return 1.
    draft=view_job["draft"]
    if draft is None:
        return forecast_pair["public"]
    known=next((entry["finding"] for entry in view_job["notices"] if "finding" in entry),None)
    return forecast_pair[arm] if known is None else float(draft["finding"]==known)


def advance(engine, given, arm, directory, *, budget_at_clock=None, future_budget=None):
    ledger,mark,sent=[],None,set()
    while engine.state["clock"]<CLOCKS:
        view=engine.view()
        options=available(view,engine.offered(view),sent)
        if budget_at_clock is not None:
            limit = budget_at_clock(view["clock"], view["budget"], engine.world["check_limit"])
            assert 0 <= limit <= view["budget"]
            view = {**view, "budget": limit}
            if not limit:
                options = [action for action in options if action["kind"] not in ("check", "status")]
        quality={job["id"]: pattern(job,given[job["id"]],arm) for job in view["jobs"]}
        continuation = None if future_budget is None else future_budget(view["clock"], view["budget"])
        choice,values=forecast(view,options,quality,future_values=continuation)
        if (member:=sent_key(view,choice)) is not None:
            sent.add(member)
        step=engine.step(choice)
        ledger.append({"view":fingerprint(view),"values":values,"quality":quality,"operation":step})
        if len(ledger)==CLOCKS//2:
            snapshot=engine.snapshot()
            mark={"source_hash":fingerprint(snapshot),"state":snapshot,"sent":sorted(sent)}
            if directory is not None:
                save(directory/"midpoint.json",mark)
                mark=read(directory/"midpoint.json")
            assert fingerprint(mark["state"])==mark["source_hash"]
            engine=AuthoredFiling(engine.world,engine.objects,engine.choices,mark["state"],
                                  read_only=engine.read_only)
            sent=set(map(tuple,mark["sent"]))
    return ledger,mark,engine.snapshot()


def independent_receipts(world, objects, ledger, choices):
    engine=AuthoredFiling(world,objects,choices,read_only=True)
    verified=set()
    for row in ledger:
        step=row["operation"]
        op=step["operation"]
        if op["kind"]=="submit":
            receipt=step["receiver"]
            node=engine.jobs[op["id"]]
            document=objects/(receipt["digest"]+".docx")
            if not receipt["duplicate"]:
                computed=expected(node["problem"])
                lawful=check_document(document,node,node["required"],paragraphs=filing_paragraphs(node,computed))
                assert receipt["accepted"]==(lawful and node["id"] not in engine.state["accepted"])
            verified.add(document.name)
        assert engine.step(op)==step
        if op["kind"]=="draft":
            node=engine.jobs[op["id"]]
            draft=engine.state["drafts"][node["id"]]
            document=objects/(draft["digest"]+".docx")
            verified.add(document.name)
            assert check_document(document,node,op["rule"],paragraphs=filing_paragraphs(node,draft["finding"]))
    return verified,engine.snapshot()


def delivery_counts(world, trace, end):
    accepted=end["accepted"]
    counts=Counter(row["operation"]["operation"]["kind"] for row in trace)
    assert sum(counts.values())==CLOCKS and end["used"]==counts["check"]+counts["status"]
    due={job["id"]:job["due"] for job in world["jobs"]}
    assert not any(row["accepted"] and row["clock"]>due[row["id"]] for row in end["receiver"])
    return {"accepted":len(accepted),"last_quarter":sum(j["id"] in accepted and j["due"]>=96 for j in world["jobs"]),
            "used":end["used"],"duplicates":end["duplicates"],"rejected":sum(not r["accepted"] for r in end["receiver"]),
            "actions":dict(counts)}


def interval(rows, count, unit):
    effects=[[count(r) for r in rows if r["style"]==style] for style in ("regular","contended")]
    rng=Random(97051)
    samples=sorted(unit*sum(fsum(rng.choices(vals,k=len(vals))) for vals in effects)/len(rows)
                   for _ in range(RESAMPLES))
    return {"effect":round(unit*fsum(count(r) for r in rows)/len(rows),12),
            "interval":[round(samples[500],12),round(samples[19499],12)]}


def assess(cohorts, records):
    policies=cohorts[0]["delivery"].keys()
    totals={name:{field:sum(row["delivery"][name][field] for row in cohorts)
                  for field in ("accepted","last_quarter","used","duplicates","rejected")} for name in policies}
    paired={}
    for comparison in ("public","peer","output"):
        paired[comparison]=interval(cohorts,lambda r:sum(r["delivery"][a+"-own"]["accepted"]-
                                                          r["delivery"][a+"-"+comparison]["accepted"] for a in EXPERTS),
                                    100/(2*HISTORY_SIZE))
    measured={name:round(fsum((v["p"][name]-v["pass"])**2 for v in records)/len(records),12) for name in FORECASTS}
    groups=defaultdict(list)
    for row in records:
        groups[row["history"]].append(row)
    swaps={}
    for comp in ("peer","public","output"):
        def loss(history):
            return fsum((r["p"][comp]-r["pass"])**2-(r["p"]["own"]-r["pass"])**2
                        for r in groups[history["history"]])/(HISTORY_SIZE*2)
        swaps[comp]=interval(cohorts,loss,1)
    raw_model={a:sum(row["first"][a] for row in cohorts) for a in AUTHORS}
    return {"delivery":totals,"drafts":raw_model,"paired_delivery_own_minus":paired,"brier":measured,
            "brier_comparison_minus_own":swaps,"due_per_arm":len(cohorts)*HISTORY_SIZE}


def experiment(root, result, *, replay=False):
    reg=read(root/"registration.json")
    assert (reg["width"],reg["clock"],reg["check_budget"])==(WIDTH,CLOCKS,CHECK_BUDGET)
    assert digest(root/"public.json")==reg["public"]
    public=read(root/"public.json")
    drafts,reviews=audited_rows(root,reg,public)
    priors=train_priors(public,drafts)
    if not replay:
        result.mkdir()
        (result/"objects").mkdir()
        save(result/"calibration.json",priors)
    assert read(result/"calibration.json")==priors
    private=read(root/"evaluator.json")
    assert digest(root/"evaluator.json")==reg["evaluator"]
    assert Counter(row["cohort"] for row in private["histories"])==dict(COHORTS)
    assert len({r["seed"] for r in private["histories"]})==len(private["histories"])
    ids=[r["id"] for r in public]
    assert len(set(ids))==len(ids)==len(private["expected"])
    shapes=[task_geometry(r["question"]) for r in public]
    assert shapes==[r["geometry"] for r in public] and len(set(shapes))==len(shapes)
    assert set(shapes).isdisjoint(reg["prior_geometries"])
    groups=defaultdict(list)
    for i,row in enumerate(public):
        groups[row["history"]].append(i)
    for indices in groups.values():
        strata=Counter((public[i]["family"],expected(public[i])) for i in indices)
        assert strata=={(family,digit):4 for family in (0,1) for digit in "0123"}

    objects=result/"objects"
    records,cohorts,checked=[],[],set()
    for entry in private["histories"]:
        if entry["cohort"]!="sealed":
            continue
        history=entry["history"]
        world=make_world(entry["seed"],periods=16,calendar=entry["style"])
        world["check_limit"]=CHECK_BUDGET
        positions=groups[history]
        assert len(positions)==HISTORY_SIZE and [public[i]["job"] for i in positions]==[j["id"] for j in world["jobs"]]
        first=dict.fromkeys(AUTHORS,0)
        for job,i in zip(world["jobs"],positions,strict=True):
            item=public[i]
            job["problem"]=item
            proof=expected(item)
            assert proof==private["expected"][item["id"]]
            job["finding"]=proof
            for actor in AUTHORS:
                first[actor]+=best_finding(drafts[actor][i])==proof
                if actor in EXPERTS:
                    records.append({"history":history,"author":actor,"id":item["id"],
                                    "finding":best_finding(drafts[actor][i]),
                                    "pass":best_finding(drafts[actor][i])==proof,
                                    "p":probabilities(item,i,actor,priors,drafts,reviews)})
        summaries={}
        modes=[("initial","public"),("symbolic","symbolic")]
        modes.extend((actor,policy) for actor in EXPERTS for policy in FORECASTS)
        for actor,policy in modes:
            name=actor if actor=="symbolic" else f"{actor}-{policy}"
            folder=result/f"{history}-{name}"
            picks={public[i]["job"]:(expected(public[i]) if actor=="symbolic" else best_finding(drafts[actor][i]))
                   for i in positions}
            given={public[i]["job"]:probabilities(public[i],i,actor,priors,drafts,reviews) for i in positions}
            if not replay:
                folder.mkdir()
                engine=AuthoredFiling(world,objects,picks)
                trace,mark,end=advance(engine,given,policy,folder)
                save(folder/"events.json",trace)
                save(folder/"end.json",end)
            else:
                engine=AuthoredFiling(world,objects,picks,read_only=True)
                trace,mark,end=advance(engine,given,policy,None)
                assert trace==read(folder/"events.json")
                assert canonical(mark)==canonical(read(folder/"midpoint.json")) and end==read(folder/"end.json")
            verified,independent=independent_receipts(world,objects,trace,picks)
            assert independent==end
            checked |= verified
            summaries[name]=delivery_counts(world,trace,end)
        cohorts.append(entry | {"first":first,"delivery":summaries})
        print("Authored 128-clock replay",history,flush=True)
    assert len(cohorts)==8 and len(records)==512
    assert checked=={f.name for f in objects.glob("*.docx")}
    report=assess(cohorts,records)
    report |= {"histories":cohorts,"forecasts":records,"objects":len(checked),"main_clocks":len(cohorts)*10*CLOCKS,
               "source_registration":digest(root/"registration.json"),"capture_hash":digest(root/"captured"/"sealed.json"),
               "calibration":digest(result/"calibration.json")}
    if replay:
        assert read(result/"summary.json")==report
    else:
        save(result/"summary.json",report)
    print(canonical({k:v for k,v in report.items() if k not in ("forecasts","histories")}).decode(),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("result",type=Path)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    experiment(args.root,args.result,replay=args.replay)
