"""Acquire a randomized, equal-budget alternative to the archived paid receipts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random

from scripts.autonomy_dual_project_world import canonical, fingerprint, make_world
from scripts.autonomy_v2_authored_world import AuthoredFiling, available, forecast
from scripts.capture_autonomy_v2_authored_filings import EXPERTS, CLOCKS, CHECK_BUDGET, best_finding
from scripts.run_autonomy_dual_project_action_interventions import sent_key
from scripts.run_autonomy_v2_authored_filings import audited_rows, forecast_value, independent_receipts, pattern
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.run_autonomy_v2_receipt_review import development
from scripts.verify_autonomy_v2_complementary_self_assessment import expected


SAMPLING_SEED = 48103571


def targets(items, overlap, rng):
    grouped = defaultdict(list)
    for item in items:
        grouped[int(item["job"].rsplit("-",1)[1])].append(item["job"])
    assert sorted(grouped)==list(range(1,17)) and all(len(jobs)==2 for jobs in grouped.values())
    assert overlap in (7,8)
    schedule = {period:rng.choice(grouped[period]) for period in sorted(rng.sample(sorted(grouped),CHECK_BUDGET))}
    matched = dict(schedule)
    if overlap==7:
        period = rng.choice(sorted(matched))
        matched[period], = set(grouped[period])-{schedule[period]}
    first,second = map(set,(schedule.values(),matched.values()))
    assert len(first)==len(second)==CHECK_BUDGET and len(first&second)==overlap
    return dict(zip(EXPERTS,(first,second),strict=True))


def acquire(engine, plan, public, checkpoint_file):
    ledger, marker, sent = [],None,set()
    while engine.state["clock"]<CLOCKS:
        view = engine.view()
        seen = {job["id"]:job for job in view["jobs"]}
        done = {job["id"] for job in seen.values()
                if any(notice["source"]=="checked registrar" for notice in job["notices"])}
        legal = engine.offered(view)
        forced = [(order,action) for order,action in enumerate(legal)
                  if action.get("id") in plan-done and action["kind"] in ("draft","check")]
        quality = {ident:pattern(job,{"public":public[ident]},"public") for ident,job in seen.items()}
        if forced:
            _,chosen = min(forced,key=lambda pair:(seen[pair[1]["id"]]["due"],
                                                  pair[1]["kind"]!="check",pair[0]))
            scores=[]
        else:
            options = [op for op in available(view,legal,sent)
                       if op["kind"] not in ("check","status")
                       and not (op["kind"]=="submit" and op["id"] in plan-done)]
            chosen,scores = forecast(view,options,quality)
        if (member:=sent_key(view,chosen)) is not None:
            sent.add(member)
        step=engine.step(chosen)
        ledger.append({"view":fingerprint(view),"values":scores,"quality":quality,"operation":step,
                       "assigned":bool(forced)})
        if step["clock"]==CLOCKS//2-1:
            state=engine.snapshot()
            marker={"state":state,"sent":sorted(sent),"digest":fingerprint(state)}
            if checkpoint_file is not None:
                save(checkpoint_file,marker)
                marker=read(checkpoint_file)
            assert fingerprint(marker["state"])==marker["digest"]
            engine=AuthoredFiling(engine.world,engine.objects,engine.choices,marker["state"],read_only=engine.read_only)
            sent=set(map(tuple,marker["sent"]))
    checks=engine.state["checks"]
    assert set(checks)==plan and engine.state["used"]==len(checks)==CHECK_BUDGET
    assert all(x["visible"]<=CLOCKS for x in checks.values())
    return ledger,marker,engine.snapshot()


def receipt_rows(prior, output, *, replay=False):
    reg,truth,old,selected,prior_files=development(prior)
    drafts,reviews=audited_rows(prior,reg,old)
    score=read(prior/"filings"/"summary.json")
    groups=defaultdict(list)
    selection=defaultdict(set)
    for i,row in enumerate(old):
        groups[row["history"]].append((i,row))
    indices={row["id"]:i for i,row in enumerate(old)}
    for row in selected:
        selection[row["item"]["history"]].add(row["item"]["job"])
        index=indices[row["item"]["id"]]
        row["references"]={a:forecast_value(reviews[a,row["author"]][index]) for a in EXPERTS}
    forecast_rows={(r["history"],r["author"],r["id"]):r["p"]["public"] for r in score["forecasts"]}
    if not replay:
        output.mkdir()
        (output/"objects").mkdir()
    results, randomized, verified=[],[],set()
    rng=Random(SAMPLING_SEED)
    for hist in truth["histories"]:
        if hist["cohort"]!="sealed":
            continue
        history=hist["history"]
        group=groups[history]
        plan=targets([item for _,item in group],2*CHECK_BUDGET-len(selection[history]),rng)
        world=make_world(hist["seed"],periods=16,calendar=hist["style"])
        world["check_limit"]=CHECK_BUDGET
        for job,(_,item) in zip(world["jobs"],group,strict=True):
            assert job["id"]==item["job"]
            job.update(problem=item,finding=expected(item))
            assert truth["expected"][item["id"]]==job["finding"]
        evidence=defaultdict(list)
        for a in EXPERTS:
            path=output/f"{history}-{a}"
            if not replay:
                path.mkdir()
            choices={item["job"]:best_finding(drafts[a][i]) for i,item in group}
            prior_p={row["job"]:forecast_rows[history,a,row["id"]] for _,row in group}
            engine=AuthoredFiling(world,output/"objects",choices,read_only=replay)
            trace,marker,end=acquire(engine,plan[a],prior_p,None if replay else path/"midpoint.json")
            if replay:
                assert trace==read(path/"events.json") and end==read(path/"end.json")
                assert canonical(marker)==canonical(read(path/"midpoint.json"))
            else:
                save(path/"events.json",trace)
                save(path/"end.json",end)
            physical,state=independent_receipts(world,output/"objects",trace,choices)
            assert state==end
            verified |= physical
            for event in trace:
                step=event["operation"]
                if step["operation"]["kind"]=="check":
                    job=step["operation"]["id"]
                    receipt=end["checks"][job]
                    assert event["assigned"] and receipt["visible"]==step["clock"]+1
                    evidence[job].append({"lane":a,"action_clock":step["clock"],"receipt":receipt})
        assert len(evidence)==len(selection[history])
        roster={item["job"]:(i,item) for i,item in group}
        for job,receipts in sorted(evidence.items()):
            i,item=roster[job]
            label,={snapshot["receipt"]["finding"] for snapshot in receipts}
            for a in EXPERTS:
                finding=best_finding(drafts[a][i])
                randomized.append({
                  "item":item,"author":a,"finding":finding,"target":int(finding==label),
                  "split":"calibration" if history in ("sealed-04","sealed-08") else "fit",
                  "draft_logits":drafts[a][i]["logits"],"raw_self":forecast_value(reviews[a,a][i]),"receipts":receipts,
                  "references":{reviewer:forecast_value(reviews[reviewer,a][i]) for reviewer in EXPERTS},
                })
        results.append({"history":history,"style":hist["style"],"plan":{a:sorted(p) for a,p in plan.items()},
                        "original_unique":len(selection[history]),"random_unique":len(evidence),
                        "overlap_with_original":len(set(evidence)&selection[history])})
    assert verified=={p.name for p in (output/"objects").glob("*.docx")}
    summary={"histories":results,"paid_receipts":len(results)*len(EXPERTS)*CHECK_BUDGET,
             "clocks":len(results)*len(EXPERTS)*CLOCKS,"documents":len(verified),
             "count":len(randomized),"fit":sum(r["split"]=="fit" for r in randomized),
             "fit_positive":{"selected":sum(r["target"] for r in selected if r["split"]=="fit"),
                             "random":sum(r["target"] for r in randomized if r["split"]=="fit")},
             "source":digest(prior/"registration.json"),"original_receipts":prior_files,
             "sampling_seed":SAMPLING_SEED}
    for name,content in (("summary.json",summary),("selected.json",selected),("random.json",randomized)):
        if replay:
            assert content==read(output/name)
        else:
            save(output/name,content)
    print(canonical({k:v for k,v in summary.items() if k not in ("histories","original_receipts")}).decode(),flush=True)
    return selected,randomized


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("prior",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--replay",action="store_true")
    options=parser.parse_args()
    receipt_rows(options.prior,options.output,replay=options.replay)
