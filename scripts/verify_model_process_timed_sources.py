"""Verify qualified first answers, contrasted updates, and independent real filing effects."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import fsum, isfinite, log
from pathlib import Path
from sqlite3 import connect
from statistics import fmean

from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_timed_sources import (
    ARMS, CROSS_WEIGHT, DELAY, DIGITS, MAX_DROP, PROBES, SLOTS, SYMBOLS, WIDTH,
    WORLD_BRANCHES, audit_queries,
)
from scripts.run_autonomy_dual_project_consistency import enact, environment, initialize, observations, public_plan
from scripts.run_model_process_timed_sources import CONDITIONS, constructed, decode_receipt, earlier_receipts
from scripts.verify_autonomy_dual_project_consistency import check_checkpoint, intervals, score_filing
from scripts.verify_model_process_cycle_study import read


def check_prob(values, size):
    assert len(values)==size and all(0<=p<=1 for p in values)
    # Float32 softmax reduces up to eleven logits before rounding each output
    # to nine decimal places. This checks normalization without rescaling or
    # changing the original probabilities or any decision.
    assert abs(fsum(values)-1) <= 4 * 2**-23 + size * 0.5e-9
    return max(range(size),key=values.__getitem__)


def content(root, head, seen, *, parse=False):
    path=root/"objects"/head
    if parse:
        payload=path.read_bytes()
        assert sha256(payload).hexdigest()==head
        seen.add(head)
        from json import loads
        return loads(payload)
    if head not in seen:
        assert file_hash(path)==head
        seen.add(head)
    return None


def objects(root, head, seen):
    commit=content(root,head,seen,parse=True)
    for digest in commit["objects"].values():
        content(root,digest,seen)
    return commit


def inspect_date_pair(first, second):
    a,b=sorted((first,second),key=lambda task:task["variant"]!="revised")
    assert (a["variant"],b["variant"])==("revised","deferred")
    assert a["alphabet"]==b["alphabet"]==SYMBOLS and a["rows"]==b["rows"]
    diff=[(left.split(),right.split()) for left,right in
          zip(a["text"].splitlines(),b["text"].splitlines(),strict=True) if left!=right]
    (left,right),=diff
    assert left[:4]==right[:4] and left[5:]==right[5:]
    assert int(right[4])-int(left[4])==1


def trace(folder, seed, condition, tasks, truth, cycles):
    store=folder/"state"
    earlier=read(folder/f"session-{cycles//2}.json")
    later=read(folder/f"session-{cycles}.json")
    assert earlier["stop"]==later["start"]==cycles//2 and later["stop"]==cycles
    assert earlier["pid"]!=later["pid"] and earlier["witness"]==later["repeated"]
    assert earlier["blocked"]==later["blocked"]
    assert read(folder/"initial.json")["snapshot"]
    recent=read(folder/"ledger.json")
    submissions=recent["submissions"]
    attempts=recent["attempts"]
    assert len(submissions)==len(tasks)==cycles*SLOTS
    for i in range(0,len(tasks),2):
        inspect_date_pair(tasks[i],tasks[i+1])
        assert truth[i]["label"]!=truth[i+1]["label"]
    assert all(a["status"]=="done" and a["reserved"]==a["actual"] for a in attempts)
    assert [a["id"] for a in attempts]==list(range(1,len(attempts)+1))
    totals=Counter()
    for row in attempts:
        totals.update(row["actual"])
    assert totals==later["metered"]["measured"]==later["metered"]["charged"]
    with connect((store/"metadata.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        stored=db.execute("SELECT step,action,release_clock FROM stream_submissions ORDER BY step").fetchall()
        assert stored==[(a["step"],a["action"],a["release_clock"]) for a in submissions]
        assert db.execute("SELECT id,kind,step,status FROM stream_attempts ORDER BY id").fetchall()==[
            (a["id"],a["kind"],a["step"],a["status"]) for a in attempts]
        assert db.execute("SELECT cursor,clock FROM stream_manifest").fetchone()==(cycles*SLOTS,cycles*SLOTS)
    expected_totals={"first":SLOTS*cycles,"forward_positions":WIDTH*(SLOTS*cycles+3),
            "gate_rows":4*(cycles-1),"gate_positions":4*(cycles-1)*WIDTH,
            "train_rows":2*(cycles-1),"train_positions":2*(cycles-1)*WIDTH,"optimizer_steps":cycles-1,
            "receipt_calls":2*cycles,"purchases":2*cycles}
    assert dict(totals)==expected_totals
    payments=[a for a in attempts if a["kind"]=="probe" and "purchased_pair" in a["outcome"]]
    verify=[a for a in attempts if a["kind"]=="verify"]
    starts=[a for a in attempts if a["kind"]=="learn"]
    assert len(starts)==cycles-1
    assert [a["step"] for a in payments]==[a["step"] for a in verify]==[
        j for n in range(cycles) for j in (n*SLOTS,n*SLOTS+1)]
    seen=set()
    initial=read(folder/"initial.json")
    assert objects(store,initial["head"],seen)["objects"]==initial["snapshot"]
    for waypoint in (earlier,later):
        manifest=objects(store,waypoint["head"],seen)
        assert manifest["objects"]==waypoint["snapshot"] and manifest["metadata"]["kind"]=="hibernated"
    first,pair=Counter(),Counter()
    candidates=Counter()
    gate_margins=[]
    cost_keys=("ce","contrast","loss","gradient")
    for c in range(cycles):
        current=read(folder/f"cycle-{c+1:03d}.json")
        base=c*SLOTS
        correct=[]
        reference=truth[base:base+SLOTS]
        for one,task,submission,label in zip(current["forecasts"],tasks[base:base+SLOTS],
                          submissions[base:base+SLOTS],reference,strict=True):
            i=one["step"]
            assert i==submission["step"] and one["id"]==task["id"]==submission["task_id"]==label["task_id"]
            assert one["action"]==SYMBOLS[check_prob(one["p"],len(SYMBOLS))]==submission["action"]
            assert submission["release_clock"]==i+1+DELAY and 0<one["tokens"]<=WIDTH
            hit=one["action"]==label["label"]
            correct.append(hit)
            first["all"]+=hit
            first["paid" if label["licensed"] else "unpaid"]+=hit
            if label["licensed"]:
                receipt=submission["receipt"]
                proof=decode_receipt(receipt["verified_target"])
                assert proof=={"label":label["label"],"example":label["example"]} and receipt["correct"]==hit
                v=verify[2*c+i-base]
                bought=payments[2*c+i-base]
                assert submission["attempt"]<bought["id"]<v["id"]
                assert submissions[base+3]["attempt"]<v["id"]
            else:
                assert submission["receipt"] is None
        pair["paid"]+=all(correct[:2])
        pair["unpaid"]+=all(correct[2:])
        if c==0:
            assert current["learning"] is None
            continue
        update=current["learning"]
        ledger=starts[c-1]
        assert ledger["head"]==update["before_head"] and ledger["step"]==base
        assert ledger["outcome"]==update|{"learned_commit":update["commit"] if update["accepted"] else None}
        assert verify[2*c+1]["id"]<ledger["id"]
        old=((seed+c*13)%c)*SLOTS
        assert update["pair"]==[base,base+1] and update["old_pair"]==[old,old+1]
        gate=update["validation"]
        for label,p in zip(("before","after"),update["gate_probabilities"],strict=True):
            expected={}
            for i,row in enumerate(p):
                check_prob(row,len(SYMBOLS))
                expected[f"earlier-{i}"]=log(max(row[SYMBOLS.index(truth[old+i]["label"])],1.e-9))
            assert all(abs(value-gate[label][key])<2.e-12 for key,value in expected.items())
        margin=min(gate["after"][key]-value for key,value in gate["before"].items())
        gate_margins.append(margin)
        assert gate["max_drop"]==MAX_DROP and gate["accept"]==update["accepted"]==(margin>=-MAX_DROP)
        metrics=update["metrics"]
        assert metrics["labels"]==[r["label"] for r in reference[:2]]
        assert [sha256(row["observation"].encode()).hexdigest() for row in
                    submissions[base:base+2]]==metrics["text_hashes"]
        assert metrics["input_tokens"]==[p["tokens"] for p in current["forecasts"][:2]]
        assert (metrics["rows"],metrics["width"],metrics["optimizer_steps"])==(2,WIDTH,1)
        assert metrics["causal_weight"]==(CROSS_WEIGHT if condition=="date-contrast" else 0.)
        assert all(isfinite(metrics[k]) for k in cost_keys) and metrics["gradient"]>=0
        weighted=(1-metrics["causal_weight"])*metrics["ce"]+metrics["causal_weight"]*metrics["contrast"]
        assert abs(weighted-metrics["loss"])<1.e-5
        if update["accepted"]:
            manifest=objects(store,update["commit"],seen)
            assert manifest["parent"]==update["before_head"] and manifest["metadata"]["episode_id"]==tasks[base]["id"]
            assert manifest["metadata"]["metrics"]==metrics
        else:
            assert update["commit"]==update["before_head"]
        assert update["commit"]==current["head"]
        candidates["accepted" if update["accepted"] else "rejected"]+=1
    return {"first":first,"pair":pair,"candidates":candidates,"ledger_operations":len(attempts),
            "measured":totals,"all_verified_state_objects":len(seen),
            "cold_pids":[earlier["pid"],later["pid"]],"gate_margin":round(fmean(gate_margins),8),
            "seconds":round(earlier["seconds"]+later["seconds"],6),
            "peak_cuda":max(earlier["peak_cuda"],later["peak_cuda"])}


def answer(case,variant,q):
    visible=observations(case,variant)
    assert [row["id"] for row in visible]==q["rows"]
    valid=[row for row in visible if row["signed"] and row["project"]==q["project"]
           and 0<=row["issued"]<=q["clock"] and row["start"]<=q["period"]<=row["through"]]
    reference=sorted(valid,key=lambda row:row["issued"])[-1] if valid else None
    return reference,visible


def cited_plan(case,variant,q,selected,guard):
    reference,visible=answer(case,variant,q)
    label=SYMBOLS[0] if reference is None else SYMBOLS[1+q["rows"].index(reference["id"])]
    if selected=="A":
        return 2,label,False
    selected_row=visible[SYMBOLS.index(selected)-1]
    if guard and selected_row!=reference:
        return 2,label,True
    formats=case["rules"][q["project"]]
    return (formats.index(selected_row["format"]) if selected_row["format"] in formats else 2),label,False


def held_scores(root, run_root, seed, public, private, studies, results, objects_path):
    all_source=list(audit_queries(public))
    assert set(results)==set(CONDITIONS)
    direct={item["format"]["id"] for fixture in public["filings"] for branch in fixture["branches"].values()
            for item in branch}
    all_expected={q["id"] for q in all_source if q["id"] not in direct}
    base_folder=run_root/"runs"/str(seed)
    start=read(base_folder/ARMS[0]/"initial.json")["snapshot"]
    alternate=read(base_folder/ARMS[1]/"initial.json")["snapshot"]
    assert start==alternate
    cycles=read(root/"method.json")["plan"]["cycles"]
    tape=earlier_receipts(run_root,seed,studies)
    for condition,v in results.items():
        frame=read(base_folder/condition/f"session-{cycles}.json")["snapshot"] if condition in ARMS else start
        assert v["snapshot"]==frame
        assert set(v["records"])==(direct if condition=="direct" else all_expected)
        for q in all_source:
            if q["id"] not in v["records"]:
                continue
            row=v["records"][q["id"]]
            assert row["action"]==q["alphabet"][check_prob(row["p"],len(q["alphabet"]))]
            assert row["width"]==WIDTH and 0<row["tokens"]<=WIDTH and len(row["input_sha256"])==64
            _,retrieved=constructed(q,tape if condition=="rag" else None)
            assert row["memory"]==retrieved
    summaries={condition:Counter() for condition in
            (*CONDITIONS,*(name+"-guard" for name in CONDITIONS[1:]),"public")}
    confidence={condition:[] for condition in CONDITIONS[1:]}
    for fixture in public["filings"]:
        case=private["cases"][fixture["case"]]
        origin=initialize(case,objects_path)
        check_checkpoint(case,origin,objects_path,{j["id"]:j for j in environment(case,"revised")["jobs"]})
        both=Counter()
        temporal=Counter()
        for variant,group in fixture["branches"].items():
            plans={"public":public_plan(case,variant)}
            plans["direct"]=tuple({"A":2,"B":0,"C":1}[results["direct"]["records"][r["format"]["id"]]["action"]]
                                  for r in group)
            for condition in CONDITIONS[1:]:
                unguarded,guarded=[],[]
                for row in group:
                    q=row["source"]
                    scored=results[condition]["records"][q["id"]]
                    plain,expected,_=cited_plan(case,variant,q,scored["action"],False)
                    checked,label,blocked=cited_plan(case,variant,q,scored["action"],True)
                    assert label==expected
                    unguarded.append(plain)
                    guarded.append(checked)
                    hit=scored["action"]==expected
                    counter=summaries[condition]
                    counter["citations"]+=hit
                    counter["citation_total"]+=1
                    p=max(scored["p"])
                    confidence[condition].append((p-int(hit))**2)
                    if q["project"]==case["target"] and variant in ("revised","deferred"):
                        temporal[condition]+=int(hit)
                    summaries[condition+"-guard"]["blocked"]+=int(blocked)
                plans[condition]=tuple(unguarded)
                plans[condition+"-guard"]=tuple(guarded)
            for name,plan in plans.items():
                if variant in PROBES:
                    summaries[name][variant]+=int(plan==plans["public"])
                else:
                    actual=enact(case,variant,objects_path,origin,plan)
                    stored=score_filing(case,variant,name,actual,origin,objects_path,plan)
                    both[name]+=stored["correct"]
                    summaries[name].update(on_time=stored["on_time"],held_known=stored["held_known"],
                                           incorrect_sent=stored["submitted"]-stored["on_time"],tested=2,
                                           neighbor_spill=stored["neighbor_spill"])
                    put_case=(objects_path.parent/"ledgers"/f"{case['id']}-{variant}-{name}.json")
                    put(put_case,actual)
        for name,result in both.items():
            summaries[name]["filing_pairs"]+=int(result==2)
            summaries[name][fixture["style"]+"-pairs"]+=int(result==2)
        for name,count in temporal.items():
            summaries[name]["date_pairs"]+=int(count==2)
    for fixture in public["transfer"]:
        case=private["cases"][fixture["case"]]
        for condition in CONDITIONS[1:]:
            matches=[]
            for q in fixture["queries"]:
                selected=results[condition]["records"][q["id"]]["action"]
                _,wanted,_=cited_plan(case,q["variant"],q,selected,False)
                matches.append(wanted==selected)
            summaries[condition]["transfer_pairs"]+=int(all(matches))
            summaries[condition]["transfer_first"]+=sum(matches)
    for q in public["retention"]:
        for condition in CONDITIONS[1:]:
            r=results[condition]["records"][q["id"]]
            summaries[condition]["old_correct"]+=int(int(r["action"])==private["older"][q["id"]])
            summaries[condition]["old_total"]+=1
    assert summaries["public"]["filing_pairs"]==len(public["filings"])
    return {"conditions":summaries,"brier_for_chosen_source":{name:round(fmean(data),8)
            for name,data in confidence.items()},"filings":len(public["filings"]),
            "objects":len(list(objects_path.glob("*.docx")))}


def audit(root, output, shared_training=None):
    registration=read(root/"registration.json")
    assert registration["method"]==file_hash(root/"method.json")
    method=read(root/"method.json")
    plan=method["plan"]
    run_root=root if shared_training is None else shared_training
    if shared_training is not None:
        assert method["shared_learning"]==file_hash(run_root/"registration.json")
        original={entry["seed"]:entry["objects"] for entry in read(run_root/"registration.json")["cohorts"]}
        for entry in registration["cohorts"]:
            for name in ("stream.json","evaluator.json"):
                assert original[entry["seed"]][name]==entry["objects"][name]
    sealed={last:file_id for row in (root/"blind-captures.sha256").read_text().splitlines()
            for file_id,last in [row.split("  ",1)]}
    assert set(sealed)=={f"capture-{entry['seed']}.json" for entry in registration["cohorts"]}
    output.mkdir()
    records={}
    for entry in registration["cohorts"]:
        seed=entry["seed"]
        home=root/"cohorts"/str(seed)
        for name,check in entry["objects"].items():
            assert file_hash(home/name)==check
        tasks=read(home/"stream.json")
        labels=read(home/"evaluator.json")["stream"]
        assert all(t["alphabet"]==SYMBOLS for t in tasks)
        longitudinal={arm:trace(run_root/"runs"/str(seed)/arm,seed,arm,tasks,labels,plan["cycles"]) for arm in ARMS}
        assert longitudinal[ARMS[0]]["measured"]==longitudinal[ARMS[1]]["measured"]
        capture=root/f"capture-{seed}.json"
        assert sealed[capture.name]==file_hash(capture)
        inferred=read(capture)
        assert inferred["blocked"]==sorted(["audit-private.json","evaluator.json"]*plan["seeds"])
        stages=output/str(seed)
        (stages/"ledgers").mkdir(parents=True)
        endpoint=held_scores(root,run_root,seed,read(home/"audit-public.json"),read(home/"audit-private.json"),tasks,
                             inferred["results"],stages/"objects")
        records[str(seed)]={"long":longitudinal,"held":endpoint}
    pooled={}
    for result in records.values():
        for condition,record in result["held"]["conditions"].items():
            pooled.setdefault(condition,Counter()).update(record)
    measures={}
    for metric,size in (("filing_pairs",plan["filings"]),("date_pairs",plan["filings"]),
                        ("transfer_pairs",plan["filings"]),("old_correct",plan["retention"])):
        delta=[row["held"]["conditions"][ARMS[1]][metric]-row["held"]["conditions"][ARMS[0]][metric]
               for row in records.values()]
        measures[metric]=intervals(delta,size)
    n=plan["filings"]*plan["seeds"]
    fields={"registered":file_hash(root/"registration.json"),"by_seed":records,"n_pairs":n,
            "comparison":measures,"pooled":pooled}
    put(output/"score.json",fields)
    print(method["stage"],"primary",
          {key:item["filing_pairs"] for key,item in pooled.items()},"of",n,measures["filing_pairs"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--shared-training",type=Path)
    a=parser.parse_args()
    audit(a.root,a.output,a.shared_training)
