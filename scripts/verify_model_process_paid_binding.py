"""Verify paid-feedback causality and score held protocol attainment."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from json import loads
from math import fsum
from pathlib import Path
from random import Random
from sqlite3 import connect

from safetensors.numpy import load

from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_paid_binding import EXPECTED, FULL, POLICIES, acquire, binding, cap
from scripts.model_process_private_transfer import (
    LOCAL_POLICIES, ORIGIN_SUPPORT, RETRIEVAL_MODES, cells_only, origin_location, origin_retrieval,
    purchase_view, source_checks,
)
from scripts.model_process_protocol_factor import DELAY, compose
from scripts.run_model_process_numeric_cell import encode, truth_trace
from scripts.run_model_process_paid_binding import SHEETS, SCOPE_LENGTH, budgets, geometry, hashes, payload
from scripts.run_model_process_step_feedback import best
from scripts.verify_model_process_cycle_study import read, semantics


def examples(cohort,entry,method,seen, *, forbidden=()):
    for name in SHEETS:
        assert file_hash(cohort/f"{name}.json")==entry["objects"][name]
    stream,released=(read(cohort/f"{name}.json")["stream"] for name in SHEETS[:2])
    held,truth=(read(cohort/f"{name}.json")["audit"] for name in SHEETS[2:4])
    panel,gold=(read(cohort/f"{name}.json")["panels"] for name in SHEETS[4:])
    assert len(stream)==method["cycles"]*5 and len(held)==96
    assert len(panel)==len(gold)==method["scopes"]
    tables=defaultdict(dict)
    structural=set()

    def verify(rows,labels,test):
        for row,target in zip(rows,labels,strict=True):
            digit,shape,family=semantics(row["task"])
            assert shape not in seen and (digit,shape,family)==(target["digit"],target["shape"],target["family"])
            assert row["scope"]==target["scope"] and row["task"]["task_id"]==target["task_id"]
            assert target["label"] in LABELS and tables[row["scope"]].setdefault(digit,target["label"])==target["label"]
            base=geometry(row)
            assert base not in forbidden and (not test or base not in structural)
            structural.add(base)
            seen.add(shape)

    verify(stream,released,False)
    verify(held,truth,True)
    for scope,(rows,targets) in enumerate(zip(panel,gold,strict=True)):
        assert len(rows)==method["panel_n"] and all(row["scope"]==scope for row in rows)
        assert Counter((row["task"]["domain"],target["digit"]) for row,target in zip(rows,targets,strict=True)) == {
            (domain,digit):3 for domain in ("dsl","table") for digit in range(4)}
        verify(rows,targets,True)
    assert all(sorted(code.values())==list(LABELS) for code in tables.values())
    return stream,released,held,truth,panel,gold


def probability(values):
    assert len(values)==4 and all(0<=x<=1 for x in values) and abs(fsum(values)-1)<1.e-7


def forecast(answer,mask,mode):
    probability(answer["digit"])
    probability(answer["code"])
    for row in answer["binding"]:
        probability(row)
    assert len(answer["binding"])==4
    assert all(abs(a-b)<2.e-8 for a,b in zip(compose(answer["digit"],answer["binding"]),answer["code"],strict=True))
    if mode.startswith("posterior"):
        assert all(abs(a-b)<2.e-8 for x,y in zip(answer["binding"],binding(mask),strict=True)
                   for a,b in zip(x,y,strict=True))
    if mode in RETRIEVAL_MODES:
        probability(answer["rag"]["code"])
        probability(answer["rag"]["digit"])


def check_worker(folder,record,number,guarded=6):
    log=folder/f"worker-{number}.log"
    assert record["log"]==file_hash(log)
    assert record["denied"]==guarded and log.read_text().count("DENIED ")==guarded


def verify_origin(cohort, entry, initial, mode):
    origin = entry["origin"]
    source_checks(cohort, entry)
    support = read(cohort / ORIGIN_SUPPORT)
    assert len(support) == origin["prior_updates"] == 100
    assert len({row["receipt"]["id"] for row in support}) == len(support)
    for prior in support:
        item, receipt = prior["item"], prior["receipt"]
        value, trace = truth_trace(item)
        assert (value, trace) == (receipt["digit"], receipt["trace"])
    cell_file, _ = origin_location(mode)
    learned = load((cohort / cell_file).read_bytes())
    current = load(initial["weights.safetensors"])
    assert {k: v.tobytes() for k, v in cells_only(current).items()} == {k: v.tobytes() for k, v in learned.items()}
    assert all(not value.any() for name, value in current.items() if name.startswith("codec."))
    assert loads(initial["state.json"])["updates"] == 0
    from hashlib import sha256
    if mode in LOCAL_POLICIES:
        from scripts.model_process_trace_consolidation import TraceCell
        expected = TraceCell(origin["seed"], "local").snapshot()
        objects = {name: sha256(data).hexdigest() for name,data in expected.items()}
    else:
        objects = origin["initial_objects"]
    for name in ("optimizer.json", "optimizer.safetensors"):
        assert sha256(initial[name]).hexdigest() == objects[name]


def check_local_update(prior, current, row, receipt):
    import numpy as np
    from scripts.audit_model_process_trace_consolidation import eligible

    positions = eligible({"item": row, "receipt": receipt})
    old = cells_only(load(prior["weights.safetensors"]))
    weights = cells_only(load(current["weights.safetensors"]))
    for name, value in weights.items():
        changed = np.any(value != old[name], axis=(0, -1))
        assert all(tuple(key) in positions.get(name, ()) for key in np.argwhere(changed))


def run_trace(folder,method,cohort,mode, *, source=None, entry=None):
    stream,truth,held,_,panel,_=cohort
    for name,value in read(folder/"training-seal.json").items():
        assert file_hash(folder/name)==value
    trace, ledger, tests = (read(folder/name) for name in ("trace.json","ledger.json","sealed-predictions.json"))
    assert tests["train_seal"]==file_hash(folder/"training-seal.json")
    assert len(trace["first"])==len(ledger["submissions"])==len(stream)
    segments=trace["segments"]
    assert len(segments)==2 and segments==[read(folder/f"segment-{i}.json") for i in (1,2)]
    assert len({r["pid"] for r in [*segments,tests["worker"]]})==3
    transferred = entry is not None and "origin" in entry
    guarded = 6 + (len(entry["origin"]["files"]) if transferred else 0)
    for num,record in enumerate([*segments,tests["worker"]],1):
        check_worker(folder,record,num,guarded)
    calls=defaultdict(list)
    for operation in ledger["attempts"]:
        assert operation["status"]=="done"
        if operation["kind"]=="probe":
            k="purchase" if "purchase" in operation["outcome"] else "witness"
        else:
            k=operation["kind"]
        calls[k].append(operation)
    assert len(calls["witness"])==2 and calls["witness"][0]["outcome"]==calls["witness"][1]["outcome"]
    assert segments[0]["witness"]==calls["witness"][0]["outcome"]["prediction"]
    assert len(calls["purchase"])==len(calls["verify"])==len(trace["releases"])==len(trace["purchased"])
    assert len(calls["learn"])==(0 if mode in RETRIEVAL_MODES else len(calls["verify"]))
    assert len(calls["predict"])==len(stream)
    old=[op["step"] for op in calls["purchase"]]
    assert old==trace["purchased"] and old==[x["step"] for x in trace["releases"]]
    mid=len(stream)//2
    initial=read(folder/"initial.json")
    head=initial["head"]
    start,state=payload(folder,head)
    assert start["objects"]==initial["snapshot"]
    if transferred:
        verify_origin(source, entry, state, mode)
    rag_replay = origin_retrieval(source, entry) if transferred and mode in RETRIEVAL_MODES else None
    mask=loads(state["paid.json"])["masks"]
    assert all(n==FULL for n in mask)
    global_masks=[mask.copy()]
    purchase_count=Counter()
    expected_prefix=defaultdict(list)
    picked=[]
    released=0
    for i in range(len(stream)+1):
        # At the terminal boundary the controller drains once, with prediction stopped.
        # A receipt due in those final ticks belongs to the terminal audit only.
        receipt_clock = i + DELAY if i == len(stream) else i
        while released < len(old) and old[released] + 1 + DELAY <= receipt_clock:
            step=old[released]
            event=trace["releases"][released]
            verify=calls["verify"][released]
            scope=step//SCOPE_LENGTH
            assert event["clock"]==receipt_clock and (event["step"],event["scope"])==(step,scope)
            assert verify["step"]==step and verify["actual"]=={"receipt_calls":1}
            assert calls["purchase"][released]["id"]<verify["id"]
            assert calls["predict"][min(i,len(stream))-1]["id"]<verify["id"]
            if i<len(stream):
                assert verify["id"]<calls["predict"][i]["id"]
            submission=ledger["submissions"][step]
            receipt=loads(submission["receipt"]["verified_target"])
            correct=truth[step]
            assert (receipt["id"],receipt["scope"],receipt["digit"],LABELS[receipt["label"]])==(
                correct["task_id"],correct["scope"],correct["digit"],correct["label"])
            assert submission["receipt"]["correct"]==(submission["action"]==correct["label"])
            assert receipt["trace"]==truth_trace(stream[step])[1]
            if mode not in RETRIEVAL_MODES:
                operation=calls["learn"][released]
                assert operation["step"]==step and operation["id"]>verify["id"] and operation["head"]==head
                assert operation["outcome"]["learned_commit"]==event["head"]
                previous = head
                head=event["head"]
                commit, data=payload(folder,head)
                if mode in LOCAL_POLICIES:
                    _, previous_state = payload(folder,previous)
                    check_local_update(previous_state, data, stream[step], receipt)
                assert commit["parent"]==operation["head"] and commit["metadata"]["episode_id"]==receipt["id"]
                assert commit["metadata"]["metrics"]==event["metrics"]==operation["outcome"]["metrics"]
                mask[scope]&=EXPECTED[receipt["digit"]][receipt["label"]]
                assert loads(data["paid.json"])["masks"]==mask
                assert event["metrics"]["compatible"]==mask[scope].bit_count()
                assert operation["actual"]=={"updates":1,"transition_rows":event["metrics"]["transition_rows"]}
            else:
                assert event["metrics"] is None and head==event["head"]
                if rag_replay is not None:
                    rag_replay.receive(stream[step], receipt)
            released+=1
            global_masks.append(mask.copy())
            expected_prefix[scope].append({"head":head,"clock":receipt_clock,"settled":released})
        if i in (mid,len(stream)):
            record=segments[int(i==len(stream))]
            checkpoint,data=payload(folder,record["head"])
            assert checkpoint["parent"]==head and checkpoint["objects"]==record["snapshot"]
            assert checkpoint["metadata"]["kind"]=="hibernated" and loads(data["paid.json"])["masks"]==mask
            head=record["head"]
        if i==len(stream):
            break
        phase,offset=divmod(i,SCOPE_LENGTH)
        if offset==0:
            assert not expected_prefix[phase]
            expected_prefix[phase].append({"head":head,"clock":i,"settled":released})
        row=stream[i]
        answer=trace["first"][i]
        example=ledger["submissions"][i]
        operation=calls["predict"][i]
        assert answer["index"]==example["step"]==operation["step"]==i
        assert example["head"]==answer["head"]==head
        assert example["task_id"]==row["task"]["task_id"] and example["observation"]==encode(row)
        submitted = answer["answer"]
        if rag_replay is not None:
            checked = rag_replay.infer(row, submitted["digit"])
            assert checked == submitted["rag"]
            assert operation["actual"]["retrieval_reads"] == checked["reads"]
            submitted = checked
        assert example["action"]==LABELS[best(submitted["code"])]
        assert example["release_clock"]==i+1+DELAY
        assert bool(example["receipt"])==(i in old)
        forecast(answer["answer"],mask[row["scope"]],mode)
        visible = purchase_view(mode, row, answer["answer"], rag_replay)
        take=acquire(mode,i,row["scope"],purchase_count[phase],picked,visible)
        assert take==answer["bought"]==(i in old)
        if take:
            transaction=calls["purchase"][len(picked)]
            assert transaction["head"]==head and transaction["actual"]=={"purchases":1}
            assert operation["id"]<transaction["id"]
            if i+1<len(stream):
                assert transaction["id"]<calls["predict"][i+1]["id"]
            authorize={"purchase":i}
            if method.get("paid_authorization")!="atomic":
                authorize["scope"]=phase
            assert transaction["outcome"]==authorize
            picked.append(i)
            purchase_count[phase]+=1
    assert released==len(old) and picked==old and all(n<=cap(mode) for n in purchase_count.values())
    if method.get("paid_authorization")=="atomic":
        uri=(folder/"state"/"metadata.sqlite").absolute().as_uri()+"?mode=ro"
        with connect(uri,uri=True) as db:
            grants=list(db.execute("SELECT step,attempt FROM stream_paid_feedback ORDER BY step"))
        assert grants==[(row["step"],row["id"]) for row in calls["purchase"]]
    assert trace["scope_cost"]=={str(k):v for k,v in purchase_count.items()}
    assert trace["phases"]=={str(k):v for k,v in expected_prefix.items()}
    count=Counter()
    for operation in ledger["attempts"]:
        count.update(operation["actual"])
    ceiling=budgets(method["cycles"],mode,transferred=transferred)
    spent={k:count[k] for k in ceiling}
    assert spent==segments[-1]["spent"] and all(0<=spent[k]<=v for k,v in ceiling.items())
    assert spent["purchases"]==spent["receipt_calls"]==len(old)
    assert len(tests["prefix"])==len(panel) and len(tests["terminal"])==len(held)
    rag_audit = origin_retrieval(source, entry) if rag_replay is not None else None
    def check_prefix(rows, predictions, settled):
        if rag_audit is not None:
            while rag_audit.next < settled:
                step = old[rag_audit.next]
                packet = loads(ledger["submissions"][step]["receipt"]["verified_target"])
                rag_audit.receive(stream[step], packet)
            assert rag_audit.next == settled
            for row, answer in zip(rows, predictions, strict=True):
                assert rag_audit.infer(row, answer["digit"]) == answer["rag"]

    for scope,values in enumerate(tests["prefix"]):
        for prefix,predictions in zip(expected_prefix[scope],values,strict=True):
            assert len(predictions)==len(panel[scope])
            check_prefix(panel[scope], predictions, prefix["settled"])
            for answer in predictions:
                forecast(answer,global_masks[prefix["settled"]][scope],mode)
    check_prefix(held, tests["terminal"], len(old))
    for row,answer in zip(held,tests["terminal"],strict=True):
        forecast(answer,mask[row["scope"]],mode)
    return trace,tests,spent


def tally(fields,answer,target):
    correct=int(best(answer["digit"])==target["digit"])
    fields["n"]+=1
    fields["digit"]+=correct
    fields["code"]+=int(LABELS[best(answer["code"])]==target["label"])
    fields["brier_error"]+=(max(answer["digit"])-correct)**2


def targets(rows,labels):
    return sum(LABELS[best(answer["code"])]==gold["label"] for answer,gold in zip(rows,labels,strict=True))


def scores(cohort,trace,tests,method,mode):
    stream,truth,held,audit,panel,gold=cohort
    values=defaultdict(Counter)
    opening = SCOPE_LENGTH * method.get("opening_scopes", 0)
    for row,target,forecast in zip(stream,truth,trace["first"],strict=True):
        groups = ["all", row["task"]["domain"], target["lane"]]
        if opening:
            phase = "opening" if row["index"] < opening else ("return" if row["index"] >= len(stream) - opening else "crossed")
            groups.extend((phase, phase + "/" + row["task"]["domain"]))
        for kind in groups:
            tally(values["stream/"+kind],forecast["answer"],target)
            if mode in RETRIEVAL_MODES:
                tally(values["rag-stream/"+kind],forecast["answer"]["rag"],target)
    old_before=iter(tests["retention_before"])
    for row,target,answer in zip(held,audit,tests["terminal"],strict=True):
        for kind in ("all",target["lane"],target["lane"]+"/"+row["task"]["domain"],"family/"+target["family"]):
            tally(values["held/"+kind],answer,target)
            if mode in RETRIEVAL_MODES:
                tally(values["rag-held/"+kind],answer["rag"],target)
        if row["scope"]<method["scopes"]//2:
            old=next(old_before)
            for kind in ("all","family/"+target["family"]):
                tally(values["old-before/"+kind],old,target)
                tally(values["old-after/"+kind],answer,target)
    assert next(old_before,None) is None
    threshold=method["pass_count"]
    censor=method["censor"]
    before,rag,cost=[],[],[]
    for scope,(predictions,labels) in enumerate(zip(tests["prefix"],gold,strict=True)):
        digits=[targets(rows,labels) for rows in predictions]
        receipt_count=len(digits)-1
        first=next((j for j,n in enumerate(digits) if n>=threshold),censor)
        sustained=next((j for j in range(len(digits)) if all(n>=threshold for n in digits[j:])),censor)
        before.append({"scope":scope,"count":digits,"first":first,"sustained":sustained,"paid":receipt_count,
                       "hit":first!=censor,"terminal_hit":digits[-1]>=threshold})
        cost.append(receipt_count)
        if mode in RETRIEVAL_MODES:
            hits=[targets([row["rag"] for row in rows],labels) for rows in predictions]
            first_rag=next((j for j,n in enumerate(hits) if n>=threshold),censor)
            result = {"scope":scope,"count":hits,"first":first_rag,"paid":receipt_count,"hit":first_rag!=censor}
            if method.get("acquisition_comparison"):
                result["sustained"] = next((i for i in range(len(hits)) if min(hits[i:]) >= threshold), censor)
                result["terminal_hit"] = hits[-1] >= threshold
            rag.append(result)
    assert sum(cost)==len(trace["purchased"])
    return {"scores":values,"attainment":before,"rag_attainment":rag}


def contrast(records,method):
    def field(trial,label,mode):
        view = "rag-" if mode in RETRIEVAL_MODES else ""
        a=trial["rag_attainment" if view else "attainment"]
        scopes=len(a)
        if label=="code":
            p=trial["scores"][view+"stream/all"]
            return p["code"]/p["n"]
        if label=="numeric":
            p=trial["scores"][view+"stream/all"]
            return p["digit"]/p["n"]
        if label in ("opening_code", "opening_numeric", "crossed_numeric", "return_numeric"):
            phase, metric = label.split("_")
            p = trial["scores"][view + "stream/" + phase]
            return p["code" if metric == "code" else "digit"] / p["n"]
        if label == "opening_attainment":
            subset = a[:method["opening_scopes"]]
            return sum(p["hit"] for p in subset) / len(subset)
        if label=="attainment":
            return sum(p["hit"] for p in a)/scopes
        return fsum(p[label] for p in a)/scopes
    pairs=(( "posterior-active5","posterior-fixed5"),("posterior-active4","posterior-fixed4"),
           ("posterior-active4","posterior-fixed5"),("posterior-fixed5","gradient-fixed5"))
    pairs = method.get("comparisons", pairs)
    labels = ("first","sustained","paid","attainment","code","numeric")
    if method.get("opening_scopes"):
        labels += ("opening_code", "opening_numeric", "opening_attainment", "crossed_numeric", "return_numeric")
    rng=Random(method["bootstrap_seed"])
    n=len(records)
    draws=[[rng.randrange(n) for _ in range(n)] for _ in range(method["bootstrap_draws"])]
    result={}
    for active,baseline in pairs:
        estimates={}
        for label in labels:
            a=[field(row["arms"][active],label,active) for row in records]
            b=[field(row["arms"][baseline],label,baseline) for row in records]
            deltas=[p-q for p,q in zip(a,b,strict=True)]
            sampled=sorted(fsum(deltas[k] for k in draw)/n for draw in draws)
            lows,highs=(sampled[int((len(sampled)-1)*q)] for q in (.025,.975))
            estimates[label]={"active":round(fsum(a)/n,8),"baseline":round(fsum(b)/n,8),
                 "diff":round(fsum(deltas)/n,8),"interval":[round(lows,8),round(highs,8)],"per_history":deltas}
            if label in ("first","sustained","paid") and fsum(b)>0:
                ratio=1-fsum(a)/fsum(b)
                ratios=sorted(1-fsum(a[k] for k in draw)/fsum(b[k] for k in draw)
                              for draw in draws if fsum(b[k] for k in draw)>0)
                estimates[label]["relative_reduction"]=round(ratio,8)
                estimates[label]["relative_interval"]=[round(ratios[int((len(ratios)-1)*q)],8) for q in (.025,.975)]
        result[active+"/vs/"+baseline]=estimates
    return result


def verify(root, *, archived=False):
    method,record=(read(root/name) for name in ("method.json","registration.json"))
    active = hashes()
    if archived:
        frozen = {name: file_hash(root / "source" / name) for name in active}
        assert frozen == method["files"]
        corrected = "scripts/verify_model_process_paid_binding.py"
        assert all(value == frozen[name] for name, value in active.items() if name != corrected)
    else:
        assert method["files"] == active
    assert record["method"]==file_hash(root/"method.json")
    assert method["exclusion"]==file_hash(root/"excluded.json") and len(record["cohorts"])==method["histories"]
    unique=set(read(root/"excluded.json"))
    forbidden = ()
    if "origin_exclusion" in method:
        path = root / "origin-geometries.json"
        assert method["origin_exclusion"] == file_hash(path)
        forbidden = set(read(path))
    histories=[]
    for entry in record["cohorts"]:
        seed=entry["seed"]
        source = root/"cohorts"/str(seed)
        cohort=examples(source,entry,method,unique,forbidden=forbidden)
        outcomes={}
        last={}
        purchases = {}
        for mode in method["policy"]:
            folder=root/"runs"/str(seed)/mode
            trace,probes,spent=run_trace(folder,method,cohort,mode,source=source,entry=entry)
            purchases[mode] = trace["purchased"]
            result=scores(cohort,trace,probes,method,mode)
            outcomes[mode]={**result,"resources":spent,"restarts":1}
            if mode in ("posterior-fixed5","gradient-fixed5"):
                commit,state=payload(folder,trace["segments"][-1]["head"])
                weights=load(state["weights.safetensors"])
                last[mode]={name:val.tobytes() for name,val in weights.items() if name.startswith("cell.")}
            print("PAID VERIFIED",seed,mode,"spent",spent["purchases"],
                "attained",sum(p["hit"] for p in result["attainment"]),"first-code",result["scores"]["stream/all"]["code"],flush=True)
        if "origin" in entry:
            assert all(steps == purchases["frozen"] for name, steps in purchases.items() if name.endswith("fixed5"))
            for name, result in outcomes.items():
                reads = result["resources"]["retrieval_reads"]
                if name in RETRIEVAL_MODES:
                    assert reads > len(cohort[0])
                else:
                    assert not reads
            history = {"seed": seed, "donor": entry["origin"]["seed"], "arms": outcomes}
            if plan := method.get("acquisition_comparison"):
                model = set(purchases[plan["private_active"]])
                retrieval = set(purchases[plan["retrieval_active"]])
                history["active_acquisition"] = {
                    "shared": len(model & retrieval), "private_only": len(model - retrieval),
                    "retrieval_only": len(retrieval - model),
                }
            histories.append(history)
        else:
            assert last["posterior-fixed5"]==last["gradient-fixed5"]
            histories.append({"seed":seed,"arms":outcomes})
    report={"verified":True,"engineering":method["engineering"],"registration":file_hash(root/"registration.json"),
            "histories":histories,"paired":contrast(histories,method)}
    put(root/"verification.json",report)
    print("PAID STUDY VERIFIED",file_hash(root/"verification.json"),flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--archived", action="store_true", help="verify the frozen inputs using this checker-only correction")
    args = cli.parse_args()
    verify(args.root, archived=args.archived)
