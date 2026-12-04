"""Replay the sealed paid-protocol score and achieved-feedback counts without Torch."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from json import loads
from math import fsum, ulp
from pathlib import Path

from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_private_transfer import RAG_ACTIVE, RETRIEVAL_MODES
from scripts.model_process_protocol_factor import PERMUTATIONS
from scripts.verify_model_process_cycle_study import read, semantics


SHEETS=("public","evaluator","audit-public","audit-private","panel-public","panel-private")


def pick(p):
    return max(range(len(p)),key=p.__getitem__)


def tally(fields,answer,target):
    digit=int(pick(answer["digit"])==target["digit"])
    fields["n"]+=1
    fields["digit"]+=digit
    fields["code"]+=int(LABELS[pick(answer["code"])]==target["label"])
    fields["brier_error"]+=(max(answer["digit"])-digit)**2


def outcome(predictions,truth):
    return sum(LABELS[pick(row["code"])]==target["label"] for row,target in zip(predictions,truth,strict=True))


def cohort(folder,entry,used):
    for name in SHEETS:
        assert file_hash(folder/f"{name}.json")==entry["objects"][name]
    stream,truth=(read(folder/f"{name}.json")["stream"] for name in SHEETS[:2])
    held,gold=(read(folder/f"{name}.json")["audit"] for name in SHEETS[2:4])
    panels,panel_labels=(read(folder/f"{name}.json")["panels"] for name in SHEETS[4:])
    code=defaultdict(dict)
    for rows,targets in ((stream,truth),(held,gold),*zip(panels,panel_labels,strict=True)):
        for row,label in zip(rows,targets,strict=True):
            digit,shape,family=semantics(row["task"])
            scope=row["scope"]
            assert (digit,shape,family)==(label["digit"],label["shape"],label["family"])
            assert row["task"]["task_id"]==label["task_id"] and scope==label["scope"] and shape not in used
            assert code[scope].setdefault(digit,label["label"])==label["label"]
            used.add(shape)
    assert all(set(x.values())==set(LABELS) for x in code.values())
    return stream,truth,held,gold,panel_labels


def attainment(method,scope,trace,truth,rag=False):
    correct=[outcome([x["rag"] for x in rows] if rag else rows,truth) for rows in trace]
    gate,censor=method["pass_count"],method["censor"]
    first=next((i for i,n in enumerate(correct) if n>=gate),censor)
    result={"scope":scope,"count":correct,"first":first,"paid":len(correct)-1,"hit":first!=censor}
    if not rag or method.get("acquisition_comparison"):
        result["sustained"]=next((i for i in range(len(correct)) if all(v>=gate for v in correct[i:])),censor)
        result["terminal_hit"]=correct[-1]>=gate
    return result



def protocol_diagnostics(method,prefix,panel):
    total=Counter()
    boundaries=defaultdict(Counter)
    for scope,(guesses,labels) in enumerate(zip(prefix,panel,strict=True)):
        codes=[outcome(rows,labels) for rows in guesses]
        digits=[sum(pick(row["digit"])==target["digit"] for row,target in zip(rows,labels,strict=True))
                for rows in guesses]
        resolved=int(all(max(row["binding"][d])>1-1.e-8 for row in guesses[-1] for d in range(4)))
        passed=method["pass_count"]
        fields={"scopes":1,"actual_ever":int(max(codes)>=passed),
                "exact_binding_ever":int(max(digits)>=passed),
                "actual_final":int(codes[-1]>=passed),"exact_binding_final":int(digits[-1]>=passed),
                "resolved":resolved,"last_digit_hits":digits[-1],"last_code_hits":codes[-1]}
        total.update(fields)
        boundaries[str(scope*4//len(panel)+1)].update(fields)
    return {"all":dict(total), "quarters":{q:dict(row) for q,row in boundaries.items()}}

def score(root,entry,method,mode,truth):
    stream,labels,held,audit,panel=truth
    home=root/"runs"/str(entry["seed"])/mode
    names=("trace.json","ledger.json","sealed-predictions.json")
    for name,sha in read(home/"training-seal.json").items():
        assert file_hash(home/name)==sha
    records,ledger,tests=(read(home/name) for name in names)
    assert tests["train_seal"]==file_hash(home/"training-seal.json")
    indicators=defaultdict(Counter)
    paid=set(records["purchased"])
    for row,target,first,entry in zip(stream,labels,records["first"],ledger["submissions"],strict=True):
        step=first["index"]
        opening = method.get("opening_scopes", 0) * 25
        answer = first["answer"]
        submitted = answer["rag"] if opening and mode in RETRIEVAL_MODES else answer
        assert step==entry["step"]==row["index"] and LABELS[pick(submitted["code"])]==entry["action"]
        assert row["task"]["task_id"]==entry["task_id"] and bool(entry["receipt"])==(step in paid)
        if step in paid:
            receipt=loads(entry["receipt"]["verified_target"])
            assert receipt["digit"]==target["digit"] and LABELS[receipt["label"]]==target["label"]
        groups = ["all", row["task"]["domain"], target["lane"]]
        if opening:
            phase = "opening" if step < opening else ("return" if step >= len(stream)-opening else "crossed")
            groups.extend((phase, phase + "/" + row["task"]["domain"]))
        for group in groups:
            tally(indicators["stream/"+group],first["answer"],target)
            if mode in RETRIEVAL_MODES:
                tally(indicators["rag-stream/"+group],first["answer"]["rag"],target)
    prior=iter(tests["retention_before"])
    for row,target,answer in zip(held,audit,tests["terminal"],strict=True):
        for group in ("all",target["lane"],target["lane"]+"/"+row["task"]["domain"],"family/"+target["family"]):
            tally(indicators["held/"+group],answer,target)
            if mode in RETRIEVAL_MODES:
                tally(indicators["rag-held/"+group],answer["rag"],target)
        if row["scope"]<method["scopes"]//2:
            old=next(prior)
            for group in ("all","family/"+target["family"]):
                tally(indicators["old-before/"+group],old,target)
                tally(indicators["old-after/"+group],answer,target)
    assert next(prior,None) is None
    phase,rag=[],[]
    for i,(guesses,labels) in enumerate(zip(tests["prefix"],panel,strict=True)):
        phase.append(attainment(method,i,guesses,labels))
        if mode in RETRIEVAL_MODES:
            rag.append(attainment(method,i,guesses,labels,rag=True))
    assert sum(row["paid"] for row in phase)==len(paid)
    return indicators,phase,rag,records,protocol_diagnostics(method,tests["prefix"],panel)


def policy_diagnostics(trace,targets, *, retrieval=False):
    row_by_step={row["step"]:row for row in trace["releases"]}
    purchased=set(trace["purchased"])
    masks=defaultdict(lambda:set(PERMUTATIONS))
    record=Counter()
    when=list(trace["releases"])
    next_release=0
    for i,item in enumerate(trace["first"]):
        while next_release<len(when) and when[next_release]["clock"]<=i:
            event=when[next_release]
            target=targets[event["step"]]
            masks[event["scope"]]={perm for perm in masks[event["scope"]]
                                   if perm[target["digit"]]==LABELS.index(target["label"])}
            next_release+=1
        if i not in purchased:
            continue
        target=targets[i]
        allowed=masks[target["scope"]]
        groups=[len({p[d] for p in allowed})>1 for d in range(4)]
        answer = item["answer"]["rag"] if retrieval else item["answer"]
        predicted=fsum(prob for prob,needed in zip(answer["digit"],groups,strict=True) if needed)
        novel=groups[target["digit"]]
        record["purchased"]+=1
        record["new_code_pair"]+=int(novel)
        record["expected_new_pair"]+=predicted
        record["novelty_brier_sum"]+=(predicted-int(novel))**2
        record["later_in_window"]+=int(i%5==2)
        assert row_by_step[i]["scope"]==target["scope"]
    record["static_or_solved"] = record["purchased"]-record["new_code_pair"]
    return dict(record)


def compare_scores(actual, expected):
    assert actual.keys() == expected.keys()
    for group, counts in actual.items():
        target = expected[group]
        assert counts.keys() == target.keys()
        for metric, value in counts.items():
            saved = target[metric]
            if metric == "brier_error":
                # Platform libm can differ by a few last bits when squaring the same error.
                assert abs(value - saved) <= 8 * ulp(saved)
            else:
                assert value == saved


def replay(root,diagnostics_path):
    method,registration,proved=(read(root/name) for name in ("method.json","registration.json","verification.json"))
    assert file_hash(root/"method.json")==registration["method"]
    assert file_hash(root/"registration.json")==proved["registration"] and proved["verified"]
    assert file_hash(root/"excluded.json")==method["exclusion"]
    assert all(file_hash(root/"source"/name)==sha for name,sha in method["files"].items())
    used=set(read(root/"excluded.json"))
    by_seed=[]
    for row,history in zip(registration["cohorts"],proved["histories"],strict=True):
        assert row["seed"]==history["seed"]
        data=cohort(root/"cohorts"/str(row["seed"]),row,used)
        effects={}
        for mode in method["policy"]:
            metrics,phase,rag,tr,protocol=score(root,row,method,mode,data)
            expected=history["arms"][mode]
            compare_scores(metrics, expected["scores"])
            assert phase==expected["attainment"] and rag==expected["rag_attainment"]
            assert len(tr["purchased"])==expected["resources"]["purchases"]
            effects[mode]={"protocol":protocol}
            if mode!="frozen":
                effects[mode]["purchase"]=policy_diagnostics(tr,data[1],retrieval=mode==RAG_ACTIVE)
        by_seed.append({"seed":row["seed"],"arms":effects})
        print("PAID SCORE MATCH",root.name,row["seed"],flush=True)
    if diagnostics_path:
        put(diagnostics_path,{"registration":proved["registration"],"histories":by_seed})


if __name__=="__main__":
    args=ArgumentParser(description=__doc__)
    args.add_argument("root",type=Path)
    args.add_argument("--diagnostics",type=Path)
    a=args.parse_args()
    replay(a.root,a.diagnostics)
