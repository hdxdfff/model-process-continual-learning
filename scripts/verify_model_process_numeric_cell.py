"""Verify sealed forecasts, real runtime updates, isolation, and transfer."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

from safetensors.numpy import load

from model_process.store import canonical
from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash, put
from scripts.model_process_numeric_cell import ARMS
from scripts.model_process_protocol_factor import compose, key, mapping
from scripts.run_model_process_numeric_cell import REGIMES, SHEETS, ReleasedRetrieval, hashes, truth_trace
from scripts.run_model_process_step_feedback import best
from scripts.verify_model_process_cycle_study import lookup_object, read, semantics


def dataset(folder, entry, method, seen):
    for kind in SHEETS:
        assert file_hash(folder/f"{kind}.json")==entry["objects"][kind]
    stream, labels = (read(folder/f"{name}.json")["stream"] for name in SHEETS[:2])
    held, truth = (read(folder/f"{name}.json")["audit"] for name in SHEETS[2:])
    assert len(stream)==method["cycles"]*TASKS and len(held)==96
    bindings, training = defaultdict(dict), Counter()
    for lane, tasks, gold in (("stream",stream,labels),("audit",held,truth)):
        for index,(row,target) in enumerate(zip(tasks,gold,strict=True)):
            digit,shape,family=semantics(row["task"])
            assert row["index"]==index and row["scope"]==target["scope"]
            assert row["task"]["task_id"]==target["task_id"] and target["label"] in LABELS
            assert (digit,shape,family)==(target["digit"],target["shape"],target["family"])
            assert truth_trace(row)[0]==digit and shape not in seen
            seen.add(shape)
            assert bindings[row["scope"]].setdefault(digit,target["label"])==target["label"]
            if lane=="stream":
                training[family]+=1
            elif target["lane"]=="transfer":
                assert not training[family]
            else:
                assert target["lane"] == "retention" and training[family]
    assert all(len(set(codes.values()))==len(codes) for codes in bindings.values())
    tables = {k for k in training if k.startswith("table")}
    expected = {"table-MAX-GE"} if entry["regime"]=="original" else {"table-MAX-GE","table-MAX-EQ","table-MIN-GE"}
    assert tables==expected
    assert Counter(item["lane"] for item in truth)=={"retention":48,"transfer":48}
    return stream,labels,held,truth


def snapshot(store,digest):
    from json import loads

    manifest = loads(lookup_object(store,digest))
    payload = {name:lookup_object(store,value) for name,value in manifest["objects"].items()}
    state = loads(payload["state.json"])
    return manifest, state, load(payload["weights.safetensors"])


def probability(p):
    assert all(0<=x<=1 for x in p) and len(p)==4 and abs(fsum(p)-1)<1.e-7


def forecast(answer):
    probability(answer["digit"])
    probability(answer["code"])
    assert len(answer["binding"])==4
    for row in answer["binding"]:
        probability(row)
    derived = compose(answer["digit"],answer["binding"])
    assert all(abs(a-b)<2.e-8 for a,b in zip(derived,answer["code"],strict=True))


def check_run(folder,method,dataset,arm):
    from json import loads

    stream,labels,held,truth = dataset
    info = read(folder/"sealed.json")
    assert info["predictions"]==file_hash(folder/"forecasts.json") and info["ledger"]==file_hash(folder/"ledger.json")
    reports, ledger = read(folder/"forecasts.json"), read(folder/"ledger.json")
    assert len(reports["stream"])==len(stream)==len(ledger["submissions"])
    assert len(reports["audit"])==len(held)==len(truth)
    assert all(a["status"]=="done" for a in ledger["attempts"])
    calls = defaultdict(list)
    for item in ledger["attempts"]:
        calls[item["kind"]].append(item)
    assert len(calls["predict"])==len(calls["verify"])==len(stream)
    assert len(calls["learn"])==(0 if arm=="frozen" else method["cycles"])
    assert len(calls["probe"])==len(held)+2
    assert calls["probe"][0]["outcome"]==calls["probe"][1]["outcome"]
    assert len(info["resume"])==2 and info["resume"][0]["pid"]!=info["resume"][1]["pid"]
    home = folder/"state"
    initial = read(folder/"initial.json")
    beginning, start_state, weights = snapshot(home,initial["head"])
    assert initial["state"]==beginning["objects"] and start_state["updates"]==0
    original = weights
    for i, evidence in enumerate(info["resume"],1):
        log = folder/f"worker-{i}.log"
        assert evidence["log"]==file_hash(log) and log.read_text().count("DENIED ")==4
        checkpoint, meters, _ = snapshot(home,evidence["head"])
        assert checkpoint["objects"]==evidence["state"] and checkpoint["metadata"]["kind"]=="hibernated"
        assert meters["updates"]==(0 if arm=="frozen" else evidence["end"])
    head = initial["head"]
    release = ReleasedRetrieval() if arm=="frozen" else None
    learned, side_effects = Counter(), Counter()
    for i,(sample,prediction,submission) in enumerate(zip(stream,reports["stream"],ledger["submissions"],strict=True)):
        step, now = i%TASKS,i//TASKS
        if step==0 and now==method["cycles"]//2:
            mid = info["resume"][0]["head"]
            assert snapshot(home,mid)[0]["parent"]==head
            head = mid
        target = labels[i]
        answer = prediction["answer"]
        forecast(answer)
        assert prediction["index"]==submission["step"]==calls["predict"][i]["step"]==i
        assert submission["action"]==prediction["action"]==LABELS[best(answer["code"])]
        assert submission["head"]==prediction["head"]==calls["predict"][i]["head"]==head
        assert submission["observation"]==canonical(sample).decode()
        assert submission["release_clock"]==i+1+DELAY and submission["task_id"]==target["task_id"]
        assert calls["verify"][i]["id"]>calls["predict"][min(i+DELAY,len(stream)-1)]["id"]
        packet = loads(submission["receipt"]["verified_target"])
        assert (packet["id"],packet["scope"],packet["digit"],LABELS[packet["label"]]) == (
            target["task_id"],target["scope"],target["digit"],target["label"])
        assert packet["trace"]==truth_trace(sample)[1]
        assert submission["receipt"]["correct"]==(submission["action"]==target["label"])
        if release is not None:
            if i>DELAY:
                past = i-DELAY-1
                receipt = loads(ledger["submissions"][past]["receipt"]["verified_target"])
                release.receive(stream[past],receipt)
            assert release.infer(sample,answer["digit"])==answer["rag"]
            assert calls["predict"][i]["actual"]["retrieval_reads"]==answer["rag"]["reads"]
        if step==TASKS-1 and arm!="frozen":
            first = i-TASKS+1
            op = calls["learn"][now]
            assert op["step"]==first and op["head"]==head
            assert calls["verify"][first]["id"]<calls["predict"][i]["id"]<op["id"]
            outcome = op["outcome"]
            after, old, weights_after = snapshot(home,outcome["learned_commit"])
            assert after["parent"]==head and old["updates"]==now+1
            assert outcome["metrics"]==after["metadata"]["metrics"]
            assert after["metadata"]["episode_id"]==labels[first]["task_id"]
            assert op["actual"]=={"updates":1,"transition_rows":outcome["metrics"]["transition_rows"]}
            allowed = "codec."+str(labels[first]["scope"])
            for name in weights:
                if name.startswith("codec.") and name!=allowed:
                    side_effects["checked"]+=1
                    assert weights[name].tobytes()==weights_after[name].tobytes()
            assert weights[allowed].tobytes()!=weights_after[allowed].tobytes()
            head,weights = outcome["learned_commit"],weights_after
            learned[labels[first]["family"]]+=1
    terminal = snapshot(home,info["resume"][-1]["head"])
    assert terminal[0]["parent"]==head
    if arm=="frozen":
        assert all(original[k].tobytes()==terminal[2][k].tobytes() for k in original)
        for past in range(release.next,len(stream)):
            ticket = ledger["submissions"][past]["receipt"]
            release.receive(stream[past],loads(ticket["verified_target"]))
    for op,row,answer in zip(calls["probe"][2:],held,reports["audit"],strict=True):
        forecast(answer)
        if release is not None:
            assert release.infer(row,answer["digit"])==answer["rag"]
        assert op["outcome"]=={"id":row["task"]["task_id"],"digest":key(answer)}
        assert op["actual"]=={"audit":1} and op["head"]==head
    return (reports,info["resume"][-1]["spent"],
            {"learned_by_family":learned,"scoped_weights_checked":side_effects["checked"],
             "resume_pids":[s["pid"] for s in info["resume"]],
             "seconds":round(sum(s["seconds"] for s in info["resume"]),3)})


def scores(report, sealed):
    stream, labels, held, truth = sealed
    totals, errors, legal = defaultdict(Counter), defaultdict(Counter), defaultdict(dict)

    def receipt(item):
        legal[item["scope"]][item["digit"]]=LABELS.index(item["label"])

    def score(category, rows, target):
        code_id=LABELS.index(target["label"])
        totals[category]["n"]+=1
        for arm, answer in rows.items():
            forecast_num=answer["digit"]
            correct=int(best(forecast_num)==target["digit"])
            totals[category][arm+"/digit"]+=correct
            totals[category][arm+"/code"]+=int(best(answer["code"])==code_id)
            estimated=compose(forecast_num,mapping(legal[target["scope"]]))
            totals[category][arm+"/legal-code"]+=int(best(estimated)==code_id)
            totals[category][arm+"/binding"]+=int(best(answer["binding"][target["digit"]])==code_id)
            errors[category][arm+"/digit-brier"]+=(max(forecast_num)-correct)**2
            if arm=="frozen":
                totals[category]["rag/digit"]+=int(best(answer["rag"]["digit"])==target["digit"])
                totals[category]["rag/code"]+=int(best(answer["rag"]["code"])==code_id)

    for i,target in enumerate(labels):
        if i>DELAY:
            receipt(labels[i-DELAY-1])
        rows = {arm:report[arm]["stream"][i]["answer"] for arm in ARMS}
        for lane in ("all",stream[i]["task"]["domain"],target["lane"]):
            score("stream/"+lane,rows,target)
    for row in labels[-DELAY-1:]:
        receipt(row)
    for i,target in enumerate(truth):
        rows = {arm:report[arm]["audit"][i] for arm in ARMS}
        lane, domain = target["lane"], held[i]["task"]["domain"]
        for key in ("all",lane,lane+"/"+domain,"family/"+target["family"]):
            score("audit/"+key,rows,target)
    return {"counts":totals,"confidence_brier":{k:{a:round(v/totals[k]["n"],9) for a,v in d.items()} for k,d in errors.items()}}


def verify(root):
    method, registry = (read(root/name) for name in ("method.json","registration.json"))
    assert file_hash(root/"method.json")==registry["method"] and method["files"]==hashes()
    assert file_hash(root/"excluded.json")==method["exclusion"]
    seeds = Counter(entry["regime"] for entry in registry["cohorts"])
    assert seeds==dict.fromkeys(REGIMES,method["histories_per_regime"])
    seen = set(read(root/"excluded.json"))
    evidence = []
    for entry in registry["cohorts"]:
        seed=entry["seed"]
        sealed=dataset(root/"cohorts"/str(seed),entry,method,seen)
        reports, resources, runtime = {},{},{}
        for arm in ARMS:
            reports[arm],resources[arm],runtime[arm] = check_run(root/"runs"/str(seed)/arm,method,sealed,arm)
        assert resources["shared-trace"]==resources["position-trace"]==resources["shared-terminal"]
        result=scores(reports,sealed)
        evidence.append({"seed":seed,"regime":entry["regime"],"metrics":result,"resources":resources,"runtime":runtime})
        for lane in ("stream/all","audit/transfer/dsl","audit/transfer/table"):
            counts=result["counts"][lane]
            print(entry["regime"],seed,lane,{k:v for k,v in counts.items() if k.endswith("/digit") or k=="n"},flush=True)
    put(root/"verification.json",{"verified":True,"engineering":method["engineering"],
        "registration":file_hash(root/"registration.json"),"cohorts":evidence})
    print("VERIFIED",file_hash(root/"verification.json"),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    verify(parser.parse_args().root)
