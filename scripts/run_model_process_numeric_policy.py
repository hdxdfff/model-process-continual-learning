"""Compare state-informed receipt selection and candidate publication under matched budgets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from json import loads
from math import fsum
from pathlib import Path
from secrets import randbelow, token_hex
from subprocess import check_output
from time import monotonic

from model_process import ModelProcess, ProcessStore
from model_process.store import canonical
from mpbench.h1_workload import LABELS
from mpbench.stream_ledger import open_stream
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash, put
from scripts.model_process_protocol_factor import data, key
from scripts.run_model_process_numeric_cell import (
    FILES, SHEETS, assessor, collect, encode, learned_digest, probe, truth_trace, worker_start,
)
from scripts.run_model_process_protocol_factor import exclusions
from scripts.run_model_process_step_feedback import best
from scripts.verify_model_process_cycle_study import read
from scripts.verify_model_process_numeric_cell import dataset, forecast, probability, snapshot


VERSION = "numeric-state-informed-publication-v1"
POLICIES = ("first-always", "surprise-always", "first-validated", "surprise-validated")
SOURCE = (*FILES, "scripts/run_model_process_numeric_policy.py", "docs/model-process-numeric-policy.md")
MAX_ANCHORS_PER_DOMAIN = 2
TOLERANCE = {"overall": .01, "domain": .03}


def source_hashes():
    return {name: file_hash(Path(name)) for name in SOURCE}


def budget(cycles):
    return {"predict":cycles*TASKS, "receipt_calls":cycles*TASKS, "updates":cycles,
            "transition_rows":cycles*16,"audit":96,"probes":2,
            "quality_probes":cycles*2*2*MAX_ANCHORS_PER_DOMAIN}


def register(args):
    assert not check_output(["git","status","--porcelain","--",*SOURCE],text=True).strip()
    previous = args.prior_study
    if args.pilot:
        assert read(args.pilot/"verification.json")["verified"]
        assert read(args.pilot/"method.json")["files"]==source_hashes()
        previous = [*previous,args.pilot]
    assert args.engineering == (args.pilot is None)
    seen, references, inherited = exclusions(previous)
    count, cycles = (1,10) if args.engineering else (3,100)
    root=args.output
    root.mkdir()
    put(root/"excluded.json",sorted(seen))
    put(root/"method.json",{"files":source_hashes(),"version":VERSION,"regime":"original",
        "cycles":cycles,"histories":count,"scope_count":cycles//5,"budget":budget(cycles),
        "policies":POLICIES,"engineering":args.engineering,"tolerance":TOLERANCE,
        "primary":"surprise-validated versus first-always cumulative native numeric first answers",
        "prior":references,"inherited_exclusions":inherited,"exclusion":file_hash(root/"excluded.json")})
    cohorts=[]
    while len(cohorts) < count:
        seed=4_650_000_000+randbelow(80_000_000)
        if any(entry["seed"]==seed for entry in cohorts):
            continue
        folder=root/"cohorts"/str(seed)
        folder.mkdir(parents=True)
        objects={}
        for name,payload in zip(SHEETS,data(seed,token_hex(24),seen,cycles),strict=True):
            path=folder/f"{name}.json"
            put(path,payload)
            if name in ("evaluator","audit-private"):
                path.chmod(0o600)
            objects[name]=file_hash(path)
        cohorts.append({"seed":seed,"regime":"original","objects":objects})
    put(root/"registration.json",{"method":file_hash(root/"method.json"),"cohorts":cohorts})
    print("POLICY REGISTERED",file_hash(root/"registration.json"),[cohort["seed"] for cohort in cohorts],flush=True)


def choose(policy, first, candidates):
    if not policy.startswith("surprise"):
        return first
    return max(candidates,key=lambda row:(row["surprise"],-row["index"]))["index"]


def brier(p, target):
    return fsum((value-int(i==target))**2 for i,value in enumerate(p))


def baseline_quality(evidence, uses_validation):
    if not evidence or not uses_validation:
        return {"always":0.0}
    per_domain=defaultdict(list)
    for row in evidence:
        per_domain[row["domain"]].append(row["brier"])
    all_errors=[row["brier"] for row in evidence]
    return {"overall":-fsum(all_errors)/len(all_errors),**{
        domain: (TOLERANCE["overall"]/TOLERANCE["domain"])*(-fsum(errors)/len(errors))
        for domain,errors in per_domain.items()
    }}


def validation_split(policy, evidence):
    return baseline_quality(evidence,policy.endswith("validated"))


def assess(ledger, process, index, audit, tasks, policy):
    current=ledger.experience(index)
    probes=2*len(audit)
    intent=ledger.begin("learn",{"updates":1,"transition_rows":16,"quality_probes":probes},step=index)
    process.observe(current)
    scans=[]
    before=process.commit
    def evaluate(backend):
        evidence=[]
        for past,digit in audit:
            row=tasks[past]
            p=backend.infer(encode(row))["digit"]
            evidence.append({"index":past,"p":p,"target":digit,"domain":row["task"]["domain"],"brier":brier(p,digit)})
        scans.append(evidence)
        return validation_split(policy,evidence)
    outcome=process.learn(current.episode_id,evaluate,max_drop=TOLERANCE["overall"])
    assert len(scans)==2 and outcome["metrics"]["steps"]==1
    assert (process.commit!=before)==outcome["accepted"]
    actual={"updates":1,"transition_rows":outcome["metrics"]["transition_rows"],"quality_probes":probes}
    event={"chosen":index,"accepted":outcome["accepted"],"parent":before,"head":process.commit,
           "validation":outcome["validation"],"scans":scans,"metrics":outcome["metrics"]}
    ledger.finish(intent,actual,event)
    return event


def session(args, method, entry, policy):
    root, seed = args.output, entry["seed"]
    cohort = root/"cohorts"/str(seed)
    assert entry["objects"]["public"]==file_hash(cohort/"public.json")
    tasks = read(cohort/"public.json")["stream"]
    folder = root/"runs"/str(seed)/policy
    folder.mkdir(parents=True)
    store = ProcessStore(folder/"state")
    protected=[cohort/"evaluator.json",cohort/"audit-public.json",cohort/"audit-private.json",store.root/"metadata.sqlite"]
    pidname=f"self-directed-{seed}-{policy}"
    goals={"registration":file_hash(root/"registration.json"),"policy":policy}
    streams, auditions, events, phases = [],[],[],[]
    anchors=defaultdict(lambda: deque(maxlen=MAX_ANCHORS_PER_DOMAIN))
    eligible=0
    previous=None
    cycles=method["cycles"]
    for block,(begin,end) in enumerate(((0,cycles//2),(cycles//2,cycles)),1):
        started=monotonic()
        backend, log = worker_start(args,folder,seed,"shared-trace",block,protected)
        with backend:
            if previous is None:
                process=ModelProcess.spawn(store,backend,pidname,goals)
                put(folder/"initial.json",{"head":process.commit,"state":learned_digest(backend)})
            else:
                process=ModelProcess.resume(store,pidname,backend)
                assert process.commit==previous["head"] and learned_digest(backend)==previous["state"]
            with open_stream(store,pidname,[r["task"]["task_id"] for r in tasks],DELAY,method["budget"],goals) as ledger:
                assert ledger.snapshot()["cursor"]==begin*TASKS
                if previous:
                    assert probe(ledger,process,tasks[0])==previous["witness"]
                with assessor(cohort,entry["objects"],store.root/"metadata.sqlite") as verify:
                    for cycle in range(begin,end):
                        first=cycle*TASKS
                        for index in range(first,first+TASKS):
                            collect(ledger,verify,None,tasks,index)
                            row=tasks[index]
                            move=ledger.begin("predict",{"predict":1},step=index)
                            answer=process.infer(encode(row))
                            action=LABELS[best(answer["code"])]
                            ledger.submit(move,encode(row),action,{"predict":1})
                            streams.append({"answer":answer,"action":action,"head":process.commit})
                        clock=first+TASKS
                        collect(ledger,verify,None,tasks,clock)
                        for i in range(eligible,clock-DELAY):
                            if i%TASKS>=3:
                                packet=loads(ledger.experience(i).target)
                                domain=tasks[i]["task"]["domain"]
                                anchors[domain].append((i,packet["digit"]))
                        eligible=clock-DELAY
                        choices=[]
                        for i in (first, first+2):
                            packet=loads(ledger.experience(i).target)
                            p=streams[i]["answer"]["digit"]
                            assert tasks[i]["task"]["domain"]==tasks[first]["task"]["domain"]
                            choices.append({"index":i,"surprise":1.0-p[packet["digit"]]})
                        chosen=choose(policy,first,choices)
                        audit=sorted(row for group in anchors.values() for row in group)
                        event=assess(ledger,process,chosen,audit,tasks,policy)
                        events.append({"choices":choices,**event})
                    if end==cycles:
                        ledger.drain_clock()
                        collect(ledger,verify,None,tasks,len(tasks)+DELAY)
                witness=None
                if end==cycles:
                    panel=cohort/"audit-public.json"
                    assert file_hash(panel)==entry["objects"]["audit-public"]
                    for row in read(panel)["audit"]:
                        attempt=ledger.begin("probe",{"audit":1})
                        answer=process.infer(encode(row))
                        ledger.finish(attempt,{"audit":1},{"id":row["task"]["task_id"],"digest":key(answer)})
                        auditions.append(answer)
                    put(folder/"ledger.json",ledger.records())
                else:
                    witness=probe(ledger,process,tasks[0])
                state=learned_digest(backend)
                pid=backend.pid
                process.hibernate()
                counters=ledger.snapshot()
            assert not Path(f"/proc/{pid}").exists()
            assert log.read_text().count("DENIED ")==len(protected)
            previous={"pid":pid,"head":process.commit,"state":state,"until":end,"witness":witness,
                      "measured":counters["measured"],"log":file_hash(log),"seconds":round(monotonic()-started,4)}
            phases.append(previous)
            print("SELF-DIRECTED CYCLES",seed,policy,end,sum(row["accepted"] for row in events),flush=True)
    assert len({row["pid"] for row in phases})==2
    put(folder/"forecasts.json",{"stream":streams,"audit":auditions,"decisions":events,"sessions":phases})
    put(folder/"sealed.json",{name:file_hash(folder/name) for name in ("initial.json","ledger.json","forecasts.json")})


def digest_state(store, witness, pid, log):
    manifest, state, _=snapshot(store,witness["head"])
    assert witness["pid"]==pid and manifest["objects"]==witness["state"]
    assert manifest["metadata"]["kind"]=="hibernated"
    assert witness["log"]==file_hash(log) and log.read_text().count("DENIED ")==4
    return manifest,state["updates"]


def verification(folder,method,registered,policy):
    tasks, labels, audit, held=registered
    for name,value in read(folder/"sealed.json").items():
        assert file_hash(folder/name)==value
    ledger, measured, initial=(read(folder/name) for name in ("ledger.json","forecasts.json","initial.json"))
    calls=defaultdict(list)
    for operation in ledger["attempts"]:
        assert operation["status"]=="done"
        calls[operation["kind"]].append(operation)
    assert len(calls["predict"])==len(calls["verify"])==len(tasks)
    assert len(calls["learn"])==len(measured["decisions"])==method["cycles"]
    assert len(calls["probe"])==len(audit)+2 and calls["probe"][0]["outcome"]==calls["probe"][1]["outcome"]
    prefix,finish=measured["sessions"]
    assert prefix["pid"]!=finish["pid"]
    state=folder/"state"
    resumed,halftime=digest_state(state,prefix,prefix["pid"],folder/"worker-1.log")
    final,final_count=digest_state(state,finish,finish["pid"],folder/"worker-2.log")
    start=snapshot(state,initial["head"])[0]
    assert start["objects"]==initial["state"]
    last=initial["head"]
    anchors=defaultdict(lambda:deque(maxlen=MAX_ANCHORS_PER_DOMAIN))
    consumed=0
    accepted=0
    totals=defaultdict(Counter)
    for cycle,event in enumerate(measured["decisions"]):
        begin=cycle*TASKS
        if cycle==method["cycles"]//2:
            assert resumed["parent"]==last and halftime==accepted
            last=prefix["head"]
        for i in range(begin,begin+TASKS):
            expected=labels[i]
            step=ledger["submissions"][i]
            item=measured["stream"][i]
            assert step["head"]==item["head"]==last==calls["predict"][i]["head"]
            assert step["step"]==i==calls["verify"][i]["step"]
            assert calls["verify"][i]["id"]>calls["predict"][min(i+DELAY,len(tasks)-1)]["id"]
            assert step["observation"]==canonical(tasks[i]).decode()
            answer=item["answer"]
            forecast(answer)
            receipt=loads(step["receipt"]["verified_target"])
            assert (receipt["id"],receipt["scope"],receipt["digit"],LABELS[receipt["label"]])==(
                expected["task_id"],expected["scope"],expected["digit"],expected["label"])
            assert receipt["trace"]==truth_trace(tasks[i])[1]
            assert step["action"]==item["action"]==LABELS[best(answer["code"])]
            assert step["release_clock"]==i+1+DELAY
            for lane in ("stream/all","stream/"+tasks[i]["task"]["domain"],"stream/"+expected["lane"]):
                totals[lane].update(n=1,digit=int(best(answer["digit"])==expected["digit"]),
                                    code=int(step["action"]==expected["label"]))
        op=calls["learn"][cycle]
        selected=event["chosen"]
        assert selected==choose(policy,begin,event["choices"])==op["step"]
        assert op["head"]==event["parent"]==last
        assert [row["index"] for row in event["choices"]]==[begin,begin+2]
        assert calls["predict"][begin+TASKS-1]["id"]<op["id"]
        recorded={k:v for k,v in op["outcome"].items() if k!="learned_commit"}
        assert recorded=={k:v for k,v in event.items() if k!="choices"}
        for entry in event["choices"]:
            i=entry["index"]
            assert calls["verify"][i]["id"]<op["id"]
            assert entry["surprise"]==1.0-measured["stream"][i]["answer"]["digit"][labels[i]["digit"]]
        until=begin+TASKS-DELAY
        for i in range(consumed,until):
            if i%TASKS>=3:
                anchors[tasks[i]["task"]["domain"]].append((i,labels[i]["digit"]))
        consumed=until
        anchors_now=sorted(row for v in anchors.values() for row in v)
        before,after=event["scans"]
        for stage in (before,after):
            assert [(r["index"],r["target"]) for r in stage]==anchors_now
            for row in stage:
                probability(row["p"])
                assert calls["verify"][row["index"]]["id"]<op["id"]
            assert all(r["brier"]==brier(r["p"],r["target"]) and r["domain"]==tasks[r["index"]]["task"]["domain"]
                       for r in stage)
        gate=event["validation"]
        assert gate["before"]==validation_split(policy,before) and gate["after"]==validation_split(policy,after)
        allow=all(gate["before"][k]-gate["after"][k]<=TOLERANCE["overall"] for k in gate["before"])
        assert allow==gate["accept"]==event["accepted"]
        assert op["actual"]["quality_probes"]==2*len(anchors_now)
        if allow:
            node, runtime, _=snapshot(state,event["head"])
            accepted+=1
            assert node["parent"]==last and runtime["updates"]==accepted
            assert node["metadata"]["episode_id"]==labels[selected]["task_id"]
            assert node["metadata"]["metrics"]==event["metrics"]
            assert op["outcome"]["learned_commit"]==event["head"]
        else:
            assert event["head"]==last and op["outcome"]["learned_commit"] is None
        last=event["head"]
    assert final["parent"]==last and accepted==final_count
    for op,answer,row,target in zip(calls["probe"][2:],measured["audit"],audit,held,strict=True):
        assert op["head"]==last and op["outcome"]=={"id":row["task"]["task_id"],"digest":key(answer)}
        forecast(answer)
        for lane in ("audit/all","audit/"+target["lane"],"audit/"+target["lane"]+"/"+row["task"]["domain"]):
            totals[lane].update(n=1,digit=int(best(answer["digit"])==target["digit"]),
                                code=int(LABELS[best(answer["code"])]==target["label"]))
    return {"scores":totals,"attempts":len(calls["learn"]),"accepted":accepted,
            "third_slot":sum(event["chosen"]%TASKS==2 for event in measured["decisions"]),
            "resources":finish["measured"],"restarts":1,"seconds":round(prefix["seconds"]+finish["seconds"],4)}


def inspect(root,method,reg):
    assert method["exclusion"]==file_hash(root/"excluded.json")
    seen=set(read(root/"excluded.json"))
    output=[]
    for entry in reg["cohorts"]:
        seed=entry["seed"]
        sealed=dataset(root/"cohorts"/str(seed),entry,method,seen)
        evidence={policy:verification(root/"runs"/str(seed)/policy,method,sealed,policy) for policy in POLICIES}
        assert all(e["resources"]==evidence[POLICIES[0]]["resources"] for e in evidence.values())
        output.append({"seed":seed,"policies":evidence})
        print("POLICY VERIFIED",seed,{k:(v["scores"]["stream/all"]["digit"],v["accepted"],v["third_slot"]) for k,v in evidence.items()},flush=True)
    put(root/"verification.json",{"verified":True,"engineering":method["engineering"],
        "registration":file_hash(root/"registration.json"),"cohorts":output})


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run","verify"))
    for option in ("output","pilot","source","launcher"):
        cli.add_argument("--"+option,type=Path)
    for option in ("prior-study","site","library"):
        cli.add_argument("--"+option,type=Path,action="append",default=[])
    cli.add_argument("--engineering",action="store_true")
    arguments=cli.parse_args()
    if arguments.mode=="register":
        register(arguments)
    else:
        root=arguments.output
        method,manifest=(read(root/name) for name in ("method.json","registration.json"))
        assert manifest["method"]==file_hash(root/"method.json") and method["files"]==source_hashes()
        if arguments.mode=="run":
            for cohort in manifest["cohorts"]:
                for policy in POLICIES:
                    session(arguments,method,cohort,policy)
        else:
            inspect(root,method,manifest)
