"""Registered 500-task protocol acquisition with actually withheld unpaid feedback."""

from argparse import ArgumentParser
from collections import defaultdict, deque
from contextlib import contextmanager
from json import dumps, loads
from os import getpid
from pathlib import Path
from random import Random
from secrets import randbelow, token_hex
from sqlite3 import Error as SQLiteError
from subprocess import PIPE, Popen, check_output
from sys import executable, stdin
from time import monotonic

from model_process import ModelProcess, ProcessStore
from mpbench.h1_workload import LABELS, _render
from mpbench.stream_ledger import open_stream
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_paid_binding import POLICIES, VERSION, acquire, cap, coverage, worker
from scripts.model_process_private_transfer import (
    CROSSED_TRANSFER_POLICIES, INHERITED_POLICIES, ORIGIN_INITIAL, RETRIEVAL_READS, carry, origin_location,
    RETRIEVAL_MODES, origin_retrieval, purchase_view, source_checks,
)
from scripts.model_process_protocol_factor import VERSION as SOURCE_VERSION
from scripts.model_process_protocol_factor import DELAY, compose, context_format, data, key
from scripts.run_model_process_delayed_qualification import FAMILY, example
from scripts.run_model_process_numeric_cell import (
    FILES as NUMERIC_FILES,
    NumericEvaluator,
    ReleasedRetrieval,
    encode,
    learned_digest,
    numerics,
    probe,
    worker_start,
)
from scripts.run_model_process_protocol_factor import exclusions
from scripts.run_model_process_step_feedback import best
from scripts.verify_model_process_cycle_study import lookup_object, read, semantics


PANEL_SIZE, PASS = 24, 18
SCOPE_LENGTH = 25
SHEETS = ("public", "evaluator", "audit-public", "audit-private", "panel-public", "panel-private")
FILES = (*NUMERIC_FILES, "scripts/model_process_paid_binding.py", "scripts/run_model_process_paid_binding.py",
         "scripts/verify_model_process_paid_binding.py", "docs/model-process-paid-binding.md",
         "scripts/model_process_private_transfer.py", "scripts/register_model_process_private_transfer.py",
         "docs/model-process-private-transfer.md", "scripts/model_process_trace_consolidation.py",
         "scripts/audit_model_process_trace_consolidation.py")
MODULE = "scripts.run_model_process_paid_binding"


def hashes():
    return {path:file_hash(Path(path)) for path in FILES}


def geometry(row):
    return key(numerics(row))


def replay_shape(rng,seen,structural,domain,fmt,family,digit):
    for _ in range(30_000):
        fields,result=example(rng,domain,family)
        if result%4!=digit:
            continue
        task={"domain":domain,"protocol":fmt,"body":_render(domain,fmt,fields)}
        row={"task":task}
        parsed,shape,_=semantics(task)
        assert parsed==digit
        normalized=geometry(row)
        if shape not in seen and normalized not in structural:
            seen.add(shape)
            structural.add(normalized)
            return task,shape
    raise RuntimeError(f"could not draw distinct {domain} probe")


def unseen_probes(seed,nonce,cycles,public,old_audit,old_truth,seen, *, excluded_geometry=(),
                  families=None, draw=replay_shape):
    rng=Random(f"{VERSION}:{seed}:{nonce}:probe-draws")
    numeric_shapes={geometry(row) for row in public["stream"]} | set(excluded_geometry)
    codes={scope:Random(f"{SOURCE_VERSION}:{seed}:{nonce}:scope:{scope}").sample(LABELS,4)
           for scope in range(cycles//5)}
    held,held_truth=[],[]
    for i,(row,gold) in enumerate(zip(old_audit["audit"],old_truth["audit"],strict=True)):
        domain=row["task"]["domain"]
        parts=tuple(gold["family"].split("-")[1:])
        task,shape=draw(rng,seen,numeric_shapes,domain,row["task"]["protocol"],parts,gold["digit"])
        ident=key([VERSION,seed,"terminal",i,shape])[:32]
        task.update(task_id=ident,cycle=cycles)
        held.append({"task":task,"scope":row["scope"],"index":i})
        held_truth.append({**gold,"task_id":ident,"shape":shape})
    panel,panel_truth=[],[]
    for scope in codes:
        fmt=context_format(scope)
        order=[(domain,digit) for domain in ("dsl","table") for digit in range(4) for _ in range(3)]
        rng.shuffle(order)
        rows,labels=[],[]
        for i,(domain,digit) in enumerate(order):
            choices = FAMILY[domain]["stream"] if families is None else families(scope, domain)
            parts=rng.choice(choices)
            if draw is replay_shape:
                task,shape=draw(rng,seen,numeric_shapes,domain,fmt,parts,digit)
            else:
                task,shape=draw(rng,seen,numeric_shapes,domain,fmt,parts,digit,alternatives=choices)
            ident=key([VERSION,seed,"attainment",scope,i,shape])[:32]
            task.update(task_id=ident,cycle=cycles)
            _,_,family=semantics(task)
            rows.append({"task":task,"scope":scope,"index":i})
            labels.append({"task_id":ident,"scope":scope,"digit":digit,"label":codes[scope][digit],
                           "shape":shape,"family":family})
        panel.append(rows)
        panel_truth.append(labels)
    return {"audit":held},{"audit":held_truth},{"panels":panel},{"panels":panel_truth}


def inherited_panels(sources,seen):
    for source in sources:
        for entry in read(source/"registration.json")["cohorts"]:
            proof=entry["objects"].get("panel-public")
            if proof:
                panel=source/"cohorts"/str(entry["seed"])/"panel-public.json"
                assert proof==file_hash(panel)
                seen.update(semantics(row["task"])[1] for rows in read(panel)["panels"] for row in rows)


def budgets(cycles,mode, *, transferred=False):
    tickets=cycles//5*cap(mode)
    reads = RETRIEVAL_READS if transferred else 32
    return {"predict":cycles*5,"purchases":tickets,"receipt_calls":tickets,"updates":tickets,
            "transition_rows":16*tickets,"retrieval_reads":reads*cycles*5,"probes":2}


def register(args):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    assert len(args.prior_study)>=5
    sources=list(args.prior_study)
    if not args.engineering:
        assert args.pilot and read(args.pilot/"verification.json")["verified"]
        assert read(args.pilot/"method.json")["files"]==hashes()
        assert read(args.pilot/"method.json")["engineering"]
        sources.append(args.pilot)
    seen,previous,inherited=exclusions(sources)
    inherited_panels(sources,seen)
    count,cycles=(1,20) if args.engineering else (10,100)
    root=args.output
    root.mkdir()
    put(root/"excluded.json",sorted(seen))
    spec={"version":VERSION,"commit":check_output(["git","rev-parse","HEAD"],text=True).strip(),
          "engineering":args.engineering,"histories":count,"cycles":cycles,"scopes":cycles//5,"policy":POLICIES,
          "delay":DELAY,"paid_authorization":"atomic","panel_n":PANEL_SIZE,"pass_count":PASS,"censor":6,
          "files":hashes(),"exclusion":file_hash(root/"excluded.json"),"previous":previous,"inherited":inherited,
          "primary":"posterior-active5 versus posterior-fixed5 paid cost to 18/24 closed-panel symbol accuracy",
          "secondary":"native symbol first answers, 20 percent capped cost contrast, retained numeric and old code",
          "cost_measure":"first settled-receipt checkpoint with >=18 native symbols, separately report sustained and attainment",
          "bootstrap_seed":539711,"bootstrap_draws":20000}
    put(root/"method.json",spec)
    entries=[]
    while len(entries)<count:
        seed=4_900_000_000+randbelow(100_000_000)
        if any(seed==entry["seed"] for entry in entries):
            continue
        nonce=token_hex(24)
        visible,private,old_held,old_truth=data(seed,nonce,seen,cycles)
        probes=unseen_probes(seed,nonce,cycles,visible,old_held,old_truth,seen)
        folder=root/"cohorts"/str(seed)
        folder.mkdir(parents=True)
        objects={}
        for name,value in zip(SHEETS,(visible,private,*probes),strict=True):
            path=folder/f"{name}.json"
            put(path,value)
            if name in ("evaluator","audit-private","panel-private"):
                path.chmod(0o600)
            objects[name]=file_hash(path)
        entries.append({"seed":seed,"objects":objects})
    put(root/"registration.json",{"method":file_hash(root/"method.json"),"cohorts":entries})
    print("PAID REGISTERED",file_hash(root/"registration.json"),[r["seed"] for r in entries],flush=True)


class PaidEvaluator(NumericEvaluator):
    def __init__(self,args):
        super().__init__(args)
        self.durable=args.durable

    def verify(self,db,step):
        statement="""SELECT a.actual,a.outcome FROM stream_attempts a
          JOIN stream_submissions s ON s.step=a.step
          WHERE a.step=? AND a.id>s.attempt AND a.kind='probe' AND a.status='done'
          AND a.id<(SELECT id FROM stream_attempts
                   WHERE step=a.step AND kind='verify' AND status='reserved')"""
        if self.durable:
            statement+=" AND EXISTS (SELECT 1 FROM stream_paid_feedback p WHERE p.step=a.step AND p.attempt=a.id)"
        rows=db.execute(statement,(step,)).fetchall()
        paid=[row for row in rows
              if row["actual"] and loads(row["actual"])=={"purchases":1}
              and loads(row["outcome"]).get("purchase")==step]
        if len(paid)!=1:
            raise ValueError("feedback requires an earlier paid purchase")
        return super().verify(db,step)


@contextmanager
def assessor(cohort,objects,database, *, durable=False):
    argv=[executable,"-B","-m",MODULE,"evaluator","--private",str(cohort/"evaluator.json"),
          "--digest",objects["evaluator"],"--database",str(database),
          "--public",str(cohort/"public.json"),"--public-digest",objects["public"]]
    if durable:
        argv.append("--durable")
    with Popen(argv,stdin=PIPE,stdout=PIPE,text=True) as child:
        def release(attempt):
            child.stdin.write(dumps({"operation":"verify","attempt":attempt})+"\n")
            child.stdin.flush()
            raw=child.stdout.readline()
            if not raw:
                raise RuntimeError("paid evaluator exited")
            result=loads(raw)
            if "error" in result:
                raise ValueError(result["error"])
            return result["result"]
        try:
            yield release
        finally:
            child.stdin.close()


def evaluator(args):
    trusted=PaidEvaluator(args)
    for raw in stdin:
        try:
            result={"result":trusted.evaluate(loads(raw))}
        except (KeyError,ValueError,TypeError,SQLiteError) as exc:
            result={"error":str(exc)}
        print(dumps(result),flush=True)


def payload(folder,head):
    state=folder/"state"
    commit=loads(lookup_object(state,head))
    return commit,{name:lookup_object(state,digest) for name,digest in commit["objects"].items()}


def release_due(ledger,process,verify,pending,clock,items,scopes,events,retrieval):
    while pending and pending[0]+1+DELAY<=clock:
        i=pending.popleft()
        grade=ledger.begin("verify",{"receipt_calls":1},step=i)
        answer=verify(grade)
        row=items[i]
        ident=row["task"]["task_id"]
        packet=loads(answer["verified_target"])
        assert packet["id"]==ident
        ledger.release(grade,ident,{"receipt_calls":1},**answer)
        change=None
        if retrieval is not None:
            retrieval.receive(row,packet)
        else:
            exp=ledger.experience(i)
            attempt=ledger.begin("learn",{"updates":1,"transition_rows":16},step=i)
            process.observe(exp)
            result=process.learn(exp.episode_id,lambda _:{"fixed_schedule":1.0},max_drop=0)
            assert result["accepted"] and result["metrics"]["source"]==ident
            change=result["metrics"]
            ledger.finish(attempt,{"updates":1,"transition_rows":change["transition_rows"]},{"metrics":change})
        record={"step":i,"clock":clock,"scope":row["scope"],"head":process.commit,"metrics":change}
        events.append(record)
        scopes[row["scope"]].append({"clock":clock,"head":process.commit,"settled":len(events)})


def live_worker(args,folder,seed,mode,index,private):
    backend,log=worker_start(args,folder,seed,mode,index,private,module=MODULE)
    assert backend.pid==backend.worker_pid and backend.pid!=getpid()
    return backend,log


def cold_evidence(worker_id,log,private):
    assert not Path(f"/proc/{worker_id}").exists()
    text=log.read_text()
    assert text.count("DENIED ")==len(private) and f"CPU READY {worker_id}" in text
    return {"pid":worker_id,"log":file_hash(log),"denied":len(private)}


def session(args,method,entry,mode):
    root,seed=args.output,entry["seed"]
    cohort=root/"cohorts"/str(seed)
    assert file_hash(cohort/"public.json")==entry["objects"]["public"]
    items=read(cohort/"public.json")["stream"]
    cycle_count=method["cycles"]
    assert len(items)==cycle_count*5
    folder=root/"runs"/str(seed)/mode
    folder.mkdir(parents=True)
    store=ProcessStore(folder/"state")
    private=[cohort/f"{name}.json" for name in SHEETS if name!="public"]+[store.root/"metadata.sqlite"]
    origin = entry.get("origin")
    private.extend(source_checks(cohort, entry))
    model_seed = origin["seed"] if origin else seed
    read_limit = RETRIEVAL_READS if origin else 32
    goals={"registration":file_hash(root/"registration.json"),"policy":mode}
    if origin:
        origin_file, location = origin_location(mode)
        head = origin
        for field in location:
            head = head[field]
        goals["numeric_origin"] = head
    identity=f"paid-{seed}-{mode}"
    anchors=defaultdict(list)
    purchased,events,forecasts,segments=[],[],[],[]
    pending=deque()
    counts=defaultdict(int)
    retrieval = (origin_retrieval(cohort, entry) or ReleasedRetrieval()) if mode in RETRIEVAL_MODES else None
    for block,(start,stop) in enumerate(((0,len(items)//2),(len(items)//2,len(items))),1):
        start_time=monotonic()
        backend,log=live_worker(args,folder,model_seed,mode,block,private)
        with backend:
            if block==1:
                if origin and origin_file != ORIGIN_INITIAL:
                    carry(backend, cohort / origin_file)
                process=ModelProcess.spawn(store,backend,identity,goals)
                put(folder/"initial.json",{"head":process.commit,"snapshot":learned_digest(backend)})
            else:
                process=ModelProcess.resume(store,identity,backend)
                prev=segments[-1]
                assert process.commit==prev["head"] and learned_digest(backend)==prev["snapshot"]
            with open_stream(store,identity,[r["task"]["task_id"] for r in items],DELAY,
                             budgets(cycle_count,mode,transferred=bool(origin)),goals) as ledger:
                assert ledger.snapshot()["cursor"]==start
                if block==2:
                    assert probe(ledger,process,items[0])==prev["witness"]
                with assessor(cohort,entry["objects"],store.root/"metadata.sqlite",durable=True) as grade:
                    for i in range(start,stop):
                        release_due(ledger,process,grade,pending,i,items,anchors,events,retrieval)
                        phase,offset=divmod(i,SCOPE_LENGTH)
                        if offset==0:
                            assert not anchors[phase]
                            anchors[phase].append({"head":process.commit,"clock":i,"settled":len(events)})
                        row=items[i]
                        attempt=ledger.begin("predict",{"predict":1,"retrieval_reads":read_limit if retrieval else 0},step=i)
                        answer=process.infer(encode(row))
                        if retrieval is not None:
                            answer["rag"]=retrieval.infer(row,answer["digit"])
                        submission = answer["rag"] if origin and retrieval else answer
                        action=LABELS[best(submission["code"])]
                        usage={"predict":1,"retrieval_reads":answer["rag"]["reads"] if retrieval else 0}
                        ledger.submit(attempt,encode(row),action,usage)
                        visible = purchase_view(mode, row, answer, retrieval)
                        selected=acquire(mode,i,row["scope"],counts[phase],purchased,visible)
                        if selected:
                            ledger.purchase_feedback(i)
                            counts[phase]+=1
                            pending.append(i)
                            purchased.append(i)
                        forecasts.append({"index":i,"head":process.commit,"answer":answer,"bought":selected})
                    if stop==len(items):
                        ledger.drain_clock()
                    clock=stop+(DELAY if stop==len(items) else 0)
                    release_due(ledger,process,grade,pending,clock,items,anchors,events,retrieval)
                    assert not pending and not ledger.pending_paid_feedback()
                witness=probe(ledger,process,items[0]) if block==1 else None
                digest=learned_digest(backend)
                worker_id=backend.pid
                process.hibernate()
                measure=ledger.snapshot()["measured"]
                if stop==len(items):
                    put(folder/"ledger.json",ledger.records())
            info={"end":stop,"head":process.commit,"snapshot":digest,"witness":witness,
                  "spent":measure,**cold_evidence(worker_id,log,private),
                  "seconds":round(monotonic()-start_time,4)}
            put(folder/f"segment-{block}.json",info)
            segments.append(info)
        print("PAID SEGMENT",seed,mode,stop,len(purchased),flush=True)
    assert len(purchased)==len(events) and len(segments)==2
    put(folder/"trace.json",{"first":forecasts,"phases":anchors,"releases":events,"segments":segments,
                            "purchased":purchased,"scope_cost":dict(counts)})
    put(folder/"training-seal.json",{name:file_hash(folder/name) for name in ("initial.json","ledger.json","trace.json")})


def run_audit(args,entry,mode):
    root,seed=args.output,entry["seed"]
    folder=root/"runs"/str(seed)/mode
    cohort=root/"cohorts"/str(seed)
    seal=read(folder/"training-seal.json")
    assert all(file_hash(folder/name)==expected for name,expected in seal.items())
    trace, ledger = (read(folder/name) for name in ("trace.json","ledger.json"))
    for name in ("panel-public","audit-public"):
        assert file_hash(cohort/f"{name}.json")==entry["objects"][name]
    panel=read(cohort/"panel-public.json")["panels"]
    audit=read(cohort/"audit-public.json")["audit"]
    stream=read(cohort/"public.json")["stream"]
    private=[cohort/f"{name}.json" for name in SHEETS if name!="public"]+[folder/"state"/"metadata.sqlite"]
    private.extend(source_checks(cohort,entry))
    model_seed = entry.get("origin", {}).get("seed", seed)
    backend,log=live_worker(args,folder,model_seed,mode,3,private)
    retrieval = (origin_retrieval(cohort, entry) or ReleasedRetrieval()) if mode in RETRIEVAL_MODES else None
    def score(head,rows,settled):
        start,snapshot=payload(folder,head)
        assert start["base"]==backend.base_ref.to_dict()
        backend.restore(snapshot)
        predictions=backend.infer(encode({"batch":rows}))
        if retrieval is not None:
            while retrieval.next<settled:
                i=trace["releases"][retrieval.next]["step"]
                target=loads(ledger["submissions"][i]["receipt"]["verified_target"])
                retrieval.receive(stream[i],target)
            assert retrieval.next==settled
            for row,answer in zip(rows,predictions,strict=True):
                answer["rag"]=retrieval.infer(row,answer["digit"])
        return predictions
    with backend:
        scored=[]
        for scope,rows in enumerate(panel):
            prefixes=trace["phases"][str(scope)]
            scored.append([score(t["head"],rows,t["settled"]) for t in prefixes])
        # Retention is scored using native params alone at both checkpoints.
        # Retrieval controls are separately captured at the final already-paid state.
        final=score(trace["segments"][-1]["head"],audit,len(trace["releases"]))
        select=[row for row in audit if row["scope"]<len(panel)//2]
        retrieval=None
        middle=score(trace["segments"][0]["head"],select,0)
        worker_id=backend.pid
    put(folder/"sealed-predictions.json",{"registration":file_hash(root/"registration.json"),
        "train_seal":file_hash(folder/"training-seal.json"),"prefix":scored,"terminal":final,"retention_before":middle,
        "worker":cold_evidence(worker_id,log,private)})
    print("PAID AUDIT SEALED",seed,mode,sum(map(len,scored)),flush=True)


def checked(args):
    method,record=(read(args.output/name) for name in ("method.json","registration.json"))
    assert method["files"]==hashes() and record["method"]==file_hash(args.output/"method.json")
    return method,record


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","run","audit","worker","evaluator"))
    for name in ("output","pilot","source","launcher","database","public"):
        cli.add_argument("--"+name,type=Path)
    for name in ("prior-study","site","library","private"):
        cli.add_argument("--"+name,type=Path,action="append",default=[])
    cli.add_argument("--digest")
    cli.add_argument("--public-digest")
    cli.add_argument("--engineering",action="store_true")
    cli.add_argument("--durable",action="store_true")
    cli.add_argument("--seed",type=int)
    cli.add_argument("--arm",choices=tuple(dict.fromkeys((*POLICIES,*INHERITED_POLICIES,*CROSSED_TRANSFER_POLICIES,*RETRIEVAL_MODES))))
    args=cli.parse_args()
    if args.mode=="worker":
        worker(args)
    elif args.mode=="evaluator":
        evaluator(args)
    elif args.mode=="register":
        register(args)
    else:
        method,index=checked(args)
        for entry in index["cohorts"]:
            for mode in method["policy"]:
                if args.seed in (None,entry["seed"]) and args.arm in (None,mode):
                    if args.mode=="run":
                        session(args,method,entry,mode)
                    else:
                        run_audit(args,entry,mode)
