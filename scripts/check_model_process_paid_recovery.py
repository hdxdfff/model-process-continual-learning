"""Real isolated worker loss before a paid receipt and after a model commit."""

from argparse import ArgumentParser
from os import kill
from pathlib import Path
from signal import SIGKILL

from model_process import Conflict, ModelProcess, ProcessStore
from model_process.isolated_backend import BackendUnavailable
from mpbench.h1_workload import LABELS
from mpbench.stream_ledger import open_stream
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import DELAY
from scripts.run_model_process_numeric_cell import encode, learned_digest, worker_start
from scripts.run_model_process_paid_binding import MODULE, SHEETS, assessor, cold_evidence
from scripts.run_model_process_step_feedback import best
from scripts.verify_model_process_cycle_study import read


POLICY = "posterior-active5"
LIMIT = {"predict":4,"purchases":1,"receipt_calls":2,"updates":1,"transition_rows":16}


def first(ledger,process,tasks,i):
    row=tasks[i]
    attempt=ledger.begin("predict",{"predict":1},step=i)
    answer=process.infer(encode(row))
    ledger.submit(attempt,encode(row),LABELS[best(answer["code"])],{"predict":1})
    return answer


def worker_loss(backend,sample):
    assert backend.pid==backend.worker_pid
    kill(backend.pid,SIGKILL)
    try:
        backend.infer(encode(sample))
    except BackendUnavailable:
        return
    raise AssertionError("terminated worker still responds")


def check_case(args,entry,cohort,tasks,mode):
    folder=args.output/mode
    folder.mkdir()
    store=ProcessStore(folder/"state")
    seed=entry["seed"]
    ident="durable-"+mode
    goals={"paid_feedback":1,"study":file_hash(args.pilot/"registration.json")}
    ids=[row["task"]["task_id"] for row in tasks]
    private=[cohort/f"{name}.json" for name in SHEETS if name!="public"]+[store.root/"metadata.sqlite"]
    workers,forecasts=[],[]

    def start():
        number=len(workers)+1
        backend,log=worker_start(args,folder,seed,POLICY,number,private,module=MODULE)
        workers.append((backend.pid,log))
        return backend

    def stream():
        return open_stream(store,ident,ids,DELAY,LIMIT,goals)

    damaged=mode=="killed"
    with start() as backend:
        process=ModelProcess.spawn(store,backend,ident,goals)
        baseline=process.commit
        original=learned_digest(backend)
        with stream() as ledger:
            forecasts.append(first(ledger,process,tasks,0))
            purchase=ledger.purchase_feedback(0)
            forecasts.append(first(ledger,process,tasks,1))
            buy_before=ledger.pending_paid_feedback()
            assert buy_before==[{"step":0,"attempt":purchase,"release_clock":3}]
        if damaged:
            worker_loss(backend,tasks[2])
        else:
            process.hibernate()

    with start() as backend:
        process=ModelProcess.resume(store,ident,backend)
        assert learned_digest(backend)==original
        with stream() as ledger:
            assert ledger.pending_paid_feedback()==buy_before
            assert ledger.purchase_feedback(0)==purchase
            try:
                ledger.begin("verify",{"receipt_calls":1},step=0)
            except Conflict as exc:
                assert "not due" in str(exc)
            else:
                raise AssertionError("released a paid receipt too early")
            forecasts.append(first(ledger,process,tasks,2))
            with assessor(cohort,entry["objects"],store.root/"metadata.sqlite",durable=True) as grade:
                ticket=ledger.begin("verify",{"receipt_calls":1},step=0)
                response=grade(ticket)
                ledger.release(ticket,ids[0],{"receipt_calls":1},**response)
            assert not ledger.pending_paid_feedback()
            sample=ledger.experience(0)
            intent=ledger.begin("learn",{"updates":1,"transition_rows":16},step=0)
            process.observe(sample)
            result=process.learn(ids[0],lambda _:{"runtime":1.0},max_drop=0)
            assert result["accepted"]
            learned=process.commit
            trained=learned_digest(backend)
            if damaged:
                worker_loss(backend,tasks[3])
            else:
                actual={"updates":1,"transition_rows":result["metrics"]["transition_rows"]}
                ledger.finish(intent,actual,{"proof":"normal completion"})
        if not damaged:
            process.hibernate()

    with start() as backend:
        process=ModelProcess.resume(store,ident,backend)
        assert learned_digest(backend)==trained
        assert store.commit(process.commit)["state"]["accepted_updates"]==1
        with stream() as ledger:
            paid_after=ledger.purchase_feedback(0)
            assert paid_after==purchase and not ledger.pending_paid_feedback()
            settled=next(r for r in ledger.records()["attempts"] if r["id"]==intent)
            assert settled["status"]==("recovered" if damaged else "done")
            assert settled["outcome"]["learned_commit"]==learned
            try:
                ledger.begin("learn",{"updates":1,"transition_rows":16},step=0)
            except Conflict as exc:
                assert "consumed" in str(exc)
            else:
                raise AssertionError("committed learning was applied twice")
            forecasts.append(first(ledger,process,tasks,3))
            with assessor(cohort,entry["objects"],store.root/"metadata.sqlite",durable=True) as grade:
                unpaid=ledger.begin("verify",{"receipt_calls":1},step=1)
                try:
                    grade(unpaid)
                except ValueError as exc:
                    assert "earlier paid purchase" in str(exc)
                else:
                    raise AssertionError("unpaid feedback was disclosed")
                ledger.cancel(unpaid,"no paid authorization")
            assert ledger.experience(0).target==response["verified_target"]
            fork_id=process.fork(ident+"-fork")
            fork_expected=process.infer(encode(tasks[3]))
            process.rollback(baseline)
            assert learned_digest(backend)==original
            retained=ledger.snapshot()
            assert retained["cursor"]==4 and not ledger.pending_paid_feedback()
            assert retained["charged"]["purchases"]==retained["measured"]["purchases"]==1
            assert retained["charged"]["updates"]==1 and retained["measured"]["receipt_calls"]==1
            assert retained["measured"]["updates"]==int(not damaged)
            receipt_rows=ledger.records()["submissions"]
            assert sum(row["receipt"] is not None for row in receipt_rows)==1
        process.hibernate()

    with start() as backend:
        fork=ModelProcess.resume(store,fork_id,backend)
        assert learned_digest(backend)==trained
        assert fork.infer(encode(tasks[3]))==fork_expected
        fork.hibernate()
    return {"first":forecasts,"trained":trained,"rollback":original,"ledger":retained,
            "worker_losses":2 if damaged else 0,"operation":settled["status"],"unique_paid_attempt":purchase,
            "probe_after_fork":fork_expected,"past_receipt":response,
            "workers":[cold_evidence(pid,log,private) for pid,log in workers]}


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    for name in ("output","pilot","source","launcher"):
        cli.add_argument("--"+name,required=True,type=Path)
    for name in ("site","library"):
        cli.add_argument("--"+name,type=Path,action="append",default=[])
    args=cli.parse_args()
    entry,=read(args.pilot/"registration.json")["cohorts"]
    cohort=args.pilot/"cohorts"/str(entry["seed"])
    assert all(file_hash(cohort/f"{name}.json")==digest for name,digest in entry["objects"].items())
    tasks=read(cohort/"public.json")["stream"][:4]
    args.output.mkdir()
    normal=check_case(args,entry,cohort,tasks,"normal")
    killed=check_case(args,entry,cohort,tasks,"killed")
    for key in ("first","trained","rollback","probe_after_fork","past_receipt","unique_paid_attempt"):
        assert normal[key]==killed[key]
    put(args.output/"verification.json",{"verified":True,"engineering":True,"seed":entry["seed"],
        "input_registration":file_hash(args.pilot/"registration.json"),"normal":normal,"killed":killed})
    print("RECOVERY VERIFIED",file_hash(args.output/"verification.json"),flush=True)
