"""Exercise the real Qwen transaction at the publication and ledger boundary."""

from argparse import ArgumentParser
from pathlib import Path

from scripts.model_process_cycle_workload import TASKS, file_hash, put
from scripts.verify_model_process_cycle_study import read


def exercise(args):
    from os import getpid, kill
    from signal import SIGKILL

    import torch

    from model_process import Conflict, ModelProcess, ProcessStore
    from mpbench.h1_workload import Task
    from mpbench.stream_ledger import open_stream
    from scripts.model_process_cycle_backend import CycleBackend
    from scripts.model_process_cycle_workload import DELAY, seal_reads
    from scripts.run_model_process_candidate_gate import publish
    from scripts.run_model_process_cycle_study import budget, seals, submit
    from scripts.run_h1_development import assessor, deliver

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    root, source = args.root, args.fixture
    registered = read(source / "registration.json")
    entry, = registered["cohorts"]
    seed = entry["seed"]
    directory = source / "cohorts" / str(seed)
    proof = source / "calibration.json"
    coefficients = read(proof)["coefficients"]
    operation = args.phase
    initial = operation != "resume"
    if initial:
        root.mkdir()
    seal_reads(directory / f"{name}.json" for name in ("evaluator", "audit-public", "audit-private"))
    path = directory / "public.json"
    assert file_hash(path) == entry["objects"]["public"]
    tasks = [Task(**row) for row in read(path)["stream"][:2*TASKS]]
    store = ProcessStore(root / "state")
    backend = CycleBackend(args.model, seed, True)
    identity = "live-settlement-check"
    goals = {"test": "known publication, unsettled ledger"}
    process = (ModelProcess.spawn(store, backend, identity, goals=goals) if initial
               else ModelProcess.resume(store, identity, backend))
    stamp = {"fixture": file_hash(source / "registration.json"), "test": "after-publish"}
    parent = root / "after-publish.json"
    with open_stream(store, identity, [task.task_id for task in tasks], DELAY, budget(2), stamp) as ledger:
        with assessor(directory / "evaluator.json", store.root / "metadata.sqlite",
                      entry["objects"]["evaluator"]) as evaluator:
            if initial:
                predictions = [submit(process, ledger, tasks, evaluator, i, "control") for i in range(TASKS)]
                deliver(ledger, evaluator)
                settle = ledger.finish

                def publication_boundary(attempt, units, outcome):
                    assert outcome["result"]["accepted"] and outcome["result"]["commit"] == process.commit
                    assert ledger.records()["attempts"][-1]["status"] == "reserved"
                    assert store.experience(identity, tasks[1].task_id)[1] == process.commit
                    put(parent, {"pid": getpid(), "publication": process.commit, "snapshot": seals(backend),
                                 "attempt": attempt, "cost": units, "first": predictions, "settled": False})
                    if operation == "fault":
                        kill(getpid(), SIGKILL)
                    settle(attempt, units, outcome)

                ledger.finish = publication_boundary
                try:
                    publish(process, ledger, predictions, tasks, 0, "all", coefficients=coefficients)
                finally:
                    ledger.finish = settle
            witness = read(parent)
            record = ledger.records()["attempts"][-1]
            restored = ledger.snapshot()
            expected = "done" if operation == "control" else "recovered"
            assert record["status"] == expected and record["id"] == witness["attempt"]
            assert restored["cursor"] == TASKS and restored["clock"] == TASKS
            assert record["outcome"]["learned_commit"] == witness["publication"] == process.commit
            assert witness["snapshot"] == seals(backend) and process.state["accepted_updates"] == 1
            assert restored["charged"]["backward_sequences"] == 1
            assert restored["measured"]["backward_sequences"] == (1 if operation == "control" else 0)
            if operation == "resume":
                assert witness["pid"] != getpid() and record["actual"] is None
            try:
                ledger.begin("learn", witness["cost"], step=1)
            except Conflict as error:
                assert "already consumed" in str(error)
            else:
                raise AssertionError("duplicate update reservation")
            assert ledger.snapshot() == restored
            forecasts = [submit(process, ledger, tasks, evaluator, i, "control") for i in range(TASKS, 2*TASKS)]
            deliver(ledger, evaluator)
            completed = publish(process, ledger, forecasts, tasks, 1, "all", coefficients=coefficients)
            assert completed["result"]["accepted"]
            ledger.drain_clock()
            deliver(ledger, evaluator)
            after = ledger.snapshot()
            receipts = [row["receipt"] for row in ledger.records()["submissions"]]
            assert all(receipts) and process.state["accepted_updates"] == after["charged"]["backward_sequences"] == 2
            terminal = seals(backend)
        process.hibernate()
    put(root / "result.json", {"pid": getpid(), "pre": witness, "recovered": record, "duplicate_blocked": True,
                               "later_first_answers": forecasts, "receipts": receipts, "terminal": terminal,
                               "charged": after["charged"], "measured": after["measured"], "status": process.status})


def score(control, interrupted, output):
    nominal = read(control / "result.json")
    recovered = read(interrupted / "result.json")
    assert nominal["recovered"]["status"] == "done" and recovered["recovered"]["status"] == "recovered"
    for k in ("snapshot", "first", "cost"):
        assert nominal["pre"][k] == recovered["pre"][k]
    for k in ("later_first_answers", "receipts", "terminal", "charged", "duplicate_blocked", "status"):
        assert nominal[k] == recovered[k]
    assert recovered["pid"] != recovered["pre"]["pid"]
    assert recovered["recovered"]["outcome"]["learned_commit"] == recovered["pre"]["publication"]
    reservation = recovered["recovered"]["reserved"]
    difference = {k: nominal["measured"][k]-recovered["measured"][k]
                  for k in nominal["measured"] if nominal["measured"][k] != recovered["measured"][k]}
    assert difference == reservation and recovered["recovered"]["actual"] is None
    put(output, {"control": file_hash(control / "result.json"), "recovered": file_hash(interrupted / "result.json"),
                 "dispatched_update_transaction": recovered["pre"]["publication"], "worker_terminated": recovered["pre"]["pid"],
                 "worker_restored": recovered["pid"], "matched_later_first_answers": len(nominal["later_first_answers"]),
                 "matched_receipts": len(nominal["receipts"]), "identical_terminal": recovered["terminal"],
                 "reserved_and_unsettled": reservation, "charged_train_paths": recovered["charged"]["backward_sequences"],
                 "retry_refused": recovered["duplicate_blocked"], "terminal_status": recovered["status"]})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("control", "fault", "resume", "score"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--interrupted", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.phase == "score":
        score(args.control, args.interrupted, args.output)
    else:
        exercise(args)
