"""Run a prospective paid-feedback study of persistent numerical rules."""

from argparse import ArgumentParser
from collections import Counter, deque
from json import loads
from os import getpid
from pathlib import Path
from sys import stderr

from model_process import ModelProcess, ProcessStore
from model_process.isolated_backend import serve_backend
from mpbench.h1_workload import LABELS
from mpbench.stream_ledger import open_stream
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_paid_binding import PaidCell, acquire
from scripts.model_process_private_transfer import LOCAL_DONOR_LOCAL_FIXED, RETRIEVAL_READS, StepRetrieval
from scripts.model_process_rule_cell import RuleCell
from scripts.replay_model_process_paid_evidence import cohort, pick
from scripts.run_model_process_numeric_cell import encode, learned_digest, worker_start
from scripts.run_model_process_numeric_paid_tape import measures
from scripts.run_model_process_paid_binding import SHEETS, assessor, cold_evidence, geometry
from scripts.run_model_process_paid_lora import checked
from scripts.verify_model_process_cycle_study import read


MODULE = "scripts.run_model_process_rule_study"
ARMS = ("independent-fixed", "bilinear-fixed", "independent-active", "bilinear-active",
        "retrieval-fixed", "retrieval-active", "frozen-fixed", "local-gradient-fixed")
COHORTS = 3
CAP = 5


def purchase_policy(arm):
    return "posterior-active5" if arm.endswith("-active") else "posterior-fixed5"


def trainable(arm):
    return not arm.startswith(("retrieval-", "frozen-"))


def worker(args):
    import torch

    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("DENIED", path.name, file=stderr, flush=True)
        else:
            raise AssertionError(f"worker accessed {path.name}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prefix = args.arm.split("-", 1)[0]
    if prefix == "local":
        backend = PaidCell(args.seed, LOCAL_DONOR_LOCAL_FIXED)
    else:
        backend = RuleCell("frozen" if prefix == "retrieval" else prefix)
    print("CPU READY", getpid(), file=stderr, flush=True)
    serve_backend(backend)


def validated_candidate(backend):
    return {"consistent": float(backend.infer('{"candidate_status":true}')["consistent"])}


def batch(process, ledger, rows):
    operation = ledger.begin("probe", {"audit_probes": len(rows)})
    predictions = process.infer(encode({"batch": rows}))
    assert len(predictions) == len(rows)
    ledger.finish(operation, {"audit_probes": len(predictions)}, {"rows": len(predictions)})
    return predictions


def readout(process, ledger, rows, retrieval):
    predictions = batch(process, ledger, rows)
    if retrieval is not None:
        predictions = [retrieval.infer(row, forecast["digit"])
                       for row, forecast in zip(rows, predictions, strict=True)]
    if retrieval is not None and rows:
        attempt = ledger.begin("probe", {"retrieval_audit_reads": RETRIEVAL_READS * len(rows)})
        ledger.finish(attempt, {"retrieval_audit_reads": sum(x["reads"] for x in predictions)}, {})
    return predictions


def publish(process, ledger, step, arm):
    exp = ledger.experience(step)
    attempt = ledger.begin("learn", {"updates": 1, "transition_rows": 16}, step=step)
    process.observe(exp)
    evaluate = validated_candidate if arm.startswith(("bilinear-", "independent-")) else lambda _: {"fixed": 1.0}
    result = process.learn(exp.episode_id, evaluate, max_drop=0)
    metrics = result["metrics"]
    ledger.finish(attempt, {"updates": 1, "transition_rows": metrics["transition_rows"]},
                  {"metrics": metrics, "accepted": result["accepted"]})
    return {"metrics": metrics, "accepted": result["accepted"]}


def run_history(args, method, entry, arm):
    seed = entry["seed"]
    directory = args.dataset / "cohorts" / str(seed)
    objects = entry["objects"]
    items = checked(directory / "public.json", objects["public"])["stream"]
    panels = checked(directory / "panel-public.json", objects["panel-public"])["panels"]
    held = checked(directory / "audit-public.json", objects["audit-public"])["audit"]
    halfway = len(items) // 2
    old = [row for row in held if row["scope"] < len(panels) // 2]
    home = args.output / "runs" / str(seed) / arm
    home.mkdir(parents=True)
    store = ProcessStore(home / "state")
    forbidden = [directory / (name + ".json") for name in SHEETS if name != "public"]
    forbidden += [args.dataset / "generation-private.json", store.root / "metadata.sqlite"]
    receipts = len(panels) * CAP
    audit = sum(map(len, panels)) * (1 + CAP) + len(held) + len(old) + 2
    budget = {"first": len(items), "purchases": receipts, "receipt_calls": receipts, "updates": receipts,
              "transition_rows": receipts * 16, "audit_probes": audit,
              "retrieval_reads": RETRIEVAL_READS * len(items),
              "retrieval_audit_reads": RETRIEVAL_READS * audit}
    identity = {"registration": file_hash(args.output / "registration.json"), "arm": arm}
    actor = f"rule-{seed}-{arm}"
    ledger_args = (store, actor, [row["task"]["task_id"] for row in items], method["delay"], budget, identity)
    retrieval = StepRetrieval([]) if arm.startswith("retrieval-") else None
    outputs, events, segments, bought = [], [], [], []
    prefixes = [[] for _ in panels]
    pending, purchased = deque(), Counter()

    def settle(ledger, process, grade, clock):
        while pending and pending[0] + 1 + method["delay"] <= clock:
            step = pending.popleft()
            row = items[step]
            scope = row["scope"]
            attempt = ledger.begin("verify", {"receipt_calls": 1}, step=step)
            response = grade(attempt)
            packet = loads(response["verified_target"])
            assert (packet["id"], packet["scope"]) == (row["task"]["task_id"], scope)
            ledger.release(attempt, packet["id"], {"receipt_calls": 1}, **response)
            if retrieval is not None:
                retrieval.receive(row, packet)
            update = publish(process, ledger, step, arm) if trainable(arm) else None
            events.append({"clock": step + 1 + method["delay"], "step": step,
                           "head": process.commit, "update": update})
            prefixes[scope].append(readout(process, ledger, panels[scope], retrieval))

    for number, (start, stop) in enumerate(((0, halfway), (halfway, len(items))), 1):
        backend, log = worker_start(args, home, seed, arm, number, forbidden, module=MODULE)
        with backend:
            if not start:
                process = ModelProcess.spawn(store, backend, actor, identity)
            else:
                process = ModelProcess.resume(store, actor, backend)
                before = segments[-1]
                assert process.commit == before["head"] and learned_digest(backend) == before["snapshot"]
            with open_stream(*ledger_args) as ledger:
                assert ledger.snapshot()["cursor"] == start
                if start:
                    assert readout(process, ledger, items[:1], retrieval) == witness
                with assessor(directory, objects, store.root / "metadata.sqlite", durable=True) as grade:
                    for step in range(start, stop):
                        settle(ledger, process, grade, step)
                        row = items[step]
                        phase, offset = divmod(step, method["scope_length"])
                        if not offset:
                            assert not prefixes[phase]
                            prefixes[phase].append(readout(process, ledger, panels[phase], retrieval))
                        attempt = ledger.begin("predict", {"first": 1, "retrieval_reads": RETRIEVAL_READS}, step=step)
                        answer = process.infer(encode(row))
                        view = answer
                        if retrieval is not None:
                            answer = retrieval.infer(row, answer["digit"])
                            view = {**answer, "binding": retrieval.binding(row["scope"])}
                        ledger.submit(attempt, encode(row), LABELS[pick(answer["code"])],
                                      {"first": 1, "retrieval_reads": answer.get("reads", 0)})
                        outputs.append(answer)
                        if acquire(purchase_policy(arm), step, row["scope"], purchased[phase], bought, view):
                            ledger.purchase_feedback(step)
                            purchased[phase] += 1
                            pending.append(step)
                            bought.append(step)
                    if stop == len(items):
                        ledger.drain_clock()
                    settle(ledger, process, grade, stop + (method["delay"] if start else 0))
                    assert not pending and not ledger.pending_paid_feedback()
                if not start:
                    previous = readout(process, ledger, old, retrieval)
                    witness = readout(process, ledger, items[:1], retrieval)
                else:
                    terminal = readout(process, ledger, held, retrieval)
                    put(home / "ledger.json", ledger.records())
                state = learned_digest(backend)
                pid = backend.pid
                process.hibernate()
                spent = ledger.snapshot()["measured"]
            segments.append({"stop": stop, "head": process.commit, "snapshot": state, "spent": spent,
                             **cold_evidence(pid, log, forbidden)})
        print("RULES", seed, arm, stop, len(bought), flush=True)
    assert segments[0]["pid"] != segments[1]["pid"]
    assert bought == [row["step"] for row in events]
    put(home / "predictions.json", {"stream": outputs, "prefix": prefixes, "old_before": previous,
                                    "terminal": terminal, "events": events, "purchases": bought})
    put(home / "sealed.json", {"ledger": file_hash(home / "ledger.json"), "predictions": file_hash(home / "predictions.json"),
                               "segments": segments})


def verify_public_uniqueness(dataset, registration):
    method = checked(dataset / "method.json", registration["method"])
    prior = set(checked(dataset / "origin-geometries.json", method["origin_exclusion"]))
    known = set()
    for entry in registration["cohorts"]:
        directory = dataset / "cohorts" / str(entry["seed"])
        for name, section in (("public", "stream"), ("audit-public", "audit"), ("panel-public", "panels")):
            rows = checked(directory / (name + ".json"), entry["objects"][name])[section]
            if section == "panels":
                assert len(rows) == method["scopes"] and all(len(g) == method["panel_n"] for g in rows)
                rows = (row for panel in rows for row in panel)
            for row in rows:
                normalized = geometry(row)
                assert normalized not in known and normalized not in prior
                known.add(normalized)
    assert len(known) == COHORTS * (method["cycles"] * 5 + 96 + method["scopes"] * method["panel_n"])
    return len(known)


def verify_run(home, arm, tasks, method):
    sealed = read(home / "sealed.json")
    raw = checked(home / "predictions.json", sealed["predictions"])
    ledger = checked(home / "ledger.json", sealed["ledger"])
    paid, total = [], Counter()
    for step, (item, forecast, submission) in enumerate(zip(tasks, raw["stream"], ledger["submissions"], strict=True)):
        assert (submission["step"], submission["task_id"], submission["observation"]) == (
            step, item["task"]["task_id"], encode(item))
        assert submission["action"] == LABELS[pick(forecast["code"])]
        assert submission["release_clock"] == step + 1 + method["delay"]
        if submission["receipt"] is not None:
            packet = loads(submission["receipt"]["verified_target"])
            assert packet["id"] == submission["task_id"] and packet["scope"] == item["scope"]
            assert submission["receipt"]["correct"] is (submission["action"] == LABELS[packet["label"]])
            paid.append(step)
    for attempt in ledger["attempts"]:
        assert attempt["status"] == "done"
        total.update(attempt["actual"])
    purchases = [a["outcome"]["purchase"] for a in ledger["attempts"] if "purchase" in (a["outcome"] or {})]
    assert paid == purchases == raw["purchases"] == [r["step"] for r in raw["events"]]
    assert [r["clock"] for r in raw["events"]] == [i + 1 + method["delay"] for i in paid]
    assert total["purchases"] == total["receipt_calls"] == len(paid)
    assert total["updates"] == (len(paid) if trainable(arm) else 0)
    assert total["first"] == len(tasks)
    for number, segment in enumerate(sealed["segments"], 1):
        assert file_hash(home / f"worker-{number}.log") == segment["log"]
    assert total == Counter(sealed["segments"][-1]["spent"])
    return raw, dict(sealed["segments"][-1]["spent"])


def score(args, method, registration):
    entries = registration["cohorts"]
    assert all((args.output / "runs" / str(x["seed"]) / arm / "sealed.json").is_file()
               for x in entries for arm in ARMS)
    independent = verify_public_uniqueness(args.dataset, registration)
    shapes, outcomes = set(), {}
    for entry in entries:
        seed = str(entry["seed"])
        public, truth, held, gold, panels = cohort(args.dataset / "cohorts" / seed, entry, shapes)
        results = {}
        reference = None
        for arm in ARMS:
            home = args.output / "runs" / seed / arm
            raw, spent = verify_run(home, arm, public, method)
            if arm.endswith("-fixed"):
                if reference is None:
                    reference = raw["purchases"]
                assert raw["purchases"] == reference == list(range(0, 500, 5))
            grade = measures(method, public, truth, held, gold, panels, raw)
            results[arm] = {"scores": grade, "spent": spent, "sealed": file_hash(home / "sealed.json")}
        outcomes[seed] = results
    put(args.output / "scores.json", {"registration": file_hash(args.output / "registration.json"),
                                     "fresh_geometry": independent, "histories": outcomes})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("worker", "register", "run", "score"))
    for label in ("output", "dataset", "launcher", "source", "design"):
        cli.add_argument("--" + label, type=Path)
    for label in ("site", "library", "private"):
        cli.add_argument("--" + label, type=Path, action="append", default=[])
    cli.add_argument("--seed", type=int)
    cli.add_argument("--arm", choices=ARMS)
    args = cli.parse_args()
    if args.phase == "worker":
        worker(args)
        return
    path = args.dataset / "registration.json"
    registration = read(path)
    method = checked(args.dataset / "method.json", registration["method"])
    assert file_hash(args.design) == method["study"]
    assert len(registration["cohorts"]) == COHORTS
    proof = {"dataset": file_hash(path), "design": method["study"], "arms": list(ARMS),
             "source": file_hash(Path(__file__)), "worker_boundary": file_hash(args.launcher)}
    record = args.output / "registration.json"
    if args.phase == "register":
        assert verify_public_uniqueness(args.dataset, registration) == 3228
        put(record, proof)
    else:
        assert read(record) == proof
        if args.phase == "score":
            score(args, method, registration)
        else:
            entries = [entry for entry in registration["cohorts"] if args.seed is None or entry["seed"] == args.seed]
            assert entries
            for entry in entries:
                for arm in (args.arm,) if args.arm else ARMS:
                    run_history(args, method, entry, arm)


if __name__ == "__main__":
    main()
