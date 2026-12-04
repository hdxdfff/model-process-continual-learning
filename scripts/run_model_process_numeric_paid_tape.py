"""Test numerical weight learning on authentic, fixed paid-feedback tapes."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from json import loads
from pathlib import Path

from model_process import ModelProcess, ProcessStore
from model_process.store import canonical
from mpbench.h1_workload import LABELS
from mpbench.stream_ledger import open_stream
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_private_transfer import carry, origin_retrieval, source_checks
from scripts.model_process_protocol_factor import compose, mapping
from scripts.replay_model_process_paid_evidence import SHEETS, attainment, cohort, pick
from scripts.run_model_process_numeric_cell import learned_digest, train, worker_start
from scripts.run_model_process_paid_lora import PACKED_ARMS, TRAIN_SEALS, checked, run_folder
from scripts.verify_model_process_cycle_study import read


@dataclass(frozen=True)
class Arm:
    worker: str
    inherit: bool = False
    update: bool = True


ARMS = {
    "cold-steps": Arm("shared-trace"),
    "cold-terminal": Arm("shared-terminal"),
    "inherited-steps": Arm("shared-trace", inherit=True),
    "inherited-terminal": Arm("shared-terminal", inherit=True),
    "inherited-frozen": Arm("frozen", inherit=True, update=False),
}
PROOF = "numeric-paid-tape-v1"
PAID_ARM = PACKED_ARMS[1]
MAIN_VIEWS = ("stream", "transfer", "retention", "old_before", "old_after")


def admitted(dataset, study):
    reference = read(study / "registration.json")
    method = checked(study / "method.json", reference["method"])
    proof = read(study / "verification.json")
    assert method["dataset"] == file_hash(dataset / "registration.json")
    assert proof["verified"] and proof["registration"] == file_hash(study / "registration.json")
    dataset_registration = read(dataset / "registration.json")
    assert reference["cohorts"] == dataset_registration["cohorts"]
    dataset_method = checked(dataset / "method.json", dataset_registration["method"])
    assert type(dataset_method["scopes"]) is int and dataset_method["scopes"] > 1
    method["scopes"] = dataset_method["scopes"]
    assert (method["cycles"], method["delay"], method["pass_count"], method["panel_n"]) == (100, 2, 18, 24)
    return method, reference["cohorts"]


def tape_for(study, method, seed, items):
    folder = run_folder(study, seed, PAID_ARM)
    seal = read(folder / "training-seal.json")
    for name in TRAIN_SEALS:
        assert file_hash(folder / name) == seal[name]
    trace, ledger = (checked(folder / name, seal[name]) for name in ("training.json", "ledger.json"))
    tape = {}
    for step, (row, submission) in enumerate(zip(items, ledger["submissions"], strict=True)):
        task_id = row["task"]["task_id"]
        clock = step + 1 + method["delay"]
        assert (submission["step"], submission["task_id"], submission["release_clock"]) == (step, task_id, clock)
        original = submission["receipt"]
        if original is not None:
            packet = loads(original["verified_target"])
            assert packet["id"] == task_id and packet["scope"] == row["scope"]
            assert original["correct"] is (submission["action"] == LABELS[packet["label"]])
            tape[step] = original["verified_target"]
    bought = [a["outcome"]["purchase"] for a in ledger["attempts"] if "purchase" in (a["outcome"] or {})]
    assert bought == list(tape) == trace["paid"] == [row["step"] for row in trace["released"]]
    assert [row["clock"] for row in trace["released"]] == [step + 1 + method["delay"] for step in tape]
    assert len(tape) == method["cycles"]
    return tape, file_hash(folder / "training-seal.json")


def predicted(process, row, observations):
    answer = process.infer(canonical(row).decode())
    digit = answer["digit"]
    return {"digit": digit, "native_code": answer["code"],
            "code": compose(digit, mapping(observations[row["scope"]]))}


def scene(ledger, process, rows, observations, retrieval):
    attempt = ledger.begin("probe", {"audit_probes": len(rows)})
    forecasts = []
    for row in rows:
        answer = predicted(process, row, observations)
        if retrieval is not None:
            answer["rag"] = retrieval.infer(row, (0.25, 0.25, 0.25, 0.25))
        forecasts.append(answer)
    ledger.finish(attempt, {"audit_probes": len(rows)}, {"outputs": len(forecasts)})
    return forecasts


def run_one(args, method, entry, arm_name):
    seed = entry["seed"]
    arm = ARMS[arm_name]
    directory = args.dataset / "cohorts" / str(seed)
    path = args.output / "runs" / str(seed) / arm_name
    path.mkdir(parents=True)
    tasks = checked(directory / "public.json", entry["objects"]["public"])["stream"]
    held = checked(directory / "audit-public.json", entry["objects"]["audit-public"])["audit"]
    panels = checked(directory / "panel-public.json", entry["objects"]["panel-public"])["panels"]
    tape, original_seal = tape_for(args.study, method, seed, tasks)
    source_checks(directory, entry)
    retrieval = origin_retrieval(directory, entry) if arm_name == "inherited-frozen" else None
    store = ProcessStore(path / "state")
    protected = [
        *(directory / (name + ".json") for name in SHEETS),
        directory / "origin-support.json", store.root / "metadata.sqlite",
        run_folder(args.study, seed, PAID_ARM) / "ledger.json",
    ]
    observations = [{} for _ in panels]
    scope_length = method["scope_length"]
    delay = method["delay"]
    midpoint = len(tasks) // 2
    old = [row for row in held if row["scope"] < len(panels) // 2]
    probe_count = sum(map(len, panels)) + sum(len(panels[tasks[step]["scope"]]) for step in tape)
    budget = {"first": len(tasks), "purchases": len(tape), "receipt_calls": len(tape),
              "updates": len(tape), "transition_rows": 16 * len(tape),
              "audit_probes": probe_count + len(old) + len(held) + 2}
    identity = {"registration": file_hash(args.output / "registration.json"), "arm": arm_name}
    actor = f"paid-numeric-{seed}-{arm_name}"
    ledger_args = (store, actor, [row["task"]["task_id"] for row in tasks], delay, budget, identity)
    first, prefixes, workers, events = [], [[] for _ in panels], [], []
    old_before = terminal = None

    def advance(ledger, process, clock):
        step = clock - 1 - delay
        if step not in tape:
            return
        row = tasks[step]
        packet = loads(tape[step])
        attempt = ledger.begin("verify", {"receipt_calls": 1}, step=step)
        correct = LABELS[pick(first[step]["code"])] == LABELS[packet["label"]]
        ledger.release(attempt, row["task"]["task_id"], {"receipt_calls": 1},
                       correct=correct, verified_target=tape[step])
        if retrieval is not None:
            retrieval.receive(row, packet)
        scope = row["scope"]
        assert observations[scope].setdefault(packet["digit"], packet["label"]) == packet["label"]
        metrics = train(ledger, process, step) if arm.update else None
        events.append({"clock": clock, "step": step, "head": process.commit, "metrics": metrics})
        prefixes[scope].append(scene(ledger, process, panels[scope], observations, retrieval))

    for number, (start, stop) in enumerate(((0, midpoint), (midpoint, len(tasks))), 1):
        backend, log = worker_start(args, path, seed, arm.worker, number, protected)
        with backend:
            if start == 0:
                if arm.inherit:
                    carry(backend, directory / "origin-local.safetensors")
                process = ModelProcess.spawn(store, backend, actor, identity)
            else:
                process = ModelProcess.resume(store, actor, backend)
                prior = workers[-1]
                assert process.commit == prior["head"] and learned_digest(backend) == prior["private_objects"]
            with open_stream(*ledger_args) as ledger:
                assert ledger.snapshot()["cursor"] == start
                if start:
                    assert scene(ledger, process, tasks[:1], observations, retrieval) == witness
                for step in range(start, stop):
                    advance(ledger, process, step)
                    row = tasks[step]
                    scope = row["scope"]
                    if step % scope_length == 0:
                        assert not prefixes[scope]
                        prefixes[scope].append(scene(ledger, process, panels[scope], observations, retrieval))
                    attempt = ledger.begin("predict", {"first": 1}, step=step)
                    answer = predicted(process, row, observations)
                    if retrieval is not None:
                        answer["rag"] = retrieval.infer(row, (0.25, 0.25, 0.25, 0.25))
                    first.append(answer)
                    ledger.submit(attempt, canonical(row).decode(), LABELS[pick(answer["code"])], {"first": 1})
                    if step in tape:
                        ledger.purchase_feedback(step)
                if not start:
                    old_before = scene(ledger, process, old, observations, retrieval)
                    witness = scene(ledger, process, tasks[:1], observations, retrieval)
                else:
                    ledger.drain_clock()
                    for clock in range(stop, stop + delay + 1):
                        advance(ledger, process, clock)
                    terminal = scene(ledger, process, held, observations, retrieval)
                    put(path / "ledger.json", ledger.records())
                resources = ledger.snapshot()["measured"]
                pid = backend.pid
                state = learned_digest(backend)
                process.hibernate()
            assert not Path(f"/proc/{pid}").exists()
        log_text = log.read_text()
        assert log_text.count("DENIED ") == len(protected) and f"CPU READY {pid}" in log_text
        workers.append({"pid": pid, "head": process.commit, "private_objects": state, "log": file_hash(log),
                        "denied": len(protected), "stop": stop, "spent": resources})
        print("NUMERIC TAPE", seed, arm_name, stop, flush=True)
    assert workers[0]["pid"] != workers[1]["pid"]
    assert [event["step"] for event in events] == list(tape)
    assert all(len(rows) == 1 + sum(tasks[step]["scope"] == i for step in tape)
               for i, rows in enumerate(prefixes))
    assert resources["audit_probes"] == budget["audit_probes"]
    put(path / "predictions.json", {"stream": first, "prefix": prefixes, "old_before": old_before,
                                   "terminal": terminal, "events": events})
    put(path / "sealed.json", {"reference_training": original_seal, "workers": workers,
                              "outputs": file_hash(path / "predictions.json"),
                              "ledger": file_hash(path / "ledger.json")})


def grade(pairs):
    counts = Counter()
    for answer, target in pairs:
        counts["n"] += 1
        counts["digit"] += pick(answer["digit"]) == target["digit"]
        counts["code"] += LABELS[pick(answer["code"])] == target["label"]
    return dict(counts)


def verified_views(home, tape, seal, tasks, held, shots, arm_name):
    stored = read(home / "sealed.json")
    assert stored["reference_training"] == seal
    traces = checked(home / "predictions.json", stored["outputs"])
    ledger = checked(home / "ledger.json", stored["ledger"])
    spent = Counter()
    received = []
    for step, submission in enumerate(ledger["submissions"]):
        answer = traces["stream"][step]
        assert submission["step"] == step and submission["observation"] == canonical(tasks[step]).decode()
        assert submission["action"] == LABELS[pick(answer["code"])]
        if submission["receipt"] is not None:
            packet = submission["receipt"]["verified_target"]
            assert packet == tape[step]
            assert submission["receipt"]["correct"] is (submission["action"] == LABELS[loads(packet)["label"]])
            received.append(step)
    for attempt in ledger["attempts"]:
        assert attempt["status"] == "done"
        spent.update(attempt["actual"])
    events = traces["events"]
    assert received == list(tape) == [row["step"] for row in events]
    assert [row["clock"] for row in events] == [i + 3 for i in tape]
    assert len(traces["stream"]) == spent["first"] == len(tasks)
    assert len(events) == spent["purchases"] == spent["receipt_calls"] == len(tape)
    assert spent["updates"] == (len(tape) if ARMS[arm_name].update else 0)
    assert spent["audit_probes"] == sum(len(p) for scope in traces["prefix"] for p in scope) + len(shots) + len(held) + 2
    for number, worker in enumerate(stored["workers"], 1):
        assert file_hash(home / f"worker-{number}.log") == worker["log"]
    reported = stored["workers"][-1]["spent"]
    assert spent.keys() <= reported.keys()
    assert Counter(reported) == spent
    return traces, reported


def measures(method, public, stream_truth, held, held_truth, panel_truth, traces, *, rag=False):
    keys = {view: [] for view in MAIN_VIEWS}
    transform = (lambda result: result["rag"]) if rag else (lambda result: result)
    for row, guess, truth in zip(public, traces["stream"], stream_truth, strict=True):
        assert row["task"]["task_id"] == truth["task_id"]
        keys["stream"].append((transform(guess), truth))
    for row, guess, target in zip(held, traces["terminal"], held_truth, strict=True):
        pairs = transform(guess), target
        keys[target["lane"]].append(pairs)
        if row["scope"] < method["scopes"] // 2:
            keys["old_after"].append(pairs)
    old_truth = [row for row in held_truth if row["scope"] < method["scopes"] // 2]
    keys["old_before"] = [(transform(answer), actual)
                          for answer, actual in zip(traces["old_before"], old_truth, strict=True)]
    report = {key: grade(pairs) for key, pairs in keys.items()}
    for lane in ("transfer", "retention"):
        assert report[lane]["n"] > 0
    details = []
    for scope, (prefix, truth) in enumerate(zip(traces["prefix"], panel_truth, strict=True)):
        normalized = [[transform(answer) for answer in rows] for rows in prefix]
        table = attainment(method, scope, normalized, truth)
        table["digit_correct"] = [grade(zip(rows, truth, strict=True))["digit"] for rows in normalized]
        details.append(table)
    report["protocols"] = {"count": len(details), "attained": sum(v["hit"] for v in details),
                           "terminal": sum(v["terminal_hit"] for v in details),
                           "perfect_binding_attained": sum(max(v["digit_correct"]) >= method["pass_count"] for v in details),
                           "details": details}
    return report


def score(args, method, entries):
    prior_shapes, histories = set(), {}
    for entry in entries:
        seed = entry["seed"]
        directory = args.dataset / "cohorts" / str(seed)
        tasks, stream, held, gold, panels = cohort(directory, entry, prior_shapes)
        shots = [row for row in held if row["scope"] < method["scopes"] // 2]
        tape, seal = tape_for(args.study, method, seed, tasks)
        group = {}
        for arm in ARMS:
            home = args.output / "runs" / str(seed) / arm
            raw, spent = verified_views(home, tape, seal, tasks, held, shots, arm)
            group[arm] = {"scores": measures(method, tasks, stream, held, gold, panels, raw), "spent": spent}
            if arm == "inherited-frozen":
                forecasts = [*raw["stream"], *raw["old_before"], *raw["terminal"]]
                for scope in raw["prefix"]:
                    for prefix in scope:
                        forecasts.extend(prefix)
                group["step-retrieval"] = {
                    "scores": measures(method, tasks, stream, held, gold, panels, raw, rag=True),
                    "spent": {"purchases": len(tape), "checkpoint_queries": len(forecasts),
                              "retrieval_reads": sum(row["rag"]["reads"] for row in forecasts)},
                }
        histories[str(seed)] = group
    put(args.output / "scores.json", {"registration": file_hash(args.output / "registration.json"), "histories": histories})


def registration(args, method, entries):
    return {"version": PROOF, "mode": "retrospective-authentic-receipt-replay",
            "dataset": file_hash(args.dataset / "registration.json"),
            "study": file_hash(args.study / "registration.json"),
            "study_verification": file_hash(args.study / "verification.json"),
            "source": file_hash(Path(__file__)),
            "arms": list(ARMS), "seeds": [entry["seed"] for entry in entries],
            "cycles": method["cycles"], "panel": [method["pass_count"], method["panel_n"]],
            "worker_boundary": file_hash(args.launcher), "same_paid_schedule": PAID_ARM}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "run", "score"))
    for name in ("dataset", "study", "output", "source", "launcher"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("site", "library"):
        parser.add_argument("--" + name, type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=tuple(ARMS))
    args = parser.parse_args()
    method, entries = admitted(args.dataset, args.study)
    binding = registration(args, method, entries)
    target = args.output / "registration.json"
    if args.phase == "register":
        put(target, binding)
        return
    assert read(target) == binding
    if args.phase == "score":
        assert all((args.output / "runs" / str(entry["seed"]) / arm / "sealed.json").is_file()
                   for entry in entries for arm in ARMS)
        score(args, method, entries)
        return
    selected = [entry for entry in entries if args.seed is None or entry["seed"] == args.seed]
    assert selected
    for entry in selected:
        for arm in (args.arm,) if args.arm else ARMS:
            run_one(args, method, entry, arm)


if __name__ == "__main__":
    main()
