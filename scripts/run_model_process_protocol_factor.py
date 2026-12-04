"""Register and execute the versioned protocol-binding intervention."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from os import getpid
from pathlib import Path
from secrets import randbelow, token_hex
from subprocess import check_output
from sys import stderr
from time import monotonic

from model_process import ModelProcess, ProcessStore
from model_process.isolated_backend import serve_backend
from model_process.store import canonical
from mpbench.stream_ledger import open_stream
from scripts.check_model_process_qwen_residency import QwenWorkers
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import (
    ARMS, BASE, CYCLES, DELAY, LABELS, TASKS, VERSION, WIDTH, assessor, data, prompts, release_packet,
)
from scripts.run_h1_development import deliver
from scripts.run_model_process_step_feedback import best, setup_torch, units
from scripts.verify_model_process_cycle_study import read, semantics


RUNS = (*ARMS, "frozen")
SHEETS = {"public": "stream", "evaluator": "stream", "audit-public": "audit", "audit-private": "audit"}
FILES = (
    "scripts/model_process_protocol_factor.py",
    "scripts/model_process_protocol_factor_backend.py",
    "scripts/run_model_process_protocol_factor.py",
    "scripts/verify_model_process_protocol_factor.py",
    "scripts/check_model_process_qwen_residency.py",
    "scripts/model_process_step_backend.py",
    "scripts/run_model_process_step_feedback.py",
    "scripts/model_process_cycle_workload.py",
    "scripts/run_model_process_delayed_qualification.py",
    "scripts/verify_model_process_cycle_study.py",
    "scripts/audit_model_process_semantic_transfer.py",
    "scripts/run_h1_development.py",
    "scripts/probe_factorial_bottleneck.py",
    "src/model_process/isolated_backend.py",
    "src/model_process/neural.py",
    "src/model_process/runtime.py",
    "src/model_process/store.py",
    "src/mpbench/h1_evaluator.py",
    "src/mpbench/h1_workload.py",
    "src/mpbench/stream_ledger.py",
    "docs/model-process-protocol-factor.md",
)
HELD = 96
BATCH = TASKS


def source_hashes():
    return {name: file_hash(Path(name)) for name in FILES}


def costs(rows, training=False):
    return units([WIDTH] * rows, WIDTH, training)


def budget(cycles):
    # One terminal held pass, a pre/post-restart witness, and the larger shared
    # frozen/RAG capture fit the same outer ceiling.
    rows = 3 * (cycles * TASKS + HELD + 2) + 2 * cycles
    return {"forward_calls": cycles * (TASKS + 1) + (HELD + BATCH-1)//BATCH + 2,
            "forward_sequences": rows, "forward_tokens": rows*WIDTH, "forward_padded": rows*WIDTH,
            "backward_sequences": 2*cycles, "backward_padded": 2*cycles*WIDTH,
            "train_tokens": 2*cycles*WIDTH, "receipt_calls": cycles*TASKS, "first_answers": cycles*TASKS}


def exclusions(sources):
    seen = set()
    registry, lists = {}, {}
    for source in sources:
        method, manifest = (source/name for name in ("method.json", "registration.json"))
        entry = read(manifest)
        assert entry["method"] == file_hash(method)
        name = str(source.resolve())
        registry[name] = file_hash(manifest)
        ancestry = source/"excluded.json"
        if ancestry.is_file():
            provenance = read(method)
            recorded = provenance.get("exclusion", provenance.get("prior"))
            assert recorded == file_hash(ancestry)
            geometries = read(ancestry)
            assert len(geometries) == len(set(geometries))
            assert all(isinstance(shape, str) and len(shape) == 64 for shape in geometries)
            seen.update(geometries)
            lists[name] = recorded
        for cohort in entry["cohorts"]:
            for name in ("public", "audit-public"):
                path = source/"cohorts"/str(cohort["seed"])/f"{name}.json"
                assert file_hash(path) == cohort["objects"][name]
                for item in read(path)[SHEETS[name]]:
                    seen.add(semantics(item.get("task", item))[1])
    return seen, registry, lists


def register(args):
    root = args.output
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    assert len(args.prior_study) >= 3
    sources = list(args.prior_study)
    if not args.engineering:
        assert args.pilot is not None
        prior_result = read(args.pilot/"verification.json")
        assert prior_result["engineering"] and prior_result["verified"]
        assert prior_result["registration"] == file_hash(args.pilot/"registration.json")
        assert read(args.pilot/"method.json")["files"] == source_hashes()
        sources.append(args.pilot)
    cycles, histories = (10, 1) if args.engineering else (CYCLES, 3)
    seen, prior, inherited = exclusions(sources)
    root.mkdir()
    put(root/"excluded.json", sorted(seen))
    method = {"version": VERSION, "commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "files": source_hashes(), "engineering": args.engineering, "base": BASE, "cycles": cycles,
              "changes": cycles//5, "tasks_per_cycle": TASKS, "boundaries": [cycles//2, cycles],
              "histories": histories, "arms": RUNS, "held": HELD, "budget": budget(cycles),
              "delayed_feedback": DELAY, "update": "one verified first episode per microcycle",
              "exclusion": file_hash(root/"excluded.json"), "previous": prior, "inherited_exclusions": inherited,
              "primary": "first-answer label accuracy, factor minus flat, paired by independent history",
              "secondary": "numeric and code retention and unseen family transfer, mechanism interventions"}
    put(root/"method.json", method)
    seeds = set()
    while len(seeds) < histories:
        seeds.add(4_400_000_000 + randbelow(100_000_000))
    cohorts = []
    for seed in sorted(seeds):
        folder = root/"cohorts"/str(seed)
        folder.mkdir(parents=True)
        nonce = token_hex(24)
        objects = {}
        for name, value in zip(SHEETS, data(seed, nonce, seen, cycles), strict=True):
            path = folder/f"{name}.json"
            put(path, value)
            if name in ("evaluator", "audit-private"):
                path.chmod(0o600)
            objects[name] = file_hash(path)
        cohorts.append({"seed": seed, "nonce": nonce, "objects": objects})
    put(root/"registration.json", {"method": file_hash(root/"method.json"), "cohorts": cohorts})
    print("REGISTERED", file_hash(root/"registration.json"), sorted(seeds), flush=True)


def inputs(root):
    method, registry = (read(root/name) for name in ("method.json", "registration.json"))
    assert registry["method"] == file_hash(root/"method.json")
    assert method["files"] == source_hashes() and method["base"] == BASE and method["arms"] == list(RUNS)
    assert method["histories"] == len(registry["cohorts"]) and method["held"] == HELD
    assert method["budget"] == budget(method["cycles"])
    return method, registry


def worker(args):
    from scripts.model_process_protocol_factor_backend import ProtocolHead

    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("Kernel denied evaluator read", path.name, flush=True, file=stderr)
        else:
            raise AssertionError(f"worker gained access to {path.name}")
    torch = setup_torch(args.seed)
    backend = ProtocolHead(args.weights, args.seed, args.arm)
    print("CUDA loaded bytes", torch.cuda.memory_allocated(), flush=True, file=stderr)
    serve_backend(backend)


def observation(item, pairs=None):
    number, letter = prompts(item)
    value = {"scope": item["scope"], "number": number, "letter": letter}
    if pairs is not None:
        value["retrieved"] = prompts(item, sorted(pairs.get(item["scope"], {}).items()))[1]
    return value


def receive_due(ledger, evaluator, pairs, next_receipt, clock, count):
    deliver(ledger, evaluator)
    end = min(count, max(0, clock-DELAY))
    for index in range(next_receipt, end):
        if pairs is not None:
            evidence = release_packet(ledger.experience(index).target)
            old = pairs[evidence["scope"]].setdefault(evidence["digit"], evidence["label"])
            assert old == evidence["label"]
    return end


def probe(process, ledger, cases, tag, *, retain_response=False):
    reserved = costs(sum(3 if "retrieved" in c else 2 for c in cases))
    attempt = ledger.begin("probe", reserved)
    responses = process.infer(canonical({"cases": cases}).decode())
    assert len(responses) == len(cases) and len({row["padded"] for row in responses}) == 1
    actual = units([n for row in responses for n in row["tokens"]], responses[0]["padded"])
    outcome = {"purpose": tag, "n": len(cases), "input": sha256(canonical(cases)).hexdigest(),
               "response": sha256(canonical(responses)).hexdigest()}
    if retain_response:
        outcome["answers"] = responses
    ledger.finish(attempt, actual, outcome)
    return responses


def learn(process, ledger, first):
    experience = ledger.experience(first)
    packet = release_packet(experience.target)
    assert packet["id"] == experience.episode_id
    attempt = ledger.begin("learn", costs(2, training=True), step=first)
    process.observe(experience)
    update = process.learn(experience.episode_id, lambda _: {"fixed_schedule": 0.0}, max_drop=0.0)
    assert update["accepted"] and update["metrics"]["optimizer_steps"] == 1
    measures = update["metrics"]
    ledger.finish(attempt, units(measures["tokens"], measures["padded"], training=True),
                  {"source": packet["id"], "metrics": measures})
    return update


def digests(backend):
    return {key: sha256(value).hexdigest() for key, value in backend.snapshot().items()}


def session(args, method, registry, entry, arm):
    seed = entry["seed"]
    cohort = args.output/"cohorts"/str(seed)
    hashes = entry["objects"]
    assert file_hash(cohort/"public.json") == hashes["public"]
    tasks = read(cohort/"public.json")["stream"]
    assert len(tasks) == method["cycles"] * TASKS
    folder = args.output/"runs"/str(seed)/arm
    folder.mkdir(parents=True)
    store = ProcessStore(folder/"state")
    ident = f"protocol-{seed}-{arm}"
    goals = {"study": file_hash(args.output/"registration.json"), "strategy": arm}
    protected = [store.root/"metadata.sqlite"]
    protected.extend(args.output/"cohorts"/str(row["seed"])/f"{sheet}.json" for row in registry["cohorts"]
                     for sheet in ("evaluator", "audit-public", "audit-private"))
    workers = QwenWorkers(folder, args.source, protected, {ident: {"seed": seed, "arm": arm}}, args,
                          worker_module="scripts.run_model_process_protocol_factor")
    pairs = defaultdict(dict) if arm == "frozen" else None
    previous = None
    delivered = 0
    witness_case = [observation(tasks[0])]
    for stop in method["boundaries"]:
        started = monotonic()
        begin = 0 if previous is None else previous["until"]
        with workers.launch(ident) as backend:
            resumed = None
            if previous is None:
                process = ModelProcess.spawn(store, backend, ident, goals=goals)
                put(folder/"initial.json", {"head": process.commit, "snapshot": digests(backend),
                                            "base": backend.base_ref.to_dict()})
            else:
                process = ModelProcess.resume(store, ident, backend)
                assert process.commit == previous["head"] and digests(backend) == previous["snapshot"]
                assert process.state == previous["state"]
            with open_stream(store, ident, [t["task"]["task_id"] for t in tasks],
                             DELAY, method["budget"], goals) as ledger:
                assert ledger.snapshot()["cursor"] == begin * TASKS
                if previous is not None:
                    resumed = probe(process, ledger, witness_case, "resume")[0]
                    assert resumed == previous["witness"]
                with assessor(cohort/"evaluator.json", store.root/"metadata.sqlite", hashes["evaluator"]) as verify:
                    for cycle in range(begin, stop):
                        start = cycle*TASKS
                        if arm in ARMS:
                            cases = [observation(task) for task in tasks[start:start+TASKS]]
                            scores = probe(process, ledger, cases, f"first-answers-{cycle+1}")
                        predictions = []
                        for index in range(start, start+TASKS):
                            delivered = receive_due(ledger, verify, pairs, delivered, index, len(tasks))
                            case = observation(tasks[index], pairs) if arm == "frozen" else cases[index-start]
                            reservation = {**costs(3), "first_answers": 1} if arm == "frozen" else {"first_answers": 1}
                            attempt = ledger.begin("predict", reservation, step=index)
                            if arm == "frozen":
                                prediction, = process.infer(canonical({"cases": [case]}).decode())
                                measured = {**units(prediction["tokens"], prediction["padded"]), "first_answers": 1}
                            else:
                                prediction, measured = scores[index-start], reservation
                            action = LABELS[best(prediction["code"])]
                            ledger.submit(attempt, canonical(case).decode(), action, measured)
                            predictions.append({"index": index, "action": action, "forecast": prediction})
                        delivered = receive_due(ledger, verify, pairs, delivered, start+TASKS, len(tasks))
                        update = learn(process, ledger, start) if arm in ARMS else None
                        put(folder/f"cycle-{cycle+1:03d}.json", {"cycle": cycle+1, "head": process.commit,
                                                               "predictions": predictions, "update": update})
                        if cycle + 1 == stop or (cycle+1) % 10 == 0:
                            print("CYCLE", seed, arm, cycle+1, flush=True)
                    if stop == method["cycles"]:
                        ledger.drain_clock()
                        delivered = receive_due(ledger, verify, pairs, delivered, len(tasks)+DELAY, len(tasks))
                        assert delivered == len(tasks)
                witness = probe(process, ledger, witness_case, "cold-boundary")[0] if stop < method["cycles"] else None
                if stop == method["cycles"]:
                    path = cohort/"audit-public.json"
                    assert file_hash(path) == hashes["audit-public"]
                    queries = read(path)["audit"]
                    assert len(queries) == HELD
                    cases = [observation(query, pairs) for query in queries]
                    held = []
                    for start in range(0, len(cases), BATCH):
                        held.extend(probe(process, ledger, cases[start:start+BATCH], "terminal-held"))
                    put(folder/"held.json", {"query": hashes["audit-public"], "results": held})
                    put(folder/"ledger.json", ledger.records())
                check = digests(backend)
                pid = backend.pid
                process.hibernate()
                counters = ledger.snapshot()
            evidence = {"controller": getpid(), "pid": pid, "from": begin, "until": stop,
                        "head": process.commit, "snapshot": check, "state": process.state, "witness": witness,
                        "resumed_witness": resumed, "charged": counters["charged"], "measured": counters["measured"],
                        "wall_seconds": round(monotonic()-started, 4)}
            put(folder/f"session-{stop:03d}.json", evidence)
            previous = evidence
    put(folder/"workers.json", list(workers.evidence(len(protected))))
    print("SEALED", seed, arm, file_hash(folder/"held.json"), flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "run", "worker"))
    for key in ("output", "source", "weights", "launcher", "pilot"):
        p.add_argument("--"+key, type=Path)
    for key in ("prior-study", "private", "site", "library"):
        p.add_argument("--"+key, type=Path, action="append", default=[])
    p.add_argument("--engineering", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--arm", choices=RUNS)
    args = p.parse_args()
    if args.mode == "worker":
        worker(args)
    elif args.mode == "register":
        register(args)
    else:
        method, registry = inputs(args.output)
        for entry in registry["cohorts"]:
            if args.seed in (None, entry["seed"]):
                for arm in RUNS:
                    if args.arm in (None, arm):
                        session(args, method, registry, entry, arm)


if __name__ == "__main__":
    main()
