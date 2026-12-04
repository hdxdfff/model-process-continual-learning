"""Register, run and score a two-arm aligned LoRA retention intervention."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random
from secrets import randbelow, token_hex
from subprocess import check_output

from mpbench.h1_workload import Task
from scripts.audit_model_process_readout_state import prompts
from scripts.model_process_cycle_workload import DELAY, LABELS, REVISION, TASKS, file_hash, put, seal_reads
from scripts.run_model_process_delayed_qualification import family_task_data
from scripts.verify_model_process_cycle_study import lookup_object, read, semantics, validate_dataset


VERSION = "retention-anchor-v1"
ARMS = ("unprotected", "anchored")
FILES = (
    "scripts/run_model_process_retention_anchor.py", "scripts/model_process_retention_backend.py",
    "scripts/audit_model_process_readout_state.py", "scripts/run_model_process_cycle_study.py",
    "scripts/model_process_cycle_backend.py", "scripts/model_process_cycle_workload.py",
    "scripts/run_model_process_delayed_qualification.py", "scripts/verify_model_process_cycle_study.py",
    "scripts/run_h1_development.py", "src/mpbench/stream_ledger.py", "src/mpbench/h1_evaluator.py",
    "src/mpbench/h1_workload.py", "src/model_process/runtime.py", "src/model_process/neural.py",
    "src/model_process/store.py", "docs/model-process-retention-anchor.md",
)


def files():
    return {name: file_hash(Path(name)) for name in FILES}


def paired_budget(cycles, boundaries):
    forwards = cycles*(TASKS+2) + 2*len(boundaries)-1
    return {
        "forward_sequences": forwards, "forward_padded": 320*forwards, "forward_tokens": 320*forwards,
        "forward_calls": cycles*(TASKS+1)+2*len(boundaries)-1, "receipt_calls": cycles*TASKS,
        "retrieved_examples": 0, "backward_sequences": 2*cycles,
        "backward_padded": 2*320*cycles, "train_tokens": 2*320*cycles,
    }


def source_geometries(study):
    source = read(study / "registration.json")
    method = read(study / "method.json")
    assert source["method"] == file_hash(study / "method.json")
    assert method["excluded"] == file_hash(study / "excluded.json")
    seen = set(read(study / "excluded.json"))
    assert len(seen) == 6045
    for entry in source["cohorts"]:
        public = study / "cohorts" / str(entry["seed"]) / "public.json"
        assert file_hash(public) == entry["public"]
        for row in read(public):
            geometry = semantics(row["task"])[1]
            assert geometry not in seen
            seen.add(geometry)
    assert len(seen) == 6189
    return seen


def register(root, source, engineering, extra):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    cycles = 12 if engineering else 100
    boundaries = [cycles//2, cycles]
    base = 4_323_800_000 if engineering else 4_323_100_000
    count = 1 if engineering else 3
    seen = source_geometries(source)
    additional = set()
    if extra:
        past = read(extra / "registration.json")
        for entry in past["cohorts"]:
            for name, lane in (("public", "stream"), ("audit-public", "audit")):
                rows = extra / "cohorts" / str(entry["seed"]) / f"{name}.json"
                assert file_hash(rows) == entry["objects"][name]
                for item in read(rows)[lane]:
                    geometry = semantics(item)[1]
                    assert geometry not in seen
                    seen.add(geometry)
                    additional.add(geometry)
    root.mkdir()
    put(root / "excluded.json", sorted(seen))
    put(root / "method.json", {
        "version": VERSION, "code": files(), "base": REVISION, "arms": ARMS,
        "cycles": cycles, "boundaries": boundaries, "engineering": engineering,
        "paired_budget": paired_budget(cycles, boundaries), "cohorts": count,
        "exclusion": file_hash(root/"excluded.json"), "prior_count": len(seen),
        "extra_geometries": len(additional), "readout": "one leading ASCII space on each label",
        "weights": {"unprotected": 0.0, "anchored": 0.5},
        "release_candidates": "second first-answer exposure from each cycle, updated only after release",
    })
    seeds = set()
    while len(seeds) < count:
        seeds.add(base+randbelow(400_000))
    entries = []
    for seed in sorted(seeds):
        destination = root / "cohorts" / str(seed)
        destination.mkdir(parents=True)
        stream, evaluator, held, truth = family_task_data(seed, token_hex(24), seen)
        stream["stream"] = stream["stream"][:cycles*TASKS]
        evaluator["stream"] = evaluator["stream"][:cycles*TASKS]
        objects = {}
        for name, value in (("public", stream), ("evaluator", evaluator), ("audit-public", held), ("audit-private", truth)):
            file = destination / f"{name}.json"
            put(file, value)
            if name in ("evaluator", "audit-private"):
                file.chmod(0o600)
            objects[name] = file_hash(file)
        entries.append({"seed": seed, "objects": objects})
    put(root/"registration.json", {"method": file_hash(root/"method.json"), "cohorts": entries})
    print("REGISTERED", file_hash(root/"registration.json"), sorted(seeds), flush=True)


def inputs(root):
    method, registration = read(root/"method.json"), read(root/"registration.json")
    assert registration["method"] == file_hash(root/"method.json")
    assert method["code"] == files() and method["arms"] == list(ARMS)
    assert len(registration["cohorts"]) == method["cohorts"]
    assert method["paired_budget"] == paired_budget(method["cycles"], method["boundaries"])
    return method, registration


def learning(process, ledger, seed, zero_based_cycle):
    from scripts.model_process_retention_backend import retention_example

    source = zero_based_cycle*TASKS+1
    event = ledger.experience(source)
    backend = process.backend
    anchor, target = retention_example(seed, zero_based_cycle)
    backend.anchor = (backend.prompt(anchor), target)
    lengths = [len(backend.tokenize(text)) for text in (event.observation, backend.anchor[0])]
    bill = {"forward_sequences": 2, "forward_padded": 640, "forward_tokens": sum(lengths), "forward_calls": 1,
            "backward_sequences": 2, "backward_padded": 640, "train_tokens": sum(lengths)}
    attempt = ledger.begin("learn", bill, step=source)
    process.observe(event)
    try:
        result = process.learn(event.episode_id, lambda _: {"fixed_publish": 0.0}, max_drop=0.0)
    finally:
        backend.anchor = None
    assert result["accepted"]
    assert [result["metrics"]["task_tokens"], result["metrics"]["anchor_tokens"]] == lengths
    ledger.finish(attempt, bill, {"learned_commit": result["commit"], "source": source})
    return {"source": source, "task": event.episode_id, "metrics": result["metrics"], "used": bill}


def run(root, seed, arm, until, model):
    import os
    from time import monotonic
    import torch

    from model_process import ModelProcess, ProcessStore
    from mpbench.stream_ledger import open_stream
    from scripts.model_process_retention_backend import RetentionBackend, WEIGHTS
    from scripts.run_h1_development import assessor, deliver
    from scripts.run_model_process_cycle_study import seals, submit, witness

    start = monotonic()
    method, registration = inputs(root)
    assert method["weights"] == WEIGHTS
    entry, = [row for row in registration["cohorts"] if row["seed"] == seed]
    cohort = root/"cohorts"/str(seed)
    blocked = seal_reads(
        root/"cohorts"/str(group["seed"])/f"{name}.json"
        for group in registration["cohorts"] for name in ("evaluator", "audit-public", "audit-private")
    )
    assert file_hash(cohort/"public.json") == entry["objects"]["public"]
    tasks = [Task(**row) for row in read(cohort/"public.json")["stream"]]
    path = root/"runs"/str(seed)/arm
    path.mkdir(parents=True, exist_ok=True)
    store = ProcessStore(path/"state")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    backend = RetentionBackend(model, seed, arm)
    process_id = f"mp-{seed}-{arm}"
    previous = sorted(path.glob("session-*.json"))
    goals = {"experiment": VERSION, "registration": file_hash(root/"registration.json"), "arm": arm}
    if previous:
        saved = read(previous[-1])
        assert saved["pid"] != os.getpid() and saved["state"]["goals"] == goals
        first = saved["until"]
        process = ModelProcess.resume(store, process_id, backend)
        assert process.commit == saved["head"] and seals(backend) == saved["snapshot"]
    else:
        first = 0
        process = ModelProcess.spawn(store, backend, process_id, goals=goals)
        put(path/"initial.json", {"head": process.commit, "snapshot": seals(backend)})
    assert until == next(stop for stop in method["boundaries"] if stop > first)
    resumed = None
    with open_stream(store, process_id, [t.task_id for t in tasks], DELAY, method["paired_budget"], goals) as ledger:
        assert ledger.snapshot()["cursor"] == first*TASKS
        if previous:
            resumed = witness(process, ledger, tasks[0])
            assert resumed == saved["witness"]
        with assessor(cohort/"evaluator.json", store.root/"metadata.sqlite", entry["objects"]["evaluator"]) as evaluator:
            for cycle in range(first, until):
                predictions = [submit(process, ledger, tasks, evaluator, i, arm)
                               for i in range(TASKS*cycle, TASKS*(cycle+1))]
                deliver(ledger, evaluator)
                update = learning(process, ledger, seed, cycle)
                put(path/f"cycle-{cycle+1:03d}.json", {
                    "cycle": cycle+1, "predictions": predictions, "update": update, "head": process.commit,
                })
                if cycle+1 == until or (cycle+1)%20 == 0:
                    print("CYCLE", seed, arm, cycle+1, flush=True)
            if until == method["cycles"]:
                ledger.drain_clock()
                deliver(ledger, evaluator)
                put(path/"ledger.json", ledger.records())
        boundary = witness(process, ledger, tasks[0])
        snapshot = seals(backend)
        process.hibernate()
        accounting = ledger.snapshot()
    put(path/f"session-{until:03d}.json", {
        "pid": os.getpid(), "from": first, "until": until, "state": process.state, "head": process.commit,
        "snapshot": snapshot, "witness": boundary, "resumed_witness": resumed, "blocked": blocked,
        "charged": accounting["charged"], "measured": accounting["measured"], "seconds": monotonic()-start,
    })


def lookup_cases(seed, audit):
    rng = Random(f"{VERSION}/held-lookup/{seed}")
    cases = []
    for start in range(0, len(audit), 4):
        mapping = rng.sample(LABELS, len(LABELS))
        given = rng.sample(range(len(LABELS)), len(LABELS))
        for row, digit in zip(audit[start:start+4], given, strict=True):
            cases.append({"task": row, "mapping": mapping, "given": digit})
    return cases


def capture(root, seed, model):
    import torch

    from scripts.model_process_retention_backend import RetentionBackend
    from scripts.run_model_process_cycle_study import seals

    method, registration = inputs(root)
    entry, = [row for row in registration["cohorts"] if row["seed"] == seed]
    cohort = root/"cohorts"/str(seed)
    blocked = seal_reads(
        root/"cohorts"/str(group["seed"])/f"{name}.json"
        for group in registration["cohorts"] for name in ("evaluator", "audit-private")
    )
    assert file_hash(cohort/"audit-public.json") == entry["objects"]["audit-public"]
    audit = read(cohort/"audit-public.json")["audit"]
    lookup = lookup_cases(seed, audit)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    backend = RetentionBackend(model, seed, "unprotected")
    panels = {}
    for arm in ARMS:
        runs = root/"runs"/str(seed)/arm
        states = [read(runs/"initial.json"), *(read(runs/f"session-{stop:03d}.json") for stop in method["boundaries"])]
        data = {}
        for stop, state in zip([0,*method["boundaries"]], states, strict=True):
            commit = read(runs/"state"/"objects"/state["head"])
            assert file_hash(runs/"state"/"objects"/state["head"]) == state["head"]
            assert commit["objects"] == state["snapshot"]
            snapshot = {k: lookup_object(runs/"state", digest) for k, digest in state["snapshot"].items()}
            backend.restore(snapshot)
            raw = [backend.prompt(Task(**item).prompt()) for item in audit]
            explicit = [backend.prompt(prompts(item,"lookup")[0]) for item in lookup]
            panels_by_task = {}
            for name, batch in (("original", raw), ("lookup", explicit)):
                predictions = [p for i in range(0, len(batch), 4) for p in backend.probabilities(batch[i:i+4])]
                panels_by_task[name] = {"probabilities": predictions, "n": len(batch),
                                        "tokens": sum(len(backend.tokenize(text)) for text in batch)}
            assert seals(backend) == state["snapshot"]
            data[str(stop)] = {"panel": panels_by_task, "head": state["head"]}
        panels[arm] = data
    assert panels["unprotected"]["0"]["panel"] == panels["anchored"]["0"]["panel"]
    put(root/f"forecast-{seed}.json", {"registration": file_hash(root/"registration.json"), "seed": seed,
             "audit": entry["objects"]["audit-public"], "blocked": blocked, "arms": panels})


def selected(probability):
    assert len(probability) == len(LABELS)
    return LABELS[max(range(len(LABELS)), key=probability.__getitem__)]


def score(root, output):
    from contextlib import closing
    from sqlite3 import connect

    method, registration = inputs(root)
    assert method["exclusion"] == file_hash(root/"excluded.json")
    seen = set(read(root/"excluded.json"))
    assert len(seen) == method["prior_count"]
    results = {}
    for entry in registration["cohorts"]:
        seed = entry["seed"]
        cohort = root/"cohorts"/str(seed)
        stream, due, audit, truth = validate_dataset(cohort, entry)
        for row in [*stream,*audit]:
            signature = semantics(row)[1]
            assert signature not in seen
            seen.add(signature)
        forecasts = read(root/f"forecast-{seed}.json")
        assert forecasts["registration"] == file_hash(root/"registration.json")
        assert forecasts["audit"] == entry["objects"]["audit-public"]
        assert forecasts["blocked"] == ["audit-private.json"]*method["cohorts"] + ["evaluator.json"]*method["cohorts"]
        lookup = lookup_cases(seed, audit)
        tally = {}
        for arm in ARMS:
            folder = root/"runs"/str(seed)/arm
            saved = [read(folder/f"session-{stop:03d}.json") for stop in method["boundaries"]]
            first, last = saved
            assert first["pid"] != last["pid"] and first["witness"] == last["resumed_witness"]
            assert last["state"]["accepted_updates"] == method["cycles"]
            descriptor = method["paired_budget"]
            actual = last["measured"]
            for key in ("forward_sequences", "forward_padded", "forward_calls", "receipt_calls",
                        "backward_sequences", "backward_padded", "retrieved_examples"):
                assert actual[key] == descriptor[key], key
            cycles = [read(folder/f"cycle-{num:03d}.json") for num in range(1, method["cycles"]+1)]
            raw = [p for cycle in cycles for p in cycle["predictions"]]
            exported = read(folder/"ledger.json")
            assert len(raw) == len(due)
            committed = {}
            for number, cycle in enumerate(cycles):
                update = cycle["update"]
                source = number*TASKS+1
                assert source == update["source"]
                event = exported["submissions"][source]
                assert event["task_id"] == update["task"] == due[source]["task_id"]
                assert event["receipt"]["verified_target"] == due[source]["label"]
                assert event["release_clock"] <= (number+1)*TASKS
                assert update["metrics"]["anchor_weight"] == method["weights"][arm]
                assert update["used"]["backward_sequences"] == 2
                committed[update["task"]] = cycle["head"]
            database = folder/"state"/"metadata.sqlite"
            uri = database.resolve().as_uri()+"?mode=ro&immutable=1"
            with closing(connect(uri, uri=True)) as db:
                assert dict(db.execute("SELECT episode_id, learned_commit FROM experiences")) == committed
                cursor, clock = db.execute("SELECT cursor, clock FROM stream_manifest").fetchone()
                assert cursor == len(raw) and clock == cursor + DELAY
                assert db.execute("SELECT count(*) FROM stream_attempts WHERE status != 'done'").fetchone()[0] == 0
            rows = forecasts["arms"][arm]
            assert rows["0"]["head"] == read(folder/"initial.json")["head"]
            for stop, state in zip(method["boundaries"], saved, strict=True):
                assert rows[str(stop)]["head"] == state["head"]
            held = {}
            for stop, row in rows.items():
                p = row["panel"]
                c = sum(selected(v)==target["label"]
                        for v,target in zip(p["original"]["probabilities"],truth,strict=True))
                t = sum(selected(v)==target["label"] and target["lane"]=="transfer"
                        for v,target in zip(p["original"]["probabilities"],truth,strict=True))
                l = sum(selected(v)==case["mapping"][case["given"]]
                        for v,case in zip(p["lookup"]["probabilities"],lookup,strict=True))
                held[stop] = {"lookup":l, "original":c, "transfer":t, "n":len(audit)}
            assert all(e["task"] == target["task_id"] and selected(e["probability"]) == e["selected"]
                       for e,target in zip(raw,due,strict=True))
            tally[arm] = {"correct":sum(e["selected"]==target["label"] for e,target in zip(raw,due,strict=True)),
                          "n":len(raw), "actual":actual, "held":held, "states":len(saved), "updates":len(committed)}
        assert tally["unprotected"]["actual"] == tally["anchored"]["actual"]
        assert tally["unprotected"]["held"]["0"] == tally["anchored"]["held"]["0"]
        results[str(seed)] = tally
    put(output, {"registration": file_hash(root/"registration.json"), "engineering": method["engineering"],
                  "cycles": method["cycles"], "histories": results, "prior_geometries": method["prior_count"],
                  "new_geometries":len(seen)-method["prior_count"]})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("register", "run", "capture", "score"))
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--until", type=int)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--output", type=Path)
    p.add_argument("--engineering", action="store_true")
    args = p.parse_args()
    if args.phase == "register":
        register(args.study, args.source, args.engineering, args.extra)
    elif args.phase == "run":
        run(args.study, args.seed, args.arm, args.until, args.model)
    elif args.phase == "capture":
        capture(args.study, args.seed, args.model)
    else:
        score(args.study, args.output)


if __name__ == "__main__":
    main()
