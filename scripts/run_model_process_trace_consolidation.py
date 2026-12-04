"""Pair identical paid-source updates and sealed new numeric tests in real workers."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum
from os import getpid
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import check_output
from sys import stderr
from time import monotonic

from safetensors.numpy import load

from model_process import Experience, ModelProcess, ProcessStore
from model_process.isolated_backend import serve_backend
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_private_transfer import StepRetrieval, cells_only
from scripts.model_process_protocol_factor import key
from scripts.model_process_trace_consolidation import MODES, VERSION, TraceCell
from scripts.register_model_process_private_transfer import CROSSED, donor_data
from scripts.run_model_process_delayed_qualification import FAMILY
from scripts.run_model_process_numeric_cell import FILES as BASE_FILES, encode, learned_digest, truth_trace, worker_start
from scripts.run_model_process_paid_binding import cold_evidence, geometry, inherited_panels, payload, replay_shape
from scripts.run_model_process_protocol_factor import exclusions
from scripts.verify_model_process_cycle_study import read, semantics


MODULE = "scripts.run_model_process_trace_consolidation"
FILES = (
    *BASE_FILES,
    "scripts/run_model_process_paid_binding.py", "scripts/register_model_process_private_transfer.py",
    "scripts/model_process_private_transfer.py", "scripts/model_process_trace_consolidation.py",
    "scripts/run_model_process_trace_consolidation.py", "docs/model-process-trace-consolidation.md",
)
STAGES = (0, 50, 100)
REPEATS = 4


def hashes():
    return {name: file_hash(Path(name)) for name in FILES}


def register(args):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    raw = read(args.donor / "registration.json")
    proven = read(args.donor / "verification.json")
    assert proven["verified"] and proven["registration"] == file_hash(args.donor / "registration.json")
    sources = [args.donor, *args.prior_study]
    if not args.engineering:
        check = read(args.pilot / "verification.json")
        assert check["engineering"] and check["verified"]
        assert read(args.pilot / "registration.json")["files"] == hashes()
        sources.append(args.pilot)
    # This related study uses query files rather than the standard cohort filenames.
    compatible = [source for source in sources if "method" in read(source / "registration.json")]
    seen, before, ancestry = exclusions(compatible)
    inherited_panels(compatible, seen)
    if args.pilot is not None:
        for entry in read(args.pilot / "registration.json")["entries"]:
            directory = args.pilot / "cohorts" / str(entry["seed"])
            assert file_hash(directory / "queries.json") == entry["queries"]
            seen.update(semantics(row["task"])[1] for row in read(directory / "queries.json"))
    materials = [donor_data(args.donor, entry) for entry in raw["cohorts"]]
    assert len(materials) == 10
    shapes = {geometry(row["item"]) for item in materials for row in item[-1]}
    root = args.output
    root.mkdir()
    put(root / "excluded.json", sorted(seen))
    put(root / "source-geometries.json", sorted(shapes))
    entries = []
    for origin, initial, final, support in materials[:1] if args.engineering else materials:
        seed = origin["seed"]
        rng = Random(f"{VERSION}:{seed}:{token_hex(24)}")
        folder = root / "cohorts" / str(seed)
        folder.mkdir(parents=True)
        local = set(shapes)
        queries = []
        for domain in ("dsl", "table"):
            for lane, programs in (("retention", FAMILY[domain]["stream"]),
                                   ("crossed", CROSSED[domain]), ("novel", FAMILY[domain]["transfer"])):
                for program in programs:
                    for digit in range(4):
                        for _ in range(REPEATS):
                            task, shape = replay_shape(rng, seen, local, domain, rng.choice(("text", "json")),
                                                       program, digit)
                            task["task_id"] = key([VERSION, seed, shape])[:32]
                            task["cycle"] = 100
                            queries.append({"task": task, "scope": 0, "lane": lane})
        rng.shuffle(queries)
        truth = [{"id": row["task"]["task_id"], "digit": semantics(row["task"])[0]} for row in queries]
        put(folder / "queries.json", queries)
        put(folder / "labels.json", truth)
        put(folder / "support.json", support)
        (folder / "initial.safetensors").write_bytes(initial)
        (folder / "joint.safetensors").write_bytes(final)
        for name in ("labels.json", "support.json", "initial.safetensors", "joint.safetensors"):
            (folder / name).chmod(0o600)
        entry = {"seed": seed, "source": origin, "queries": file_hash(folder / "queries.json"),
                 "labels": file_hash(folder / "labels.json"), "support": file_hash(folder / "support.json"),
                 "initial": file_hash(folder / "initial.safetensors"), "joint": file_hash(folder / "joint.safetensors")}
        entries.append(entry)
    put(root / "registration.json", {"files": hashes(), "version": VERSION, "engineering": args.engineering,
        "entries": entries, "prior": before, "ancestry": ancestry, "source": proven["registration"],
        "excluded": file_hash(root / "excluded.json"), "support_geometry": file_hash(root / "source-geometries.json"),
        "stages": STAGES, "arms": MODES, "bootstrap_seed": 417008})
    print("TRACE CONSOLIDATION REGISTERED", file_hash(root / "registration.json"), len(entries), flush=True)


def worker(args):
    import torch
    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("DENIED", path.name, file=stderr, flush=True)
        else:
            raise AssertionError(f"worker accessed {path}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print("CPU READY", getpid(), file=stderr, flush=True)
    serve_backend(TraceCell(args.seed, args.arm))


def open_data(root, entry):
    folder = root / "cohorts" / str(entry["seed"])
    files = {"queries": "queries.json", "labels": "labels.json", "support": "support.json",
             "initial": "initial.safetensors", "joint": "joint.safetensors"}
    paths = {key: folder / name for key, name in files.items()}
    assert all(file_hash(path) == entry[key] for key, path in paths.items())
    return paths, read(paths["support"]), read(paths["queries"])


def session(args, entry, mode):
    root = args.output
    paths, support, _ = open_data(root, entry)
    seed = entry["seed"]
    run = root / "runs" / str(seed) / mode
    run.mkdir(parents=True)
    store = ProcessStore(run / "state")
    private = [*paths.values(), store.root / "metadata.sqlite"]
    ident = f"trace-{seed}-{mode}"
    stages, updates, workers = {}, [], []
    witness = support[0]["item"]
    for number, (start, stop) in enumerate(zip(STAGES[:-1], STAGES[1:], strict=True), 1):
        start_time = monotonic()
        backend, log = worker_start(args, run, seed, mode, number, private, module=MODULE)
        with backend:
            pid = backend.pid
            if number == 1:
                process = ModelProcess.spawn(store, backend, ident,
                                             {"source": entry["source"]["head"], "proof": entry["support"]})
                stages["0"] = {"head": process.commit, "state": learned_digest(backend)}
            else:
                process = ModelProcess.resume(store, ident, backend)
                assert process.commit == stages[str(start)]["head"]
                assert learned_digest(backend) == stages[str(start)]["state"]
                assert process.infer(encode(witness)) == stages[str(start)]["witness"]
            for entry_support in support[start:stop]:
                item, packet = entry_support["item"], entry_support["receipt"]
                episode = Experience(packet["id"], ident, process.commit, encode(item), ("source-replay",),
                    "previously purchased verification", 1.0, "sealed-paid-feedback",
                    key(entry_support), True, encode(packet))
                process.observe(episode)
                applied = process.learn(episode.episode_id, lambda _: {"fixed_replay": 1.0}, max_drop=0)
                assert applied["accepted"] and applied["metrics"]["steps"] == 1
                updates.append(applied)
            state = learned_digest(backend)
            out = process.infer(encode(witness))
            process.hibernate()
            stages[str(stop)] = {"head": process.commit, "state": state, "witness": out}
        workers.append(cold_evidence(pid, log, private) | {"seconds": round(monotonic() - start_time, 5)})
    put(run / "training.json", {"stages": stages, "updates": updates, "workers": workers})
    print("TRACE SEALED", seed, mode, len(updates), flush=True)


def capture(args, entry, mode):
    root = args.output
    paths, _, queries = open_data(root, entry)
    run = root / "runs" / str(entry["seed"]) / mode
    learned = read(run / "training.json")
    private = [*paths.values(), run / "state" / "metadata.sqlite"]
    backend, log = worker_start(args, run, entry["seed"], mode, 3, private, module=MODULE)
    predictions = {}
    with backend:
        pid = backend.pid
        for stage, point in learned["stages"].items():
            head, snapshot = payload(run, point["head"])
            assert head["base"] == backend.base_ref.to_dict()
            backend.restore(snapshot)
            assert learned_digest(backend) == point["state"]
            predictions[stage] = backend.infer(encode({"batch": queries}))
    put(run / "predictions.json", {"training": file_hash(run / "training.json"), "prediction": predictions,
                                    "worker": cold_evidence(pid, log, private)})


def counts(rows, truth, outputs):
    scores = defaultdict(Counter)
    for row, target, p in zip(rows, truth, outputs, strict=True):
        assert len(p) == 4 and all(0 <= value <= 1 for value in p)
        assert abs(fsum(p) - 1) < 1e-8 and target["id"] == row["task"]["task_id"]
        exact = max(range(len(p)), key=p.__getitem__) == target["digit"]
        for group in ("all", row["lane"], row["task"]["domain"], row["lane"] + "/" + row["task"]["domain"]):
            scores[group].update(n=1, correct=int(exact), brier=(max(p) - int(exact))**2)
    return dict(scores)


def verify(root, registration):
    excluded = root / "excluded.json"
    support_geometry = root / "source-geometries.json"
    assert file_hash(excluded) == registration["excluded"]
    assert file_hash(support_geometry) == registration["support_geometry"]
    seen, donor_shapes = set(read(excluded)), set(read(support_geometry))
    histories = []
    for entry in registration["entries"]:
        paths, support, queries = open_data(root, entry)
        labels = read(paths["labels"])
        for row in support:
            assert truth_trace(row["item"]) == (row["receipt"]["digit"], row["receipt"]["trace"])
            assert geometry(row["item"]) in donor_shapes
        assert len({row["receipt"]["id"] for row in support}) == 100
        local = set(donor_shapes)
        for query, label in zip(queries, labels, strict=True):
            digit, raw, _ = semantics(query["task"])
            assert (digit, label["id"]) == (label["digit"], query["task"]["task_id"])
            encoded = geometry(query)
            assert raw not in seen and encoded not in local
            seen.add(raw)
            local.add(encoded)
        result = {}
        for mode in MODES:
            run = root / "runs" / str(entry["seed"]) / mode
            train, forecasts = [read(run / name) for name in ("training.json", "predictions.json")]
            assert file_hash(run / "training.json") == forecasts["training"]
            workers = [*train["workers"], forecasts["worker"]]
            assert len({row["pid"] for row in workers}) == 3
            for i, witness in enumerate(workers, 1):
                log = run / f"worker-{i}.log"
                assert witness["log"] == file_hash(log) and witness["denied"] == log.read_text().count("DENIED ") == 6
            current = train["stages"]["0"]["head"]
            for i, (receipt, delta) in enumerate(zip(support, train["updates"], strict=True), 1):
                commit, _ = payload(run, delta["commit"])
                assert delta["accepted"] and commit["parent"] == current
                expected = receipt["receipt"]["id"]
                assert delta["metrics"]["source"] == commit["metadata"]["episode_id"] == expected
                current = delta["commit"]
                if i in STAGES:
                    cold, state = payload(run, train["stages"][str(i)]["head"])
                    assert cold["parent"] == current and cold["metadata"]["kind"] == "hibernated"
                    assert cold["objects"] == train["stages"][str(i)]["state"]
                    if mode == "joint" and i == STAGES[-1]:
                        cells = cells_only(load(state["weights.safetensors"]))
                        donor = load(paths["joint"].read_bytes())
                        assert {k:v.tobytes() for k,v in cells.items()} == {k:v.tobytes() for k,v in donor.items()}
                    current = train["stages"][str(i)]["head"]
            result[mode] = {stage: counts(queries, labels, values)
                            for stage, values in forecasts["prediction"].items()}
        assert result["joint"]["0"] == result["trace-only"]["0"] == result["local"]["0"]
        result["archive"] = {}
        for stage in STAGES:
            archive = StepRetrieval(support[:stage])
            result["archive"][str(stage)] = counts(queries, labels, [archive.infer(row, None)["digit"]
                                                                   for row in queries])
        histories.append({"seed": entry["seed"], "arms": result})
    put(root / "verification.json", {"verified": True, "engineering": registration["engineering"],
        "registration": file_hash(root / "registration.json"), "histories": histories})
    print("TRACE CONSOLIDATION VERIFIED", file_hash(root / "verification.json"), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "run", "capture", "verify", "worker"))
    for name in ("output", "donor", "pilot", "source", "launcher"):
        cli.add_argument("--" + name, type=Path)
    for name in ("prior-study", "private", "site", "library"):
        cli.add_argument("--" + name, type=Path, action="append", default=[])
    cli.add_argument("--seed", type=int)
    cli.add_argument("--arm", choices=MODES)
    cli.add_argument("--engineering", action="store_true")
    args = cli.parse_args()
    if args.mode == "worker":
        worker(args)
    elif args.mode == "register":
        register(args)
    else:
        registration = read(args.output / "registration.json")
        assert registration["files"] == hashes()
        if args.mode == "verify":
            verify(args.output, registration)
        else:
            for entry in registration["entries"]:
                if args.seed in (None, entry["seed"]):
                    for mode in MODES:
                        if args.arm in (None, mode):
                            (session if args.mode == "run" else capture)(args, entry, mode)
