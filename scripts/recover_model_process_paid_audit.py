"""Complete missing primary audits in a separate run after a genuine controller failure."""

from argparse import ArgumentParser
from collections import Counter
from fcntl import LOCK_EX, LOCK_NB, flock
from itertools import batched
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic_ns
from types import SimpleNamespace

from model_process.store import canonical
from replay_model_process_paid_primary_audit import (
    CASE_BATCH, CALL_LIMIT, budget_and_requests, cases_at, physical_windows, public_sections,
    readout_arms, reconstruct, registered_heads,
)
from scripts.model_process_cycle_workload import file_hash, put
from scripts.run_model_process_paid_binding import payload
from scripts.run_model_process_paid_lora import MODE, TRAIN_SEALS, checked, inputs, run_folder, workers
from scripts.run_model_process_paid_neural_retrieval import open_tokenizer
from scripts.run_model_process_protocol_factor import observation
from scripts.verify_model_process_cycle_study import read
from scripts.verify_model_process_paid_lora import verify, worker


def declared_program(args, method, registry):
    summary = read(args.public_plan)
    registration = file_hash(args.study / "registration.json")
    assert summary["study_registration"] == registration and summary["forward_limit"] == CALL_LIMIT
    assert summary["tokenizer"] == file_hash(args.weights / "tokenizer.json")
    assert summary["scored_endpoints"] is False
    assert [row["seed"] for row in summary["histories"]] == [e["seed"] for e in registry["cohorts"]]
    return {
        "training_registration": registration, "dataset": method["dataset"],
        "public_plan": file_hash(args.public_plan),
        "program": file_hash(Path(__file__)),
        "planning_source": file_hash(Path(__file__).with_name("replay_model_process_paid_primary_audit.py")),
        "worker_boundary": file_hash(args.launcher),
        "arms": list(readout_arms(method)),
        "contingency": "Terminal controller failure after all registered training arms sealed successfully",
        "attempts": "reuse completed audits, recover missing readouts separately, never overwrite either record",
        "worker_calls_at_most": CALL_LIMIT,
        "scoring": "verify every physical window, reconstruct the original forecast layout, run the frozen scorer",
        "accounting": "original failure remains visible; each additional worker and inference budget is recorded",
    }


def stopped_failure(study, registry, arms):
    code = study / "controller-exit.txt"
    if not code.is_file():
        raise RuntimeError("The original audit has not recorded a terminal exit.")
    if int(code.read_text()) == 0:
        raise RuntimeError("The original audit already completed successfully.")
    assert not (study / "verification.json").exists()
    pid, tick = map(int, (study / "controller-pid.txt").read_text().split())
    try:
        running = int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19])
    except FileNotFoundError:
        running = None
    assert running != tick, "the registered original controller is still running"
    phases = {"run": {}, "audit": {}}
    for line in (study / "branch-exits.log").read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and arms == (MODE,):
            phase, seed, status = fields
            arm = MODE
        else:
            phase, seed, arm, status = fields
        key = int(seed), arm
        assert key not in phases[phase]
        phases[phase][key] = int(status)
    keys = {(entry["seed"], arm) for entry in registry["cohorts"] for arm in arms}
    assert phases["run"] == dict.fromkeys(keys, 0)
    assert phases["audit"].keys() <= keys
    if phases["audit"] == dict.fromkeys(keys, 0):
        raise RuntimeError("All original readouts are sealed. Score the captured readouts directly.")
    return {key: phases["audit"].get(key) for key in keys}


def readout_plan(args, method, entry, arm, expected, tokenizer):
    folder = run_folder(args.study, entry["seed"], arm)
    assert expected["seed"] == entry["seed"]
    seal = read(folder / "training-seal.json")
    for name in TRAIN_SEALS:
        assert file_hash(folder / name) == seal[name]
    trace = read(folder / "training.json")
    sections = public_sections(args.dataset, method, entry)
    heads = registered_heads(sections, method, trace)
    pinned = expected["sealed_training"].get(arm)
    if pinned is not None:
        assert pinned["seal"] == file_hash(folder / "training-seal.json")
        assert pinned["ordered_checkpoints"] == [heads[section.endpoint] for section in sections]
    windows = physical_windows(sections)
    assert [budget_and_requests(window, tokenizer) for window in windows] == expected["windows"]
    return folder, trace, heads, windows


def reuse_sealed(source, target, *, write):
    incoming = source.resolve(strict=True)
    if write and not target.is_symlink():
        target.symlink_to(incoming)
    assert target.is_symlink() and target.resolve(strict=True) == incoming


def mirror_training(original, destination, trace, *, write):
    if write:
        destination.mkdir(parents=True, exist_ok=True)
    names = (*TRAIN_SEALS, "training-seal.json", "state", *(row["log"] for row in trace["workers"]))
    for name in names:
        reuse_sealed(original / name, destination / name, write=write)


def original_audit(original, windows, tokenizer):
    predictions = read(original / "predictions.json")
    assert predictions["training"] == file_hash(original / "training-seal.json")
    worker(original / "audit", predictions["worker"])
    total = Counter()
    for window in windows:
        answers = {section.endpoint: cases_at(predictions, section.endpoint) for section in window}
        total.update(budget_and_requests(window, tokenizer, answers)["budget"])
    assert dict(total) == predictions["audit_compute"]
    return {"source": "completed original audit", "predictions": file_hash(original / "predictions.json"),
            "audit_compute": dict(total)}


def capture_window(args, method, entry, arm, original, heads, window, directory, number, expected,
                   tokenizer):
    identity = f"audit-{entry['seed']}-{arm}"
    store = SimpleNamespace(root=original / "state")
    launch, denied = workers(args, entry, directory, identity, store, arm,
                             timeout=method.get("worker_timeout", 55))
    rows = []
    started = monotonic_ns()
    with launch.launch(identity) as backend:
        for section in window:
            head = heads[section.endpoint]
            meta, snapshot = payload(original, head)
            assert meta["base"] == backend.base_ref.to_dict()
            backend.restore(snapshot)
            forecast = []
            for batch in batched(section.rows, CASE_BATCH):
                requests = canonical({"cases": [observation(row) for row in batch]}).decode()
                forecast.extend(backend.infer(requests))
            rows.append({"endpoint": section.endpoint, "head": head, "answers": forecast})
    evidence, = launch.evidence(denied)
    forecasts = {section.endpoint: row["answers"] for section, row in zip(window, rows, strict=True)}
    assert budget_and_requests(window, tokenizer, forecasts) == expected
    put(directory / "readout.json", {"number": number, "request": expected, "rows": rows,
                                    "worker": evidence, "elapsed_ns": monotonic_ns() - started})
    put(directory / "seal.json", {"readout.json": file_hash(directory / "readout.json")})


def sealed_window(directory, number, expected):
    seal = read(directory / "seal.json")
    captured = checked(directory / "readout.json", seal["readout.json"])
    assert captured["number"] == number and captured["request"] == expected
    worker(directory, captured["worker"])
    assert captured["worker"]["time_ns"] <= captured["elapsed_ns"]
    return seal["readout.json"], captured


def publish_window(directory, number, expected, capture):
    """Publish a readout only once its content and worker log are both sealed."""
    directory.parent.mkdir(exist_ok=True)
    prefix = f".{directory.name}-attempt-"
    for previous in sorted(directory.parent.glob(prefix + "*")):
        try:
            sealed_window(previous, number, expected)
        except (AssertionError, FileNotFoundError, KeyError, ValueError):
            continue
        previous.rename(directory)
        return
    attempt = Path(mkdtemp(prefix=prefix, dir=directory.parent))
    capture(attempt)
    sealed_window(attempt, number, expected)
    attempt.rename(directory)


def recovered_forecasts(args, method, entry, arm, original, heads, windows, expected, destination, tokenizer):
    train_hash = file_hash(original / "training-seal.json")
    artifacts = []
    notes = []
    expenses = []
    paths = []
    unfinished = []
    for number, (window, spec) in enumerate(zip(windows, expected["windows"], strict=True), 1):
        name = f"window-{number:03d}"
        directory = destination / "audit" / name
        if args.phase == "capture" and not directory.exists():
            publish_window(directory, number, spec, lambda attempt: capture_window(
                args, method, entry, arm, original, heads, window, attempt, number, spec, tokenizer,
            ))
        digest, captured = sealed_window(directory, number, spec)
        artifacts.append(captured["rows"])
        notes.append(captured["worker"] | {"log": f"{name}/{captured['worker']['log']}"})
        expenses.append(captured["elapsed_ns"])
        paths.append(digest)
        for attempt in sorted(directory.parent.glob(f".{name}-attempt-*")):
            unfinished.append({
                "directory": attempt.name,
                "log_sha256": {log.name: file_hash(log) for log in sorted(attempt.glob("worker-*.log"))},
            })
    assert len({note["pid"] for note in notes}) == len(notes)
    reconstructed = reconstruct(heads, windows, artifacts, tokenizer)
    # The frozen verifier consumes its historical schema. The complete window evidence
    # is checked above and recorded with the recovered result.
    reconstructed.update(training=train_hash, worker=notes[0])
    path = destination / "predictions.json"
    if args.phase == "capture" and not path.exists():
        put(path, reconstructed)
    assert read(path) == reconstructed
    return {"source": "bounded-window recovery", "predictions": file_hash(path), "windows": paths,
            "workers": notes, "elapsed_ns": expenses, "unpublished_attempts": unfinished,
            "audit_compute": reconstructed["audit_compute"]}


def run(args, method, registry, specification):
    arms = readout_arms(method)
    failures = stopped_failure(args.study, registry, arms)
    tokenizer = open_tokenizer(args.weights)
    details = []
    write = args.phase == "capture"
    for entry, expected in zip(registry["cohorts"], specification["histories"], strict=True):
        for arm in arms:
            seed = entry["seed"]
            original, trace, heads, windows = readout_plan(args, method, entry, arm, expected, tokenizer)
            destination = run_folder(args.output, seed, arm)
            mirror_training(original, destination, trace, write=write)
            if failures[seed, arm] == 0:
                note = original_audit(original, windows, tokenizer)
                for name in ("predictions.json", "audit"):
                    reuse_sealed(original / name, destination / name, write=write)
            else:
                note = recovered_forecasts(args, method, entry, arm, original, heads, windows, expected,
                                           destination, tokenizer)
            details.append({"seed": seed, "arm": arm, "original_exit": failures[seed, arm], **note})
    evidence = {"plan": file_hash(args.output / "recovery-plan.json"), "readouts": details}
    path = args.output / "physical-audit-evidence.json"
    if args.phase == "capture" and not path.exists():
        put(path, evidence)
    assert read(path) == evidence
    if args.phase == "score":
        verify(args.output, args.dataset)
    print("Audit recovery", args.phase, file_hash(path), flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("register", "capture", "score"))
    for name in ("study", "dataset", "public-plan", "weights", "output"):
        cli.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    for name in ("site", "library"):
        cli.add_argument("--" + name, type=Path, action="append", default=[])
    args = cli.parse_args()
    args.source = (args.study / "source").resolve(strict=True)
    args.launcher = (args.study / "worker-boundary").resolve(strict=True)
    assert Path.cwd() == args.source
    method, registry = inputs(args.study, args.dataset)
    plan = declared_program(args, method, registry)
    path = args.output / "recovery-plan.json"
    if args.phase == "register":
        args.output.mkdir()
        put(path, plan)
        for name in ("registration.json", "method.json"):
            (args.output / name).symlink_to((args.study / name).resolve(strict=True))
        print("Registered physical audit contingency", file_hash(path), flush=True)
        return
    assert read(path) == plan
    for name in ("registration.json", "method.json"):
        reuse_sealed(args.study / name, args.output / name, write=False)
    with (args.output / ".recovery.lock").open("a+b") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run(args, method, registry, read(args.public_plan))


if __name__ == "__main__":
    main()
