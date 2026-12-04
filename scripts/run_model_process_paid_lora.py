"""Run ordinary Online LoRA against pre-registered, delayed paid receipts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from dataclasses import replace
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from json import loads
from os import O_DIRECTORY, close, fsync, open as open_fd
from pathlib import Path
from sys import stderr
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

from model_process import Conflict, ModelProcess, ProcessStore
from model_process.isolated_backend import serve_backend
from model_process.records import TrainingExample
from model_process.store import canonical
from mpbench.h1_workload import LABELS
from mpbench.stream_ledger import open_stream
from scripts.audit_model_process_packed_trace import TRACE_FINAL_PLACEHOLDER
from scripts.check_model_process_qwen_residency import QwenWorkers, worker_present, worker_start_tick
from scripts.model_process_cycle_workload import TASKS, file_hash, put
from scripts.model_process_paid_binding import acquire
from scripts.model_process_private_transfer import LOCAL_DONOR_LOCAL_FIXED, ORIGIN_SUPPORT
from scripts.model_process_paid_rehearsal import ARMS as REHEARSAL_ARMS
from scripts.model_process_paid_rehearsal import KL_WEIGHT, context_digest, rehearsal_context, training_cost
from scripts.model_process_protocol_factor import BASE, DELAY, WIDTH
from scripts.run_model_process_numeric_cell import encode
from scripts.run_model_process_paid_binding import FILES as PAID_FILES
from scripts.run_model_process_paid_binding import SHEETS, SCOPE_LENGTH, assessor, payload
from scripts.run_model_process_protocol_factor import FILES as LORA_FILES
from scripts.run_model_process_protocol_factor import budget, costs, digests, observation, probe
from scripts.run_model_process_step_feedback import best, setup_torch, units
from scripts.verify_model_process_cycle_study import read


MODULE = "scripts.run_model_process_paid_lora"
MODE = "ordinary-online-lora"
PACKED_ARMS = ("terminal-packed-match", "packed-trace")
PACKED_HIDDEN_FINAL = "packed-trace-hidden-final"
PACKED_INPUT_ABLATION = (PACKED_ARMS[1], PACKED_HIDDEN_FINAL)
PACKED_MODES = (*PACKED_ARMS, PACKED_HIDDEN_FINAL)
FILES = dict.fromkeys((*PAID_FILES, *LORA_FILES, "scripts/run_model_process_paid_lora.py",
                       "scripts/verify_model_process_paid_lora.py", "scripts/check_model_process_qwen_residency.py",
                       "scripts/model_process_paid_rehearsal.py", "scripts/audit_model_process_packed_trace.py"))
TRAIN_SEALS = ("training.json", "ledger.json", "warmup.json")
WORKER_FILES = (*SHEETS, ORIGIN_SUPPORT)


def hashes():
    return {name: file_hash(Path(name)) for name in FILES}


def checked(path, digest):
    assert file_hash(path) == digest
    return read(path)


def run_folder(root, seed, mode):
    folder = root / "runs" / str(seed)
    return folder if mode == MODE else folder / mode


def training_design(method):
    return method.get("rehearsal") or method.get("packed_trace") or {}


def packed_context(item, mode):
    context = {"item": item, "packed": mode != PACKED_ARMS[0]}
    if mode == PACKED_HIDDEN_FINAL:
        context["hide_final_input"] = True
    return context


def training_segment_stops(method):
    total = TASKS * method["cycles"]
    window = method.get("resident_window", total)
    return sorted({total // 2, total, *range(window, total, window)})


def midpoint_head(trace, method):
    midpoint = TASKS * method["cycles"] // 2
    return trace["segments"][training_segment_stops(method).index(midpoint)]["head"]


def measured_training(metric):
    cost = training_cost(metric["tokens"], metric["padded"], metric.get("passes", 1))
    if "projection_shape" in metric:
        rows, positions, _ = metric["projection_shape"]
        cost["training_projection_positions"] = rows * positions
    return cost


def warm_reference(root, dataset, entries):
    registration = read(root / "registration.json")
    method = checked(root / "method.json", registration["method"])
    proof = read(root / "verification.json")
    assert proof["verified"] and proof["registration"] == file_hash(root / "registration.json")
    assert method["base"] == BASE and method["dataset"] == file_hash(dataset / "registration.json")
    assert registration["cohorts"] == entries
    snapshots = {}
    for entry in entries:
        folder = run_folder(root, entry["seed"], MODE)
        digest = read(folder / "training-seal.json")
        trace = checked(folder / "training.json", digest["training.json"])
        warmup = checked(folder / "warmup.json", digest["warmup.json"])
        first = trace["first"][0]["head"]
        initial, _ = payload(folder, first)
        assert initial["objects"] == warmup["final"] and initial["state"]["accepted_updates"] == 0
        snapshots[str(entry["seed"])] = {"head": first, "objects": initial["objects"], "warmup": digest["warmup.json"]}
    return {"proof": file_hash(root / "verification.json"), "checkpoints": snapshots}


def register(args):
    data = args.dataset
    origin = read(data / "registration.json")
    base = checked(data / "method.json", origin["method"])
    assert base["acquisition_comparison"]["private_fixed"] == LOCAL_DONOR_LOCAL_FIXED
    count = 1 if base["engineering"] else 3
    packed_arms = ()
    if args.ablate_trace_final_input:
        packed_arms = PACKED_INPUT_ABLATION
    elif args.packed_trace:
        packed_arms = PACKED_ARMS
    if not base["engineering"]:
        manifest = read(args.pilot / "method.json")
        proof = read(args.pilot / "verification.json")
        assert manifest["engineering"] and proof["verified"] and manifest["files"] == hashes()
        assert bool(manifest.get("rehearsal")) == args.matched_replay
        assert tuple(manifest.get("packed_trace", {}).get("arms", ())) == packed_arms
        assert proof["registration"] == file_hash(args.pilot / "registration.json")
    entries = origin["cohorts"][:count]
    method = {
        "dataset": file_hash(data / "registration.json"), "base": BASE, "files": hashes(),
        "engineering": base["engineering"], "cycles": base["cycles"], "histories": count,
        "scope_length": SCOPE_LENGTH, "delay": DELAY, "panel_n": base["panel_n"],
        "pass_count": base["pass_count"], "censor": base["censor"],
        "pilot": None if base["engineering"] else file_hash(args.pilot / "registration.json"),
        "selection": "first three donor-ordered histories in the frozen four-arm registration",
        "receipt_rule": LOCAL_DONOR_LOCAL_FIXED, "prior_receipts": 100,
        "durable_first_prediction": True, "resumable_training": "committed-stream-window-v2",
        "supervision": "canonical digit and submitted symbol in the same receipt; one gradient over two views",
        "budget": budget(base["cycles"]) | {"purchases": base["cycles"], "receipt_calls": base["cycles"]},
    }
    if args.worker_timeout is not None:
        method["worker_timeout"] = args.worker_timeout
    if args.resident_window is not None:
        method["resident_window"] = args.resident_window
    if args.matched_replay:
        added = training_cost([WIDTH, WIDTH], WIDTH)
        for key, value in added.items():
            method["budget"][key] += base["cycles"] * value
        method["rehearsal"] = {
            "arms": REHEARSAL_ARMS, "kl_weight": KL_WEIGHT, "passes": 2,
            "selection": "sample a mature receipt with a stable seed, preferring another protocol scope",
            "teacher": "the earlier first-answer distribution, for views correct under that mature receipt",
            "matched": "equal padded shapes, two passes and one optimizer step, active rank four",
            "warm": warm_reference(args.start_from, data, entries) if args.start_from else None,
        }
        method["supervision"] = "two two-view passes per actual receipt with one optimizer step"
    elif packed_arms:
        method["budget"]["training_projection_positions"] = 2 * WIDTH * base["cycles"]
        method["packed_trace"] = {
            "arms": packed_arms,
            "matched": "same padded inputs, projected logit shape and one optimizer step per receipt",
            "supervision": "full-vocabulary next-token loss; terminal labels or terminal labels plus the authenticated trace",
            "warm": warm_reference(args.start_from, data, entries) if args.start_from else None,
        }
        if args.ablate_trace_final_input:
            method["packed_trace"]["supervision"] = "complete authenticated trace in both arms, with or without the final answer in auxiliary inputs"
            method["packed_trace"]["hidden_final_input"] = TRACE_FINAL_PLACEHOLDER
        method["supervision"] = method["packed_trace"]["supervision"]
    if args.start_from:
        assert args.matched_replay or packed_arms
        method["classification"] = "previously scored stream; causal diagnostic"
    args.output.mkdir()
    put(args.output / "method.json", method)
    put(args.output / "registration.json", {"method": file_hash(args.output / "method.json"), "cohorts": entries})
    print("PAID LORA REGISTERED", file_hash(args.output / "registration.json"), [e["seed"] for e in entries], flush=True)


def inputs(root, dataset):
    reg = read(root / "registration.json")
    method = checked(root / "method.json", reg["method"])
    authoritative = checked(dataset / "registration.json", method["dataset"])
    assert reg["cohorts"] == authoritative["cohorts"][:method["histories"]]
    assert hashes() == method["files"]
    return method, reg


def worker(args):
    from scripts.model_process_protocol_factor_backend import MatchedRehearsalLoRA, PackedTraceLoRA, PlainOnlineLoRA

    assert args.arm in (MODE, *REHEARSAL_ARMS, *PACKED_MODES)
    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("Kernel denied evaluator read", path.name, flush=True, file=stderr)
        else:
            raise AssertionError(f"worker accessed {path.name}")
    torch = setup_torch(args.seed)
    if args.arm in REHEARSAL_ARMS:
        backend = MatchedRehearsalLoRA(args.weights, args.seed, args.arm)
    else:
        kind = PackedTraceLoRA if args.arm in PACKED_MODES else PlainOnlineLoRA
        backend = kind(args.weights, args.seed)
    print("CUDA loaded bytes", torch.cuda.memory_allocated(), flush=True, file=stderr)
    serve_backend(backend)


def workers(args, entry, folder, ident, store, mode=MODE, *, timeout=55, completed_workers=0):
    data = args.dataset / "cohorts" / str(entry["seed"])
    denied = [data / (name if name == ORIGIN_SUPPORT else name + ".json") for name in WORKER_FILES]
    denied.append(store.root / "metadata.sqlite")
    actor = {"seed": entry["origin"]["seed"], "arm": mode}
    launcher = QwenWorkers(folder, args.source.resolve(), denied, {ident: actor}, args,
                           worker_module=MODULE, timeout=timeout, completed_workers=completed_workers)
    return launcher, len(denied)


def warmup(backend, cohort, entry):
    support = checked(cohort / ORIGIN_SUPPORT, entry["origin"]["files"][ORIGIN_SUPPORT])
    assert len(support) == entry["origin"]["prior_updates"] == 100
    initial = digests(backend)
    records = []
    for row in support:
        example = TrainingExample(encode(row["item"]), canonical(row["receipt"]).decode())
        metric = backend.update_fast([example], 1)
        assert metric["source"] == row["receipt"]["id"] and metric["optimizer_steps"] == 1
        records.append(metric)
    current = digests(backend)
    assert current["adapters.safetensors"] != initial["adapters.safetensors"]
    return {"initial": initial, "final": current, "updates": records,
            "support": entry["origin"]["files"][ORIGIN_SUPPORT]}


def restore_warm_start(args, method, entry, backend):
    reference = training_design(method).get("warm")
    if reference is None:
        return warmup(backend, args.dataset / "cohorts" / str(entry["seed"]), entry)
    assert args.start_from is not None and file_hash(args.start_from / "verification.json") == reference["proof"]
    bound = reference["checkpoints"][str(entry["seed"])]
    original = run_folder(args.start_from, entry["seed"], MODE)
    precursor = checked(original / "warmup.json", bound["warmup"])
    initial, state = payload(original, bound["head"])
    assert initial["objects"] == bound["objects"] == precursor["final"]
    assert initial["base"] == backend.base_ref.to_dict() and initial["state"]["accepted_updates"] == 0
    backend.restore(state)
    assert digests(backend) == bound["objects"]
    return precursor


def settle(ledger, process, grade, pending, clock, items, prefixes, released, first, seed, mode, receipted):
    while pending and pending[0] + 1 + DELAY <= clock:
        index = pending.popleft()
        item = items[index]
        task_id = item["task"]["task_id"]
        if index not in receipted:
            receipt_attempt = ledger.begin("verify", {"receipt_calls": 1}, step=index)
            outcome = grade(receipt_attempt)
            ledger.release(receipt_attempt, task_id, {"receipt_calls": 1}, **outcome)
        example = ledger.experience(index)
        reserved = costs(2, training=True)
        if mode in REHEARSAL_ARMS:
            context = rehearsal_context(items, seed, index, released, first,
                                        lambda prior: loads(ledger.experience(prior).target))
            example = replace(example, observation=canonical(context).decode())
            reserved = training_cost([WIDTH] * 4, WIDTH, 2)
        elif mode in PACKED_MODES:
            context = packed_context(item, mode)
            example = replace(example, observation=canonical(context).decode())
            reserved["training_projection_positions"] = 2 * WIDTH
        attempt = ledger.begin("learn", reserved, step=index)
        process.observe(example)
        result = process.learn(example.episode_id, lambda _: {"fixed_schedule": 1.0}, max_drop=0)
        metric = result["metrics"]
        assert result["accepted"] and metric["source"] == task_id and metric["optimizer_steps"] == 1
        if mode in REHEARSAL_ARMS:
            assert metric["context_sha256"] == context_digest(context) and metric["arm"] == mode
        ledger.finish(attempt, measured_training(metric), {"metrics": metric})
        released.append({"clock": clock, "step": index, "head": process.commit, "metric": metric})
        prefixes[item["scope"]].append({"head": process.commit, "settled": len(released)})


def atomic_training_record(path, value):
    """Publish a complete durable record in the same directory as its old version."""
    with NamedTemporaryFile(dir=path.parent, prefix=".training-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            fsync(stream.fileno())
            temporary.replace(path)
            directory = open_fd(path.parent, O_DIRECTORY)
            try:
                fsync(directory)
            finally:
                close(directory)
        finally:
            temporary.unlink(missing_ok=True)


def journal_digest(records):
    return sha256(canonical(records)).hexdigest()


def launch_record(folder, launch, start, stop):
    note = launch.released[-1]
    tick = worker_start_tick(note["pid"])
    if tick is None:
        raise Conflict("the training worker exited before its launch was recorded")
    path = (folder / note["log"]).with_suffix(".started.json")
    atomic_training_record(path, note | {
        "start": start, "stop": stop, "start_tick": tick,
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    })


def unsealed_workers(folder, trace, window, ident):
    known = {note["log"] for key in ("workers", "replaced_workers") for note in trace.get(key, ())}
    logs = sorted(path for path in folder.glob("worker-*.log") if path.name not in known)
    notes = []
    for path in logs:
        record = path.with_suffix(".started.json")
        if not record.is_file():
            raise Conflict(f"cannot establish worker identity for {path.name}")
        note = read(record)
        if (note["log"] != path.name or (note["start"], note["stop"]) != window
                or note["actor"] != ident):
            raise Conflict("worker launch record does not match the current window")
        notes.append(note)
    deadline = monotonic() + 5
    while any(worker_present(note) for note in notes):
        if monotonic() >= deadline:
            raise Conflict("a worker from the unsealed window has yet to exit")
        sleep(.05)
    return notes


def resume_trace(ledger, progress, items, start, stop):
    """Derive the in-memory schedule from committed stream operations."""
    records, state = ledger.records(), ledger.snapshot()
    cursor = state["cursor"]
    submissions, attempts = records["submissions"], records["attempts"]
    expected_clocks = {cursor}
    if cursor == len(items):
        expected_clocks.add(cursor + DELAY)
    if not start <= cursor <= stop or len(submissions) != cursor or state["clock"] not in expected_clocks:
        raise Conflict("the stream position is outside the unsealed training window")
    if progress is not None:
        count = progress.get("attempt_count")
        if count is None:
            raise Conflict("the sealed window lacks the journal length needed for interior recovery")
        prefix = {"submissions": submissions[:start], "attempts": attempts[:count]}
        if len(attempts) < count or journal_digest(prefix) != progress["journal"]:
            raise Conflict("the sealed stream prefix changed")
    ref = state["process"]
    head = ref["head"]
    if ref["status"] == "HIBERNATED" and cursor == stop:
        closing = ledger.store.commit(head)
        if closing["metadata"]["kind"] != "hibernated":
            raise Conflict("the final model head does not seal the active window")
        head = closing["parent"]
    expected = progress["process"]["head"] if progress else (submissions[0]["head"] if cursor else head)
    if progress is None and ledger.store.commit(expected)["metadata"]["kind"] != "spawn":
        raise Conflict("the training stream has no initial model version")

    first, paid, learned, prefixes = [], [], [], defaultdict(list)
    for attempt in attempts:
        step, kind = attempt["step"], attempt["kind"]
        if step is None or attempt["status"] != "done":
            continue
        outcome = attempt["outcome"]
        if step >= start and attempt["head"] != expected:
            raise Conflict("a committed operation uses an unexpected model version")
        if kind == "predict":
            submission = submissions[step]
            answer = outcome.get("prediction")
            if (not isinstance(answer, dict) or submission["attempt"] != attempt["id"]
                    or LABELS[best(answer["code"])] != submission["action"]):
                raise Conflict("the committed first prediction cannot be reconstructed")
            scope, offset = divmod(step, SCOPE_LENGTH)
            if offset == 0:
                prefixes[scope].append({"head": attempt["head"], "settled": len(learned)})
            first.append({"step": step, "head": attempt["head"], "answer": answer})
        elif kind == "probe" and outcome.get("purchase") == step:
            paid.append(step)
        elif kind == "learn":
            due = submissions[step]["release_clock"]
            if due != len(first):
                raise Conflict("a learned receipt does not match its scheduled delivery clock")
            commit = outcome["learned_commit"]
            learned.append({"clock": due, "step": step,
                            "head": commit, "metric": outcome["metrics"]})
            prefixes[items[step]["scope"]].append({"head": commit, "settled": len(learned)})
            if step >= start:
                expected = commit

    if expected != head or [row["step"] for row in first] != list(range(cursor)):
        raise Conflict("the durable stream does not account for the current model version")
    receipted = {row["step"] for row in submissions if row["receipt"] is not None}
    consumed = {row["step"] for row in learned}
    if (len(set(paid)) != len(paid) or len(consumed) != len(learned)
            or not consumed <= receipted <= set(paid)
            or {row["step"] for row in ledger.pending_paid_feedback()} != set(paid) - receipted):
        raise Conflict("the durable purchases, receipts and updates disagree")
    return ({"first": first, "paid": paid, "released": learned, "prefixes": prefixes},
            deque(step for step in paid if step not in consumed), receipted, state)


def training_witness(ledger, cases, purpose):
    entries = [a["outcome"] for a in ledger.records()["attempts"]
               if a["kind"] == "probe" and a["status"] == "done" and a["outcome"].get("purpose") == purpose]
    if not entries:
        return None
    entry, = entries
    answers = entry["answers"]
    if (len(answers) != len(cases) or entry["input"] != sha256(canonical(cases)).hexdigest()
            or entry["response"] != sha256(canonical(answers)).hexdigest()):
        raise Conflict("the recorded hibernation witness does not match its digest")
    return answers


def publish_training_window(folder, ledger, goals, seed, trace):
    state = ledger.snapshot()
    records = ledger.records()
    progress = {
        "goals": goals, "seed": seed, "warmup": file_hash(folder / "warmup.json"),
        "cursor": state["cursor"], "clock": state["clock"], "process": state["process"],
        "journal": journal_digest(records), "attempt_count": len(records["attempts"]), "trace": trace,
    }
    check_training_boundary(ledger, progress)
    atomic_training_record(folder / "training-progress.json", progress)
    return progress


def check_training_boundary(ledger, progress):
    state = ledger.snapshot()
    if (state["cursor"] != progress["cursor"] or state["clock"] != progress["clock"]
            or state["process"] != progress["process"] or journal_digest(ledger.records()) != progress["journal"]
            or ledger.pending_paid_feedback()):
        raise Conflict("the ledger has moved beyond the last sealed training window")
    segment = progress["trace"]["segments"][-1]
    commit = ledger.store.commit(segment["head"])
    if (segment["stop"] != state["cursor"] or segment["head"] != state["process"]["head"]
            or state["process"]["status"] != "HIBERNATED" or commit["objects"] != segment["snapshot"]):
        raise Conflict("the training window does not match the hibernated model")


def finalize_training(folder, ledger, progress):
    check_training_boundary(ledger, progress)
    raw = progress["trace"]
    trace = raw | {"prefixes": {int(scope): rows for scope, rows in raw["prefixes"].items()}}
    artifacts = {"ledger.json": ledger.records(), "training.json": trace}
    for name, value in artifacts.items():
        path = folder / name
        if path.exists():
            assert path.read_bytes() == canonical(value) + b"\n"
        else:
            atomic_training_record(path, value)
    seals = {name: file_hash(folder / name) for name in TRAIN_SEALS}
    seal_path = folder / "training-seal.json"
    if seal_path.exists():
        assert read(seal_path) == seals
    else:
        atomic_training_record(seal_path, seals)


def run(args, method, entry, mode=MODE):
    folder = run_folder(args.output, entry["seed"], mode)
    existing = False
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        if not getattr(args, "resume", False):
            raise
        existing = True
    with (folder / ".training-controller.lock").open("a+b") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise Conflict("the training arm already has a controller") from exc
        run_training(args, method, entry, mode, folder, resume=existing)


def run_training(args, method, entry, mode, folder, *, resume):
    root, seed = args.output, entry["seed"]
    cohort = args.dataset / "cohorts" / str(seed)
    items = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
    assert len(items) == TASKS * method["cycles"]
    ident = f"paid-lora-{seed}" if mode == MODE else f"paid-lora-{seed}-{mode}"
    store = ProcessStore(folder / "state")
    goals = {"registration": file_hash(root / "registration.json"), "arm": mode}
    task_ids = [item["task"]["task_id"] for item in items]
    ledger_args = (store, ident, task_ids, DELAY, method["budget"], goals)
    middle, stops = len(items) // 2, training_segment_stops(method)
    windows = list(zip([0, *stops[:-1]], stops, strict=True))
    progress_path = folder / "training-progress.json"
    trace = {"first": [], "paid": [], "released": [], "segments": [], "prefixes": defaultdict(list), "workers": []}
    pending, receipted, unsealed = deque(), set(), []
    progress = None
    active = None
    witness_case = [observation(items[0])]
    if resume:
        if progress_path.is_file():
            progress = read(progress_path)
            if progress["goals"] != goals or progress["seed"] != seed or progress["warmup"] != file_hash(folder / "warmup.json"):
                raise Conflict("the sealed training registration or warm start changed")
            trace = progress["trace"]
            trace["prefixes"] = defaultdict(list, {int(scope): rows for scope, rows in trace["prefixes"].items()})
            segments = trace["segments"]
            assert [row["stop"] for row in segments] == stops[:len(segments)]
            assert len(trace["first"]) == progress["cursor"] == segments[-1]["stop"]
            assert len(trace["workers"]) == len(segments)
            for note in (*trace["workers"], *trace.get("replaced_workers", ())):
                assert note["reaped"] and file_hash(folder / note["log"]) == note["log_sha256"]
        remaining = windows[len(trace["segments"]):]
        unsealed = unsealed_workers(folder, trace, remaining[0] if remaining else None, ident)
        if not unsealed and progress is None:
            raise Conflict("no durable training window is available to resume")
        with open_stream(*ledger_args, learning_cost=measured_training) as ledger:
            if unsealed:
                start, stop = remaining[0]
                rebuilt, pending, receipted, active = resume_trace(ledger, progress, items, start, stop)
                trace.update(rebuilt)
            else:
                check_training_boundary(ledger, progress)
            if len(trace["segments"]) == len(stops):
                assert len(trace["paid"]) == len(trace["released"]) == method["cycles"]
                finalize_training(folder, ledger, progress)
                return

    completed = trace["workers"]
    replaced_workers = trace.get("replaced_workers", [])
    launch, denied = workers(args, entry, folder, ident, store, mode, timeout=method.get("worker_timeout", 55),
                             completed_workers=len(completed) + len(replaced_workers) + len(unsealed))
    previous_workers = list(launch.evidence(denied, notes=unsealed))
    if previous_workers:
        start, stop = windows[len(trace["segments"])]
        if active["process"]["status"] == "HIBERNATED" and active["cursor"] == stop:
            if pending:
                raise Conflict("the hibernated window still has unsettled purchases")
            with open_stream(*ledger_args, learning_cost=measured_training) as ledger:
                witness = training_witness(ledger, witness_case, "before-hibernation") if stop == middle else None
                if stop == middle and witness is None:
                    raise Conflict("the hibernated midpoint lacks its witness")
                head = active["process"]["head"]
                trace["segments"].append({"stop": stop, "head": head, "snapshot": store.commit(head)["objects"],
                                          "witness": witness, "seconds": None, "spent": active["measured"]})
                completed.append(previous_workers.pop())
                if previous_workers:
                    trace["replaced_workers"] = [*replaced_workers, *previous_workers]
                progress = publish_training_window(folder, ledger, goals, seed, trace)
            active = None
        else:
            trace["replaced_workers"] = [*replaced_workers, *previous_workers]

    first, paid, released, segments, prefixes = (
        trace[key] for key in ("first", "paid", "released", "segments", "prefixes")
    )
    counts = Counter(step // SCOPE_LENGTH for step in paid)

    def purchase(ledger, index, answer):
        scope = items[index]["scope"]
        if acquire(LOCAL_DONOR_LOCAL_FIXED, index, scope, counts[index // SCOPE_LENGTH], paid, answer):
            ledger.purchase_feedback(index)
            paid.append(index)
            pending.append(index)
            counts[index // SCOPE_LENGTH] += 1

    for start, stop in windows[len(segments):]:
        beginning = monotonic()
        with launch.launch(ident) as backend:
            launch_record(folder, launch, start, stop)
            if start or active:
                fresh = store.process(ident)
                process = ModelProcess.resume(store, ident, backend)
                assert process.commit == fresh["head"] and digests(backend) == store.commit(process.commit)["objects"]
            else:
                precursor = restore_warm_start(args, method, entry, backend)
                atomic_training_record(folder / "warmup.json", precursor)
                process = ModelProcess.spawn(store, backend, ident, goals=goals)
            with open_stream(*ledger_args, learning_cost=measured_training) as ledger:
                cursor = ledger.snapshot()["cursor"]
                assert cursor == (active["cursor"] if active else start)
                if start == middle:
                    witness = training_witness(ledger, witness_case, "restored") if active else None
                    if witness is None:
                        witness = probe(process, ledger, witness_case, "restored", retain_response=True)
                    assert witness == segments[-1]["witness"]
                if cursor > start:
                    purchase(ledger, cursor - 1, first[-1]["answer"])
                with assessor(cohort, entry["objects"], store.root / "metadata.sqlite", durable=True) as grade:
                    for index in range(cursor, stop):
                        settle(ledger, process, grade, pending, index, items, prefixes, released, first, seed, mode, receipted)
                        phase, offset = divmod(index, SCOPE_LENGTH)
                        if offset == 0:
                            prefixes[phase].append({"head": process.commit, "settled": len(released)})
                        row = items[index]
                        attempt = ledger.begin("predict", costs(2) | {"first_answers": 1}, step=index)
                        answer, = process.infer(canonical({"cases": [observation(row)]}).decode())
                        action = LABELS[best(answer["code"])]
                        ledger.submit(attempt, encode(row), action,
                                      units(answer["tokens"], answer["padded"]) | {"first_answers": 1},
                                      prediction=answer)
                        first.append({"step": index, "head": process.commit, "answer": answer})
                        purchase(ledger, index, answer)
                    if stop == len(items):
                        ledger.drain_clock()
                    settle(ledger, process, grade, pending, stop + (DELAY if stop == len(items) else 0),
                           items, prefixes, released, first, seed, mode, receipted)
                    assert not pending and not ledger.pending_paid_feedback()
                witness = None
                if stop == middle:
                    witness = training_witness(ledger, witness_case, "before-hibernation") if active else None
                    if witness is None:
                        witness = probe(process, ledger, witness_case, "before-hibernation", retain_response=True)
                snapshot = digests(backend)
                process.hibernate()
                segments.append({"stop": stop, "head": process.commit, "snapshot": snapshot, "witness": witness,
                                 "seconds": round(monotonic() - beginning, 4), "spent": ledger.snapshot()["measured"]})
        completed.extend(launch.evidence(denied, notes=launch.released[-1:]))
        with open_stream(*ledger_args, learning_cost=measured_training) as ledger:
            progress = publish_training_window(folder, ledger, goals, seed, trace)
        active = None
        print("PAID LORA SEGMENT", seed, mode, stop, len(paid), flush=True)
    assert len(paid) == len(released) == method["cycles"]
    with open_stream(*ledger_args, learning_cost=measured_training) as ledger:
        finalize_training(folder, ledger, progress)


def audit(args, method, entry, mode=MODE):
    seed = entry["seed"]
    folder = run_folder(args.output, seed, mode)
    seal = read(folder / "training-seal.json")
    for key in TRAIN_SEALS:
        assert file_hash(folder / key) == seal[key]
    trace = read(folder / "training.json")
    pilot_home = folder / "audit"
    pilot_home.mkdir()
    store = ProcessStore(folder / "state")
    ident = f"paid-lora-{seed}" if mode == MODE else f"paid-lora-{seed}-{mode}"
    launch, denied = workers(args, entry, pilot_home, ident, store, mode,
                             timeout=method.get("worker_timeout", 55))
    cohort = args.dataset / "cohorts" / str(seed)
    panels = checked(cohort / "panel-public.json", entry["objects"]["panel-public"])["panels"]
    held = checked(cohort / "audit-public.json", entry["objects"]["audit-public"])["audit"]
    consumption = Counter()
    with launch.launch(ident) as backend:
        def score(head, rows):
            meta, snapshot = payload(folder, head)
            assert meta["base"] == backend.base_ref.to_dict()
            backend.restore(snapshot)
            first = []
            for offset in range(0, len(rows), 5):
                cases = [observation(row) for row in rows[offset:offset+5]]
                answers = backend.infer(canonical({"cases": cases}).decode())
                lengths = [n for answer in answers for n in answer["tokens"]]
                consumption.update(units(lengths, answers[0]["padded"]))
                first.extend(answers)
            return first
        prefixes = [[score(prefix["head"], rows) for prefix in trace["prefixes"][str(scope)]]
                    for scope, rows in enumerate(panels)]
        old = [row for row in held if row["scope"] < len(panels)//2]
        before = score(midpoint_head(trace, method), old)
        terminal = score(trace["segments"][-1]["head"], held)
    put(folder / "predictions.json", {"training": file_hash(folder / "training-seal.json"),
                                      "prefix": prefixes, "terminal": terminal, "old_before": before,
                                      "audit_compute": dict(consumption), "worker": list(launch.evidence(denied))[0]})
    print("PAID LORA AUDIT SEALED", seed, mode, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("register", "run", "audit", "worker"))
    for name in ("output", "pilot", "dataset", "source", "weights", "launcher", "start-from"):
        cli.add_argument("--"+name, type=Path)
    for name in ("site", "private", "library"):
        cli.add_argument("--"+name, action="append", type=Path, default=[])
    cli.add_argument("--seed", type=int)
    cli.add_argument("--resume", action="store_true", help="resume from the committed stream and model state")
    cli.add_argument("--worker-timeout", type=int, help="positive RPC timeout in seconds, recorded at registration")
    cli.add_argument("--resident-window", type=int,
                     help="maximum first-answer steps per training worker, recorded at registration")
    cli.add_argument("--arm", choices=(MODE, *REHEARSAL_ARMS, *PACKED_MODES))
    design = cli.add_mutually_exclusive_group()
    design.add_argument("--matched-replay", action="store_true")
    design.add_argument("--packed-trace", action="store_true")
    design.add_argument("--ablate-trace-final-input", action="store_true")
    args = cli.parse_args()
    if args.resume and args.phase != "run":
        cli.error("--resume can only be used with run")
    if args.worker_timeout is not None and (args.phase != "register" or args.worker_timeout <= 0):
        cli.error("--worker-timeout is a positive number of seconds supplied at registration")
    if args.resident_window is not None and (
        args.phase != "register" or args.resident_window <= 0 or args.resident_window % TASKS
    ):
        cli.error("--resident-window is a positive multiple of the cycle size, supplied at registration")
    if args.phase == "worker":
        worker(args)
    elif args.phase == "register":
        register(args)
    else:
        method, reg = inputs(args.output, args.dataset)
        assert args.weights.resolve().name == method["base"]
        modes = training_design(method).get("arms", (MODE,))
        assert args.arm is None or args.arm in modes
        for entry in reg["cohorts"]:
            if args.seed not in (None, entry["seed"]):
                continue
            for mode in modes:
                if args.arm not in (None, mode):
                    continue
                if args.phase == "run":
                    run(args, method, entry, mode)
                else:
                    audit(args, method, entry, mode)


if __name__ == "__main__":
    main()
