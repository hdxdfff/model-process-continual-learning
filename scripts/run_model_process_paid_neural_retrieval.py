"""Paired neural readout with and without admissible retrieval on frozen learning trajectories."""

from argparse import ArgumentParser
from collections import Counter
from itertools import batched
from json import loads
from pathlib import Path
from time import monotonic_ns

from model_process.store import canonical
from scripts.audit_model_process_packed_trace import padded_width, trace_suffix
from scripts.check_model_process_qwen_residency import QwenWorkers
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_numeric_cell import inputs as public_geometry
from scripts.model_process_private_transfer import LOCAL_DONOR_LOCAL_FIXED, ORIGIN_SUPPORT
from scripts.model_process_protocol_factor import BASE, WIDTH, prompts
from scripts.run_model_process_paid_binding import SHEETS, payload
from scripts.run_model_process_paid_lora import (
    MODE, MODULE, PACKED_ARMS, WORKER_FILES, inputs, midpoint_head, run_folder, training_design,
)
from scripts.run_model_process_protocol_factor import digests, observation
from scripts.verify_model_process_cycle_study import read
from scripts.verify_model_process_paid_lora import score, worker

VERSION = "model-process-paid-neural-context-readout-v2"
READOUT_WINDOW = 100
FROZEN = "warm-frozen"
STATES = (FROZEN, *PACKED_ARMS)
GROUPS = ("stream", "terminal", "old_before")
TRAIN_SEALS = ("training.json", "ledger.json", "warmup.json")


def checked(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"changed registered object: {path}")
    return read(path)


def paid_inputs(dataset, entry):
    """Read the already independently verified purchase order and delivery clocks."""
    seed = str(entry["seed"])
    cohort = dataset / "cohorts" / seed
    stream = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
    terminal = checked(cohort / "audit-public.json", entry["objects"]["audit-public"])["audit"]
    reference = dataset / "runs" / seed / LOCAL_DONOR_LOCAL_FIXED
    seal = read(reference / "training-seal.json")
    trace = checked(reference / "trace.json", seal["trace.json"])
    ledger = checked(reference / "ledger.json", seal["ledger.json"])
    received = []
    for gross in trace["releases"]:
        index, clock = gross["step"], gross["clock"]
        task, submission = stream[index], ledger["submissions"][index]
        packet = loads(submission["receipt"]["verified_target"])
        assert submission["step"] == index and submission["release_clock"] <= clock
        assert task["scope"] == packet["scope"] and task["task"]["task_id"] == packet["id"]
        assert type(packet["digit"]) is int and type(packet["label"]) is int
        assert 0 <= packet["digit"] < 4 and 0 <= packet["label"] < 4
        received.append((clock, index, task, packet))
    assert [index for _, index, _, _ in received] == trace["purchased"]
    assert all(a[0] <= b[0] for a, b in zip(received, received[1:]))
    assert len(stream) == 500 and len(received) == 100 and len(terminal) == 96
    return stream, terminal, received


def operator_signature(row):
    domain, parts = public_geometry(row)
    if domain == "dsl":
        return tuple(op for op, _ in parts[1])
    return tuple(parts[:2])


def paired_views(row, receipts, clock):
    """Two distinct conditions with two views each in one common padded batch."""
    ordinary = observation(row)
    task = row["task"]
    signature = operator_signature(row)
    current_mapping = {}
    candidates = []
    available_steps = []
    for stamp, index, example, receipt in receipts:
        if stamp > clock:
            break
        assert example["task"]["task_id"] != task["task_id"]
        available_steps.append(index)
        same_scope = example["scope"] == row["scope"]
        if same_scope:
            assert current_mapping.setdefault(receipt["digit"], receipt["label"]) == receipt["label"]
        if example["task"]["domain"] == task["domain"]:
            ordering = (operator_signature(example) == signature, same_scope,
                        example["task"]["protocol"] == task["protocol"], index)
            candidates.append((ordering, example, receipt))
    assert len(set(current_mapping.values())) == len(current_mapping)
    number, letter = prompts(row, sorted(current_mapping.items()))
    retrieved = ""
    chosen_step = None
    if candidates:
        order, example, receipt = max(candidates, key=lambda candidate: candidate[0])
        chosen_step = order[-1]
        suffix, _ = trace_suffix(example, receipt)
        retrieved = (
            "Previously verified example\n"
            f"{example['task']['body']}\n"
            f"Verified value: {receipt['digit']}{suffix}\n\n"
            "Current task\n"
        )
    rag = {"scope": row["scope"], "number": retrieved + number, "letter": retrieved + letter}
    context = {"clock": clock, "released_steps": available_steps,
               "example_step": chosen_step, "mapping": sorted(current_mapping.items())}
    return [ordinary, rag], context


def prompt_width(tokenizer, cases):
    lengths = []
    for case in cases:
        for key, suffix in (("number", "Value: "), ("letter", "Code:")):
            text = tokenizer.apply_chat_template([{"role": "user", "content": case[key]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
            lengths.append(len(tokenizer.encode(text + suffix, add_special_tokens=False)))
    width = padded_width(lengths)
    if not (len(lengths) == 4 and 0 < min(lengths) and width <= WIDTH):
        raise ValueError(f"paired readout exceeds the shared {WIDTH}-token limit: {lengths}")
    return lengths, width


def contexts(dataset, entry, tokenizer):
    stream, terminal, received = paid_inputs(dataset, entry)
    middle = len(stream) // 2
    phases = {
        "stream": [(row, index) for index, row in enumerate(stream)],
        "terminal": [(row, received[-1][0]) for row in terminal],
        "old_before": [(row, middle) for row in terminal if row["scope"] < 10],
    }
    for group, rows in phases.items():
        for index, (row, cutoff) in enumerate(rows):
            cases, context = paired_views(row, received, cutoff)
            lengths, width = prompt_width(tokenizer, cases)
            yield group, index, row, cases, context | {"lengths": lengths, "width": width}


def open_tokenizer(weights):
    from transformers import AutoTokenizer

    assert weights.resolve().name == BASE
    return AutoTokenizer.from_pretrained(str(weights), local_files_only=True)


def registered_contexts(dataset, entries, tokenizer):
    from hashlib import sha256

    summaries = []
    for entry in entries:
        totals = {name: Counter() for name in GROUPS}
        identity = sha256()
        for group, index, row, cases, plan in contexts(dataset, entry, tokenizer):
            comparison = totals[group]
            comparison.update({"paired_queries": 1, "normal_tokens": sum(plan["lengths"][:2]),
                "retrieval_tokens": sum(plan["lengths"][2:]), "padded_positions_per_condition": 2*plan["width"],
                "with_example": int(plan["example_step"] is not None),
                "with_current_mapping": int(bool(plan["mapping"]))})
            comparison["maximum_width"] = max(comparison["maximum_width"], plan["width"])
            identity.update(canonical([group, index, row["task"]["task_id"], plan, cases]))
        summaries.append({"seed": entry["seed"], "contexts": identity.hexdigest(),
                          "accounting": {group: dict(values) for group, values in totals.items()}})
    return summaries


def register(args):
    method, formal = inputs(args.formal, args.dataset)
    assert tuple(training_design(method)["arms"]) == PACKED_ARMS
    reference = read(args.dataset / "verification.json")
    assert reference["verified"] and reference["registration"] == method["dataset"]
    entries = formal["cohorts"]
    plan = registered_contexts(args.dataset, entries, open_tokenizer(args.weights))
    args.output.mkdir()
    options = {
        "version": VERSION, "formal": file_hash(args.formal / "registration.json"),
        "dataset": method["dataset"], "reference": file_hash(args.dataset / "verification.json"),
        "source": file_hash(Path(__file__)), "tokenizer": file_hash(args.weights / "tokenizer.json"),
        "effect_analysis": file_hash(Path(__file__).with_name("audit_model_process_paid_neural_retrieval.py")),
        "states": STATES, "groups": GROUPS, "contexts": plan,
        "readout_window": READOUT_WINDOW,
        "failure_rule": "retain completed windows and withhold scores when any state capture is incomplete",
        "question_and_architecture": "identical, with and without one legally released example and current scope mappings",
        "feedback_release": "independent fixed-purchase reference on the registered clock",
        "warm_frozen": "the common inherited starting adapter before any new training",
        "online": "each arm's actual pre-answer checkpoint, and the actual midpoint or final checkpoint for probes",
        "matched_inference": "one shared four-row forward per state and query; two equally padded rows per condition",
        "training_accounting": "actual archived learning and warmup costs, with zero new training for frozen readout",
    }
    put(args.output / "method.json", options)
    put(args.output / "registration.json", {"method": file_hash(args.output / "method.json"), "cohorts": entries})
    print("REGISTERED MATCHED CONTEXT READOUT", file_hash(args.output / "registration.json"), flush=True)


def design(args):
    reg = read(args.output / "registration.json")
    cfg = checked(args.output / "method.json", reg["method"])
    method, formal = inputs(args.formal, args.dataset)
    assert cfg["version"] == VERSION and cfg["source"] == file_hash(Path(__file__))
    assert cfg["formal"] == file_hash(args.formal / "registration.json") and cfg["dataset"] == method["dataset"]
    assert cfg["reference"] == file_hash(args.dataset / "verification.json")
    assert cfg["tokenizer"] == file_hash(args.weights / "tokenizer.json")
    assert cfg["readout_window"] == READOUT_WINDOW
    assert cfg["effect_analysis"] == file_hash(Path(__file__).with_name("audit_model_process_paid_neural_retrieval.py"))
    assert reg["cohorts"] == formal["cohorts"]
    return reg, cfg, method


def state_requests(formal, method, entry, state):
    arm = PACKED_ARMS[0] if state == FROZEN else state
    folder = run_folder(formal, entry["seed"], arm)
    sealed = read(folder / "training-seal.json")
    trace = checked(folder / "training.json", sealed["training.json"])
    initial = trace["first"][0]["head"]
    live = {
        "stream": [row["head"] for row in trace["first"]],
        "terminal": trace["segments"][-1]["head"],
        "old_before": midpoint_head(trace, method),
    }
    return folder, initial if state == FROZEN else live


def head_for(heads, group, index):
    if isinstance(heads, str):
        return heads
    return heads[group][index] if group == "stream" else heads[group]


def readout_window(backend, source, heads, batch):
    restored, expected = None, None
    rows = []
    for group, index, row, cases, plan in batch:
        head = head_for(heads, group, index)
        if restored != head:
            if expected is not None:
                assert digests(backend) == expected
            manifest, snapshot = payload(source, head)
            assert manifest["base"] == backend.base_ref.to_dict()
            backend.restore(snapshot)
            expected = manifest["objects"]
            assert digests(backend) == expected
            restored = head
        ordinary, retrieved = backend.infer(canonical({"cases": cases}).decode())
        assert ordinary["tokens"] + retrieved["tokens"] == plan["lengths"]
        assert ordinary["padded"] == retrieved["padded"] == plan["width"]
        rows.append([group, index, {"task_id": row["task"]["task_id"], "head": head,
                                    "ordinary": ordinary, "retrieved": retrieved}])
    assert digests(backend) == expected
    return rows


def sealed_windows(directory, registry, seed, state, counts, seals):
    offsets = {}
    total = 0
    for group in GROUPS:
        offsets[group] = total
        total += counts[group]
    first_rows = range(0, total, READOUT_WINDOW)
    results = {group: [] for group in GROUPS}
    pids = set()
    resources = Counter()
    for number, (first, seal) in enumerate(zip(first_rows, seals, strict=True), 1):
        block = checked(directory / f"window-{number:03d}.json", seal)
        assert (block["registration"], block["seed"], block["state"]) == (registry, seed, state)
        assert block["first_row"] == first and len(block["rows"]) == min(READOUT_WINDOW, total - first)
        note = block["worker"]
        assert note["pid"] not in pids and note["log"] == f"worker-{number:03d}.log"
        worker(directory, note)
        assert 0 < note["time_ns"] <= block["elapsed_ns"]
        pids.add(note["pid"])
        resources.update({"worker_loads": 1, "worker_load_ns": note["time_ns"],
                          "window_elapsed_ns": block["elapsed_ns"], "forward_calls": len(block["rows"])})
        for position, (group, index, point) in enumerate(block["rows"], first):
            assert position == offsets[group] + index and index == len(results[group])
            results[group].append(point)
    assert {key: len(value) for key, value in results.items()} == counts
    return results, dict(resources)


def capture(args, method, entry, state, tokenizer, counts):
    source, heads = state_requests(args.formal, method, entry, state)
    directory = args.output / "runs" / str(entry["seed"]) / state
    directory.mkdir(parents=True)
    actor = f"paid-neural-context-{entry['seed']}"
    data = args.dataset / "cohorts" / str(entry["seed"])
    private = [data / (name if name == ORIGIN_SUPPORT else name + ".json") for name in WORKER_FILES]
    private.append(source / "state" / "metadata.sqlite")
    actors = {actor: {"seed": entry["origin"]["seed"], "arm": MODE}}
    launch = QwenWorkers(directory, args.source.resolve(), private, actors, args,
                         worker_module=MODULE, timeout=method.get("worker_timeout", 55))
    registry = file_hash(args.output / "registration.json")
    seals = []
    for number, batch in enumerate(batched(contexts(args.dataset, entry, tokenizer), READOUT_WINDOW), 1):
        started = monotonic_ns()
        with launch.launch(actor) as backend:
            rows = readout_window(backend, source, heads, batch)
        block = directory / f"window-{number:03d}.json"
        put(block, {"registration": registry, "seed": entry["seed"], "state": state,
                    "first_row": READOUT_WINDOW * (number - 1), "rows": rows,
                    "elapsed_ns": monotonic_ns() - started, "worker": list(launch.evidence(len(private)))[-1]})
        seals.append(file_hash(block))
        print("PAIRED CONTEXT WINDOW SEALED", entry["seed"], state, number, len(rows), flush=True)
    groups, resources = sealed_windows(directory, registry, entry["seed"], state, counts, seals)
    put(directory / "predictions.json", {"state": state, "groups": groups, "resources": resources,
                                        "registration": registry, "windows": seals})
    print("PAIRED CONTEXT CAPTURE SEALED", entry["seed"], state, flush=True)

def verified_formal(formal, design):
    data = read(formal / "verification.json")
    assert data["verified"] and data["matched_tensor_shapes"] and data["registration"] == design["formal"]
    return data


def verify(args, reg, cfg, method, tokenizer):
    plan = registered_contexts(args.dataset, reg["cohorts"], tokenizer)
    assert plan == cfg["contexts"]
    formal = verified_formal(args.formal, cfg)
    primary = {row["seed"]: row["arms"] for row in formal["histories"]}
    registry = file_hash(args.output / "registration.json")
    captures = {}
    for entry, history in zip(reg["cohorts"], cfg["contexts"], strict=True):
        seed = entry["seed"]
        counts = {group: history["accounting"][group]["paired_queries"] for group in GROUPS}
        for state in STATES:
            directory = args.output / "runs" / str(seed) / state
            result = read(directory / "predictions.json")
            assert result["state"] == state and result["registration"] == registry
            groups, resources = sealed_windows(directory, registry, seed, state, counts, result["windows"])
            assert groups == result["groups"] and resources == result["resources"]
            captures[seed, state] = groups, resources
    audited = []
    for entry in reg["cohorts"]:
        cohort = args.dataset / "cohorts" / str(entry["seed"])
        stream = checked(cohort / "evaluator.json", entry["objects"]["evaluator"])["stream"]
        terminal = checked(cohort / "audit-private.json", entry["objects"]["audit-private"])["audit"]
        held = checked(cohort / "audit-public.json", entry["objects"]["audit-public"])["audit"]
        gold = {"stream": stream, "terminal": terminal,
                "old_before": [target for row, target in zip(held, terminal, strict=True) if row["scope"] < 10]}
        states = {}
        for state in STATES:
            groups, resources = captures[entry["seed"], state]
            _, heads = state_requests(args.formal, method, entry, state)
            coverage = Counter()
            for group, i, row, cases, context in contexts(args.dataset, entry, tokenizer):
                event = groups[group][i]
                assert event["head"] == head_for(heads, group, i) and event["task_id"] == row["task"]["task_id"]
                left, right = event["ordinary"], event["retrieved"]
                assert left["tokens"] + right["tokens"] == context["lengths"]
                assert left["padded"] == right["padded"] == context["width"]
                if cases[0] == cases[1]:
                    for field in ("code", "digit"):
                        assert all(abs(a - b) < 1.e-6 for a, b in zip(left[field], right[field], strict=True))
                coverage[group] += 1
            result_scores = {}
            for group, labels in gold.items():
                items = groups[group]
                assert len(items) == coverage[group] == len(labels)
                assert [row["task_id"] for row in items] == [row["task_id"] for row in labels]
                result_scores[group] = {
                    mode: score([row[mode] for row in items], labels) for mode in ("ordinary", "retrieved")}
                if group == "terminal":
                    result_scores["transfer"] = {mode: score([row[mode] for row in items], labels, key="transfer")
                        for mode in ("ordinary", "retrieved")}
            result_scores["source_training"] = ({"updates": 0} if state == FROZEN else
                                                 primary[entry["seed"]][state]["resources"]["stream"])
            result_scores["readout_resources"] = resources
            states[state] = result_scores
        audited.append({"seed": entry["seed"], "states": states})
    put(args.output / "verification.json", {"verified": True,
        "registration": file_hash(args.output / "registration.json"), "histories": audited})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("register", "run", "verify"))
    for name in ("dataset", "formal", "output", "weights"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("source", "launcher"):
        cli.add_argument("--" + name, type=Path)
    for name in ("site", "library"):
        cli.add_argument("--" + name, type=Path, action="append", default=[])
    cli.add_argument("--seed", type=int, help="capture only this registered history")
    cli.add_argument("--state", choices=STATES, help="capture only this registered model state")
    args = cli.parse_args()
    if args.phase != "run" and (args.seed is not None or args.state is not None):
        cli.error("--seed and --state apply only to capture runs")
    if args.phase == "register":
        register(args)
        return
    reg, cfg, method = design(args)
    tokenizer = open_tokenizer(args.weights)
    if args.phase == "verify":
        verify(args, reg, cfg, method, tokenizer)
        return
    assert args.launcher is not None and args.source is not None
    assert args.source.resolve() == Path.cwd() == Path(__file__).resolve().parents[1]
    verified_formal(args.formal, cfg)
    assert registered_contexts(args.dataset, reg["cohorts"], tokenizer) == cfg["contexts"]
    if args.seed is not None and args.seed not in {entry["seed"] for entry in reg["cohorts"]}:
        cli.error("--seed must identify a registered history")
    for entry, history in zip(reg["cohorts"], cfg["contexts"], strict=True):
        if args.seed not in (None, entry["seed"]):
            continue
        counts = {group: history["accounting"][group]["paired_queries"] for group in GROUPS}
        for state in STATES:
            if args.state in (None, state):
                capture(args, method, entry, state, tokenizer, counts)


if __name__ == "__main__":
    main()
