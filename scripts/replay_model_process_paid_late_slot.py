"""Test one late-slot rule with real delayed receipts on an earlier sealed cohort."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from json import loads
from pathlib import Path
from random import Random

from model_process import ModelProcess, ProcessStore
from mpbench.h1_workload import LABELS
from mpbench.stream_ledger import open_stream
from scripts.audit_model_process_causal_acquisition import SLOTS, WINDOW, approved
from scripts.audit_model_process_paid_binding_effects import diff
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_paid_binding import PaidCell, acquire, cap
from scripts.model_process_private_transfer import ORIGIN_SUPPORT, RETRIEVAL_READS, origin_retrieval
from scripts.model_process_protocol_factor import DELAY
from scripts.replay_model_process_paid_active_control import checked
from scripts.replay_model_process_paid_evidence import attainment, cohort, pick, read, tally
from scripts.run_model_process_paid_binding import SCOPE_LENGTH, assessor, budgets, encode, probe, release_due
from scripts.run_model_process_step_feedback import setup_torch


ARMS = ("registered_active", "threshold_at_both_slots")


def buy(mode, arm, step, scope, phase_count, purchased, current):
    if arm == ARMS[1] and step % WINDOW == 2:
        # Keep the actual clock for the purchase, but reuse this window's early-slot test.
        step -= 2
    return acquire(mode, step, scope, phase_count, purchased, current)


def sealed_panel(home, entry, stream, events, anchors, ledger):
    retrieval = origin_retrieval(home, entry)
    panels = checked(home / "panel-public.json", entry["objects"]["panel-public"])["panels"]
    held = checked(home / "audit-public.json", entry["objects"]["audit-public"])["audit"]

    def score(rows, count):
        while retrieval.next < count:
            step = events[retrieval.next]["step"]
            receipt = loads(ledger["submissions"][step]["receipt"]["verified_target"])
            retrieval.receive(stream[step], receipt)
        assert retrieval.next == count
        return [retrieval.infer(row, None) for row in rows]

    prefix = [[score(rows, position["settled"]) for position in anchors[scope]] for scope, rows in enumerate(panels)]
    return {"prefix": prefix, "terminal": score(held, len(events))}


def original_replayed(root, entry, forecast, panel, purchases, events):
    old = root / "runs" / str(entry["seed"]) / "rag-active5"
    seal = read(old / "training-seal.json")
    trace = checked(old / "trace.json", seal["trace.json"])
    sealed = read(old / "sealed-predictions.json")
    assert sealed["train_seal"] == file_hash(old / "training-seal.json")
    assert purchases == trace["purchased"]
    assert forecast == [row["answer"]["rag"] for row in trace["first"]]
    assert panel["terminal"] == [row["rag"] for row in sealed["terminal"]]
    assert panel["prefix"] == [[[row["rag"] for row in milestone] for milestone in scope]
                               for scope in sealed["prefix"]]
    assert [(e["step"], e["clock"]) for e in events] == [(e["step"], e["clock"]) for e in trace["releases"]]


def execute(args, entry, method, arm, *, decide=buy, assess_transitions=False):
    mode = method["acquisition_comparison"]["retrieval_active"]
    assert mode == "rag-active5"
    seed = entry["seed"]
    home = args.reference / "cohorts" / str(seed)
    stream = checked(home / "public.json", entry["objects"]["public"])["stream"]
    assert file_hash(home / ORIGIN_SUPPORT) == entry["origin"]["files"][ORIGIN_SUPPORT]
    assert len(stream) == method["cycles"] * WINDOW
    folder = args.output / "runs" / str(seed) / arm
    folder.mkdir(parents=True)
    store = ProcessStore(folder / "state")
    identity = f"late-slot-{seed}-{arm}"
    manifest = {"method": file_hash(args.output / "method.json"), "policy": arm}
    setup_torch(entry["origin"]["seed"])
    retrieval = origin_retrieval(home, entry)
    counts = Counter()
    forecast, purchased, events, pending = [], [], [], deque()
    assessments = {}
    anchors = defaultdict(list)
    middle = len(stream) // 2
    witness = None
    with assessor(home, entry["objects"], store.root / "metadata.sqlite", durable=True) as grade:
        for start, stop in ((0, middle), (middle, len(stream))):
            backend = PaidCell(entry["origin"]["seed"], mode)
            if start:
                process = ModelProcess.resume(store, identity, backend)
                assert process.commit == saved_head and backend.snapshot() == saved_state
            else:
                process = ModelProcess.spawn(store, backend, identity, goals=manifest)
            with open_stream(store, identity, [row["task"]["task_id"] for row in stream], DELAY,
                             budgets(method["cycles"], mode, transferred=True), manifest) as ledger:
                assert ledger.snapshot()["cursor"] == start
                if start:
                    assert witness == probe(ledger, process, stream[0])
                for step in range(start, stop):
                    release_due(ledger, process, grade, pending, step, stream, anchors, events, retrieval)
                    phase, offset = divmod(step, SCOPE_LENGTH)
                    if offset == 0:
                        anchors[phase].append({"settled": len(events)})
                    row = stream[step]
                    attempt = ledger.begin("predict", {"predict": 1, "retrieval_reads": RETRIEVAL_READS}, step=step)
                    eligible = (
                        assess_transitions and row["scope"] == phase and offset % WINDOW in SLOTS
                        and (not purchased or purchased[-1] // WINDOW != step // WINDOW)
                        and counts[phase] < cap(mode)
                    )
                    answer = retrieval.infer(row, process.infer(encode(row))["digit"], assess_coverage=eligible)
                    probability = answer.pop("unseen_transition_probability", None)
                    if probability is not None:
                        assessments[step] = probability
                    ledger.submit(attempt, encode(row), LABELS[pick(answer["code"])],
                                  {"predict": 1, "retrieval_reads": answer["reads"]})
                    forecast.append(answer)
                    visible = {"digit": answer["digit"], "binding": retrieval.binding(row["scope"])}
                    if probability is not None:
                        visible["unseen_transition_probability"] = probability
                    if decide(mode, arm, step, row["scope"], counts[phase], purchased, visible):
                        ledger.purchase_feedback(step)
                        counts[phase] += 1
                        purchased.append(step)
                        pending.append(step)
                if stop == len(stream):
                    ledger.drain_clock()
                clock = stop + (DELAY if stop == len(stream) else 0)
                release_due(ledger, process, grade, pending, clock, stream, anchors, events, retrieval)
                assert not pending and not ledger.pending_paid_feedback()
                if start == 0:
                    witness = probe(ledger, process, stream[0])
                    saved_state = backend.snapshot()
                process.hibernate()
                saved_head = process.commit
                if stop == len(stream):
                    records = ledger.records()
                    resources = ledger.snapshot()["measured"]
    assert len(purchased) == len(events) == retrieval.next == resources.get("purchases", 0)
    panel = sealed_panel(home, entry, stream, events, anchors, records)
    if arm == ARMS[0]:
        original_replayed(args.reference, entry, forecast, panel, purchased, events)
    put(folder / "ledger.json", records)
    output = {"stream": forecast, "panel": panel, "events": events, "resources": resources}
    if assess_transitions:
        assert set(purchased) <= assessments.keys()
        output["assessments"] = assessments
    put(folder / "outputs.json", output)
    put(folder / "seal.json", {name: file_hash(folder/name) for name in ("ledger.json", "outputs.json")})
    print("Causal replay sealed", seed, arm, len(purchased), flush=True)


def checked_capture(folder, method):
    seal = read(folder / "seal.json")
    output = checked(folder / "outputs.json", seal["outputs.json"])
    ledger = checked(folder / "ledger.json", seal["ledger.json"])
    completed = Counter(event["kind"] for event in ledger["attempts"] if event["status"] == "done")
    assert completed["predict"] == len(output["stream"]) == method["cycles"] * WINDOW
    assert completed["verify"] == len(output["events"]) == output["resources"]["purchases"]
    return output


def result_for(method, captured, labels, held, panels):
    grouped = defaultdict(Counter)
    for output, label in zip(captured["stream"], labels, strict=True):
        tally(grouped["stream"], output, label)
    for output, label in zip(captured["panel"]["terminal"], held, strict=True):
        tally(grouped[label["lane"]], output, label)
    gates = [attainment(method, scope, predictions, labels)
             for scope, (predictions, labels) in enumerate(zip(captured["panel"]["prefix"], panels, strict=True))]
    assert sum(row["paid"] for row in gates) == captured["resources"]["purchases"]
    return {"scores": dict(grouped), "resources": captured["resources"],
            "paid_to_gate": sum(g["first"] for g in gates),
            "attained": sum(g["hit"] for g in gates),
            "retained_gate": sum(g["terminal_hit"] for g in gates)}


def paired_results(histories, method, arms):
    n = len(histories)
    rng = Random(method["bootstrap_seed"])
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(method["bootstrap_draws"])]
    comparisons = {}
    for group in ("stream", "transfer", "retention"):
        for field in ("digit", "code", "brier_error"):
            columns = [[h["arms"][arm]["scores"][group] for h in histories] for arm in arms]
            baseline, experimental = ([row[field] / row["n"] for row in col] for col in columns)
            comparisons[f"{group}/{field}"] = diff(experimental, baseline, draws)
    baseline, experimental = ([h["arms"][arm]["paid_to_gate"] / method["scopes"] for h in histories] for arm in arms)
    comparisons["auth_to_gate_per_scope"] = diff(experimental, baseline, draws)
    return comparisons


def score(args, registration, method):
    seen = set(read(args.reference / "excluded.json"))
    inputs = [
        (entry, {arm: checked_capture(args.output / "runs" / str(entry["seed"]) / arm, method) for arm in ARMS})
        for entry in registration["cohorts"]
    ]
    histories = []
    for entry, outputs in inputs:
        seed = entry["seed"]
        _, labels, _, held, panels = cohort(args.reference / "cohorts" / str(seed), entry, seen)
        arms = {arm: result_for(method, captured, labels, held, panels) for arm, captured in outputs.items()}
        histories.append({"seed": seed, "arms": arms})
    comparisons = paired_results(histories, method, ARMS)
    put(args.output / "verification.json", {"method": file_hash(args.output / "method.json"),
                                           "histories": histories, "paired": comparisons})
    print("Causal late-slot comparisons sealed", file_hash(args.output / "verification.json"), flush=True)

def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("register", "capture", "score"))
    for name in ("reference", "excluded-registration", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seed", type=int)
    args = cli.parse_args()
    registration, method, _, identity = approved(args.reference, args.excluded_registration)
    plan = {
        "design": "retrospective model-in-loop acquisition diagnostic on the sealed older independent histories",
        "source": file_hash(Path(__file__)), "reference": identity["reference_verification"],
        "live_study_excluded": identity["excluded_formal_registration"],
        "same_origin_receipt_index_and_delayed_evaluator": True,
        "original_policy_must_replay_exactly": True,
        "arms": list(ARMS),
        "intervention": "at the late slot only, use the original early slot gate when any binding is unresolved",
        "analysis": "stream, old skill, new family, actual purchases, and the original 18/24 first gate with censoring",
    }
    if args.phase == "register":
        args.output.mkdir()
        put(args.output / "method.json", plan)
        print("Registered late-slot experiment", file_hash(args.output / "method.json"), flush=True)
        return
    assert read(args.output / "method.json") == plan
    if args.phase == "score":
        assert args.seed is None
        score(args, registration, method)
        return
    targets = [entry for entry in registration["cohorts"] if args.seed in (None, entry["seed"])]
    assert targets
    for entry in targets:
        for arm in ARMS:
            folder = args.output / "runs" / str(entry["seed"]) / arm
            if not folder.exists():
                execute(args, entry, method, arm)
            else:
                seal = read(folder / "seal.json")
                for file, digest in seal.items():
                    assert file_hash(folder / file) == digest


if __name__ == "__main__":
    main()
