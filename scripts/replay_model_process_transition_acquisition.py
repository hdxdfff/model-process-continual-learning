"""Test whether current-state transition coverage recovers useful late feedback."""

from argparse import ArgumentParser
from collections import Counter
from json import loads
from pathlib import Path

from scripts import model_process_private_transfer as transfer
from scripts.audit_model_process_causal_acquisition import WINDOW, approved
from scripts.model_process_cycle_workload import file_hash, put
from scripts.replay_model_process_paid_active_control import checked
from scripts.replay_model_process_paid_evidence import cohort, read
from scripts.replay_model_process_paid_late_slot import (
    ARMS, buy, checked_capture, execute, paired_results, result_for,
)


POLICY = "transition_coverage"
THRESHOLD = 0.5


def coverage_buy(mode, _arm, step, scope, phase_count, purchased, current):
    if buy(mode, ARMS[1], step, scope, phase_count, purchased, current):
        return True
    return (step % WINDOW == 2
            and current.get("unseen_transition_probability", 0) >= THRESHOLD
            and buy(mode, ARMS[0], step, scope, phase_count, purchased, current))


def verify_forecasts_and_calibration(captured, ledger, home, entry, rows):
    """Recompute forecasts using the receipt state present at each decision clock."""
    assert file_hash(home / transfer.ORIGIN_SUPPORT) == entry["origin"]["files"][transfer.ORIGIN_SUPPORT]
    model = transfer.origin_retrieval(home, entry)
    releases = iter(captured["events"])
    due = next(releases, None)
    purchases = {event["step"] for event in captured["events"]}
    counts = Counter()
    assessments = captured.get("assessments", {})
    for step, (row, saved, submission) in enumerate(zip(rows, captured["stream"], ledger["submissions"], strict=True)):
        assert step == row["index"] == submission["step"]
        while due is not None and due["clock"] <= step:
            i = due["step"]
            feedback = loads(ledger["submissions"][i]["receipt"]["verified_target"])
            model.receive(rows[i], feedback)
            due = next(releases, None)
        needs_assessment = step in purchases or str(step) in assessments
        actual = model.infer(row, None, assess_coverage=needs_assessment)
        probability = actual.pop("unseen_transition_probability", None)
        assert actual == saved
        if str(step) in assessments:
            assert abs(assessments[str(step)] - probability) < 1e-12
        if step in purchases:
            packet = loads(submission["receipt"]["verified_target"])
            observed = int(any(key not in model.index for key, _ in transfer.step_observations(row, packet)))
            counts["n"] += 1
            counts["novel_receipts"] += observed
            counts["brier_sum"] += (probability - observed)**2
            counts["confidence_proxy_brier_sum"] += (1.0 - max(actual["digit"]) - observed)**2
            counts["positive_predictions"] += int(probability >= THRESHOLD)
            counts["positive_novel_receipts"] += int(probability >= THRESHOLD and observed)
    assert counts["n"] == len(purchases)
    return dict(counts)


def archived_sources(args, registration, reference_proof):
    comparison = read(args.archived_comparators / "verification.json")
    method = read(args.archived_comparators / "method.json")
    assert comparison["method"] == file_hash(args.archived_comparators / "method.json")
    assert method["reference"] == reference_proof
    assert method["live_study_excluded"] == file_hash(args.excluded_registration)
    assert method["arms"] == list(ARMS)
    assert [h["seed"] for h in comparison["histories"]] == [e["seed"] for e in registration["cohorts"]]
    return comparison


def evaluate(args, registration, method, archived):
    all_captures = []
    for entry in registration["cohorts"]:
        seed = str(entry["seed"])
        folders = {arm: args.archived_comparators / "runs" / seed / arm for arm in ARMS}
        folders[POLICY] = args.output / "runs" / seed / POLICY
        outputs = {arm: checked_capture(folder, method) for arm, folder in folders.items()}
        all_captures.append((entry, folders, outputs))
    scored = []
    seen = set(read(args.reference / "excluded.json"))
    for saved, (entry, folders, outputs) in zip(archived["histories"], all_captures, strict=True):
        home = args.reference / "cohorts" / str(entry["seed"])
        rows, labels, _, held, panels = cohort(home, entry, seen)
        arms = {arm: result_for(method, output, labels, held, panels) for arm, output in outputs.items()}
        assert {arm: arms[arm] for arm in ARMS} == saved["arms"]
        measures = {}
        for arm, folder in folders.items():
            ledger = checked(folder / "ledger.json", read(folder / "seal.json")["ledger.json"])
            measures[arm] = verify_forecasts_and_calibration(outputs[arm], ledger, home, entry, rows)
        scored.append({"seed": entry["seed"], "arms": arms, "transition_coverage_calibration": measures})
    paired = {arm: paired_results(scored, method, (arm, POLICY)) for arm in ARMS}
    target = args.output / "verification.json"
    put(target, {"method": file_hash(args.output / "method.json"), "histories": scored, "paired": paired})
    print("Transition coverage comparison sealed", file_hash(target), flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("register", "capture", "score"))
    for name in ("reference", "excluded-registration", "archived-comparators", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--seed", type=int)
    args = cli.parse_args()
    registration, method, _, identity = approved(args.reference, args.excluded_registration)
    old = archived_sources(args, registration, identity["reference_verification"])
    plan = {
        "design": "retrospective, verified closed-loop comparisons, no new formal test data",
        "reference": identity["reference_verification"], "live_study_excluded": identity["excluded_formal_registration"],
        "archived_comparators": file_hash(args.archived_comparators / "verification.json"),
        "source": file_hash(Path(__file__)),
        "transition_source": file_hash(Path(transfer.__file__)),
        "replay_source": file_hash(Path(__file__).with_name("replay_model_process_paid_late_slot.py")),
        "action": "only retain an otherwise rejected legal late purchase if estimated unseen-transition probability meets threshold",
        "threshold": THRESHOLD,
        "assessment_event": "the paid receipt contains at least one numerical transition key missing at decision time",
        "evaluation": "old registered scopes, scores, 18/24 gate and exact paid-receipt clocks",
    }
    if args.phase == "register":
        args.output.mkdir()
        put(args.output / "method.json", plan)
        print("Registered numeric-coverage policy", file_hash(args.output / "method.json"), flush=True)
        return
    assert read(args.output / "method.json") == plan
    if args.phase == "score":
        assert args.seed is None
        evaluate(args, registration, method, old)
        return
    targets = [entry for entry in registration["cohorts"] if args.seed in (None, entry["seed"])]
    assert targets
    for entry in targets:
        folder = args.output / "runs" / str(entry["seed"]) / POLICY
        if folder.exists():
            checked_capture(folder, method)
        else:
            execute(args, entry, method, POLICY, decide=coverage_buy, assess_transitions=True)


if __name__ == "__main__":
    main()
