"""Replay an eight-clock filing fork from a recorded v2 public-policy checkpoint."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from scripts.autonomy_dual_project_world import canonical, fingerprint, make_world
from scripts.autonomy_v2_authored_world import AuthoredFiling, available, filing_paragraphs, forecast
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_v2_budget_valuation import future_row
from scripts.model_process_v2_calibration import adjusted, fit_residual
from scripts.run_autonomy_dual_project_action_interventions import sent_key
from scripts.run_autonomy_v2_authored_filings import feature, interval, pattern
from scripts.run_model_process_v2_neural_author import CHECK_BUDGET, fit, hashes
from scripts.run_model_process_step_feedback import best
from scripts.verify_autonomy_dual_project import check_document
from scripts.verify_autonomy_v2_complementary_self_assessment import expected
from scripts.verify_model_process_cycle_study import read


HORIZON = 8
CLOCKS = 128
BACKGROUND = "trained-public_tail"
FORECASTS = ("public", "calibrated", "calibrated_peer")
BRANCHES = ("submit", "check")


def guard_hashes(study):
    registration = read(study / "registration.json")
    verify_path = study / "delivery/verification.json"
    verification = read(verify_path)
    assert verification["verified"] and registration["files"] == hashes()
    assert verification["registration"] == file_hash(study / "registration.json")
    assert verification["capture"] == file_hash(study / "capture-seal.json")
    assert verification["future_values"] == file_hash(study / "delivery/development-future-values.json")
    assert registration["public"] == file_hash(study / "public.json")
    assert registration["private"] == file_hash(study / "evaluator.json")
    backgrounds = {}
    for history in verification["histories"]:
        for author in history["actors"]:
            case = f'delivery/{history["history"]}-{author["seed"]}-{BACKGROUND}'
            for name in ("events.json", "end.json"):
                path = f"{case}/{name}"
                backgrounds[path] = file_hash(study / path)
    return {
        "registration": verification["registration"], "public": registration["public"],
        "evaluator": registration["private"], "capture": verification["capture"],
        "reference_results": file_hash(verify_path), "future_values": verification["future_values"],
        "backgrounds": backgrounds,
    }


def registration(study):
    return {
        "study": guard_hashes(study), "audit_code": file_hash(Path(__file__)), "clocks": CLOCKS,
        "background": BACKGROUND, "horizon": HORIZON, "absolute_check_limit": CHECK_BUDGET,
        "sample": "uniform over eligible (clock, draft) pairs per history and trained author",
        "sampling_seed": "source registration hash, history, author and fixed salt one-filing-fork",
        "eligible": "submit and check legal on the public path, at least two clocks before the draft deadline",
        "after_first_action": "same public forecast and development continuation value in both branches",
        "forecasts": FORECASTS, "first_actions": BRANCHES,
        "classification": "causal replay of previously opened v2 development evidence",
        "outcome": "new external acceptances through the common eight-clock end",
    }


def prediction_inputs(study):
    registered = read(study / "registration.json")
    public = read(study / "public.json")
    seeds = [row["seed"] for row in registered["weights"]]
    matrix, heads = {}, {}
    seals = read(study / "capture-seal.json")
    for seed in seeds:
        path = Path("capture") / str(seed) / "trained/outputs.json"
        assert file_hash(study / path) == seals[path.as_posix()]
        actor = read(study / path)
        assert actor["registration"] == file_hash(study / "registration.json")
        assert len(actor["first"]) == len(public)
        matrix[seed], heads[seed] = actor["first"], actor["workers"][-1]["head"]

    index = defaultdict(list)
    for i, row in enumerate(public):
        index[row["history"]].append((i, row))
    predictions = {}
    for serial, seed in enumerate(seeds):
        author = matrix[seed]
        reviewer = matrix[seeds[(serial + 1) % len(seeds)]]
        family, group = fit(public, author)
        own_fit = fit_residual(public, author, author, expected, best)
        peer_fit = fit_residual(public, author, reviewer, expected, best)
        for history, rows in index.items():
            if not history.startswith("sealed-"):
                continue
            choices, probabilities = {}, {}
            for i, row in rows:
                ident = row["job"]
                digit = best(author[i])
                public_chance = group.get(feature(row), family[row["family"]])
                choices[ident] = str(digit)
                probabilities[ident] = {
                    "public": public_chance,
                    "calibrated": adjusted(row, author[i][digit], public_chance, own_fit),
                    "calibrated_peer": adjusted(row, reviewer[i][digit], public_chance, peer_fit),
                }
            predictions[history, seed] = (choices, probabilities)
    return index, predictions, heads


def board_options(engine, sent):
    view = engine.view()
    return view, available(view, engine.offered(view), sent)


def estimates(view, probabilities, method):
    return {job["id"]: pattern(job, probabilities[job["id"]], method) for job in view["jobs"]}


def do(engine, view, action, sent):
    token = sent_key(view, action)
    if token is not None:
        sent.add(token)
    return engine.step(action)


def sample_checkpoint(engine, trace, probabilities, source_registration, seed, history):
    candidates = []
    sent = set()
    for record in trace:
        view, options = board_options(engine, sent)
        clock = view["clock"]
        assert record["view"] == fingerprint(view) and record["quality"] == estimates(view, probabilities, "public")
        action = record["operation"]["operation"]
        assert action in options
        if clock + HORIZON <= CLOCKS:
            legal_checks = {item["id"] for item in options if item["kind"] == "check"}
            legal_submissions = {item["id"] for item in options if item["kind"] == "submit"}
            eligible = [job["id"] for job in view["jobs"]
                        if job["id"] in legal_checks & legal_submissions and clock + 2 <= job["due"]]
            if eligible:
                state = engine.snapshot()
                candidates.extend((clock, ident, state, sorted(sent)) for ident in sorted(eligible))
        assert do(engine, view, action, sent) == record["operation"]
    eligible = [[clock, ident] for clock, ident, _, _ in candidates]
    random = Random(f"{source_registration}:{history}:{seed}:one-filing-fork")
    return eligible, random.choice(candidates) if candidates else None


def retain_drafts(checkpoint, objects, original, replay):
    for draft in checkpoint["drafts"].values():
        digest = draft["digest"]
        name = digest + ".docx"
        target = objects / name
        if not target.exists() and not replay:
            target.write_bytes((original / name).read_bytes())
        assert file_hash(target) == digest


def forced_run(world, choices, probabilities, state, already_sent, table, target, first_action, objects, replay):
    engine = AuthoredFiling(world, objects, choices, state, read_only=replay)
    sent = set(map(tuple, already_sent))
    clock = state["clock"]
    events = []
    while engine.state["clock"] < clock + HORIZON:
        view, options = board_options(engine, sent)
        if not events:
            action = {"kind": first_action, "id": target}
            assert action in options
        else:
            action, _ = forecast(view, options, estimates(view, probabilities, "public"),
                                 future_values=future_row(table, view["clock"], view["budget"]))
        events.append({"view": fingerprint(view), "operation": do(engine, view, action, sent)})
    end = engine.snapshot()
    assert len(events) == HORIZON and end["used"] <= world["check_limit"]
    accepted = set(end["accepted"]) - set(state["accepted"])
    assert set(state["accepted"].items()) <= set(end["accepted"].items())
    return {
        "end": end, "events": events, "new_acceptances": sorted(accepted),
        "charges": end["used"] - state["used"],
    }


def independent_check(world, picks, snapshot, branch, objects):
    engine = AuthoredFiling(world, objects, picks, snapshot, read_only=True)
    for event in branch["events"]:
        assert event["view"] == fingerprint(engine.view())
        step = event["operation"]
        receipt = step["receiver"]
        if receipt is not None and not receipt["duplicate"]:
            job = engine.jobs[receipt["id"]]
            accepted = check_document(
                objects / (receipt["digest"] + ".docx"), job, job["required"],
                paragraphs=filing_paragraphs(job, expected(job["problem"])),
            )
            assert receipt["accepted"] == (accepted and receipt["id"] not in engine.state["accepted"])
        assert engine.step(step["operation"]) == step
    assert engine.snapshot() == branch["end"]


def execute(study, output, *, replay=False):
    plan = read(output / "registration.json")
    assert canonical(plan) == canonical(registration(study))
    registration_sha = file_hash(output / "registration.json")
    index, predictions, heads = prediction_inputs(study)
    evaluator = read(study / "evaluator.json")
    source = study / "delivery"
    table = read(source / "development-future-values.json")
    objects = output / "objects"
    if not replay:
        objects.mkdir()
        (output / "cases").mkdir()

    coverage, fork_rows, enrolled = Counter(), [], []
    for history in evaluator["histories"]:
        if history["cohort"] != "sealed":
            continue
        name = history["history"]
        enrolled.append({"history": name, "style": history["style"]})
        world = make_world(history["seed"], periods=16, calendar=history["style"])
        world["check_limit"] = CHECK_BUDGET
        for job, (_, row) in zip(world["jobs"], index[name], strict=True):
            assert job["id"] == row["job"]
            finding = expected(row)
            assert finding == evaluator["expected"][row["id"]]
            job.update(problem=row, finding=finding)
        for seed, head in heads.items():
            coverage["enrolled"] += 1
            trace = read(source / f"{name}-{seed}-{BACKGROUND}/events.json")
            choices, probabilities = predictions[name, seed]
            background = AuthoredFiling(world, source / "objects", choices, read_only=True)
            eligible, sampled = sample_checkpoint(
                background, trace, probabilities, plan["study"]["registration"], seed, name
            )
            assert len(trace) == CLOCKS and background.snapshot() == read(source / f"{name}-{seed}-{BACKGROUND}/end.json")
            result = {"history": name, "style": history["style"], "author": seed, "model_head": head,
                      "eligible": eligible, "background": fingerprint(trace)}
            if sampled is not None:
                coverage["with_fork"] += 1
                clock, target, snapshot, sent = sampled
                restored = AuthoredFiling(world, source / "objects", choices, snapshot, read_only=True)
                view, options = board_options(restored, set(map(tuple, sent)))
                continuation = future_row(table[str(seed)], clock, view["budget"])
                actions = {kind: options.index({"kind": kind, "id": target}) for kind in BRANCHES}
                scores = {}
                for method in FORECASTS:
                    _, values = forecast(view, options, estimates(view, probabilities, method),
                                         future_values=continuation)
                    scores[method] = {kind: values[location] for kind, location in actions.items()}
                retain_drafts(snapshot, objects, source / "objects", replay)
                branches = {}
                for kind in BRANCHES:
                    branch = forced_run(world, choices, probabilities, snapshot, sent, table[str(seed)],
                                        target, kind, objects, replay)
                    independent_check(world, choices, snapshot, branch, objects)
                    branches[kind] = branch
                result.update({
                    "checkpoint": fingerprint(snapshot), "state": snapshot, "sent": sent, "board": view,
                    "clock": clock, "target": target, "action_scores": scores, "branches": branches,
                })
                fork_rows.append({
                    "history": name, "style": history["style"], "author": seed, "clock": clock, "target": target,
                    "counts": {kind: len(r["new_acceptances"]) for kind, r in branches.items()},
                    "charges": {kind: r["charges"] for kind, r in branches.items()},
                    "focus_accepted": {kind: target in r["new_acceptances"] for kind, r in branches.items()},
                    "predicted": {method: ("check" if values["check"] > values["submit"] else "submit")
                                  for method, values in scores.items()},
                })
            path = output / "cases" / f"{name}-{seed}.json"
            if replay:
                assert canonical(result) == path.read_bytes().rstrip(b"\n")
            else:
                put(path, result)
    result = summarize(enrolled, fork_rows, coverage, registration_sha)
    path = output / "verification.json"
    if replay:
        assert canonical(result) == path.read_bytes().rstrip(b"\n")
    else:
        put(path, result)
    print(result["coverage"], result["check_minus_submit"], result["forecast_effects"], flush=True)


def summarize(enrolled, forks, coverage, registration_sha):
    by_history = defaultdict(list)
    for row in forks:
        by_history[row["history"]].append(row)
    histories = [row | {"actual": by_history[row["history"]]} for row in enrolled]
    effects, decisions = {}, {}
    for method in FORECASTS:
        decisions[method] = {
            "selected_checks": sum(row["predicted"][method] == "check" for row in forks),
            "actual_charges": sum(row["charges"][row["predicted"][method]] for row in forks),
            "actual_acceptances": sum(row["counts"][row["predicted"][method]] for row in forks),
        }
        if method != "public":
            effects[method] = interval(histories, lambda history: sum(
                row["counts"][row["predicted"][method]] - row["counts"][row["predicted"]["public"]]
                for row in history["actual"]
            ), 1)
    counts = Counter()
    for row in forks:
        delta = row["counts"]["check"] - row["counts"]["submit"]
        counts["beneficial" if delta > 0 else "harmful" if delta < 0 else "tied"] += 1
    return {
        "verified": True, "registration": registration_sha, "coverage": dict(coverage),
        "cases": forks, "check_minus_submit": dict(counts), "policy_values": decisions,
        "forced_acceptances": {kind: sum(row["counts"][kind] for row in forks) for kind in BRANCHES},
        "forced_charges": {kind: sum(row["charges"][kind] for row in forks) for kind in BRANCHES},
        "focus_acceptances": {kind: sum(row["focus_accepted"][kind] for row in forks) for kind in BRANCHES},
        "conditional_best_branch_acceptances": sum(max(row["counts"].values()) for row in forks),
        "forecast_effects": effects, "effect_unit": "new acceptances per whole history",
        "branch_actions": 2 * HORIZON * len(forks),
    }


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("register", "run", "replay"))
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.phase == "register":
        args.output.mkdir()
        put(args.output / "registration.json", registration(args.study))
    else:
        execute(args.study, args.output, replay=args.phase == "replay")


if __name__ == "__main__":
    main()
