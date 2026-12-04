"""Score equal publication slots from sealed predictions and immutable ledgers."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from math import fsum, isclose
from pathlib import Path

from scripts.analyze_model_process_cycle_study import paired, swap_confidence
from scripts.calibrate_model_process_gate import gate_features, log_loss, policy_decision
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash, put
from scripts.model_process_publication_quota import (
    ARMS, BOUNDARIES, PINNED_MODEL, VERSION, audit_marks, limits, select, windows,
)
from scripts.verify_model_process_candidate_gate import common_state, insight
from scripts.verify_model_process_cycle_study import check_commit, check_run, read, semantics, validate_dataset


FIXED_WORK = ("forward_sequences", "forward_padded", "forward_calls", "backward_sequences",
              "backward_padded", "receipt_calls", "retrieved_examples")


def check_trial(item, width, due, ledger_row, recipe):
    source = item["source"]
    assert ledger_row["kind"] == "learn" and ledger_row["step"] == source
    assert ledger_row["status"] == "done" and ledger_row["actual"] == item["cost"] == ledger_row["reserved"]
    assert ledger_row["outcome"] == {**item, "learned_commit": item["result"]["commit"]
                                    if item["result"]["accepted"] else None}
    gates = item["gates"]
    assert gates["current"] == TASKS * (width - 1) + 2
    labels = [due[i]["label"] for i in gates.values()]
    assert all(i + 1 + DELAY <= width * TASKS for i in (source, *gates.values()))
    before, after = [phase["probabilities"] for phase in item["gate"]]
    for phase in item["gate"]:
        expected = {name: log_loss(p, y) for name, p, y in zip(gates, phase["probabilities"], labels, strict=True)}
        assert set(expected) == set(phase["losses"])
        assert all(isclose(value, phase["losses"][key], abs_tol=1e-10) for key, value in expected.items())
    features = gate_features(before, after, labels, due[source]["label"])
    prediction = item["decision"]
    assert prediction["action"] == "linear-adapter"
    assert len(features) == len(prediction["features"])
    assert all(isclose(a, b, rel_tol=0., abs_tol=1e-12) for a, b in zip(features, prediction["features"], strict=True))
    assert isclose(policy_decision("calibrated", features, recipe)[1], prediction["risk"], rel_tol=0., abs_tol=1e-12)
    units = item["cost"]
    assert units["forward_calls"] == 4 and units["forward_sequences"] == 2 * len(gates) + 2
    assert units["backward_sequences"] == 1 and units["backward_padded"] == 320
    assert units["forward_padded"] == 320 * units["forward_sequences"]
    assert item["result"]["metrics"]["tokens"] == units["train_tokens"]
    assert item["result"]["metrics"]["steps"] == item["result"]["metrics"]["examples"] == 1


def check_schedule(folder, blocks, method, stream, due, seed, arm, recipe):
    manifest = read(folder / "ledger.json")
    attempts = iter(row for row in manifest["attempts"] if row["kind"] == "learn")
    state = folder / "state"
    initial = read(folder / "initial.json")
    head, carried = initial["head"], initial["snapshot"]
    accepted = 0
    menu = []
    actions = []
    for row in blocks:
        clock = row["cycle"]
        assert all(manifest["submissions"][item["step"]]["head"] == head for item in row["predictions"])
        result = row["update"]
        offer = {k: v for k, v in result.items() if k != "slot"}
        attempt = next(attempts)
        assert attempt["head"] == head and offer["quota_stage"] == "offer" and offer["cycle"] == clock
        assert offer["source"] == (clock - 1) * TASKS + 1
        assert not offer["result"]["accepted"] and offer["result"]["commit"] == head
        assert offer["before"] == offer["after"] == carried
        check_trial(offer, clock, due, attempt, recipe)
        if offer["candidates_for_audit"]:
            assert offer["candidates_for_audit"][1] == offer["decision"]["candidate"]["adapters.safetensors"]
        menu.append(offer)
        if clock in method["windows"]:
            chosen = select(arm, seed, clock, menu)
            write = result["slot"]
            attempt = next(attempts)
            assert attempt["head"] == head and write["quota_stage"] == "write" and write["cycle"] == clock
            assert write["source"] == chosen["source"] and write["chosen_cycle"] == chosen["cycle"]
            assert write["before"] == chosen["before"] == carried
            assert write["result"]["metrics"] == chosen["result"]["metrics"]
            assert write["after"] == write["decision"]["candidate"] == chosen["decision"]["candidate"]
            assert write["result"]["accepted"] and not write["candidates_for_audit"]
            check_trial(write, clock, due, attempt, recipe)
            commit = check_commit(state, write["result"]["commit"])
            assert commit["parent"] == head and commit["objects"] == write["after"]
            assert commit["metadata"]["episode_id"] == stream[write["source"]]["task_id"]
            accepted += 1
            head, carried = write["result"]["commit"], write["after"]
            crossed = any(chosen["cycle"] <= boundary < clock for boundary in method["boundaries"])
            actions.append({"slot": clock, "choice": chosen["cycle"], "risk": chosen["decision"]["risk"], "crossed": crossed})
            menu = []
        else:
            assert "slot" not in result
        assert row["head"] == head
        if clock in method["boundaries"]:
            saved = read(folder / f"session-{clock:03d}.json")
            marker = check_commit(state, saved["head"])
            assert marker["parent"] == head and marker["objects"] == carried
            assert saved["state"]["accepted_updates"] == accepted
            head = saved["head"]
    assert not menu and next(attempts, None) is None and accepted == len(method["windows"])
    return actions


def diagnostics(history, candidates, paired_actions, method):
    by_cycle = {row["cycle"]: row for row in candidates}
    beginning = 1
    decisions = []
    for action in paired_actions:
        end, chosen = action["slot"], action["choice"]
        offered = list(range(beginning, end + 1))
        beginning = end + 1
        if not all(i in by_cycle for i in offered):
            continue
        scores = [by_cycle[i]["risk"] for i in offered]
        picked = by_cycle[chosen]
        decisions.append({
            "slot": end, "choice": chosen, "worst_nll_delta": picked["risk"],
            "mean_uniform_risk": round(fsum(scores) / len(scores), 12),
            "minimum_risk": min(scores), "minimum_hit": picked["risk"] == min(scores),
            "held_delta_correct": picked["delta_correct"],
            "predicted_choice": min(offered, key=lambda i: (history[i-1]["update"]["decision"]["risk"], i)),
        })
    assert len(decisions) == (1 if method["cycles"] == 8 else 2)
    return decisions


def score(root, output):
    method = read(root / "method.json")
    registered = read(root / "registration.json")
    assert registered["method"] == file_hash(root / "method.json")
    assert method["base"] == PINNED_MODEL and method["version"] == VERSION and method["human"] == 0
    cycles, count = method["cycles"], len(registered["cohorts"])
    assert method["arms"] == list(ARMS) and method["windows"] == list(windows(cycles))
    assert method["boundaries"] == ([3, 8] if cycles == 8 else list(BOUNDARIES))
    assert method["candidate_marks"] == audit_marks(cycles) and method["budget"] == limits(cycles)
    assert count == (1 if cycles == 8 else 3)
    assert method["files"] == {name: file_hash(Path(name)) for name in method["files"]}
    assert method["calibration"] == file_hash(root / "calibration.json")
    assert method["exclusion"] == file_hash(root / "excluded.json")
    previous = read(root / "excluded.json")
    assert previous == sorted(set(previous)) and method["reference"]
    seen = set(previous)
    fitted = read(root / "calibration.json")
    registered_seeds = [item["seed"] for item in registered["cohorts"]]
    assert len(set(registered_seeds)) == count and set(registered_seeds).isdisjoint(fitted["seeds"])
    directory = root / "runs"
    assert all((directory / str(seed) / arm / "audit-capture.json").is_file()
               for seed in registered_seeds for arm in ARMS), "freeze every prediction before opening labels"
    results = {}
    for entry in registered["cohorts"]:
        seed = entry["seed"]
        stream, due, probes, truth = validate_dataset(root / "cohorts" / str(seed), entry)
        assert len(stream) == TASKS * cycles and len(probes) == 32
        for item in (*stream, *probes):
            key = semantics(item)[1]
            assert key not in seen
            seen.add(key)
        folders = {arm: directory / str(seed) / arm for arm in ARMS}
        histories = {arm: [read(path / f"cycle-{i:03d}.json") for i in range(1, cycles + 1)]
                     for arm, path in folders.items()}
        group = {}
        starting = []
        last_held = {}
        for arm, folder in folders.items():
            starting.append(read(folder / "initial.json")["snapshot"])
            values = check_run(folder, method, stream, due, arm, learning_arm=True)
            values["promotions"] = check_schedule(folder, histories[arm], method, stream, due, seed, arm, fitted["coefficients"])
            values["independent"], candidates = insight(folder, method, entry, probes, truth, stream, histories[arm], arm)
            values["menus"] = diagnostics(histories[arm], candidates, values["promotions"], method)
            capture = read(folder / "audit-capture.json")
            last_held[arm] = capture["predictions"][str(cycles)]["forecasts"]
            assert values["cost"]["backward_sequences"] == cycles + len(method["windows"])
            group[arm] = values
        assert starting.count(starting[0]) == len(ARMS)
        bill = {tuple(group[arm]["cost"][key] for key in FIXED_WORK) for arm in ARMS}
        assert len(bill) == 1
        shared = {a+"-"+b: common_state([histories[a], histories[b]]) for a, b in combinations(ARMS, 2)}
        assert min(shared.values()) >= method["windows"][0]
        labels = [row["label"] for row in truth]
        sibling = {a+"-"+b: round(.5*(swap_confidence(last_held[a], last_held[b], labels) +
                                     swap_confidence(last_held[b], last_held[a], labels)), 10)
                   for a, b in combinations(ARMS, 2)}
        results[str(seed)] = {"arms": group, "common_candidates": shared, "swapped_brier_gain": sibling}
        print("Verified", seed, {arm: row["correct"] for arm, row in group.items()}, flush=True)
    summaries = [row["arms"] for row in results.values()]
    totals = {}
    for arm in ARMS:
        rows = [row[arm] for row in summaries]
        menus = [menu for row in rows for menu in row["menus"]]
        totals[arm] = {
            "correct": sum(row["correct"] for row in rows), "questions": sum(row["n"] for row in rows),
            "published": sum(len(row["promotions"]) for row in rows),
            "published_across_resume": sum(a["crossed"] for row in rows for a in row["promotions"]),
            "closed_initial": sum(row["independent"]["0"]["correct"] for row in rows),
            "closed_terminal": sum(row["independent"][str(cycles)]["correct"] for row in rows),
            "retention": sum(row["independent"][str(cycles)]["retention"]["correct"] for row in rows),
            "transfer": sum(row["independent"][str(cycles)]["transfer"]["correct"] for row in rows),
            "brier": round(fsum(row["confidence_brier"] for row in rows) / len(rows), 10),
            "cost": dict(sum((Counter(row["cost"]) for row in rows), Counter())),
            "menus": len(menus), "held_best": sum(row["minimum_hit"] for row in menus),
            "held_risk_minus_uniform": round(fsum(row["worst_nll_delta"]-row["mean_uniform_risk"] for row in menus)/len(menus), 12),
        }
    effects = {f"risk-{arm}": paired([x["risk"]["correct"] for x in summaries],
                                     [x[arm]["correct"] for x in summaries], TASKS*cycles)
               for arm in ("uniform", "latest")}
    put(output, {"registration": file_hash(root / "registration.json"), "cycles": cycles,
                 "previous_geometry_count": len(previous), "new_geometry_count": len(seen)-len(previous),
                 "history": results, "totals": totals, "effects": effects})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score(args.study, args.output)
