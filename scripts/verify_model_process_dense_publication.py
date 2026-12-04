"""Verify the dense frequency reference with the same physical work ledger."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.analyze_model_process_cycle_study import paired
from scripts.model_process_cycle_workload import TASKS, file_hash, put
from scripts.model_process_publication_quota import ARMS
from scripts.verify_model_process_candidate_gate import approval, insight
from scripts.verify_model_process_cycle_study import check_commit, check_run, read, validate_dataset
from scripts.verify_model_process_publication_quota import FIXED_WORK, check_trial


def check_attempts(folder, rows, method, due, recipe):
    ledger = read(folder / "ledger.json")
    attempts = iter(row for row in ledger["attempts"] if row["kind"] == "learn")
    initial = read(folder / "initial.json")
    last, snapshot = initial["head"], initial["snapshot"]
    state = folder / "state"
    cost = Counter()
    placebos = 0
    for row in rows:
        clock = row["cycle"]
        main = {key: value for key, value in row["update"].items() if key != "placebo"}
        expected = all(ledger["submissions"][r["step"]]["head"] == last for r in row["predictions"])
        assert expected and main["source"] == (clock-1)*TASKS + 1 and main["before"] == snapshot
        approval("all", main, due, recipe)
        attempt = next(attempts)
        assert attempt["outcome"] == {**main, "learned_commit": row["head"]}
        assert attempt["head"] == last and attempt["step"] == main["source"]
        assert attempt["status"] == "done" and attempt["actual"] == main["cost"] == attempt["reserved"]
        assert main["result"]["metrics"]["tokens"] == main["cost"]["train_tokens"]
        assert main["result"]["metrics"]["steps"] == main["result"]["metrics"]["examples"] == 1
        assert main["cost"]["backward_sequences"] == 1
        assert main["after"] == main["decision"]["candidate"]
        commit = check_commit(state, row["head"])
        assert commit["parent"] == last and commit["objects"] == main["after"]
        assert commit["metadata"]["episode_id"] == ledger["submissions"][main["source"]]["task_id"]
        last, snapshot = row["head"], main["after"]
        cost.update(main["cost"])
        if clock in method["windows"]:
            placebo = row["update"]["placebo"]
            attempt = next(attempts)
            assert attempt["head"] == last and placebo["source"] == (clock-1)*TASKS
            assert placebo["before"] == placebo["after"] == snapshot
            assert not placebo["result"]["accepted"] and placebo["result"]["commit"] == last
            check_trial(placebo, clock, due, attempt, recipe)
            placebos += 1
            cost.update(placebo["cost"])
        else:
            assert "placebo" not in row["update"]
        if clock in method["boundaries"]:
            session = read(folder / f"session-{clock:03d}.json")
            checkpoint = check_commit(state, session["head"])
            assert checkpoint["parent"] == last and checkpoint["objects"] == snapshot
            assert session["state"]["accepted_updates"] == clock
            last = session["head"]
    assert placebos == len(method["windows"]) and next(attempts, None) is None
    return dict(cost)


def score(study, reference, primary, output):
    method = read(study / "method.json")
    r = read(study / "registration.json")
    source = read(reference / "registration.json")
    base = read(reference / "method.json")
    matched = read(primary)
    proof = file_hash(reference / "registration.json")
    assert method["reference_registration"] == matched["registration"] == proof
    assert r["method"] == file_hash(study / "method.json") and r["cohorts"] == source["cohorts"]
    assert method["version"] == "dense-publication-reference-v1" and method["arms"] == ["dense"]
    assert method["files"] == {name: file_hash(Path(name)) for name in method["files"]}
    assert all(method[key] == base[key] for key in ("budget", "windows", "boundaries", "calibration", "cycles"))
    assert method["calibration"] == file_hash(study / "calibration.json")
    recipe = read(study / "calibration.json")["coefficients"]
    assert all((study/"runs"/str(member["seed"])/"dense"/"audit-capture.json").is_file() for member in r["cohorts"])
    results = {}
    for item in r["cohorts"]:
        seed = str(item["seed"])
        stream, due, query, truth = validate_dataset(study / "cohorts" / seed, item)
        runs = study/"runs"/seed/"dense"
        report = check_run(runs, method, stream, due, "dense", learning_arm=True)
        blocks = [read(runs / f"cycle-{i:03d}.json") for i in range(1, method["cycles"]+1)]
        initial = read(runs/"initial.json")["snapshot"]
        assert initial == read(reference/"runs"/seed/"risk"/"initial.json")["snapshot"]
        report["actual_training"] = check_attempts(runs, blocks, method, due, recipe)
        report["closed"], _ = insight(runs, method, item, query, truth, stream, blocks, "dense")
        bill = matched["history"][seed]["arms"]["risk"]["cost"]
        assert all(bill[k] == report["cost"][k] for k in FIXED_WORK)
        assert report["learner"]["accepted"] == method["cycles"]
        results[seed] = report
        print("Verified dense",seed,report["correct"],flush=True)
    totals = {"correct":sum(x["correct"] for x in results.values()),
              "questions":sum(x["n"] for x in results.values()),
              "committed":sum(x["learner"]["accepted"] for x in results.values()),
              "cost":dict(sum((Counter(x["cost"]) for x in results.values()),Counter()))}
    terminal = [row["closed"][str(method["cycles"])] for row in results.values()]
    totals.update(closed=sum(x["correct"] for x in terminal),
                  retention=sum(x["retention"]["correct"] for x in terminal),
                  transfer=sum(x["transfer"]["correct"] for x in terminal))
    effects = {f"dense-{arm}": paired(
        [row["correct"] for row in results.values()],
        [matched["history"][seed]["arms"][arm]["correct"] for seed in results], TASKS*method["cycles"])
        for arm in ARMS}
    put(output, {"primary":proof,"registration":file_hash(study/"registration.json"),
                 "totals":totals,"effects":effects,"histories":results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score(args.study, args.reference, args.primary, args.output)
