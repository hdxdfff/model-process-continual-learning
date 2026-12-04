"""Run an equal-compute, every-cycle publication reference on the frozen cohort."""

from argparse import ArgumentParser
from functools import partial
from os import link
from pathlib import Path
from shutil import copytree
from subprocess import check_output

from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_publication_quota import VERSION as QUOTA_VERSION
from scripts.run_model_process_candidate_gate import publish
from scripts.run_model_process_cycle_study import cycle_gates, read, run
from scripts.run_model_process_publication_quota import trial
from scripts.verify_model_process_cycle_study import capture


VERSION = "dense-publication-reference-v1"
MARKS = (1, 10, 20, 40, 60, 80, 100)
EXTRA = ("scripts/study_model_process_dense_publication.py",
         "scripts/verify_model_process_dense_publication.py",
         "scripts/run_model_process_candidate_gate.py",
         "docs/model-process-dense-publication-reference.md")


def register(reference, target):
    parent = read(reference / "method.json")
    prior = read(reference / "registration.json")
    assert prior["method"] == file_hash(reference / "method.json") and parent["version"] == QUOTA_VERSION
    files = (*parent["files"], *EXTRA)
    assert not check_output(["git", "status", "--porcelain", "--", *files], text=True).strip()
    assert not (reference / "score.json").exists() or parent["cycles"] == 8
    target.mkdir()
    copytree(reference / "cohorts", target / "cohorts", copy_function=link)
    link(reference / "calibration.json", target / "calibration.json")
    study = {**parent, "version": VERSION, "arms": ["dense"], "candidate_marks": MARKS,
             "reference_registration": file_hash(reference / "registration.json"),
             "files": {name: file_hash(Path(name)) for name in files}}
    put(target / "method.json", study)
    put(target / "registration.json", {"method": file_hash(target / "method.json"), "cohorts": prior["cohorts"]})
    print("REGISTERED", file_hash(target / "registration.json"), flush=True)


def inputs(root, seed):
    method = read(root / "method.json")
    registration = read(root / "registration.json")
    assert method["version"] == VERSION and registration["method"] == file_hash(root / "method.json")
    assert method["files"] == {name: file_hash(Path(name)) for name in method["files"]}
    assert method["calibration"] == file_hash(root / "calibration.json")
    cohort, = [item for item in registration["cohorts"] if item["seed"] == seed]
    home = root / "cohorts" / str(seed)
    assert file_hash(home / "public.json") == cohort["objects"]["public"]
    return method, cohort, home


def step(process, ledger, predictions, tasks, cycle, arm, *, method, recipe):
    ordinary = publish(process, ledger, predictions, tasks, cycle, "all", coefficients=recipe)
    clock = cycle + 1
    if clock not in method["windows"]:
        return ordinary
    placebo = trial(process, ledger, predictions[0]["step"], cycle_gates(tasks, cycle), clock, recipe)
    assert placebo["before"] == placebo["after"] == ordinary["after"]
    return {**ordinary, "placebo": placebo}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "run", "capture"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--until", type=int)
    parser.add_argument("--arm", default="dense", choices=("dense",))
    args = parser.parse_args()
    if args.phase == "register":
        register(args.reference, args.study)
    elif args.phase == "run":
        method = read(args.study / "method.json")
        recipe = read(args.study / "calibration.json")["coefficients"]
        run(args, input_reader=inputs, writer=partial(step, method=method, recipe=recipe),
            online_slots=True, experiment=VERSION)
    else:
        capture(args, *inputs(args.study, args.seed), online_slots=True, learning_arm=True)


if __name__ == "__main__":
    main()
