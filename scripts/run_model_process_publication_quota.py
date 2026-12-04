"""Run real same-quota trajectories with durable candidate menus."""

from argparse import ArgumentParser
from dataclasses import asdict
from functools import partial
from pathlib import Path
from random import Random
from secrets import randbelow, token_hex
from subprocess import check_output

from mpbench.h1_workload import Task, _candidate, _render
from scripts.calibrate_model_process_gate import VERSION as CALIBRATION_VERSION
from scripts.calibrate_model_process_gate import gate_features, log_loss, policy_decision
from scripts.model_process_cycle_workload import LABELS, TASKS, file_hash, fingerprint, put, task_data
from scripts.model_process_publication_quota import (
    ARMS, BOUNDARIES, COHORT_FILES, GEOMETRY_FILES, PINNED_MODEL, VERSION, audit_marks, limits, select, windows,
)
from scripts.run_model_process_cycle_study import cost, cycle_gates, read, rows, run, seals
from scripts.verify_model_process_cycle_study import capture, semantics


FILES = (
    "scripts/model_process_publication_quota.py",
    "scripts/run_model_process_publication_quota.py",
    "scripts/verify_model_process_publication_quota.py",
    "scripts/model_process_cycle_workload.py",
    "scripts/model_process_cycle_backend.py",
    "scripts/run_model_process_cycle_study.py",
    "scripts/verify_model_process_cycle_study.py",
    "scripts/calibrate_model_process_gate.py",
    "scripts/analyze_model_process_cycle_study.py",
    "src/model_process/runtime.py",
    "src/model_process/store.py",
    "src/model_process/records.py",
    "src/model_process/neural.py",
    "src/model_process/supervisor.py",
    "src/mpbench/stream_ledger.py",
    "src/mpbench/h1_workload.py",
    "src/mpbench/h1_evaluator.py",
    "scripts/run_h1_development.py",
    "docs/model-process-publication-quota.md",
)


def reference_geometries(references, extra):
    excluded = set()
    inputs = []
    for root in references:
        registration = read(root / "registration.json")
        inputs.append({"kind": "cohort", "sha256": file_hash(root / "registration.json")})
        for member in registration["cohorts"]:
            directory = root / "cohorts" / str(member["seed"])
            for key, lane in zip(GEOMETRY_FILES, ("stream", "audit"), strict=True):
                file = directory / f"{key}.json"
                assert file_hash(file) == member["objects"][key]
                excluded.update(semantics(row)[1] for row in read(file)[lane])
    if extra:
        method = read(extra / "method.json")
        inputs.append({"kind": "supplementary-public", "sha256": file_hash(extra / "method.json")})
        for member in method["examples"]:
            file = extra / f"public-{member['seed']}.json"
            assert file_hash(file) == member["public"]
            excluded.update(semantics(row["task"])[1] for row in read(file))
    return excluded, inputs


def replace_seen(tasks, truths, past, nonce, stream):
    replaced = expanded = 0
    for position, (task, truth) in enumerate(zip(tasks, truths, strict=True)):
        residue, geometry, family = semantics(task)
        assert geometry == truth["fingerprint"] and family == truth["family"]
        if geometry in past:
            random = Random(f"{VERSION}:{nonce}:{task['task_id']}")
            axis = ("changed" if position % TASKS == 4 else "first") if stream else (
                "gate" if truth["lane"] == "transfer" else "first"
            )
            for attempt in range(20_000):
                match, value, answer = _candidate(random, task["domain"], axis)
                if match != family or answer % len(LABELS) != residue:
                    continue
                extended = task["domain"] == "dsl" and attempt >= 512
                if extended:
                    # Every DSL operation preserves congruence when the start differs by a multiple of four.
                    start, steps = value
                    value = (start + len(LABELS) * random.randrange(3, 23), steps)
                geometry = fingerprint([task["domain"], value])
                if geometry not in past:
                    expanded += int(extended)
                    break
            else:
                raise RuntimeError(f"exhausted distinct {family} geometries")
            task_id = fingerprint([VERSION, nonce, task["task_id"], geometry])[:32]
            body = _render(task["domain"], task["protocol"], value)
            tasks[position] = asdict(Task(task_id, task["cycle"], task["domain"], task["protocol"], body))
            truths[position] = {**truth, "task_id": task_id, "fingerprint": geometry}
            assert semantics(tasks[position]) == (residue, geometry, family)
            replaced += 1
        past.add(geometry)
    return {"replaced": replaced, "expanded_starts": expanded}


def register(root, calibration, references, extra, engineering):
    frozen = check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    if not engineering and frozen:
        raise ValueError("commit all measured code before drawing formal cohorts")
    recipe = read(calibration)
    assert recipe["version"] == CALIBRATION_VERSION
    past, reference = reference_geometries(references, extra)
    excluded = sorted(past)
    assert excluded, "the calibration and previous prospective inputs must be excluded"
    cycles = 8 if engineering else 100
    low = 4_319_800_000 if engineering else 4_319_200_000
    seeds = set()
    until = 1 if engineering else 3
    while len(seeds) < until:
        seeds.add(low + randbelow(500_000))
    assert seeds.isdisjoint(recipe["seeds"])
    nonce = token_hex(24)
    datasets = {seed: task_data(seed, nonce, cycles) for seed in sorted(seeds)}
    replacements = {}
    for seed, (public, truth, _, _) in datasets.items():
        replacements[seed] = {"stream": replace_seen(public["stream"], truth["stream"], past, nonce, True)}
    for seed, (_, _, public, truth) in datasets.items():
        replacements[seed]["audit"] = replace_seen(public["audit"], truth["audit"], past, nonce, False)
    root.mkdir()
    put(root / "excluded.json", excluded)
    with (root / "calibration.json").open("xb") as out:
        out.write(calibration.read_bytes())
    method = {
        "version": VERSION, "base": PINNED_MODEL, "cycles": cycles, "arms": ARMS,
        "budget": limits(cycles), "idle_cost": 3, "boundaries": (3, 8) if engineering else BOUNDARIES,
        "windows": windows(cycles), "candidate_marks": audit_marks(cycles), "human": 0,
        "calibration": file_hash(root / "calibration.json"), "exclusion": file_hash(root / "excluded.json"),
        "reference": reference, "replacement_counts": replacements,
        "files": {name: file_hash(Path(name)) for name in FILES},
    }
    put(root / "method.json", method)
    cohort = []
    for seed, objects in datasets.items():
        home = root / "cohorts" / str(seed)
        home.mkdir(parents=True)
        bound = {}
        for key, value in zip(COHORT_FILES, objects, strict=True):
            path = home / f"{key}.json"
            put(path, value)
            if key in ("evaluator", "audit-private"):
                path.chmod(0o600)
            bound[key] = file_hash(path)
        cohort.append({"seed": seed, "objects": bound})
    put(root / "registration.json", {"method": file_hash(root / "method.json"), "cohorts": cohort})
    print("REGISTERED", file_hash(root / "registration.json"), sorted(seeds), flush=True)


def inputs(root, seed):
    method = read(root / "method.json")
    registered = read(root / "registration.json")
    assert method["version"] == VERSION and registered["method"] == file_hash(root / "method.json")
    assert method["calibration"] == file_hash(root / "calibration.json")
    assert method["files"] == {name: file_hash(Path(name)) for name in FILES}
    cohort, = [row for row in registered["cohorts"] if row["seed"] == seed]
    home = root / "cohorts" / str(seed)
    assert file_hash(home / "public.json") == cohort["objects"]["public"]
    return method, cohort, home


def trial(process, ledger, source, gates, clock, recipe, *, chosen=None, audit=False):
    records = rows(ledger)
    backend = process.backend
    prompts = [records[index]["observation"] for index in gates.values()]
    labels = [records[index]["receipt"]["verified_target"] for index in gates.values()]
    experience = ledger.experience(source)
    example_length = len(backend.tokenize(experience.observation))
    gate_lengths = [len(backend.tokenize(prompt)) for prompt in prompts]
    bill = cost(gate_lengths * 2 + [example_length] * 2, 4, train=example_length)
    attempt = ledger.begin("learn", bill, step=source)
    process.observe(experience)
    before = seals(backend)
    pieces = []
    marks = []
    predicted = {}
    publish = chosen is not None

    def evaluate(model):
        probabilities = model.probabilities(prompts)
        losses = {key: log_loss(values, label)
                  for key, values, label in zip(gates, probabilities, labels, strict=True)}
        pieces.append({"probabilities": probabilities, "losses": losses})
        if audit:
            marks.append(process.store.put(model.snapshot()["adapters.safetensors"]))
        if len(pieces) == 1:
            return {"publication": 0.}
        features = gate_features(pieces[0]["probabilities"], probabilities, labels, experience.target)
        predicted.update(features=features, risk=policy_decision("calibrated", features, recipe)[1],
                         candidate=seals(model))
        if publish:
            assert chosen["before"] == before
            assert chosen["decision"]["candidate"] == predicted["candidate"]
        return {"publication": 0. if publish else -1.}

    result = process.learn(experience.episode_id, evaluate, steps=1, max_drop=0.)
    assert result["accepted"] == publish
    if publish:
        assert result["metrics"] == chosen["result"]["metrics"]
    after = seals(backend)
    assert after == (predicted["candidate"] if publish else before)
    output = {
        "quota_stage": "write" if publish else "offer", "cycle": clock, "source": source,
        "decision": {"action": "linear-adapter", **predicted}, "before": before, "after": after,
        "gate": pieces, "gates": gates, "result": result, "cost": bill, "candidates_for_audit": marks,
    }
    if publish:
        output["chosen_cycle"] = chosen["cycle"]
    ledger.finish(attempt, bill, output)
    return output


def write_cycle(process, ledger, predictions, tasks, cycle, arm, *, method, seed, recipe):
    clock = cycle + 1
    offer = trial(process, ledger, predictions[1]["step"], cycle_gates(tasks, cycle), clock, recipe,
                  audit=clock in method["candidate_marks"])
    if clock not in method["windows"]:
        return offer
    last = max((stop for stop in method["windows"] if stop < clock), default=0)
    menu = [row["outcome"] for row in ledger.records()["attempts"]
            if row["outcome"] and row["outcome"].get("quota_stage") == "offer"
            and last < row["outcome"]["cycle"] <= clock]
    assert [item["cycle"] for item in menu] == list(range(last + 1, clock + 1))
    assert all(item["before"] == offer["before"] for item in menu)
    chosen = select(arm, seed, clock, menu)
    result = trial(process, ledger, chosen["source"], cycle_gates(tasks, cycle), clock, recipe, chosen=chosen)
    return {**offer, "slot": result}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "run", "capture"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--exclude", type=Path, nargs="+")
    parser.add_argument("--supplementary", type=Path)
    parser.add_argument("--engineering", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    if args.phase == "register":
        register(args.study, args.calibration, args.exclude, args.supplementary, args.engineering)
    elif args.phase == "run":
        method = read(args.study / "method.json")
        coefficients = read(args.study / "calibration.json")["coefficients"]
        writer = partial(write_cycle, method=method, seed=args.seed, recipe=coefficients)
        run(args, input_reader=inputs, writer=writer, online_slots=True, experiment=VERSION)
    else:
        capture(args, *inputs(args.study, args.seed), online_slots=True, learning_arm=True)


if __name__ == "__main__":
    main()
