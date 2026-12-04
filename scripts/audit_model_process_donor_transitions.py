"""Diagnose whether isolated numeric checkpoints lack coverage or compose it poorly."""

from argparse import ArgumentParser
from collections import Counter
from json import loads
from pathlib import Path

import numpy as np
from safetensors.numpy import load

from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_numeric_cell import inputs
from scripts.model_process_private_transfer import StepRetrieval
from scripts.run_model_process_paid_binding import payload
from scripts.run_model_process_numeric_cell import truth_trace
from scripts.verify_model_process_cycle_study import read


ARM = "posterior-fixed5"


def tables(raw):
    native = load(raw)["cell.arithmetic"]
    assert native.shape == (4, 3, 4, 4, 4)
    route = np.full((4, 4), 0.25, dtype=np.float64)
    logits = (route @ native.reshape(4, -1)).reshape(native.shape)
    scale = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return scale / scale.sum(axis=-1, keepdims=True)


def operation(op, operand, value):
    return ((value+operand), (value-operand), (value*operand))[op] % 4


def input_paths(item, rows):
    domain, (initial, moves) = inputs(item)
    assert domain == "dsl" and len(moves) == len(rows) == 4
    belief = np.eye(4)[initial]
    greedy = initial
    for position, (op, operand) in enumerate(moves):
        table = rows[position, op, operand]
        belief = belief @ table
        greedy = int(table[greedy].argmax())
    return belief, greedy


def diagnosed(rows, learned, evidence):
    from scripts.model_process_numeric_cell import DSL

    retrieval = StepRetrieval(evidence)
    diagnosis = Counter()
    per_op = {name: Counter() for name in DSL}
    oracle_missing = learned.copy()
    for index in np.ndindex(learned.shape[:4]):
        _, op, operand, state = index
        targets = retrieval.index.get(("arithmetic", op, operand, state))
        if not targets:
            oracle_missing[index] = np.eye(4)[operation(op, operand, state)]
    for item in rows:
        if item["task"]["domain"] != "dsl":
            continue
        _, (_, moves) = inputs(item)
        target, episode = truth_trace(item)
        visits = episode["residues"]
        keys = [("arithmetic", op, operand, state) for (op, operand), state in zip(moves, visits[:-1], strict=True)]
        guesses = [int(learned[position, op, arg, state].argmax())
                   for position, (_, op, arg, state) in enumerate(keys)]
        support = [key in retrieval.index for key in keys]
        good = [g == t for g, t in zip(guesses, visits[1:], strict=True)]
        probabilities, hard = input_paths(item, learned)
        ready, missing = bool(all(good)), not all(support)
        soft_pass = int(probabilities.argmax()) == target
        corrected, _ = input_paths(item, oracle_missing)
        rag = retrieval.infer(item, None)["digit"]
        diagnosis.update(total=1, soft=int(soft_pass), hard=int(hard==target), exact_on_unseen=int(corrected.argmax()==target),
                         archive=int(max(range(4), key=rag.__getitem__)==target), all_gold_transitions_ready=int(ready),
                         soft_wrong_with_all_ready=int(ready and not soft_pass), any_gold_transition_unseen=int(missing),
                         soft_wrong_with_missing=int(missing and not soft_pass),
                         soft_wrong_all_seen=int(not missing and not soft_pass), all_gold_transitions_seen=int(not missing))
        for (_, op, _, _), seen, correct in zip(keys, support, good, strict=True):
            per_op[DSL[op]].update(steps=1, seen=int(seen), seen_exact=int(seen and correct),
                                  unseen_exact=int(not seen and correct), correct=int(correct))
    return {"episodes": dict(diagnosis), "operators": {name: dict(v) for name, v in per_op.items()}}


def verify_terminal(queries, expected, learned):
    validated = 0
    for item, forecast in zip(queries, expected, strict=True):
        if item["task"]["domain"] == "dsl":
            current, _ = input_paths(item, learned)
            np.testing.assert_allclose(current, forecast["digit"], atol=8e-12, rtol=0)
            validated += 1
    return validated


def diagnose(root):
    register = read(root / "registration.json")
    proof = read(root / "verification.json")
    assert proof["verified"] and proof["registration"] == file_hash(root / "registration.json")
    histories = []
    for cohort in register["cohorts"]:
        seed = cohort["seed"]
        public = root / "cohorts" / str(seed)
        run = root / "runs" / str(seed) / ARM
        filenames = {"source": "public", "panels": "panel-public", "terminal": "audit-public"}
        objects = {}
        for name, source in filenames.items():
            doc = public / (source + ".json")
            assert file_hash(doc) == cohort["objects"][source]
            objects[name] = read(doc)
        for name, sha in read(run / "training-seal.json").items():
            assert file_hash(run / name) == sha
        trace, ledger, predictions = [read(run / name) for name in ("trace.json", "ledger.json", "sealed-predictions.json")]
        assert predictions["train_seal"] == file_hash(run / "training-seal.json")
        source = objects["source"]["stream"]
        pages = [row for group in objects["panels"]["panels"] for row in group]
        result = {}
        for segment in trace["segments"]:
            end, seen = segment["end"], segment["spent"]["purchases"]
            _, state = payload(run, segment["head"])
            learned = tables(state["weights.safetensors"])
            evidence = []
            for release in trace["releases"][:seen]:
                i = release["step"]
                packet = loads(ledger["submissions"][i]["receipt"]["verified_target"])
                assert source[i]["task"]["task_id"] == packet["id"]
                evidence.append({"item": source[i], "receipt": packet})
            metrics = diagnosed(pages, learned, evidence)
            if end == 500:
                metrics["terminal_records_checked"] = verify_terminal(
                    objects["terminal"]["audit"], predictions["terminal"], learned,
                )
            result[str(seen)] = metrics
        histories.append({"seed": seed, "results": result})
    combined = {}
    for stage in ("50", "100"):
        results = [group["results"][stage] for group in histories]
        scopes = Counter()
        all_ops = {name: Counter() for name in ("ADD", "SUB", "MUL")}
        for report in results:
            scopes.update(report["episodes"])
            for name, values in report["operators"].items():
                all_ops[name].update(values)
        combined[stage] = {"episodes": dict(scopes), "operators": {name: dict(v) for name,v in all_ops.items()},
                           "terminal_records_checked": sum(r.get("terminal_records_checked",0) for r in results)}
    return {"registration": proof["registration"], "histories": histories, "combined": combined,
            "scope": "post-hoc use of original sealed donor panels for numerical diagnosis only"}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    output = diagnose(args.root)
    put(args.output, output)
    print(output["combined"])
