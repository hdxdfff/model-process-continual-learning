"""Replay the same step index on the active arm's actual, legally due receipts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from scripts.audit_model_process_paid_binding_effects import diff
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_private_transfer import LOCAL_DONOR_LOCAL_ACTIVE, origin_retrieval
from scripts.model_process_protocol_factor import DELAY
from scripts.replay_model_process_paid_evidence import loads, read, tally


def checked(path, digest):
    assert file_hash(path) == digest
    return read(path)


def replay(root, entry, policy):
    seed = str(entry["seed"])
    folder, run = root / "cohorts" / seed, root / "runs" / seed / policy
    seal = read(run / "training-seal.json")
    trace, ledger = (checked(run / name, seal[name]) for name in ("trace.json", "ledger.json"))
    stream = checked(folder / "public.json", entry["objects"]["public"])["stream"]
    assert len(ledger["submissions"]) == len(stream) == len(trace["first"])
    events = defaultdict(list)
    for step, event in zip(trace["purchased"], trace["releases"], strict=True):
        assert step == event["step"]
        submission = ledger["submissions"][step]
        due = step + 1 + DELAY
        assert submission["step"] == step and submission["release_clock"] == due
        assert event["clock"] == (due if due < len(stream) else len(stream) + DELAY)
        packet = loads(submission["receipt"]["verified_target"])
        assert packet["id"] == submission["task_id"] == stream[step]["task"]["task_id"]
        assert packet["scope"] == event["scope"] == stream[step]["scope"]
        events[event["clock"]].append((stream[step], packet))
    retrieval = origin_retrieval(folder, entry)
    outputs = []
    for i, (row, first) in enumerate(zip(stream, trace["first"], strict=True)):
        assert i == row["index"] == first["index"]
        for observed, packet in events.pop(i, ()):
            retrieval.receive(observed, packet)
        answer = retrieval.infer(row, None)
        if policy == "frozen":
            assert answer == first["answer"]["rag"]
        outputs.append(answer)
    for observed, packet in events.pop(len(stream) + DELAY, ()):
        retrieval.receive(observed, packet)
    assert not events and retrieval.next == len(trace["purchased"])
    held = checked(folder / "audit-public.json", entry["objects"]["audit-public"])["audit"]
    sealed = read(run / "sealed-predictions.json")
    assert sealed["train_seal"] == file_hash(run / "training-seal.json")
    endpoints = [retrieval.infer(row, None) for row in held]
    if policy == "frozen":
        assert endpoints == [answer["rag"] for answer in sealed["terminal"]]
    return outputs, endpoints, trace, sealed


def counts(predictions, truth, group):
    total = Counter()
    for answer, target in zip(predictions, truth, strict=True):
        if group == "stream" or target["lane"] == "transfer":
            tally(total, answer, target)
    return total


def study(root):
    reg, method, verified = (read(root / name) for name in ("registration.json", "method.json", "verification.json"))
    registration = file_hash(root / "registration.json")
    assert verified["verified"] and verified["registration"] == registration
    assert file_hash(root / "method.json") == reg["method"]
    assert not method["engineering"] and method["factorial"]
    fixed = method["strongest_control"]["policy"]
    active = LOCAL_DONOR_LOCAL_ACTIVE
    assert fixed == "frozen"
    histories = []
    for entry, proof in zip(reg["cohorts"], verified["histories"], strict=True):
        assert entry["seed"] == proof["seed"]
        folder = root / "cohorts" / str(entry["seed"])
        fixed_stream, fixed_held, fixed_trace, _ = replay(root, entry, fixed)
        active_stream, active_held, trace, sealed = replay(root, entry, active)
        used = len(trace["purchased"])
        assert used == proof["arms"][active]["resources"]["purchases"]
        assert len(fixed_trace["purchased"]) == proof["arms"][fixed]["resources"]["purchases"]
        first = [row["answer"] for row in trace["first"]]
        groups = {}
        for group, name, key, predictions in (
            ("stream", "evaluator", "stream", (first, active_stream, fixed_stream)),
            ("held", "audit-private", "audit", (sealed["terminal"], active_held, fixed_held)),
        ):
            truth = checked(folder / (name + ".json"), entry["objects"][name])[key]
            names = ("active-local", "active-receipt-retrieval", "fixed-receipt-retrieval")
            results = {name: counts(answers, truth, group) for name, answers in zip(names, predictions, strict=True)}
            scope = "stream/all" if group == "stream" else "held/transfer"
            for name, arm, view in ((names[0], active, scope), (names[2], fixed, "rag-" + scope)):
                expected = proof["arms"][arm]["scores"][view]
                assert all(results[name][field] == expected[field] for field in ("n", "code", "digit"))
            groups[group] = results
        histories.append({"seed": entry["seed"], "active_receipts": used, "groups": groups})
    n = len(histories)
    rng = Random(method["bootstrap_seed"])
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(method["bootstrap_draws"])]
    results = {}
    for group in ("stream", "held"):
        arms = {name: [row["groups"][group][name] for row in histories] for name in histories[0]["groups"][group]}
        result = {"totals": {name: sum(rows, Counter()) for name, rows in arms.items()}}
        for left, right in (("active-local", "active-receipt-retrieval"),
                            ("active-receipt-retrieval", "fixed-receipt-retrieval")):
            result[left + "/vs/" + right] = {
                field: diff([row[field] / row["n"] for row in arms[left]],
                            [row[field] / row["n"] for row in arms[right]], draws)
                for field in ("code", "digit")
            }
        results[group] = result
    return {"registration": registration, "primary": False,
            "active_receipts": sum(row["active_receipts"] for row in histories),
            "results": results, "histories": histories}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    put(args.output, study(args.root))
