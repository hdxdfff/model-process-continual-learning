"""Score old-protocol retention at the midstream and terminal evidence boundaries."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random

from scripts.audit_model_process_paid_binding_effects import diff
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_private_transfer import origin_retrieval
from scripts.replay_model_process_paid_evidence import cohort, loads, read, tally


def retained(folder, entry, data, run, cutoff, *, retrieval):
    stream, _, held, gold, _ = data
    seal = read(run / "training-seal.json")
    for name, digest in seal.items():
        assert file_hash(run / name) == digest
    trace, ledger, tests = (read(run / name) for name in ("trace.json", "ledger.json", "sealed-predictions.json"))
    assert tests["train_seal"] == file_hash(run / "training-seal.json")
    rows = [(row, label, answer) for row, label, answer in zip(held, gold, tests["terminal"], strict=True)
            if row["scope"] < cutoff]
    before, after = Counter(), Counter()
    if retrieval:
        index = origin_retrieval(folder, entry)
        received = iter(trace["releases"])

        def accept(event):
            step = event["step"]
            packet = loads(ledger["submissions"][step]["receipt"]["verified_target"])
            index.receive(stream[step], packet)

        event = next(received, None)
        while event is not None and event["clock"] <= len(stream)//2:
            accept(event)
            event = next(received, None)
        for row, label, _ in rows:
            tally(before, index.infer(row, None), label)
        if event is not None:
            accept(event)
        for event in received:
            accept(event)
        for row, label, expected in rows:
            answer = index.infer(row, None)
            assert answer == expected["rag"]
            tally(after, answer, label)
    else:
        for (_, label, answer), earlier in zip(rows, tests["retention_before"], strict=True):
            tally(before, earlier, label)
            tally(after, answer, label)
    return {"before": before, "after": after}


def summary(root):
    reg, method, proof = (read(root / name) for name in ("registration.json", "method.json", "verification.json"))
    assert proof["verified"] and proof["registration"] == file_hash(root / "registration.json")
    assert reg["method"] == file_hash(root / "method.json")
    plan = method["acquisition_comparison"]
    modes = (plan["private_fixed"], plan["retrieval_fixed"], plan["private_active"], plan["retrieval_active"])
    labels = set(read(root / "excluded.json"))
    histories = []
    for entry, proved in zip(reg["cohorts"], proof["histories"], strict=True):
        seed = str(entry["seed"])
        folder = root / "cohorts" / seed
        data = cohort(folder, entry, labels)
        assert entry["seed"] == proved["seed"]
        arms = {}
        for mode in modes:
            indexed = mode in (plan["retrieval_fixed"], plan["retrieval_active"])
            outcome = retained(folder, entry, data, root / "runs" / seed / mode, method["scopes"]//2, retrieval=indexed)
            if not indexed:
                scores = proved["arms"][mode]["scores"]
                for point, actual in outcome.items():
                    assert all(actual[k] == scores["old-"+point+"/all"][k] for k in ("n", "code", "digit"))
            arms[mode] = outcome
        histories.append({"seed": entry["seed"], "arms": arms})
    n = len(histories)
    rng = Random(method["bootstrap_seed"])
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(method["bootstrap_draws"])]

    def rates(mode, phase, field):
        samples = [history["arms"][mode][phase] for history in histories]
        return [row[field]/row["n"] for row in samples]

    comparisons = {}
    for left, right in zip(modes[::2], modes[1::2], strict=True):
        for field in ("code", "digit"):
            result = {}
            for mode in (left, right):
                result[mode] = diff(rates(mode, "after", field), rates(mode, "before", field), draws)
            result["change_difference"] = diff(result[left]["per_history"], result[right]["per_history"], draws)
            comparisons[left+"/vs/"+right+"/"+field] = result
    return {"registration": proof["registration"], "midpoint_paid_receipts_only": True,
            "comparisons": comparisons, "histories": histories}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    put(args.output, summary(args.root))
