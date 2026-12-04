"""Compare independently scored ordinary and packed Online LoRA on identical histories."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import file_digest
from itertools import product
from json import dumps, loads
from pathlib import Path
from statistics import mean


ORDINARY = "ordinary-online-lora"
PACKED = ("terminal-packed-match", "packed-trace")
GROUPS = ("stream", "transfer", "old_before", "old_after")
PAIRED = ((PACKED[0], ORDINARY), (PACKED[1], ORDINARY), (PACKED[1], PACKED[0]))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked(path, mark):
    if digest(path) != mark:
        raise ValueError(f"Hash differs for {path}")
    return loads(path.read_bytes())


def sealed(root):
    mark = digest(root / "registration.json")
    registry = checked(root / "registration.json", mark)
    method = checked(root / "method.json", registry["method"])
    score = loads((root / "verification.json").read_bytes())
    assert score["verified"] and score["registration"] == mark and score["dataset"] == method["dataset"]
    assert score["engineering"] == method["engineering"]
    assert [item["seed"] for item in score["histories"]] == [entry["seed"] for entry in registry["cohorts"]]
    return mark, registry, method, score


def facts(folder):
    seal = loads((folder / "training-seal.json").read_bytes())
    train = checked(folder / "training.json", seal["training.json"])
    warm = checked(folder / "warmup.json", seal["warmup.json"])
    forecast = loads((folder / "predictions.json").read_bytes())
    assert forecast["training"] == digest(folder / "training-seal.json")
    schedule = [(event["step"], event["clock"]) for event in train["released"]]
    assert [step for step, _ in schedule] == train["paid"]
    return schedule, warm, forecast["audit_compute"]


def comparison(rows, arm, reference):
    summary = {}
    for group in GROUPS:
        metrics = {}
        for target in ("code", "digit"):
            deltas = []
            for history in rows:
                a = history["arms"][arm][group]
                b = history["arms"][reference][group]
                assert a["n"] == b["n"] and a["n"] > 0
                deltas.append(Fraction(100 * (a[target] - b[target]), a["n"]))
            total = sum(deltas)
            tails = sum(abs(sum(sign * value for sign, value in zip(signs, deltas, strict=True))) >= abs(total)
                        for signs in product((-1, 1), repeat=len(deltas)))
            metrics[target] = {"per_history_pp": list(map(float, deltas)), "mean_pp": float(total / len(deltas)),
                               "exact_two_sided_p": tails / 2**len(deltas)}
        metrics["mean_brier_delta"] = mean(
            (row["arms"][arm][group]["brier_error"] - row["arms"][reference][group]["brier_error"])
            / row["arms"][arm][group]["n"] for row in rows
        )
        summary[group] = metrics
    return {"arm": arm, "reference": reference, "groups": summary}


def compare(ordinary, packed):
    old_id, old_registry, old_method, old = sealed(ordinary)
    new_id, new_registry, new_method, new = sealed(packed)
    if old["dataset"] != new["dataset"] or old_registry["cohorts"] != new_registry["cohorts"]:
        raise ValueError("The ordinary and packed arms were evaluated on different registered histories.")
    assert "packed_trace" not in old_method and "rehearsal" not in old_method
    assert new["matched_tensor_shapes"] and tuple(new_method["packed_trace"]["arms"]) == PACKED
    for name in ("base", "cycles", "scope_length", "receipt_rule", "delay", "prior_receipts"):
        assert old_method[name] == new_method[name]

    histories = []
    for control, paired in zip(old["histories"], new["histories"], strict=True):
        seed = control["seed"]
        assert paired["seed"] == seed
        arms = {ORDINARY: control, **paired["arms"]}
        source = ordinary / "runs" / str(seed)
        schedule, warm, audit_compute = facts(source)
        for name in PACKED:
            assert facts(packed / "runs" / str(seed) / name) == (schedule, warm, audit_compute)
            assert paired["arms"][name]["resources"]["prior"] == control["resources"]["prior"]
        stream = control["resources"]["stream"]
        assert len(schedule) == stream["purchases"] == old_method["cycles"]
        keys = ("first_answers", "receipt_calls", "purchases", "forward_calls", "forward_sequences",
                "backward_sequences")
        for data in arms.values():
            measured = data["resources"]["stream"]
            assert all(measured[k] == stream[k] for k in keys)
            assert measured["forward_tokens"] - measured["train_tokens"] == stream["forward_tokens"] - stream["train_tokens"]
            assert data["resources"]["audit"] == audit_compute
        rows = {}
        for name, result in arms.items():
            threshold = result["threshold"]
            rows[name] = {key: result[key] for key in (*GROUPS, "resources")} | {
                "first_attainment_cost_sum": sum(scope["first"] for scope in threshold),
                "reached": sum(scope["hit"] for scope in threshold),
                "eligible_scopes": len(threshold),
            }
        histories.append({"seed": seed, "arms": rows})
    return {"dataset": old["dataset"], "engineering": old["engineering"], "histories": histories,
            "registrations": {ORDINARY: old_id, "paired": new_id},
            "independent_scores": {ORDINARY: digest(ordinary / "verification.json"),
                                   "paired": digest(packed / "verification.json")},
            "comparisons": [comparison(histories, arm, reference) for arm, reference in PAIRED]}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("ordinary", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = compare(args.ordinary, args.paired)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    print("Same-history scored comparison:", digest(args.output))


if __name__ == "__main__":
    main()
