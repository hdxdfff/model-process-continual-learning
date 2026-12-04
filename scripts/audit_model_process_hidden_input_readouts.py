"""Verify sealed paired readouts from public inputs without opening any target labels."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from math import fsum, isfinite
from pathlib import Path

from model_process.store import canonical


ARMS = ("packed-trace", "packed-trace-hidden-final")
UNIT_WIDTH = 5


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        assert sha256(raw).hexdigest() == expected
    return loads(raw)


def values_digest(value):
    return sha256(canonical(value)).hexdigest()


def verify_readouts(payload, trace, panels, held):
    older = [item for item in held if item["scope"] < len(panels)//2]
    assert len(payload["prefix"]) == len(panels) == 20
    groups = []
    for index, (actual, public) in enumerate(zip(payload["prefix"], panels, strict=True)):
        assert len(actual) == len(trace["prefixes"][str(index)])
        for forecasts in actual:
            groups.append((forecasts, len(public)))
    groups.extend(((payload["old_before"], len(older)), (payload["terminal"], len(held))))
    costs = Counter()
    layout = []
    for forecasts, expected in groups:
        assert len(forecasts) == expected
        per_probe = []
        for start in range(0, expected, UNIT_WIDTH):
            batch = forecasts[start:start+UNIT_WIDTH]
            width = batch[0]["padded"]
            lengths = []
            for row in batch:
                assert row["padded"] == width
                assert len(row["tokens"]) == 2 and all(type(n) is int and 0 < n <= width for n in row["tokens"])
                for key in ("digit", "code"):
                    scores = row[key]
                    assert len(scores) == 4 and all(isfinite(x) and 0 <= x <= 1 for x in scores)
                    assert abs(fsum(scores) - 1) < 2e-6
                lengths.extend(row["tokens"])
            costs.update(forward_calls=1, forward_sequences=len(lengths),
                         forward_tokens=sum(lengths), forward_padded=width*len(lengths))
            per_probe.append([width, lengths])
        layout.append(per_probe)
    assert dict(costs) == payload["audit_compute"]
    return {"costs": dict(costs), "layout": values_digest(layout), "readouts": sum(count for _, count in groups),
            "terminal": len(held), "previous_scope": len(older)}


def certify(study, dataset, seed):
    reg_path = study / "registration.json"
    registration = checked(reg_path)
    method = checked(study / "method.json", registration["method"])
    assert digest(dataset / "registration.json") == method["dataset"]
    entry, = (row for row in registration["cohorts"] if row["seed"] == seed)
    root = dataset / "cohorts" / str(seed)
    panels = checked(root / "panel-public.json", entry["objects"]["panel-public"])["panels"]
    held = checked(root / "audit-public.json", entry["objects"]["audit-public"])["audit"]
    exits = (study / "branch-exits.log").read_text().splitlines()
    evidence, measured = {}, []
    for arm in ARMS:
        assert f"audit {seed} {arm} 0" in exits
        folder = study / "runs" / str(seed) / arm
        seal_path = folder / "training-seal.json"
        seal = checked(seal_path)
        trace = checked(folder / "training.json", seal["training.json"])
        pred_path = folder / "predictions.json"
        result = checked(pred_path)
        assert result["training"] == digest(seal_path)
        worker = result["worker"]
        assert worker["actor"] == f"paid-lora-{seed}-{arm}" and worker["reaped"]
        log = folder / "audit" / worker["log"]
        assert digest(log) == worker["log_sha256"]
        lines = log.read_text().splitlines()
        denied = [line for line in lines if line.startswith("Kernel denied evaluator read ")]
        assert len(denied) == len(set(denied)) == worker["kernel_denied"] == 8
        allocation, = (line for line in lines if line.startswith("CUDA loaded bytes "))
        assert 0 < int(allocation.split()[-1]) == worker["allocated_cuda"]
        measured.append(verify_readouts(result, trace, panels, held))
        evidence[arm] = {"predictions": digest(pred_path), "training": digest(seal_path),
                         "retired_worker": worker["pid"], "log": worker["log_sha256"]}
    assert measured[0] == measured[1] and len({worker["retired_worker"] for worker in evidence.values()}) == 2
    return {"registration": digest(reg_path), "seed": seed, "same_observed_costs_and_layout": measured[0],
            "arms": evidence, "private_files_opened": False}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("study", "dataset", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    evidence = certify(args.study, args.dataset, args.seed)
    value = canonical(evidence) + b"\n"
    if args.output.exists():
        assert args.output.read_bytes() == value
    else:
        with args.output.open("xb") as stream:
            stream.write(value)
    print(args.seed, evidence["same_observed_costs_and_layout"], digest(args.output))


if __name__ == "__main__":
    main()
