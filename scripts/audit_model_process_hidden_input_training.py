"""Check one sealed masked-input training arm without opening evaluation labels."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import dumps, loads
from pathlib import Path


def read(path):
    return loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(value):
    return sha256(dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def publish_certificate(study, geometry_path, seed, arm):
    reg = read(study / "registration.json")
    method = read(study / "method.json")
    geo = read(geometry_path)
    assert reg["method"] == digest(study / "method.json")
    assert method["dataset"] == geo["training_reference"]
    assert arm in method["packed_trace"]["arms"]
    assert seed in {entry["seed"] for entry in reg["cohorts"]}
    assert method["cycles"] == 100 and method["histories"] == 3 and not method["engineering"]
    assert f"run {seed} {arm} 0" in (study / "branch-exits.log").read_text().splitlines()
    expected = next(row for row in geo["histories"] if row["seed"] == seed)
    branch = study / "runs" / str(seed) / arm
    seal_path = branch / "training-seal.json"
    for name, check in read(seal_path).items():
        assert digest(branch / name) == check
    trace = read(branch / "training.json")
    ledger = read(branch / "ledger.json")
    warmup = read(branch / "warmup.json")
    assert len(trace["first"]) == len(ledger["submissions"]) == 500
    assert len(warmup["updates"]) == method["prior_receipts"]
    assert [row["step"] for row in trace["first"]] == list(range(500))
    assert [row["stop"] for row in trace["segments"]] == list(range(25, 501, 25))
    workers = trace["workers"]
    assert len(workers) == len({worker["pid"] for worker in workers}) == 20
    for worker in workers:
        assert worker["reaped"] and worker["kernel_denied"] == 8
        assert digest(branch / worker["log"]) == worker["log_sha256"]
    before, after = [entry["outcome"] for entry in ledger["attempts"]
                     if entry["kind"] == "probe" and entry["step"] is None]
    assert [before["purpose"], after["purpose"]] == ["before-hibernation", "restored"]
    assert before["input"] == after["input"] and before["response"] == after["response"]
    schedule, totals = [], Counter()
    hidden = arm == "packed-trace-hidden-final"
    for event in trace["released"]:
        step, clock = event["step"], event["clock"]
        submission = ledger["submissions"][step]
        receipt = submission["receipt"]["verified_target"]
        task = submission["task_id"]
        assert loads(receipt)["id"] == task and submission["step"] == step
        assert submission["release_clock"] == clock == step + 1 + method["delay"]
        schedule.append((step, clock, task, receipt))
        metric = event["metric"]
        assert metric["source"] == task
        assert metric.get("final_input_hidden", False) == hidden and metric["optimizer_steps"] == 1
        rows, positions, _ = metric["projection_shape"]
        assert metric["shape"] == [2, metric["padded"]] and rows == 2
        totals.update({
            "padded_positions_per_arm": rows * metric["padded"],
            "projected_positions_per_arm": rows * positions,
            "supervised_tokens_per_arm": metric["supervised_tokens"],
        })
    assert len(schedule) == expected["purchased_receipts"] and fingerprint(schedule) == expected["receipt_schedule"]
    assert [row[0] for row in schedule] == trace["paid"]
    assert all(value == expected[key] for key, value in totals.items())
    assert max(row["metric"]["padded"] for row in trace["released"]) == expected["maximum_width"]
    return {
        "registration": digest(study / "registration.json"), "seed": seed, "arm": arm,
        "training_seal": digest(seal_path), "geometry": digest(geometry_path),
        "actual_training_receipts": len(schedule), "training_timesteps": len(trace["first"]),
        "gpu_workers": len(workers), "midpoint_probe_reproduced": True,
        "warmup": digest(branch / "warmup.json"), "resources": dict(totals),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("study", "geometry", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()
    certificate = publish_certificate(args.study, args.geometry, args.seed, args.arm)
    body = dumps(certificate, sort_keys=True, separators=(",", ":")) + "\n"
    if args.output.exists():
        assert args.output.read_text() == body
    else:
        with args.output.open("x") as stream:
            stream.write(body)
    print(digest(args.output), certificate["resources"])
