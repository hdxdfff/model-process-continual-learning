#!/usr/bin/env python3
"""Run blinded H1 queries with fixed supports, no retrieval and no weight updates."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from model_process.store import canonical
from mpbench.h1_audit_journal import audit_journal
from mpbench.h1_audit_workload import query_prompt
from mpbench.h1_workload import LABELS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified_inputs(lock_file, public_file, snapshot_directory):
    lock_blob = lock_file.read_bytes()
    lock = json.loads(lock_blob)
    public_blob = public_file.read_bytes()
    public = json.loads(public_blob)
    snapshot_blob = (snapshot_directory / "manifest.json").read_bytes()
    if public["method_lock_sha256"] != sha(lock_blob):
        raise ValueError("query data differs from the audit method lock")
    if sha(snapshot_blob) != lock["snapshot_manifest_sha256"]:
        raise ValueError("snapshot manifest differs from the audit method lock")
    if any(sha(Path(path).read_bytes()) != digest for path, digest in lock["sources"].items()):
        raise ValueError("local method sources differ from the sealed lock")
    if subprocess.run(["git", "diff", "--quiet", "runtime-v0.1", "--", "src/model_process"]).returncode:
        raise ValueError("model runtime differs from runtime-v0.1")
    identity = {"schema": "h1-blind-predictions-v1", "method_lock_sha256": sha(lock_blob),
                "snapshot_manifest_sha256": sha(snapshot_blob), "public_sha256": sha(public_blob)}
    return lock["plan"], public["records"], json.loads(snapshot_blob)["streams"], identity


def run_arm(backend, ledger, seed, arm, records, plan):
    from scripts.probe_h1_bottlenecks import choose

    for record in records:
        for task in record["queries"]:
            for q in plan["support_sizes"]:
                text = backend.prompt(query_prompt(record, task, q))
                n = backend.tokens(text)
                key = (seed, arm, task["id"], q, "direct")
                reservation = ledger.begin(key, sha(text.encode()), 1, n)
                if reservation is not None:
                    started = time.monotonic_ns()
                    label = backend.infer(text)
                    ledger.submit(reservation, label, n, (time.monotonic_ns() - started) // 1000)
            q = plan["secondary_factored_support_size"]
            number_request = task["problem"] + "\nReturn the remainder as exactly one digit."
            number_prompt = backend.prompt(number_request) + "Remainder: "
            first_cost = backend.tokens(number_prompt)
            card = "\n".join(
                f"{item['public_remainder']}: {item['verified_label']}" for item in record["support"][:q]
            )
            label_requests = {
                value: f"Use this lookup table:\n{card}\nThe input is {value}. Return the corresponding letter only."
                for value in "0123"
            }
            label_costs = {k: backend.tokens(backend.prompt(v) + "Answer:") for k, v in label_requests.items()}
            if any(count > plan["maximum_prompt_tokens"] for count in (first_cost, *label_costs.values())):
                raise ValueError("factored prompt exceeds the shared context budget")
            key = (seed, arm, task["id"], q, "factored")
            reservation = ledger.begin(key, sha(canonical([number_prompt, label_requests])),
                                       2, first_cost + max(label_costs.values()))
            if reservation is not None:
                started = time.monotonic_ns()
                number = choose(backend, number_request, tuple("0123"), prefix="Remainder: ")
                label = choose(backend, label_requests[number], LABELS, prefix="Answer:", whitespace=" ")
                ledger.submit(reservation, label, first_cost + label_costs[number],
                              (time.monotonic_ns() - started) // 1000, intermediate=number)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from mpbench.h1_qwen import load_backend

    plan, records, snapshots, identity = verified_inputs(args.lock, args.public, args.snapshots)
    with audit_journal(args.output, identity, plan) as ledger:
        verified = {(row["seed"], row["arm"]): row["adapter_sha256"] for row in ledger.arms()}
        for seed in plan["history_seeds"]:
            references = snapshots[str(seed)]
            expected = {arm: references["arms"][arm]["objects"]["adapters.safetensors"]
                        for arm in ("initial", "learned")}
            if all(verified.get((seed, arm)) == digest for arm, digest in expected.items()):
                continue
            backend = load_backend(args.model, seed, "cuda")
            if references["base"] != backend.base_ref.to_dict():
                raise ValueError("audit foundation model differs from the training snapshot")
            stream = [item for item in records if item["seed"] == seed]
            for arm in ("initial", "learned"):
                root = args.snapshots / str(seed) / arm
                reference = references["arms"][arm]
                snapshot = {name: (root / name).read_bytes() for name in reference["objects"]}
                if any(sha(value) != reference["objects"][name] for name, value in snapshot.items()):
                    raise ValueError("audit snapshot bytes differ from the frozen manifest")
                backend.restore(snapshot)
                run_arm(backend, ledger, seed, arm, stream, plan)
                after = sha(backend.snapshot()["adapters.safetensors"])
                ledger.verify_arm(seed, arm, after, expected[arm])
                print(f"blind run {seed} {arm}: committed", flush=True)
            backend.unload()
        body = {"identity": identity, "arms": ledger.arms(), "predictions": ledger.records(),
                "gpu": torch.cuda.get_device_name(), "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
        target = args.output / "predictions.json"
        temporary = target.with_name(".predictions.tmp")
        temporary.write_bytes(canonical(body) + b"\n")
        temporary.replace(target)


if __name__ == "__main__":
    main()
