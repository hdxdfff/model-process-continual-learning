#!/usr/bin/env python3
"""Submit blinded raw, public-compiler and independent binding readouts."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from model_process.store import canonical
from mpbench.h1_audit_journal import audit_journal
from mpbench.mechanism_workload import DIGITS, LABELS, binding_from_support
from scripts.predict_h1_audit import verified_inputs
from scripts.seal_h1_audit import sha256
from scripts.seal_mechanism_audit import ARMS
from scripts.train_h1_audit_histories import save_json

VALUE_PREFIX = "Value: "
LABEL_PREFIX = "Answer:"


def card(examples):
    return "\n".join(f"{value} -> {label}" for value, label in examples)


def direct_request(query, support, q):
    rule = ("\nPublic verified output mapping (value -> label):\n" + card(support[:q])) if q else ""
    return query["raw"] + rule + "\nReturn the output label, one of A, B, C, D."


def factored_requests(query, support):
    value = query["normalized"] + "\nReturn the task result as a single digit."
    cue = (f"Public verified output mapping (value -> label):\n{card(support)}"
           f"\nMap the independent input {query['binding_probe']} to its label. Return one letter.")
    return value, cue


def checked_inputs(lock, public, snapshots):
    plan, records, manifest, identity = verified_inputs(lock, public, snapshots)
    identity["schema"] = "mechanism-blind-predictions-v1"
    return plan, records, manifest, identity


def run_arm(backend, ledger, seed, arm, records, plan, choose):
    for record in records:
        support = record["support"]
        compiler = binding_from_support(support)
        for query in record["queries"]:
            for q in plan["support_sizes"]:
                request = direct_request(query, support, q)
                prompt = backend.prompt(request) + LABEL_PREFIX
                tokens = backend.tokens(prompt)
                key = (seed, arm, query["id"], q, "direct")
                reservation = ledger.begin(key, sha256(prompt.encode()), 1, tokens)
                if reservation is not None:
                    started = time.monotonic_ns()
                    label = choose(backend, request, LABELS, prefix=LABEL_PREFIX, whitespace=" ")
                    ledger.submit(reservation, label, tokens, (time.monotonic_ns() - started) // 1000)
            value, cue = factored_requests(query, support)
            prompts = [backend.prompt(value) + VALUE_PREFIX, backend.prompt(cue) + LABEL_PREFIX]
            token_counts = [backend.tokens(p) for p in prompts]
            if max(token_counts) > plan["maximum_prompt_tokens"]:
                raise ValueError("factored readout exceeds per-call token limit")
            key = (seed, arm, query["id"], 4, "factored")
            n = sum(token_counts)
            reservation = ledger.begin(key, sha256(canonical(prompts)), 2, n)
            if reservation is not None:
                started = time.monotonic_ns()
                digit = choose(backend, value, DIGITS, prefix=VALUE_PREFIX)
                bound_cue = choose(backend, cue, LABELS, prefix=LABEL_PREFIX, whitespace=" ")
                ledger.submit(reservation, compiler[digit], n, (time.monotonic_ns() - started) // 1000,
                              intermediate=json.dumps([digit, bound_cue], separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "lock", "public", "snapshots", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()

    import torch
    from mpbench.h1_qwen import load_backend
    from scripts.probe_h1_bottlenecks import choose

    plan, records, streams, identity = checked_inputs(args.lock, args.public, args.snapshots)
    with audit_journal(args.output, identity, plan) as ledger:
        target = args.output / "predictions.json"
        if target.exists():
            previous = json.loads(target.read_bytes())
            if (previous["identity"] != identity or previous["arms"] != ledger.arms() or
                    previous["predictions"] != ledger.records()):
                raise ValueError("existing blind export no longer matches the ledger")
            print("blind export already committed", flush=True)
            return
        verified = {(row["seed"], row["arm"]): row["adapter_sha256"] for row in ledger.arms()}
        for seed in plan["history_seeds"]:
            stream = streams[str(seed)]
            expected = {arm: stream["arms"][arm]["objects"]["adapters.safetensors"] for arm in ARMS}
            pending = [arm for arm in ARMS if verified.get((seed, arm)) != expected[arm]]
            if not pending:
                continue
            backend = load_backend(args.model, seed, "cuda")
            if stream["base"] != backend.base_ref.to_dict():
                raise ValueError("wrong foundation model for frozen history")
            workload = [record for record in records if record["seed"] == seed]
            for arm in pending:
                directory = args.snapshots / str(seed) / arm
                reference = stream["arms"][arm]["objects"]
                snapshot = {name: (directory / name).read_bytes() for name in reference}
                if any(sha256(data) != reference[name] for name, data in snapshot.items()):
                    raise ValueError("snapshot object differs from its frozen manifest")
                backend.restore(snapshot)
                run_arm(backend, ledger, seed, arm, workload, plan, choose)
                ledger.verify_arm(seed, arm, sha256(backend.snapshot()["adapters.safetensors"]), expected[arm])
                print(f"blind run {seed} {arm}: committed", flush=True)
            backend.unload()
        body = {"identity": identity, "arms": ledger.arms(), "predictions": ledger.records(),
                "gpu": torch.cuda.get_device_name(), "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
        save_json(target, body)


if __name__ == "__main__":
    main()
