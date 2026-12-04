#!/usr/bin/env python3
"""Run paired raw and normalized Qwen3 adaptation diagnostics on public inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from model_process.store import canonical
from mpbench.protocol_factorial import LABELS, SCHEMAS, normalize
from scripts.screen_protocol_factorial import Q

VIEWS = ("raw", "normalized")
CAP = 4096
PREFIX = "Answer:"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(path, data):
    staging = path.with_name("." + path.name + ".tmp")
    staging.write_bytes(canonical(data) + b"\n")
    staging.replace(path)


def instructions(public, view):
    domain, schema = public["domain"], SCHEMAS[public["schema"]]
    history = public["history"]
    if domain == "dsl":
        shift, copy, swap = schema["opcodes"] if view == "raw" else ("SHIFT", "COPY", "SWAP")
        rules = (f"{shift} register k shifts its digit modulo four. Rule 0 adds k; rule 1 subtracts k. "
                 f"{copy} a b copies register a into b. {swap} a b exchanges the values. "
                 "Execute in order and read the requested register. The four registers are numbered 0 through 3.")
    else:
        rules = ("Table rows have group, zone, rank, value in that order. Filter by the provided group "
                 "and, when present, zone. Rule 0 returns the value with smallest rank; "
                 "rule 1 returns the value with largest rank.")
    fields = f"Wire fields in semantic order: {', '.join(schema[domain])}." if view == "raw" else ""
    old = ", ".join(f"{i} -> {label}" for i, label in enumerate(history["binding"]))
    binding_status = ("Current codebook is unchanged." if public["binding_id"] == history["binding_id"]
                      else "Current codebook may remap all four digits. Infer it from verified examples.")
    return (f"{rules}\n{fields}\nPreviously verified rule: {history['version']}. "
            f"Previously verified codebook: {old}. {binding_status} "
            "Use the current verified examples to decide whether the rule still holds.")


def body_text(public, row, view):
    if view == "raw":
        return row["body"]
    domain = public["domain"]
    values, second, third = normalize(domain, row["body"], public["schema"])
    if domain == "dsl":
        operations = ("SHIFT", "COPY", "SWAP")
        program = "; ".join(f"{operations[op]} {a} {b}" for op, a, b in second)
        return f"Initial registers {values}. Run {program}. Read register {third}."
    rows = "; ".join(" ".join(map(str, row)) for row in values)
    zone = f" and zone {third}" if third is not None else ""
    return f"Rows: {rows}. Select group {second}{zone}."


def prompt(public, query, view, q):
    history = instructions(public, view)
    support = [f"{body_text(public, row, view)} => {row['verified_label']}" for row in public["support"][:q]]
    example_block = "\nVerified examples:\n" + "\n".join(support) if support else ""
    return (history + example_block + "\nQuery: " + body_text(public, query, view) +
            "\nReturn its current output label. Choose exactly one of A, B, C, D.")


def run(model, public_file, output):
    from mpbench.h1_qwen import load_backend
    from scripts.probe_h1_bottlenecks import choose

    source = public_file.read_bytes()
    records = json.loads(source)
    output.mkdir(parents=True, exist_ok=True)
    shards = output / "rows"
    shards.mkdir(exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    lock = {"public_sha256": digest(source), "method_commit": commit, "support_sizes": Q, "input_cap": CAP,
            "model_revision": model.resolve().name, "views": VIEWS,
            "maximum_new_predictions": sum(len(cell["query"]) for record in records.values() for cell in record.values())
            * len(VIEWS) * len(Q)}
    manifest = output / "method.json"
    if manifest.exists():
        initial = json.loads(manifest.read_bytes())
        if canonical(initial) != canonical(lock):
            raise ValueError("public screen identity changed across runs")
    else:
        write_atomic(manifest, lock)
    backend = load_backend(model, 81001, "cuda")
    initial_adapters = digest(backend.snapshot()["adapters.safetensors"])
    for key, cells in records.items():
        for cell, world in cells.items():
            for view in VIEWS:
                for q in Q:
                    name = f"{key.replace(':', '-')}-{cell}-{view}-q{q:02d}.json"
                    path = shards / name
                    if path.exists():
                        continue
                    predictions = []
                    for query in world["query"]:
                        request = prompt(world, query, view, q)
                        rendered = backend.prompt(request) + PREFIX
                        n = backend.tokens(rendered)
                        if n > CAP:
                            raise ValueError(f"{name} exceeds the fixed context limit")
                        began = time.monotonic_ns()
                        label = choose(backend, request, LABELS, prefix=PREFIX, whitespace=" ")
                        predictions.append({"id": query["id"], "label": label, "tokens": n,
                                            "prompt_sha256": digest(rendered.encode()),
                                            "elapsed_us": (time.monotonic_ns() - began) // 1000})
                    write_atomic(path, {"key": key, "cell": cell, "view": view, "q": q,
                                        "predictions": predictions})
            print(f"{key} {cell}: committed", flush=True)
    if digest(backend.snapshot()["adapters.safetensors"]) != initial_adapters:
        raise ValueError("a frozen screen modified its adapters")
    write_atomic(output / "complete.json", {"base": backend.base_ref.to_dict(), "adapter_sha256": initial_adapters,
                                           "shards": len(list(shards.glob("*.json"))), "method_sha256": digest(manifest.read_bytes())})
    backend.unload()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "public", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.public, args.output)


if __name__ == "__main__":
    main()
