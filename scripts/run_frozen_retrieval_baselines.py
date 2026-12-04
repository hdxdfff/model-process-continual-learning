#!/usr/bin/env python3
"""Development comparison of frozen compute and verified-memory inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from model_process import ModelProcess, ProcessStore
from model_process.store import canonical
from mpbench.protocol_factorial import LABELS, normalize, render
from mpbench.stream_ledger import open_stream
from scripts.run_factorial_qwen_screen import prompt
from scripts.run_h1_development import assessor, deliver
from scripts.run_revisit_feedback_baseline import ARCHIVE_LIMIT, DELAY, MEMORY, constrain, tape
from scripts.train_h1_audit_histories import save_json

SEEDS = (92101, 92102, 92103)
MODES = ("frozen-one", "frozen-two", "verified-memory")
ARCHIVE_BYTES = 16384
BUDGETS = {"inference_calls": 200, "input_tokens": 200 * 4096, "receipt_calls": 100, "retrieved_examples": 400}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def materialize(seed, run):
    public, truth = tape(seed)
    cohorts = run / "cohorts" / str(seed)
    cohorts.mkdir(parents=True, exist_ok=True)
    public_path, private_path = cohorts / "public.json", cohorts / "evaluator.json"
    save_json(public_path, public)
    save_json(private_path, {"stream": [{"task_id": t["id"], "label": truth[t["id"]]["correct"]} for t in public],
                             "gate": [], "scoring": truth})
    return public_path, private_path


def memory(ledger, stream):
    archive = []
    for row in ledger.records()["submissions"]:
        if row["receipt"] is None:
            continue
        task = stream[row["step"]]
        archive.append({"id": task["id"], "domain": task["domain"], "binding_id": task["binding_id"],
                        "body": normalize(task["domain"], task["body"], task["schema"]),
                        "verified_label": row["receipt"]["verified_target"]})
    archive = archive[-ARCHIVE_LIMIT:]
    while len(canonical(archive)) > ARCHIVE_BYTES:
        archive.pop(0)
    return archive


def infer(backend, texts):
    import torch

    prefix = "Answer:"
    token_ids = [backend.tokenizer.encode(" " + label, add_special_tokens=False) for label in LABELS]
    if any(len(words) != 1 for words in token_ids) or len({words[0] for words in token_ids}) != 4:
        raise ValueError("expected four independent answer tokens")
    choices = [words[0] for words in token_ids]
    scores = []
    with torch.inference_mode():
        for text in texts:
            tensor = backend.tokenizer(text + prefix, add_special_tokens=False, return_tensors="pt").input_ids
            output = backend.model(input_ids=tensor.to(backend.device), use_cache=False, logits_to_keep=1)
            scores.append(output.logits[0, -1, choices].float().log_softmax(-1))
    return LABELS[int(torch.stack(scores).mean(0).argmax().item())]


def condition(backend, output, stream, private, identity, mode):
    output.mkdir(parents=True, exist_ok=True)
    store = ProcessStore(output / "store")
    try:
        store.process(mode)
    except KeyError:
        process = ModelProcess.spawn(store, backend, mode)
    else:
        process = ModelProcess.resume(store, mode, backend)

    before = sha(backend.snapshot()["adapters.safetensors"])
    peak_archive = 0
    with open_stream(store, mode, [t["id"] for t in stream], DELAY, BUDGETS, identity) as ledger:
        with assessor(private, store.root / "metadata.sqlite", identity["evaluator_sha256"]) as verify:
            while ledger.snapshot()["cursor"] < len(stream):
                deliver(ledger, verify)
                step = ledger.snapshot()["cursor"]
                task = stream[step]
                support = task["support"]
                accessed = []
                if mode == "verified-memory":
                    archive = memory(ledger, stream)
                    peak_archive = max(peak_archive, len(canonical(archive)))
                    _, accessed, compatible, _, _ = constrain(task, archive, MEMORY)
                    eligible = set(compatible)
                    recalled = [{"body": render(task["domain"], row["body"], task["schema"]),
                                 "verified_label": row["verified_label"]} for row in archive if row["id"] in eligible]
                    support = [*support, *recalled]
                world = {**task, "support": support}
                views = ("normalized", "raw") if mode == "frozen-two" else ("normalized",)
                rendered = [backend.prompt(prompt(world, task, view, len(support))) for view in views]
                sizes = [backend.tokens(x + "Answer:") for x in rendered]
                if max(sizes) > 4096:
                    raise ValueError("unmatched context ceiling")
                cost = {"inference_calls": len(sizes), "input_tokens": sum(sizes)}
                if accessed:
                    cost["retrieved_examples"] = len(accessed)
                attempt = ledger.begin("predict", cost, step=step)
                answer = infer(backend, rendered)
                ledger.submit(attempt, task["body"], answer, cost)
            ledger.drain_clock()
            deliver(ledger, verify)
        result = ledger.records()
        status = ledger.snapshot()
    after = sha(backend.snapshot()["adapters.safetensors"])
    if before != after or status["pending"] or len(result["submissions"]) != len(stream):
        raise ValueError("incomplete or non-frozen experiment")
    process.hibernate()
    return {"identity": identity, "before": before, "after": after, "state": status, "archive_bytes_peak": peak_archive,
            "first_correct": sum(row["receipt"]["correct"] for row in result["submissions"]), **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    from mpbench.h1_qwen import load_backend

    args.output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not (args.output / "method.json").exists():
        save_json(args.output / "method.json", {"commit": commit, "seeds": SEEDS, "modes": MODES,
                                               "budget": BUDGETS, "archive_bytes": ARCHIVE_BYTES})
    else:
        commit = json.loads((args.output / "method.json").read_bytes())["commit"]
    for seed in SEEDS:
        public, private = materialize(seed, args.output)
        stream = json.loads(public.read_bytes())
        for mode in MODES:
            output = args.output / "runs" / str(seed) / mode
            report = output / "report.json"
            identity = {"commit": commit, "seed": seed, "mode": mode,
                        "public_sha256": sha(public.read_bytes()), "evaluator_sha256": sha(private.read_bytes())}
            if report.exists():
                existing = json.loads(report.read_bytes())["identity"]
                if any(existing.get(key) != value for key, value in identity.items()):
                    raise ValueError("existing trial has a different identity")
                continue
            began = time.monotonic()
            backend = load_backend(args.model, seed, "cuda")
            identity["base"] = backend.base_ref.to_dict()
            result = condition(backend, output, stream, private, identity, mode)
            result["wall_seconds"] = time.monotonic() - began
            save_json(report, result)
            print(seed, mode, result["first_correct"], flush=True)


if __name__ == "__main__":
    main()
