#!/usr/bin/env python3
"""Isolate model execution, binding and rule inference on revealed development tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

from model_process.store import canonical
from mpbench.protocol_factorial import LABELS, normalize, solve
from scripts.run_factorial_qwen_screen import body_text

QWEN2 = "15852e8c16360a2fea060d615a32b45270f8a8fc"
QWEN_SMALL = "c1899de289a04d12100db370d81485cdf75e47ca"
RULES = {
    "dsl": "Registers are numbered 0–3. SHIFT r k adds k modulo four in rule 0 and subtracts k in rule 1. "
           "COPY a b copies a into b. SWAP a b exchanges the entries.",
    "table": "Filter by group and optionally by zone. Rule 0 selects the smallest rank. "
             "Rule 1 selects the largest rank. Read the selected row's value.",
}
NUMBERS = tuple("0123")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lookup_table(values):
    return "Current verified codebook: " + ", ".join(f"{i} -> {value}" for i, value in enumerate(values)) + "."


def build(public, evaluator):
    requests = []
    for history, cells in public.items():
        task = cells["joint"]
        truth = evaluator[history]["joint"]
        domain = task["domain"]
        mapping = lookup_table(truth["binding"])
        semantic = RULES[domain] + f" The current rule is {truth['version']}."
        for r, expected in zip(task["query"], truth["labels"], strict=True):
            digit = solve(domain, normalize(domain, r["body"], task["schema"]), truth["version"])
            if truth["binding"][digit] != expected:
                raise ValueError("revealed evaluator conflicts with the normalized body")
            body = body_text(task, r, "normalized")
            methods = {
                "solve": (f"{semantic}\n{body}\nReturn the result as a digit from 0 to 3.", NUMBERS, str(digit)),
                "binding": (f"{mapping}\nThe input digit is {digit}. Return the corresponding label A, B, C or D.",
                            LABELS, expected),
                "solve-and-bind": (f"{semantic}\n{mapping}\n{body}\nReturn the corresponding label A, B, C or D.",
                                   LABELS, expected),
            }
            for name, (prompt, candidates, answer) in methods.items():
                requests.append((r["id"], domain, name, prompt, candidates, answer))
        for q in (0, 16):
            support = "\n".join(
                body_text(task, row, "normalized") + " => " + row["verified_label"] for row in task["support"][:q]
            )
            prompt = (f"{RULES[domain]} The old rule was {task['history']['version']}.\n{mapping}\n"
                      f"Verified examples from the current rule:\n{support}\nChoose the current rule 0 or 1.")
            requests.append((history, domain, f"rule-q{q}", prompt, tuple("01"), str(truth["version"])))
    if len(requests) != 444:
        raise ValueError("the predeclared development readout count changed")
    return requests


def get_backend(model_path):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    revision = model_path.resolve().name
    if revision == QWEN_SMALL:
        from mpbench.h1_qwen import load_backend
        return load_backend(model_path, 81001, "cuda")
    if revision != QWEN2:
        raise ValueError("expected one of the pinned probe bases")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16)
    model.to("cuda").eval()

    def prompt(text):
        return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)

    return SimpleNamespace(model=model, tokenizer=tokenizer, device="cuda", prompt=prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "development", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()

    import torch
    from scripts.probe_h1_bottlenecks import choose

    public, evaluator = (args.development / name for name in ("public.json", "evaluator.json"))
    requests = build(json.loads(public.read_bytes()), json.loads(evaluator.read_bytes()))
    backend = get_backend(args.model)
    rows, counts = [], {}
    for query, domain, readout, text, alphabet, label in requests:
        prefix, space = ("Value: ", "") if alphabet != LABELS else ("Answer:", " ")
        rendered = backend.prompt(text) + prefix
        n = len(backend.tokenizer.encode(rendered, add_special_tokens=False))
        if n > 4096:
            raise ValueError(f"prompt exceeds the frozen input limit for {query}")
        predicted = choose(backend, text, alphabet, prefix=prefix, whitespace=space)
        rows.append({"id": query, "domain": domain, "readout": readout, "predicted": predicted,
                     "answer": label, "tokens": n, "prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest()})
        tally = counts.setdefault(readout, {}).setdefault(domain, {"n": 0, "correct": 0})
        tally["n"] += 1
        tally["correct"] += predicted == label
    report = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "model_revision": args.model.resolve().name, "counts": counts, "rows": rows,
              "public_sha256": fingerprint(public), "evaluator_sha256": fingerprint(evaluator),
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
    with args.output.open("xb") as out:
        out.write(canonical(report) + b"\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
