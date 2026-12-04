#!/usr/bin/env python3
"""Compare equivalent public instruction renderings on fresh development cases."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from model_process.store import canonical
from mpbench.mechanism_workload import DIGITS, evaluate, make_problems, render

SEEDS = (14310, 14311)


def verbal_parts(problem):
    body = problem.body
    if problem.domain == "dsl":
        facts = ["Initially " + ", ".join(f"register {name} contains {value}"
                                         for name, value in body["initial"].items()) + "."]
        for index, (op, first, second) in enumerate(body["steps"], 1):
            if op == "COPY":
                action = f"Copy the value in register {first} into register {second}."
            elif op == "SWAP":
                action = f"Exchange the values stored in registers {first} and {second}."
            elif op == "SET":
                action = f"Replace the value in register {first} with {second}."
            else:
                raise ValueError("unexpected DSL instruction")
            facts.append(f"Step {index}. {action}")
        return facts, f"What number is in register {body['query']} after completing every step?"
    facts = [
        f"Row {number}: team {row['team']}, zone {row['zone']}, priority {row['priority']}, value {row['value']}."
        for number, row in enumerate(body["rows"], 1)
    ]
    rank = "largest" if body["rank"] == "max" else "smallest"
    question = (f"Among rows whose {body['column']} is {body['match']}, find the one with the {rank} priority. "
                "What is its value?")
    return facts, question


def generated_trace(backend, text):
    import torch

    prompt = backend.prompt(
        text + "\nWork out the steps briefly, then write FINAL: n where n is a single digit in 0, 1, 2, 3."
    )
    tokens = backend.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(backend.device)
    with torch.inference_mode():
        result = backend.model.generate(
            input_ids=tokens.input_ids, attention_mask=tokens.attention_mask, do_sample=False,
            use_cache=True, max_new_tokens=72, temperature=None, top_p=None, top_k=None,
        )
    new = result[0, tokens.input_ids.shape[1]:]
    decoded = backend.tokenizer.decode(new, skip_special_tokens=True)
    finals = re.findall(r"FINAL\s*:\s*([0-3])\b", decoded, re.IGNORECASE)
    return (finals[-1] if finals else None), decoded, int(new.shape[0]), backend.tokens(prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    from mpbench.h1_qwen import load_backend
    from scripts.probe_h1_bottlenecks import choose

    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cases = [problem for seed in SEEDS for problem in make_problems(seed, "development", repeats=2)]
    dataset = hashlib.sha256(canonical([asdict(problem) for problem in cases])).hexdigest()
    backend = load_backend(args.model, SEEDS[0], "cuda")
    rows = []
    for case in cases:
        facts, question = verbal_parts(case)
        variants = {
            "lines": render(case, "lines"),
            "object": render(case, "object"),
            "verbal": "\n".join([*facts, question]),
            "question_first": "\n".join([question, *facts, "Return the requested value."]),
        }
        started = time.monotonic_ns()
        trace, trace_text, output_tokens, trace_input = generated_trace(backend, variants["verbal"])
        chosen = {
            key: choose(backend, text + "\nReturn one digit only.", DIGITS, prefix="Value: ")
            for key, text in variants.items()
        }
        rows.append({
            "task_id": case.id, "domain": case.domain, "family": case.family, "truth": evaluate(case),
            "predictions": {**chosen, "trace": trace}, "trace_text": trace_text, "trace_output_tokens": output_tokens,
            "input_tokens": {**{key: backend.tokens(backend.prompt(text + "\nReturn one digit only.") + "Value: ")
                               for key, text in variants.items()}, "trace": trace_input},
            "elapsed_us": (time.monotonic_ns() - started) // 1000,
        })
    summary = {}
    for domain in ("dsl", "table"):
        selected = [row for row in rows if row["domain"] == domain]
        summary[domain] = {"n": len(selected), **{
            name: sum(row["predictions"][name] == row["truth"] for row in selected)
            for name in rows[0]["predictions"]
        }, "trace_coverage": sum(row["predictions"]["trace"] is not None for row in selected)}
    with args.output.open("xb") as stream:
        report = {"scope": "fresh exploratory renderings for numeric execution", "code_commit": code,
                  "seeds": SEEDS, "dataset_sha256": dataset, "base": backend.base_ref.to_dict(),
                  "summary": summary, "rows": rows}
        stream.write(canonical(report) + b"\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
