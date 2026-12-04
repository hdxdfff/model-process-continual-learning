#!/usr/bin/env python3
"""Development-only diagnosis of arithmetic, label binding and constrained readout."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch

from mpbench.h1_qwen import load_backend
from mpbench.h1_workload import LABELS, SEEDS, development


def choose(backend, text, alphabet, *, prefix="", whitespace=""):
    choices = [backend.tokenizer.encode(whitespace + value, add_special_tokens=False)
               for value in alphabet]
    if not all(len(ids) == 1 for ids in choices) or len({ids[0] for ids in choices}) != len(alphabet):
        raise ValueError("diagnostic options must be distinct single tokens")
    ids = backend.tokenizer(backend.prompt(text) + prefix,
                            add_special_tokens=False, return_tensors="pt").input_ids.to(backend.device)
    with torch.inference_mode():
        logits = backend.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        weights = logits[[ids[0] for ids in choices]]
        return alphabet[int(weights.argmax().item())]


def probes(task, answer, binding):
    card = "\n".join(f"{key}: {value}" for key, value in sorted(binding.items()))
    definition = task.prompt().split("Use the label binding", maxsplit=1)[0]
    solve = f"{definition}\n{task.body}"
    return {
        "copy_letter": (f"Repeat this letter exactly: {answer.label}\nReturn one letter only.",
                        LABELS, answer.label, "", ""),
        "compute_remainder": (f"{solve}\nReturn the remainder as exactly one digit.",
                              tuple("0123"), str(answer.remainder), "Remainder: ", ""),
        "map_given_remainder": (f"Use this lookup table:\n{card}\n"
                                f"The input is {answer.remainder}. Return the corresponding letter only.",
                                LABELS, answer.label, "Answer:", " "),
        "solve_and_map_prefixed": (f"{solve}\nConvert the remainder to its letter using this lookup table:\n"
                                    f"{card}\nReturn the letter only.",
                                    LABELS, answer.label, "Answer:", " "),
        "worked_example_map": (f"{solve}\nApply this output rule: " + "; ".join(
            f"when the remainder equals {key}, say {value}" for key, value in sorted(binding.items())
        ) + ". Return one letter.", LABELS, answer.label, "", ""),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    public, private = development(SEEDS[0])
    backend = load_backend(args.model, SEEDS[0], "cuda")
    bindings = {}
    for task, answer in zip(public["stream"], private["stream"], strict=True):
        bindings.setdefault(task.protocol, {})[answer.remainder] = answer.label
    rows = []
    for task, answer in zip(public["gate"], private["gate"], strict=True):
        predictions = {}
        for mode, (text, alphabet, expected, prefix, whitespace) in probes(
            task, answer, bindings[task.protocol]
        ).items():
            guess = choose(backend, text, alphabet, prefix=prefix, whitespace=whitespace)
            predictions[mode] = {"predicted": guess, "expected": expected, "correct": guess == expected}
        rows.append({"task_id": task.task_id, "domain": task.domain, "protocol": task.protocol,
                     "predictions": predictions})
    totals = {
        mode: sum(row["predictions"][mode]["correct"] for row in rows)
        for mode in rows[0]["predictions"]
    }
    per_domain = {domain: {
        mode: sum(row["predictions"][mode]["correct"] for row in rows if row["domain"] == domain)
        for mode in totals
    } for domain in ("dsl", "table")}
    report = {"scope": "exploratory diagnosis on the development gate only", "git_commit": commit,
              "base": backend.base_ref.to_dict(), "seed": SEEDS[0], "n": len(rows), "correct": totals,
              "correct_by_domain": per_domain, "rows": rows}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}))


if __name__ == "__main__":
    main()
