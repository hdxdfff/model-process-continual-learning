#!/usr/bin/env python3
"""Recompute paired H4 facts from first requests, cut records and run reports."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from scripts.run_h4_recovery import digest, receiver_summary, tape, write_json


def load(path):
    return json.loads(path.read_bytes())


def verify(root):
    manifest_blob = (root / "method.json").read_bytes()
    plan = json.loads(manifest_blob)
    aggregate = load(root / "result.json")
    if aggregate["method_sha256"] != digest(manifest_blob):
        raise ValueError("H4 plan differs from recorded results")
    indexed = {(row["seed"], row["case"], row["mode"]): row for row in aggregate["mode_cases"]}
    n = len(plan["seeds"]) * len(plan["cases"]) * len(plan["modes"])
    if n != len(indexed) or n != len(aggregate["mode_cases"]):
        raise ValueError("H4 does not have exactly one row per prescribed comparison")
    grouped = defaultdict(list)
    for seed in plan["seeds"]:
        tasks = tape(seed)
        ref = load(root / str(seed) / "reference" / "report.json")
        for case, step in plan["cases"].items():
            parent = root / str(seed) / case
            cut = load(parent / "prefix" / "cut.json")
            if cut["step"] != step or cut["case"] != case:
                raise ValueError("unexpected failure injection boundary")
            for mode in plan["modes"]:
                directory = parent / mode
                run = load(directory / "report.json")
                external = receiver_summary(directory, tasks)
                charges = run["terminal"]["charged"]
                if mode != "full":
                    charges = {k: n + cut["state"]["charged"][k] for k, n in charges.items()}
                if any(n > plan["budget"][key] for key, n in charges.items()):
                    raise ValueError("a branch exceeded the shared remaining budget")
                if mode == "full":
                    before = run["recovery"]["state"]
                    if (run["recovery"]["snapshot"] != cut["snapshot"] or before["charged"] != cut["state"]["charged"] or
                            before["cursor"] != cut["state"]["cursor"] or before["pending"] != cut["state"]["pending"]):
                        raise ValueError("complete recovery does not reproduce committed weights and controls at the cut")
                if external["rejected_mismatched_receipts"] < 1 or len(external["first_actions"]) != len(tasks):
                    raise ValueError("the complete verified tape and mismatched receipt challenge are required")
                row = {"seed": seed, "case": case, "mode": mode,
                       "exact_terminal_state": run["snapshot"] == ref["snapshot"],
                       "exact_first_actions": external["first_actions"] == ref["first_actions"],
                       "correct_first": external["correct_first"], "reference_correct": ref["correct_first"],
                       "repeat_requests": external["repeated_requests"], "unique_tasks": len(tasks),
                       "charged": charges, "recovery_bytes": int(run["recovery_input_bytes"]),
                       "ready_us": run["recovery"]["ready_us"],
                       "rejected_mismatched_receipts": external["rejected_mismatched_receipts"],
                       "ledger_recovered": sum(a["status"] == "recovered" for a in run["attempts"]),
                       "ledger_interrupted": sum(a["status"] == "interrupted" for a in run["attempts"])}
                if indexed[seed, case, mode] != row:
                    raise ValueError("recorded H4 result differs from first-request evidence")
                grouped[mode].append(row)

    return {mode: {"trials": len(rows),
                   "exact_state": sum(r["exact_terminal_state"] for r in rows),
                   "exact_first_actions": sum(r["exact_first_actions"] for r in rows),
                   "repeats": sum(r["repeat_requests"] for r in rows),
                   "correct_first": sum(r["correct_first"] for r in rows),
                   "unique_tasks": sum(r["unique_tasks"] for r in rows),
                   "median_recovery_bytes": median(r["recovery_bytes"] for r in rows),
                   "median_ready_us": median(r["ready_us"] for r in rows),
                   "by_case": {case: {
                       "repeats": sum(r["repeat_requests"] for r in rows if r["case"] == case),
                       "recovered_attempts": sum(r["ledger_recovered"] for r in rows if r["case"] == case),
                       "interrupted_attempts": sum(r["ledger_interrupted"] for r in rows if r["case"] == case)
                   } for case in plan["cases"]}}
            for mode, rows in grouped.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.study)
    write_json(args.output, result)
    print(json.dumps({k: {name: value for name, value in v.items() if name != "by_case"}
                      for k, v in result.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
