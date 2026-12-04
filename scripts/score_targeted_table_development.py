#!/usr/bin/env python3
"""Check paired Qwen3.5 table first answers and the specified development gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from model_process.store import canonical
from mpbench.mechanism_workload import binding_from_support
from scripts.run_targeted_table_development import ARMS, QWEN2, SEEDS


def score(root):
    method = json.loads((root / "method.json").read_bytes())
    if tuple(method["seeds"]) != SEEDS or tuple(method["arms"]) != ARMS or method["base"] != QWEN2:
        raise ValueError("development study plan changed")
    histories = {}
    for seed in SEEDS:
        source = root / "cohorts" / str(seed)
        public, private = [(source / f"{lane}.json").read_bytes() for lane in ("public", "evaluator")]
        stream, evaluator = json.loads(public)["stream"], json.loads(private)["stream"]
        expected = {"public": hashlib.sha256(public).hexdigest(),
                    "evaluator": hashlib.sha256(private).hexdigest()}
        counts, bases, observations = {}, set(), []
        for mode in ARMS:
            path = root / str(seed) / mode / "report.json"
            report = json.loads(path.read_bytes())
            identity = report["identity"]
            if (identity["git_commit"] != method["git_commit"] or identity["digests"] != expected or
                    identity["base"]["revision"] != QWEN2 or report["state"]["pending"]):
                raise ValueError("trial deviates from its frozen table inputs or base")
            bases.add(canonical(identity["base"]))
            score_count = 0
            observations_seen = []
            for step, (task, truth, row) in enumerate(zip(stream, evaluator, report["submissions"], strict=True)):
                if task["task_id"] != truth["task_id"] or task["task_id"] != row["task_id"] or row["step"] != step:
                    raise ValueError("out of order first response")
                receipt = row["receipt"]
                label = binding_from_support(task["visible_support"])[receipt["verified_target"]] if (
                    mode == "canonical-value") else receipt["verified_target"]
                if truth["label"] != label or receipt["correct"] != (row["action"] == label) or row["release_clock"] != step + 3:
                    raise ValueError("feedback differs from the signed historical receipt")
                observations_seen.append(row["observation"])
                score_count += receipt["correct"]
            if report["n"] != 100 or report["first_correct"] != score_count:
                raise ValueError("table count mismatches first submissions")
            observations.append(observations_seen)
            events = [row for row in report["attempts"] if row["kind"] == "learn"]
            probes = {}
            for phase in ("initial", "final"):
                rows = [a["outcome"] for a in report["attempts"] if a["kind"] == "probe" and a["outcome"] and
                        a["outcome"].get("phase") == phase and a["outcome"].get("readout") == "execution"]
                probes[phase] = sum(x["correct"] for x in rows)
                if len(rows) != 4:
                    raise ValueError("the combined table and DSL gate fixture is incomplete")
            counts[mode] = {"correct": score_count, "total": report["n"], "gate_correct_out_of_32": probes,
                            "update_attempts": len(events), "promoted": sum(bool((r["outcome"] or {}).get("learned_commit"))
                                                                          for r in events),
                            "peak_cuda_bytes": report["peak_cuda_allocated_bytes"], "measured": report["state"]["measured"]}
        if len(bases) != 1 or observations[0] != observations[1]:
            raise ValueError("table first-answer comparisons used differing stems")
        histories[str(seed)] = counts
    effects = [row["canonical-value"]["correct"] - row["frozen"]["correct"] for row in histories.values()]
    return {"scope": "paired development", "histories": histories, "paired_pp": effects,
            "mean_pp": mean(effects), "preregistered_confirmation_entry": mean(effects) >= 5 and min(effects) > 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = score(args.study)
    with args.output.open("xb") as out:
        out.write(canonical(data) + b"\n")
    print(json.dumps({key: value for key, value in data.items() if key != "histories"}, sort_keys=True))


if __name__ == "__main__":
    main()
