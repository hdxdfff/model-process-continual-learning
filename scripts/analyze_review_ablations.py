#!/usr/bin/env python3
"""Validate all ten ablation careers and report career-level paired contrasts."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import analyze_qwen35_sweep as v2_analysis
import review_ablation_protocol as protocol
import run_review_supervised as base


def validate_artifacts(root: Path, context: dict, condition: str) -> dict:
    path = root / condition / "results.json"
    if not protocol.valid_existing(path, context, condition):
        raise ValueError(f"missing result: {path}")
    result = json.loads(path.read_text())
    if result.get("test_bytecode_policy") != "isolated-prefix-no-write":
        raise ValueError(f"unsafe test bytecode policy: {path}")
    reference = context["references"]["frozen"]
    if result["model"] != reference["model"] or result["environment"] != reference["environment"]:
        raise ValueError(f"model/runtime mismatch: {path}")
    if result["run_seed"] != context["manifest"]["config"]["seed"]:
        raise ValueError(f"seed mismatch: {path}")
    if result["storage_budget_bytes"] != context["budget"]:
        raise ValueError(f"storage budget mismatch: {path}")
    expected_tasks = context["tasks"] if condition in protocol.LORA else [
        t for t in context["tasks"] if t["project_id"] == context["manifest"]["holdout_project"]]
    if [r["task_id"] for r in result["records"]] != [t["task_id"] for t in expected_tasks]:
        raise ValueError(f"task sequence mismatch: {path}")
    if any(r["correct"] != t["latent_rule"] for r, t in zip(result["records"], expected_tasks)):
        raise ValueError(f"evaluator labels mismatch: {path}")
    if any(r["passed"] != (r["predicted"] == r["correct"]) for r in result["records"]):
        raise ValueError(f"label/repair consistency mismatch: {path}")
    held = [r for r in result["records"] if r.get("held_out", True)]
    if result["held_out_success"] != sum(r["passed"] for r in held) / len(held):
        raise ValueError(f"score mismatch: {path}")
    if result["prediction_counts"] != dict(collections.Counter(r["predicted"] for r in held)):
        raise ValueError(f"prediction counts mismatch: {path}")
    if condition not in protocol.LORA:
        archive_path = root / condition / "archive.json"
        archive = json.loads(archive_path.read_text())
        gate = result["archive_gate"]
        if archive != context["archives"][gate] or protocol.sha(archive_path) != result["archive_sha256"]:
            raise ValueError(f"archive mismatch: {path}")
        if result["archive_bytes"] != base.archive_bytes(archive) or result["archive_bytes"] > context["budget"]:
            raise ValueError(f"archive storage mismatch: {path}")
        if result["archive_entries"] != len(archive):
            raise ValueError(f"archive entry count mismatch: {path}")
        tasks = {t["task_id"]: t for t in expected_tasks}
        for row in held:
            reviews = protocol.select_reviews(archive, tasks[row["task_id"]]["ticket"], result["retrieval_mode"])
            labels = list(map(protocol.review_label, reviews))
            if labels != row["retrieved_labels"]:
                raise ValueError(f"retrieval mismatch: {path}")
            if result["retrieval_mode"] == "fixed" and row["predicted"] != (labels[0] if labels else "unknown"):
                raise ValueError(f"fixed prediction mismatch: {path}")
        if condition == "rag-six-success":
            expected = context["references"]["rag"]["open_book_records"]
            if [{k: r[k] for k in expected[0]} for r in held] != expected:
                raise ValueError(f"V2 control mismatch: {path}")
    else:
        count = 45 if condition == "lora-all-feedback" else context["references"]["online-lora"]["accepted_update_count"]
        indices = protocol.update_indices(45, count)
        if result["update_count"] != count or result["update_indices"] != sorted(indices):
            raise ValueError(f"update schedule mismatch: {path}")
        for i, row in enumerate(result["records"]):
            if (row["review_loss"] is not None) != (i in indices):
                raise ValueError(f"update gating mismatch: {path}")
        if result["failed_task_update_count"] != sum(not r["passed"] and r["review_loss"] is not None for r in result["records"]):
            raise ValueError(f"failed-update count mismatch: {path}")
        adapter = root / condition / "adapter"
        size = sum((adapter / name).stat().st_size for name in ("adapter_config.json", "adapter_model.safetensors"))
        if size != result["adapter_serialized_bytes"] or size != context["budget"]:
            raise ValueError(f"adapter size mismatch: {path}")
        if protocol.sha(adapter / "adapter_model.safetensors") != result["adapter_sha256"]:
            raise ValueError(f"adapter hash mismatch: {path}")
        for project, immediate in result["project_retention_before"].items():
            final = result["project_retention_after"][project]
            for probe in (immediate, final):
                if any(r["passed"] != (r["predicted"] == r["correct"]) for r in probe["records"]):
                    raise ValueError(f"probe label/repair consistency mismatch: {path}")
                if probe["score"] != sum(r["passed"] for r in probe["records"]) / len(probe["records"]):
                    raise ValueError(f"probe score mismatch: {path}")
            if immediate["score"] - final["score"] != result["project_forgetting"][project]:
                raise ValueError(f"forgetting mismatch: {path}")
        if result["forgetting"] != sum(result["project_forgetting"][p] for p in ("project-00", "project-01")) / 2:
            raise ValueError(f"primary forgetting mismatch: {path}")
        if result["project_forgetting"]["project-02"] != 0 or result["heldout_no_update_recall_delta"] != 0:
            raise ValueError(f"no-update stability failed: {path}")
    if condition in protocol.LORA or "-fixed-" not in condition:
        if result["determinism"] != reference["determinism"] or not result["load_in_4bit"]:
            raise ValueError(f"determinism/quantization mismatch: {path}")
    return result


def summarize(rows: list[dict], samples: int, seed: int) -> dict:
    scores = {c: [r["scores"][c] for r in rows] for c in ("frozen", "lora-success") + protocol.CONDITIONS}
    contrasts = []
    for gate in protocol.GATES:
        for mode in ("fixed", "single", "balanced"):
            contrasts.append((f"rag-{mode}-{gate}", f"rag-six-{gate}"))
    for mode in protocol.MODES:
        contrasts.append((f"rag-{mode}-all-feedback", f"rag-{mode}-success"))
    contrasts += [(c, "lora-success") for c in protocol.LORA]
    contrasts += [(c, "frozen") for c in ("lora-success",) + protocol.LORA]
    paired = {}
    for i, (a, b) in enumerate(contrasts):
        delta = [x - y for x, y in zip(scores[a], scores[b])]
        paired[f"{a}_minus_{b}"] = {
            "mean": v2_analysis.mean(delta),
            "bootstrap_95_ci": v2_analysis.bootstrap_mean_ci(delta, samples, seed + i),
        }
    return {
        "protocol_version": protocol.PROTOCOL, "complete_paired_careers": len(rows),
        "mean_held_out_success": {c: v2_analysis.mean(v) for c, v in scores.items()},
        "paired_contrasts": paired, "paired_rows": rows,
        "notes": [
            "Exploratory post-V2 ablations; intervals are not adjusted for multiple comparisons.",
            "RAG interventions use fixed archives, not newly evolved online RAG trajectories.",
            "Success archives are from V2 RAG; all-feedback archives contain only the 45 training reviewer labels.",
            "Balanced retrieval cannot invent labels absent from the archive.",
            "LoRA-count-matched uses the V2 success update count and deterministic evenly spaced tasks, not the same timing or labels.",
            "Storage caps match; compute, feedback count and prompt-token budgets do not.",
            "Shared six-label Python templates do not establish general lifelong software engineering.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/qwen35-ablation"))
    parser.add_argument("--v2", type=Path, default=Path("artifacts/qwen35-v2"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()
    rows = []
    for seed in range(1, 11):
        name = f"qwen35-seed-{seed:02d}"
        context = protocol.load_context(args.data / name, args.v2 / name)
        results = {c: validate_artifacts(args.artifacts / name, context, c) for c in protocol.CONDITIONS}
        rows.append({
            "career": name,
            "scores": {"frozen": context["references"]["frozen"]["held_out_success"],
                       "lora-success": context["references"]["online-lora"]["held_out_success"],
                       **{c: r["held_out_success"] for c, r in results.items()}},
            "prediction_counts": {c: r["prediction_counts"] for c, r in results.items()},
            "lora_updates": {"lora-success": context["references"]["online-lora"]["accepted_update_count"],
                             **{c: results[c]["update_count"] for c in protocol.LORA}},
            "failed_task_updates": {c: results[c]["failed_task_update_count"] for c in protocol.LORA},
            "forgetting": {"lora-success": context["references"]["online-lora"]["forgetting"],
                           **{c: results[c]["forgetting"] for c in protocol.LORA}},
            "archive_bytes": {c: results[c]["archive_bytes"] for c in protocol.RAG},
        })
    summary = summarize(rows, args.bootstrap_samples, 20260918)
    if args.output:
        protocol.write_json(args.output, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
