#!/usr/bin/env python3
"""Validate and summarize paired Qwen3.5 career outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


CONDITIONS = ("frozen", "rag", "online-lora")


def load_result(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid result: {path}") from exc


def bootstrap_mean_ci(values: list[float], samples: int, seed: int) -> list[float] | None:
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(samples))
    return [means[int(0.025 * (samples - 1))], means[int(0.975 * (samples - 1))]]


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def validate_result(result: dict, condition: str, manifest: dict, career: Path) -> None:
    expected_hash = manifest["public_stream_sha256"]
    checks = {
        "condition": result.get("condition") == condition,
        "task_stream_sha256": result.get("task_stream_sha256") == expected_hash,
        "run_seed": result.get("run_seed") == manifest["config"]["seed"],
        "record_count": len(result.get("records", [])) == manifest["task_count"],
        "model": bool(result.get("model")),
        "determinism": bool(result.get("determinism")),
        "protocol_version": result.get("protocol_version") == "mpbench-v2-accepted-fixed-seed",
    }
    if condition == "online-lora":
        checks["lora_rank"] = result.get("lora_rank") == 8
        checks["retention_before"] = result.get("retention_before_train_success") is not None
        checks["retention_after"] = result.get("retention_after_train_success") is not None
        checks["strict_determinism"] = result.get("determinism", {}).get("warn_only") is False
        checks["failed_update_gating"] = all(
            row["review_loss"] is None for row in result["records"] if not row["passed"] or row["held_out"]
        )
        checks["project_retention"] = all(
            result.get(key) is not None
            for key in ("project_retention_before", "project_retention_after", "project_forgetting")
        )
        checks["forgetting"] = result.get("forgetting") is not None
    if condition == "rag":
        checks["rag_budget"] = result.get("rag_archive_budget_bytes", 0) > 0
        checks["rag_archive_bytes"] = result.get("rag_archive_bytes", -1) <= result.get("rag_archive_budget_bytes", 0)
        checks["open_book"] = result.get("open_book_held_out_success") is not None
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"protocol validation failed for {career.name}/{condition}: {', '.join(failed)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/qwen35-v2"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = []
    for career in sorted(args.artifacts.glob("qwen35-seed-*")):
        manifest = json.loads((args.data / career.name / "manifest.json").read_text(encoding="utf-8"))
        result = {condition: load_result(career / condition / "results.json") for condition in CONDITIONS}
        for condition, payload in result.items():
            validate_result(payload, condition, manifest, career)
        for key in ("model", "load_in_4bit", "runner_sha256", "environment", "determinism"):
            if any(result[c][key] != result["frozen"][key] for c in CONDITIONS):
                raise ValueError(f"paired protocol mismatch: {career.name}/{key}")
        runner_hash = hashlib.sha256(Path("scripts/run_review_supervised.py").read_bytes()).hexdigest()
        if result["frozen"]["runner_sha256"] != runner_hash:
            raise ValueError(f"runner hash mismatch: {career.name}")
        adapter = career / "online-lora" / "adapter"
        tensor = adapter / "adapter_model.safetensors"
        adapter_bytes = tensor.stat().st_size + (adapter / "adapter_config.json").stat().st_size
        if adapter_bytes != result["online-lora"]["adapter_serialized_bytes"]:
            raise ValueError(f"adapter size mismatch: {career.name}")
        if hashlib.sha256(tensor.read_bytes()).hexdigest() != result["online-lora"]["adapter_sha256"]:
            raise ValueError(f"adapter tensor hash mismatch: {career.name}")
        archive = (career / "rag" / "archive.json").read_bytes()
        if len(archive) != result["rag"]["rag_archive_bytes"]:
            raise ValueError(f"archive size mismatch: {career.name}")
        if result["rag"]["rag_archive_budget_bytes"] != result["online-lora"]["adapter_serialized_bytes"]:
            raise ValueError(f"unmatched serialized storage caps: {career.name}")
        reference_hash = hashlib.sha256((career / "online-lora" / "results.json").read_bytes()).hexdigest()
        if result["rag"].get("budget_reference_sha256") != reference_hash:
            raise ValueError(f"budget reference hash mismatch: {career.name}")
        rows.append({
            "career": career.name,
            "frozen_held_out": result["frozen"]["held_out_success"],
            "rag_held_out": result["rag"]["held_out_success"],
            "rag_open_book_held_out": result["rag"]["open_book_held_out_success"],
            "online_lora_held_out": result["online-lora"]["held_out_success"],
            "online_lora_retention_before": result["online-lora"]["retention_before_train_success"],
            "online_lora_retention_after": result["online-lora"]["retention_after_train_success"],
            "online_lora_forgetting": result["online-lora"]["forgetting"],
            "project_retention_before": {
                p: probe["score"] for p, probe in result["online-lora"]["project_retention_before"].items()
            },
            "project_retention_after": {
                p: probe["score"] for p, probe in result["online-lora"]["project_retention_after"].items()
            },
            "project_forgetting": result["online-lora"]["project_forgetting"],
            "heldout_no_update_recall_delta": result["online-lora"]["heldout_no_update_recall_delta"],
            "rag_archive_bytes": result["rag"]["rag_archive_bytes"],
            "rag_archive_budget_bytes": result["rag"]["rag_archive_budget_bytes"],
            "online_lora_private_trainable_state_bytes": result["online-lora"]["private_trainable_state_bytes"],
            "adapter_serialized_bytes": result["online-lora"]["adapter_serialized_bytes"],
        })
    if len(rows) < 10:
        raise ValueError(f"expected at least 10 complete careers, found {len(rows)}")
    rag_delta = [row["rag_held_out"] - row["frozen_held_out"] for row in rows]
    rag_open_delta = [row["rag_open_book_held_out"] - row["frozen_held_out"] for row in rows]
    lora_delta = [row["online_lora_held_out"] - row["frozen_held_out"] for row in rows]
    primary_delta = [row["online_lora_held_out"] - row["rag_held_out"] for row in rows]
    operational_delta = [row["online_lora_held_out"] - row["rag_open_book_held_out"] for row in rows]
    forgetting = [row["online_lora_forgetting"] for row in rows]
    summary = {
        "protocol": "closed-brain review-supervised diagnosis-and-repair",
        "complete_paired_careers": len(rows),
        "required_careers": 10,
        "inference_eligible": len(rows) >= 10,
        "paired_rows": rows,
        "primary_closed_brain_lora_minus_rag": {
            "mean": mean(primary_delta),
            "bootstrap_95_ci": bootstrap_mean_ci(primary_delta, args.bootstrap_samples, args.seed + 4),
        },
        "operational_lora_closed_minus_rag_open": {
            "mean": mean(operational_delta),
            "bootstrap_95_ci": bootstrap_mean_ci(operational_delta, args.bootstrap_samples, args.seed + 5),
            "note": "Different evaluation access: not a pure internalization contrast.",
        },
        "closed_brain_transfer": {
            "rag_minus_frozen_mean": mean(rag_delta),
            "rag_minus_frozen_bootstrap_95_ci": bootstrap_mean_ci(rag_delta, args.bootstrap_samples, args.seed),
            "online_lora_minus_frozen_mean": mean(lora_delta),
            "online_lora_minus_frozen_bootstrap_95_ci": bootstrap_mean_ci(lora_delta, args.bootstrap_samples, args.seed + 1),
        },
        "rag_open_book_transfer": {
            "rag_open_book_minus_frozen_mean": mean(rag_open_delta),
            "rag_open_book_minus_frozen_bootstrap_95_ci": bootstrap_mean_ci(rag_open_delta, args.bootstrap_samples, args.seed + 2),
            "mean_held_out_success": mean([row["rag_open_book_held_out"] for row in rows]),
        },
        "online_lora_retention": {
            "primary_measure": "Mean immediate-post-project minus final-training recall for projects 00 and 01 only.",
            "no_update_measure": "Before/after held-out inference recall is a stability check, not forgetting.",
            "evaluated_careers": len(rows),
            "mean_train_recall_before_held_out": mean([row["online_lora_retention_before"] for row in rows]),
            "mean_train_recall_after_held_out": mean([row["online_lora_retention_after"] for row in rows]),
            "mean_forgetting": mean(forgetting),
            "forgetting_bootstrap_95_ci": bootstrap_mean_ci(forgetting, args.bootstrap_samples, args.seed + 3),
        },
        "matched_budget": {
            "accounting": "Equal storage caps for serialized adapter tensors plus config versus complete UTF-8 JSON archive; actual archive use may be below cap. Base model, runtime optimizer and common retrieval code excluded.",
            "rag_archive_budget_bytes": sorted({row["rag_archive_budget_bytes"] for row in rows}),
            "rag_archive_bytes_min": min(row["rag_archive_bytes"] for row in rows),
            "rag_archive_bytes_max": max(row["rag_archive_bytes"] for row in rows),
            "online_lora_private_trainable_state_bytes_min": min(row["online_lora_private_trainable_state_bytes"] for row in rows),
            "online_lora_private_trainable_state_bytes_max": max(row["online_lora_private_trainable_state_bytes"] for row in rows),
            "adapter_serialized_bytes": sorted({row["adapter_serialized_bytes"] for row in rows}),
        },
        "interpretation": "Eligible for the pre-specified paired analysis; this remains limited to the controlled benchmark.",
    }
    payload = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
