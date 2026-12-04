#!/usr/bin/env python3
"""Isolated fixed-archive RAG and all-feedback LoRA ablations; V2 is immutable."""
from __future__ import annotations

import argparse
import collections
import importlib.metadata
import os
import shutil
from pathlib import Path

import run_review_supervised as base
import review_ablation_protocol as protocol


def load_model(model_path: str, seed: int, lora: bool):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    policy = base.configure_determinism(seed, torch)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ), device_map={"": 0}, low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    optimizer = None
    if lora:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ))
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    model.eval()
    return model, processor, optimizer, policy


def metadata(context: dict, condition: str, model_path: str, policy: dict | None) -> dict:
    return {
        "protocol_version": protocol.PROTOCOL, "condition": condition,
        "code_hashes": protocol.code_hashes(), "source_hashes": context["source_hashes"],
        "career_files": context["career_files"],
        "task_stream_sha256": context["manifest"]["public_stream_sha256"],
        "run_seed": context["manifest"]["config"]["seed"],
        "model": model_path, "load_in_4bit": policy is not None,
        "environment": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "bitsandbytes")},
        "determinism": policy, "storage_budget_bytes": context["budget"],
        "test_bytecode_policy": "isolated-prefix-no-write",
    }


def repair(task: dict, predicted: str, repo: Path, executions: dict) -> bool:
    if predicted in base.FIXES:
        base.patch(repo, f"{task['latent_rule']}_{task['order']}", predicted)
    return base.test_repair(executions[task["task_id"]], repo)


def task_record(task: dict, predicted: str, passed: bool, **extras) -> dict:
    return {"task_id": task["task_id"], "correct": task["latent_rule"],
            "predicted": predicted, "passed": passed, **extras}


def run_rag(args, context: dict) -> None:
    pending = [c for c in protocol.RAG if not protocol.valid_existing(
        args.output / c / "results.json", context, c)]
    model = processor = policy = None
    for condition in pending:
        gate = "all-feedback" if condition.endswith("all-feedback") else "success"
        mode = condition.split("-")[1]
        if args.cpu_only and mode != "fixed":
            continue
        if mode != "fixed" and model is None:
            model, processor, _, policy = load_model(args.model, context["manifest"]["config"]["seed"], False)
            if metadata(context, condition, args.model, policy)["environment"] != context["references"]["rag"]["environment"]:
                raise ValueError("runtime drift from V2")
            if policy != context["references"]["rag"]["determinism"]:
                raise ValueError("determinism drift from V2")
        root = args.output / condition
        root.mkdir(parents=True, exist_ok=True)
        work = root / "work"
        if work.exists():
            shutil.rmtree(work)
        shutil.copytree(args.career / "repos", work)
        archive = context["archives"][gate]
        (root / "archive.json").write_bytes(base.serialize_archive(archive))
        records = []
        for task in context["tasks"]:
            if task["project_id"] != context["manifest"]["holdout_project"]:
                continue
            reviews = protocol.select_reviews(archive, task["ticket"], mode)
            labels = [protocol.review_label(x) for x in reviews]
            repo = work / task["project_id"]
            source = next((repo / "src").glob("*_logic.py")).read_text()
            text = base.prompt(task["ticket"], source, reviews)
            if mode == "fixed":
                predicted = labels[0] if labels else "unknown"
            else:
                predicted = base.choose(model, processor, text, "cuda:0")
            passed = repair(task, predicted, repo, context["executions"])
            records.append(task_record(task, predicted, passed, retrieved_labels=labels))
        if condition == "rag-six-success":
            expected = context["references"]["rag"]["open_book_records"]
            actual = [{k: r[k] for k in expected[0]} for r in records]
            if actual != expected:
                raise ValueError("V2 RAG-six fresh-process control mismatch")
        result = metadata(context, condition, args.model, policy if mode != "fixed" else None)
        result.update(
            evaluation_access="open-book", archive_gate=gate, retrieval_mode=mode,
            archive_bytes=base.archive_bytes(archive), archive_entries=len(archive),
            archive_sha256=protocol.sha(root / "archive.json"),
            archive_label_counts=dict(collections.Counter(map(protocol.review_label, archive))),
            records=records, held_out_success=sum(r["passed"] for r in records) / len(records),
            prediction_counts=dict(collections.Counter(r["predicted"] for r in records)),
            v2_control_exact_match=condition == "rag-six-success",
        )
        protocol.write_json(root / "results.json", result)
        print(f"COMPLETE {args.career.name} {condition} success={result['held_out_success']:.4f}", flush=True)


def run_lora(args, context: dict) -> None:
    condition = args.condition
    root = args.output / condition
    if protocol.valid_existing(root / "results.json", context, condition):
        print(f"SKIP {args.career.name} {condition}", flush=True)
        return
    train = [t for t in context["tasks"] if t["project_id"] != context["manifest"]["holdout_project"]]
    count = len(train) if condition == "lora-all-feedback" else context["references"]["online-lora"]["accepted_update_count"]
    indices = protocol.update_indices(len(train), count)
    model, processor, optimizer, policy = load_model(args.model, context["manifest"]["config"]["seed"], True)
    result = metadata(context, condition, args.model, policy)
    reference = context["references"]["online-lora"]
    if policy != reference["determinism"] or result["environment"] != reference["environment"]:
        raise ValueError("LoRA runtime or determinism drift from V2")
    root.mkdir(parents=True, exist_ok=True)
    work = root / "work"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(args.career / "repos", work)
    records = []
    before = {}
    after = {}
    for i, task in enumerate(train):
        repo = work / task["project_id"]
        source = next((repo / "src").glob("*_logic.py")).read_text()
        text = base.prompt(task["ticket"], source, [])
        model.eval()
        predicted = base.choose(model, processor, text, "cuda:0")
        passed = repair(task, predicted, repo, context["executions"])
        loss = None
        if i in indices:
            model.train()
            loss = base.train_review(model, processor, text, task["latent_rule"], optimizer, "cuda:0")
        records.append(task_record(task, predicted, passed, held_out=False, review_loss=loss))
        if i + 1 == len(train) or train[i + 1]["project_id"] != task["project_id"]:
            subset = [t for t in train if t["project_id"] == task["project_id"]]
            score, rows = base.evaluate_retention(model, processor, args.career, subset,
                context["executions"], context["manifest"]["holdout_project"], "cuda:0", root,
                f"project-{task['project_id']}-before")
            before[task["project_id"]] = {"score": score, "records": rows}
    for project in before:
        score, rows = base.evaluate_retention(model, processor, args.career,
            [t for t in train if t["project_id"] == project], context["executions"],
            context["manifest"]["holdout_project"], "cuda:0", root, f"project-{project}-after")
        after[project] = {"score": score, "records": rows}
    recall_before, stability_before = base.evaluate_retention(model, processor, args.career,
        context["tasks"], context["executions"], context["manifest"]["holdout_project"],
        "cuda:0", root, "before-heldout")
    for task in context["tasks"]:
        if task["project_id"] != context["manifest"]["holdout_project"]:
            continue
        repo = work / task["project_id"]
        source = next((repo / "src").glob("*_logic.py")).read_text()
        model.eval()
        predicted = base.choose(model, processor, base.prompt(task["ticket"], source, []), "cuda:0")
        passed = repair(task, predicted, repo, context["executions"])
        records.append(task_record(task, predicted, passed, held_out=True, review_loss=None))
    recall_after, stability_after = base.evaluate_retention(model, processor, args.career,
        context["tasks"], context["executions"], context["manifest"]["holdout_project"],
        "cuda:0", root, "after-heldout")
    adapter = root / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    adapter_bytes = sum((adapter / name).stat().st_size for name in ("adapter_config.json", "adapter_model.safetensors"))
    forgetting = {p: before[p]["score"] - after[p]["score"] for p in before}
    held = [r for r in records if r["held_out"]]
    result.update(
        evaluation_access="closed-book", update_policy=condition,
        update_indices=sorted(indices), update_count=count, lora_rank=8,
        failed_task_update_count=sum(not r["passed"] and r["review_loss"] is not None for r in records),
        adapter_serialized_bytes=adapter_bytes, adapter_sha256=protocol.sha(adapter / "adapter_model.safetensors"),
        records=records, held_out_success=sum(r["passed"] for r in held) / len(held),
        prediction_counts=dict(collections.Counter(r["predicted"] for r in held)),
        project_retention_before=before, project_retention_after=after, project_forgetting=forgetting,
        forgetting=sum(forgetting[p] for p in list(before)[:-1]) / (len(before) - 1),
        heldout_no_update_recall_delta=recall_before - recall_after,
        retention_before_records=stability_before, retention_after_records=stability_after,
    )
    protocol.write_json(root / "results.json", result)
    print(f"COMPLETE {args.career.name} {condition} updates={count} success={result['held_out_success']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("rag-suite",) + protocol.LORA, required=True)
    parser.add_argument("--career", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    context = protocol.load_context(args.career, args.v2)
    if args.model != context["references"]["frozen"]["model"]:
        raise ValueError("model differs from sealed V2 reference")
    with protocol.isolated_test_bytecode():
        if args.condition == "rag-suite":
            run_rag(args, context)
        elif args.cpu_only:
            raise ValueError("CPU-only is for fixed retrieval")
        else:
            run_lora(args, context)


if __name__ == "__main__":
    main()
