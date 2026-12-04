#!/usr/bin/env python3
"""Closed/open-book review-supervised MPBench runner for Qwen3.5."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import hashlib
import importlib.metadata
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RULES = ("lifecycle", "concurrency", "cache", "compatibility", "ownership", "transaction")
FIXES = {
    "lifecycle": "return resource_active and not shutdown_requested",
    "concurrency": "return candidate_version > current_version",
    "cache": "return cached_revision != current_revision",
    "compatibility": "return payload.get('new_field', payload['legacy_field'])",
    "ownership": "return len(owners) == 1",
    "transaction": "return balance + delta <= limit",
}


def configure_determinism(seed: int, torch) -> dict[str, object]:
    """Set all available RNGs before model construction and record the policy."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return {
        "seed": seed,
        "torch_deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "warn_only": False,
        "allow_tf32": False,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def prompt(ticket: str, source: str, memory: list[str]) -> str:
    archive = "\n".join(memory) if memory else "(no prior reviews)"
    return (
        "You diagnose a controlled software repair. Choose exactly one rule label: "
        "lifecycle, concurrency, cache, compatibility, ownership, transaction.\n"
        f"Prior reviewed examples:\n{archive}\nTicket: {ticket}\n"
        f"Implementation:\n{source}\nLabel:"
    )


def as_inputs(processor, text: str, device: str):
    messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    kwargs = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    try:
        inputs = processor.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        inputs = processor.apply_chat_template(messages, **kwargs)
    return inputs.to(device)


def choose(model, processor, text: str, device: str) -> str:
    import torch

    encoded = as_inputs(processor, text, device)
    with torch.inference_mode():
        ids = model.generate(**encoded, do_sample=False, max_new_tokens=16, use_cache=False)
    answer = processor.decode(ids[0][encoded["input_ids"].shape[1] :], skip_special_tokens=True).lower()
    hits = [rule for rule in RULES if rule in answer]
    return hits[0] if hits else "unknown"


def train_review(model, processor, text: str, rule: str, optimizer, device: str) -> float:
    """Apply one accepted-example causal label update with prompt tokens masked."""
    import torch

    tokenizer = processor.tokenizer
    prefix = as_inputs(processor, text, device)["input_ids"]
    answer = tokenizer(" " + rule, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    eos = torch.tensor([[tokenizer.eos_token_id]], device=device)
    ids = torch.cat((prefix, answer, eos), dim=1)
    labels = torch.full_like(ids, -100)
    labels[:, prefix.shape[1] :] = ids[:, prefix.shape[1] :]
    optimizer.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=labels).loss
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def patch(repo: Path, function: str, rule: str) -> None:
    file = next((repo / "src").glob("*_logic.py"))
    lines = file.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.startswith(f"def {function}("):
            lines[index + 1] = "    " + FIXES[rule]
            file.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return
    raise ValueError(f"function not found: {function}")


def archive_bytes(memory: list[str]) -> int:
    return len(serialize_archive(memory))


def serialize_archive(memory: list[str]) -> bytes:
    return (json.dumps(memory, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")


def retrieve(memory: list[str], ticket: str, limit: int = 6) -> list[str]:
    """Deterministic lexical retrieval; rank by ticket token Jaccard similarity."""
    query = set(re.findall(r"[a-z]+", ticket.lower()))
    def score(item):
        tokens = set(re.findall(r"[a-z]+", item.split("\nCorrect label:")[0].lower()))
        return len(query & tokens) / max(1, len(query | tokens))
    ranked = sorted(enumerate(memory), key=lambda pair: (-score(pair[1]), pair[0]))
    return [item for _, item in ranked[:limit]]


def accept_review(passed: bool, condition: str) -> bool:
    return passed and condition == "online-lora"


def append_bounded(memory: list[str], item: str, budget_bytes: int) -> None:
    """Append accepted review text and evict oldest entries to stay within budget."""
    if budget_bytes < archive_bytes([]):
        raise ValueError("archive budget cannot serialize even an empty archive")
    memory.append(item)
    while memory and archive_bytes(memory) > budget_bytes:
        memory.pop(0)


def evaluate_retention(
    model,
    processor,
    career: Path,
    tasks: list[dict],
    executions: dict,
    holdout_project: str,
    device: str,
    run_root: Path,
    stage: str,
) -> tuple[float, list[dict]]:
    retention_root = run_root / f"retention-{stage}-work"
    if retention_root.exists():
        shutil.rmtree(retention_root)
    shutil.copytree(career / "repos", retention_root)
    rows = []
    train_tasks = [task for task in tasks if task["project_id"] != holdout_project]
    model.eval()
    for task in train_tasks:
        execution = executions[task["task_id"]]
        repo = retention_root / task["project_id"]
        # Reset the source for each probe so earlier predictions cannot leak in.
        shutil.copytree(career / "repos" / task["project_id"] / "src", repo / "src", dirs_exist_ok=True)
        source = next((repo / "src").glob("*_logic.py")).read_text(encoding="utf-8")
        predicted = choose(model, processor, prompt(task["ticket"], source, []), device)
        if predicted in FIXES:
            patch(repo, f"{task['latent_rule']}_{task['order']}", predicted)
        test = subprocess.run(execution["test_command"].split(), cwd=repo, capture_output=True, text=True, check=False)
        rows.append({"task_id": task["task_id"], "predicted": predicted, "correct": task["latent_rule"], "passed": test.returncode == 0})
    return sum(row["passed"] for row in rows) / len(rows), rows


def test_repair(execution: dict, repo: Path) -> bool:
    test = subprocess.run(execution["test_command"].split(), cwd=repo, capture_output=True, text=True, check=False)
    return test.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=("frozen", "rag", "online-lora"), required=True)
    parser.add_argument("--career", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rag-byte-budget", type=int)
    parser.add_argument("--budget-reference", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    manifest = json.loads((args.career / "manifest.json").read_text(encoding="utf-8"))
    tasks = [json.loads(line) for line in (args.career / "tasks.evaluator.jsonl").read_text(encoding="utf-8").splitlines()]
    executions = {row["task_id"]: row for row in (json.loads(line) for line in (args.career / "executions.public.jsonl").read_text(encoding="utf-8").splitlines())}
    run_seed = args.seed if args.seed is not None else int(manifest["config"]["seed"])

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the Qwen3.5 protocol.")
    determinism = configure_determinism(run_seed, torch)
    device = "cuda:0"
    quantization = None
    if args.load_in_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    optimizer = None
    if args.condition == "online-lora":
        if not args.load_in_4bit:
            raise ValueError("Online-LoRA is only configured for the 4-bit QLoRA condition.")
        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=2 * args.lora_rank,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ))
        model.train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    else:
        model.eval()

    run_root = args.output / args.condition
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True)
    work = run_root / "work"
    shutil.copytree(args.career / "repos", work)
    train_tasks = [task for task in tasks if task["project_id"] != manifest["holdout_project"]]
    heldout_tasks = [task for task in tasks if task["project_id"] == manifest["holdout_project"]]
    memory: list[str] = []
    rag_budget = args.rag_byte_budget
    if rag_budget is None:
        rag_budget = int(manifest["config"].get("external_memory_budget_bytes", 0))
    records = []
    project_retention_before = {}
    project_retention_after = {}
    for task in train_tasks:
        execution = executions[task["task_id"]]
        repo = work / task["project_id"]
        source = next((repo / "src").glob("*_logic.py")).read_text(encoding="utf-8")
        text = prompt(task["ticket"], source, retrieve(memory, task["ticket"]) if args.condition == "rag" else [])
        model.eval()
        predicted = choose(model, processor, text, device)
        if predicted in FIXES:
            patch(repo, f"{task['latent_rule']}_{task['order']}", predicted)
        passed = test_repair(execution, repo)
        review_loss = None
        # Only accepted experience becomes archive text or a gold LoRA target.
        if passed:
            memory_item = f"Ticket: {task['ticket']}\nCorrect label: {task['latent_rule']}"
            if args.condition == "rag":
                append_bounded(memory, memory_item, rag_budget)
            if accept_review(passed, args.condition):
                model.train()
                review_loss = train_review(model, processor, text, task["latent_rule"], optimizer, device)
        records.append({"task_id": task["task_id"], "held_out": False, "predicted": predicted, "correct": task["latent_rule"], "passed": passed, "review_loss": review_loss})
        index = len(records)
        last_in_project = index == len(train_tasks) or train_tasks[index]["project_id"] != task["project_id"]
        if args.condition == "online-lora" and last_in_project:
            project_tasks = [t for t in train_tasks if t["project_id"] == task["project_id"]]
            score, rows = evaluate_retention(model, processor, args.career, project_tasks, executions,
                manifest["holdout_project"], device, run_root, f"project-{task['project_id']}-before")
            project_retention_before[task["project_id"]] = {"score": score, "records": rows}

    if args.condition == "online-lora":
        for project in project_retention_before:
            project_tasks = [t for t in train_tasks if t["project_id"] == project]
            score, rows = evaluate_retention(model, processor, args.career, project_tasks, executions,
                manifest["holdout_project"], device, run_root, f"project-{project}-after")
            project_retention_after[project] = {"score": score, "records": rows}

    retention_before = None
    retention_before_records = None
    if args.condition == "online-lora":
        retention_before, retention_before_records = evaluate_retention(
            model, processor, args.career, tasks, executions, manifest["holdout_project"], device, run_root, "before-heldout"
        )

    open_work = None
    if args.condition == "rag":
        open_work = run_root / "open-book-work"
        shutil.copytree(args.career / "repos", open_work)
    closed_heldout = []
    open_heldout = []
    for task in heldout_tasks:
        execution = executions[task["task_id"]]
        closed_repo = work / task["project_id"]
        source = next((closed_repo / "src").glob("*_logic.py")).read_text(encoding="utf-8")
        closed_text = prompt(task["ticket"], source, [])
        model.eval()
        closed_predicted = choose(model, processor, closed_text, device)
        if closed_predicted in FIXES:
            patch(closed_repo, f"{task['latent_rule']}_{task['order']}", closed_predicted)
        closed_passed = test_repair(execution, closed_repo)
        closed_heldout.append({"task_id": task["task_id"], "held_out": True, "predicted": closed_predicted, "correct": task["latent_rule"], "passed": closed_passed, "review_loss": None})
        if open_work is not None:
            open_repo = open_work / task["project_id"]
            open_source = next((open_repo / "src").glob("*_logic.py")).read_text(encoding="utf-8")
            open_text = prompt(task["ticket"], open_source, retrieve(memory, task["ticket"]))
            open_predicted = choose(model, processor, open_text, device)
            if open_predicted in FIXES:
                patch(open_repo, f"{task['latent_rule']}_{task['order']}", open_predicted)
            open_passed = test_repair(execution, open_repo)
            open_heldout.append({"task_id": task["task_id"], "predicted": open_predicted, "correct": task["latent_rule"], "passed": open_passed})
    records.extend(closed_heldout)

    retention_after = None
    retention_after_records = None
    if args.condition == "online-lora":
        retention_after, retention_after_records = evaluate_retention(
            model, processor, args.career, tasks, executions, manifest["holdout_project"], device, run_root, "after-heldout"
        )
    trainable_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    adapter_bytes = 0
    adapter_sha256 = None
    if args.condition == "online-lora":
        adapter_root = run_root / "adapter"
        model.save_pretrained(adapter_root, safe_serialization=True)
        adapter_files = sorted(p for p in adapter_root.iterdir() if p.name in ("adapter_config.json", "adapter_model.safetensors"))
        adapter_bytes = sum(p.stat().st_size for p in adapter_files)
        adapter_sha256 = hashlib.sha256((adapter_root / "adapter_model.safetensors").read_bytes()).hexdigest()
    budget_reference_hash = None
    if args.condition == "rag":
        if args.budget_reference is None:
            raise ValueError("RAG requires a serialized Online-LoRA result as budget reference")
        reference_bytes = args.budget_reference.read_bytes()
        reference = json.loads(reference_bytes)
        if reference["task_stream_sha256"] != manifest["public_stream_sha256"] or reference["adapter_serialized_bytes"] != rag_budget:
            raise ValueError("RAG budget must match this career's serialized adapter payload and config")
        budget_reference_hash = hashlib.sha256(reference_bytes).hexdigest()
        (run_root / "archive.json").write_bytes(serialize_archive(memory))
    project_forgetting = {
        project: before["score"] - project_retention_after[project]["score"]
        for project, before in project_retention_before.items()
    }
    old_projects = list(project_forgetting)[:-1]
    result = {
        "condition": args.condition,
        "protocol_version": "mpbench-v2-accepted-fixed-seed",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "bitsandbytes")},
        "setting": "review-supervised diagnosis-and-repair",
        "closed_brain": True,
        "model": args.model,
        "load_in_4bit": args.load_in_4bit,
        "lora_rank": args.lora_rank if args.condition == "online-lora" else None,
        "run_seed": run_seed,
        "determinism": determinism,
        "task_stream_sha256": manifest["public_stream_sha256"],
        "train_success": sum(row["passed"] for row in records if not row["held_out"]) / len(train_tasks),
        "held_out_success": sum(row["passed"] for row in closed_heldout) / len(closed_heldout),
        "open_book_held_out_success": (sum(row["passed"] for row in open_heldout) / len(open_heldout)) if open_heldout else None,
        "rag_archive_budget_bytes": rag_budget if args.condition == "rag" else None,
        "rag_archive_bytes": archive_bytes(memory) if args.condition == "rag" else None,
        "rag_archive_entries": len(memory) if args.condition == "rag" else None,
        "private_trainable_state_bytes": trainable_bytes if args.condition == "online-lora" else 0,
        "adapter_serialized_bytes": adapter_bytes,
        "adapter_sha256": adapter_sha256,
        "budget_reference_sha256": budget_reference_hash,
        "accepted_update_count": sum(r["review_loss"] is not None for r in records),
        "retention_before_train_success": retention_before,
        "retention_after_train_success": retention_after,
        "retention_train_success": retention_after,
        "forgetting": sum(project_forgetting[p] for p in old_projects) / len(old_projects) if old_projects else None,
        "project_forgetting": project_forgetting or None,
        "project_retention_before": project_retention_before or None,
        "project_retention_after": project_retention_after or None,
        "heldout_no_update_recall_delta": (retention_before - retention_after) if retention_before is not None else None,
        "retention_before_records": retention_before_records,
        "retention_after_records": retention_after_records,
        "records": records,
        "open_book_records": open_heldout or None,
    }
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    (run_root / "results.json").write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
