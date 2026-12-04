"""CPU-only controls and provenance for the post-V2 ablations."""
from __future__ import annotations

import hashlib
import contextlib
import json
import math
import os
import tempfile
from pathlib import Path

import run_review_supervised as base

PROTOCOL = "mpbench-v3-post-v2-ablation"
GATES = ("success", "all-feedback")
MODES = ("fixed", "single", "six", "balanced")
LORA = ("lora-all-feedback", "lora-count-matched")
RAG = tuple(f"rag-{mode}-{gate}" for gate in GATES for mode in MODES)
CONDITIONS = RAG + LORA


@contextlib.contextmanager
def isolated_test_bytecode():
    """Ignore existing repo .pyc files and never write reusable test bytecode."""
    names = ("PYTHONPYCACHEPREFIX", "PYTHONDONTWRITEBYTECODE")
    previous = {name: os.environ.get(name) for name in names}
    with tempfile.TemporaryDirectory(prefix="mpbench-test-bytecode-") as folder:
        os.environ["PYTHONPYCACHEPREFIX"] = folder
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            yield
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {name: sha(root / name) for name in (
        "run_review_supervised.py", "review_ablation_protocol.py", "run_review_ablation.py",
    )}


def review_label(item: str) -> str:
    label = item.rsplit("\nCorrect label: ", 1)[-1]
    if label not in base.RULES:
        raise ValueError("invalid archive review label")
    return label


def select_reviews(memory: list[str], ticket: str, mode: str) -> list[str]:
    if mode in ("fixed", "single"):
        return base.retrieve(memory, ticket, 1)
    if mode == "six":
        return base.retrieve(memory, ticket, 6)
    if mode != "balanced":
        raise ValueError(f"unknown retrieval mode: {mode}")
    selected = []
    seen = set()
    for item in base.retrieve(memory, ticket, len(memory)):
        label = review_label(item)
        if label not in seen:
            selected.append(item)
            seen.add(label)
    return selected


def feedback_archive(tasks: list[dict], holdout: str, budget: int) -> list[str]:
    memory = []
    for task in tasks:
        if task["project_id"] != holdout:
            base.append_bounded(memory, f"Ticket: {task['ticket']}\nCorrect label: {task['latent_rule']}", budget)
    return memory


def update_indices(total: int, count: int) -> set[int]:
    if not 0 <= count <= total:
        raise ValueError("update count outside trajectory")
    return {math.floor((i + 0.5) * total / count) for i in range(count)}


def write_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_context(career: Path, v2: Path) -> dict:
    manifest = json.loads((career / "manifest.json").read_text())
    tasks = [json.loads(line) for line in (career / "tasks.evaluator.jsonl").read_text().splitlines()]
    executions = {x["task_id"]: x for x in map(json.loads, (career / "executions.public.jsonl").read_text().splitlines())}
    references = {c: json.loads((v2 / c / "results.json").read_text()) for c in ("frozen", "rag", "online-lora")}
    for condition, result in references.items():
        if (result["protocol_version"] != "mpbench-v2-accepted-fixed-seed"
                or result["task_stream_sha256"] != manifest["public_stream_sha256"]
                or result["run_seed"] != manifest["config"]["seed"]
                or result["runner_sha256"] != sha(Path(base.__file__))
                or result["condition"] != condition):
            raise ValueError(f"invalid V2 reference: {condition}")
    budget = references["online-lora"]["adapter_serialized_bytes"]
    if budget != references["rag"]["rag_archive_budget_bytes"]:
        raise ValueError("V2 storage caps mismatch")
    if references["rag"]["budget_reference_sha256"] != sha(v2 / "online-lora/results.json"):
        raise ValueError("V2 budget reference mismatch")
    success = json.loads((v2 / "rag/archive.json").read_text())
    if base.archive_bytes(success) != references["rag"]["rag_archive_bytes"]:
        raise ValueError("V2 archive byte mismatch")
    allowed = {f"Ticket: {t['ticket']}\nCorrect label: {t['latent_rule']}"
               for t in tasks if t["project_id"] != manifest["holdout_project"]}
    if not set(success) <= allowed:
        raise ValueError("archive contains non-training examples")
    expected_success = []
    task_map = {t["task_id"]: t for t in tasks}
    for record in references["rag"]["records"]:
        if not record["held_out"] and record["passed"]:
            task = task_map[record["task_id"]]
            base.append_bounded(expected_success, f"Ticket: {task['ticket']}\nCorrect label: {task['latent_rule']}", budget)
    if success != expected_success:
        raise ValueError("V2 success archive does not match passed training records")
    return {
        "manifest": manifest, "tasks": tasks, "executions": executions, "references": references,
        "archives": {"success": success, "all-feedback": feedback_archive(tasks, manifest["holdout_project"], budget)},
        "source_hashes": {**{c: sha(v2 / c / "results.json") for c in references},
                          "rag_archive": sha(v2 / "rag/archive.json")},
        "career_files": {f: sha(career / f) for f in (
            "manifest.json", "tasks.evaluator.jsonl", "executions.public.jsonl",
        )},
        "budget": budget,
    }


def valid_existing(path: Path, context: dict, condition: str) -> bool:
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    expected = {
        "protocol_version": PROTOCOL, "condition": condition, "code_hashes": code_hashes(),
        "source_hashes": context["source_hashes"], "career_files": context["career_files"],
    }
    if any(result.get(k) != v for k, v in expected.items()):
        raise ValueError(f"incompatible existing result: {path}")
    return True
