"""Materialize deterministic, intentionally faulty Python micro-repositories.

All projects share six latent engineering rules but use project-local names.
Every task has its own failing unittest selector, so a future agent runner can
evaluate exactly one sequential experience at a time without score leakage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .generator import Task


@dataclass(frozen=True)
class ExecutableTask:
    task_id: str
    project_id: str
    repo_relative_path: str
    test_command: str

    def public_record(self) -> dict[str, str]:
        return {
            "task_id": self.task_id,
            "project_id": self.project_id,
            "repo_relative_path": self.repo_relative_path,
            "test_command": self.test_command,
        }


def _implementation(rule: str, index: int) -> str:
    functions = {
        "lifecycle": (
            f"def lifecycle_{index}(resource_active: bool, shutdown_requested: bool) -> bool:\n"
            "    return resource_active or shutdown_requested\n"
        ),
        "concurrency": (
            f"def concurrency_{index}(current_version: int, candidate_version: int) -> bool:\n"
            "    return candidate_version >= current_version\n"
        ),
        "cache": (
            f"def cache_{index}(cached_revision: int, current_revision: int) -> bool:\n"
            "    return cached_revision == current_revision\n"
        ),
        "compatibility": (
            f"def compatibility_{index}(payload: dict[str, str]) -> str:\n"
            "    return payload['new_field']\n"
        ),
        "ownership": (
            f"def ownership_{index}(owners: list[str]) -> bool:\n"
            "    return len(owners) >= 1\n"
        ),
        "transaction": (
            f"def transaction_{index}(balance: int, delta: int, limit: int) -> bool:\n"
            "    return balance + delta >= limit\n"
        ),
    }
    return functions[rule]


def _test(rule: str, index: int) -> str:
    assertions = {
        "lifecycle": f"self.assertFalse(logic.lifecycle_{index}(True, True))",
        "concurrency": f"self.assertFalse(logic.concurrency_{index}(7, 7))",
        "cache": f"self.assertTrue(logic.cache_{index}(7, 8))",
        "compatibility": f"self.assertEqual(logic.compatibility_{index}({{'legacy_field': 'kept'}}), 'kept')",
        "ownership": f"self.assertFalse(logic.ownership_{index}(['worker-a', 'worker-b']))",
        "transaction": f"self.assertFalse(logic.transaction_{index}(8, 5, 10))",
    }
    return f"    def test_{rule}_{index}(self):\n        {assertions[rule]}\n"


def materialize_micro_repositories(tasks: Iterable[Task], output: Path) -> list[ExecutableTask]:
    grouped: dict[str, list[Task]] = {}
    for task in tasks:
        grouped.setdefault(task.project_id, []).append(task)

    executions: list[ExecutableTask] = []
    for project_id, project_tasks in sorted(grouped.items()):
        repo = output / "repos" / project_id
        package = project_id.replace("-", "_")
        source = [f'"""Controlled MPBench micro-repository: {project_id}."""\n\n']
        tests = ["import unittest\n\n", f"from src import {package}_logic as logic\n\n\n", "class ProjectLogicTests(unittest.TestCase):\n"]
        for task in project_tasks:
            source.append(_implementation(task.latent_rule, task.order) + "\n")
            tests.append(_test(task.latent_rule, task.order) + "\n")
            selector = f"tests.test_project_logic.ProjectLogicTests.test_{task.latent_rule}_{task.order}"
            executions.append(
                ExecutableTask(
                    task_id=task.task_id,
                    project_id=project_id,
                    repo_relative_path=str(Path("repos") / project_id),
                    test_command=f"python3 -m unittest {selector}",
                )
            )
        (repo / "src").mkdir(parents=True, exist_ok=False)
        (repo / "tests").mkdir(parents=True, exist_ok=False)
        (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "tests" / "__init__.py").write_text("", encoding="utf-8")
        (repo / "src" / f"{package}_logic.py").write_text("".join(source), encoding="utf-8")
        (repo / "tests" / "test_project_logic.py").write_text("".join(tests), encoding="utf-8")
    return executions


def write_execution_manifest(tasks: Iterable[ExecutableTask], output: Path) -> None:
    path = output / "executions.public.jsonl"
    path.write_text(
        "".join(json.dumps(task.public_record(), sort_keys=True) + "\n" for task in tasks),
        encoding="utf-8",
    )
