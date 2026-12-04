from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from random import Random
from typing import Iterable


RULES = (
    "lifecycle",
    "concurrency",
    "cache",
    "compatibility",
    "ownership",
    "transaction",
)
SURFACES = (
    ("python-service", "handler", "context", "fixture"),
    ("typescript-client", "hook", "store", "spec"),
    ("java-worker", "listener", "session", "test"),
    ("go-daemon", "goroutine", "channel", "case"),
)


@dataclass(frozen=True)
class CareerConfig:
    seed: int = 20260917
    projects: int = 4
    tasks_per_project: int = 15


@dataclass(frozen=True)
class Task:
    task_id: str
    project_id: str
    order: int
    surface: str
    ticket: str
    latent_rule: str

    def public_record(self) -> dict[str, object]:
        record = asdict(self)
        record.pop("latent_rule")
        return record


def _task_ticket(rule: str, words: tuple[str, ...], variant: int) -> str:
    component, boundary, test_word = words[1:]
    templates = {
        "lifecycle": f"Ensure {component} releases its {boundary} on shutdown; add a {test_word}.",
        "concurrency": f"Prevent a stale {component} update when callbacks overlap; add a {test_word}.",
        "cache": f"Invalidate the {component} cache after a {boundary} change; add a {test_word}.",
        "compatibility": f"Keep the {component} contract compatible when {boundary} is absent; add a {test_word}.",
        "ownership": f"Make one {component} own each {boundary}; add a {test_word}.",
        "transaction": f"Make the {component} {boundary} update atomic; add a {test_word}.",
    }
    return f"Issue {variant}: {templates[rule]}"


def generate_career(config: CareerConfig) -> list[Task]:
    if config.projects < 2:
        raise ValueError("at least two projects are required for transfer")
    if config.tasks_per_project < len(RULES):
        raise ValueError("each project must contain every latent rule")

    rng = Random(config.seed)
    tasks: list[Task] = []
    for project_index in range(config.projects):
        words = SURFACES[project_index % len(SURFACES)]
        project_id = f"project-{project_index:02d}"
        project_rules = list(RULES)
        while len(project_rules) < config.tasks_per_project:
            project_rules.append(rng.choice(RULES))
        rng.shuffle(project_rules)
        for order, rule in enumerate(project_rules):
            tasks.append(
                Task(
                    task_id=f"{project_id}-task-{order:03d}",
                    project_id=project_id,
                    order=order,
                    surface=words[0],
                    ticket=_task_ticket(rule, words, order),
                    latent_rule=rule,
                )
            )
    return tasks


def stream_hash(tasks: Iterable[Task], *, include_labels: bool = False) -> str:
    records = [task.public_record() if not include_labels else asdict(task) for task in tasks]
    canonical = repr(records).encode("utf-8")
    return sha256(canonical).hexdigest()
