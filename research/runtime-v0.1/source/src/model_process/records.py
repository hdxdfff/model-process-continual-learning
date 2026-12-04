from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BaseRef:
    model_id: str
    revision: str
    sha256: str
    schema: int = 1

    def __post_init__(self):
        if not self.model_id or not self.revision or self.schema != 1:
            raise ValueError("base model, immutable revision and supported schema required")
        if len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256):
            raise ValueError("base sha256 must be a lowercase SHA-256 digest")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class TrainingExample:
    prompt: str
    target: str


@dataclass(frozen=True)
class Experience:
    episode_id: str
    process_id: str
    parent_commit: str
    observation: str
    actions: tuple[str, ...]
    outcome: str
    reward: float
    verifier: str
    evidence: str
    passed: bool | None
    target: str | None = None
    importance: float = 0.5

    def __post_init__(self):
        if not self.episode_id or not self.process_id or not self.parent_commit:
            raise ValueError("episode identity and causal parent required")
        if self.passed is not None and type(self.passed) is not bool:
            raise ValueError("passed must be bool or None")
        for value in (self.reward, self.importance):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("reward and importance must be finite values in [0, 1]")

    @property
    def eligible(self):
        # v0 uses verified positive SFT only; failures remain archive-only.
        return (self.passed is True and self.reward >= .5 and bool(self.verifier.strip())
                and bool(self.evidence.strip()) and bool(self.target and self.target.strip()))

    def example(self):
        if not self.eligible:
            raise ValueError("experience has no verified positive training target")
        return TrainingExample(self.observation, self.target)


@dataclass(frozen=True)
class Validation:
    before: dict[str, float]
    after: dict[str, float]
    max_drop: float = 0.02

    def __post_init__(self):
        if not self.before or self.before.keys() != self.after.keys():
            raise ValueError("sentinel results must be nonempty and have identical keys")
        if not math.isfinite(self.max_drop) or self.max_drop < 0:
            raise ValueError("invalid sentinel tolerance")
        if any(not math.isfinite(x) for x in (*self.before.values(), *self.after.values())):
            raise ValueError("non-finite sentinel result")

    @property
    def accept(self):
        return all(self.before[k] - self.after[k] <= self.max_drop for k in self.before)

    def to_dict(self):
        return {**asdict(self), "accept": self.accept}
