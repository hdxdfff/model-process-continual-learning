"""Deterministic decisions over legal feedback and a bounded compute lease."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class LearningDecision:
    action: str
    source: int
    steps: int
    reason: str


def choose_learning(losses, *, lease, live_updates, revisit_loss):
    """Choose a verified experience and one candidate write within the lease.

    Each entry is (stream step, loss of the already submitted prediction).
    The caller releases examples and validates candidates through the runtime.
    """
    if type(lease) is not int or lease < 0 or type(live_updates) is not int or live_updates < 0:
        raise ValueError("remaining lease and live updates must be nonnegative integers")
    if any(type(step) is not int or step < 0 or not isfinite(loss) or loss < 0 for step, loss in losses):
        raise ValueError("invalid released prediction evidence")
    if revisit_loss is not None and (not isfinite(revisit_loss) or revisit_loss < 0):
        raise ValueError("invalid revisit evidence")
    if not lease or not losses:
        return LearningDecision("retain", -1, 0, "no-admissible-write")
    source, hard = max(losses, key=lambda item: (item[1], -item[0]))
    if live_updates >= 4 and revisit_loss is not None and revisit_loss >= hard:
        return LearningDecision("consolidate", source, 1, "revisit-loss-supports-consolidation")
    return LearningDecision("learn", source, 1, "largest-matured-prediction-loss")


def choose_dispatch(*, task_ready, idle_slots, reload_cost):
    """Wake to serve an admitted task. Suspend when the idle lease covers loading."""
    if type(task_ready) is not bool or type(idle_slots) is not int or type(reload_cost) is not int:
        raise ValueError("invalid dispatch observation")
    if idle_slots < 0 or reload_cost < 1:
        raise ValueError("invalid idle lease or reload cost")
    if task_ready:
        return "infer"
    return "hibernate" if idle_slots >= reload_cost else "idle"
