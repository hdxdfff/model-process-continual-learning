from __future__ import annotations

from collections.abc import Sequence


def capability(outcomes: Sequence[bool]) -> float:
    if not outcomes:
        raise ValueError("capability requires at least one outcome")
    return sum(outcomes) / len(outcomes)


def experience_gain(before: Sequence[bool], after: Sequence[bool]) -> float:
    return capability(after) - capability(before)


def forward_transfer(fresh_held_out: Sequence[bool], experienced_held_out: Sequence[bool]) -> float:
    return experience_gain(fresh_held_out, experienced_held_out)


def forgetting(old_before: Sequence[bool], old_after: Sequence[bool]) -> float:
    return capability(old_before) - capability(old_after)


def plastic_state_efficiency(gain: float, private_state_bytes: int) -> float:
    if private_state_bytes <= 0:
        raise ValueError("private_state_bytes must be positive")
    return gain / (private_state_bytes / (1024 * 1024))
