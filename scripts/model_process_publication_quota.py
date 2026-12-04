"""Shared, portable rules for the fixed-publication experiment."""

from random import Random

from scripts.model_process_cycle_workload import REVISION, TASKS


VERSION = "equal-publication-v1"
ARMS = ("uniform", "risk", "latest")
BOUNDARIES = (20, 43, 60, 79, 100)
PERIOD = (7, 14, 20)
AUDITED_WINDOWS = ((1, 7), (81, 87))
GEOMETRY_FILES = ("public", "audit-public")
LIMIT = 320
COHORT_FILES = ("public", "evaluator", "audit-public", "audit-private")
PINNED_MODEL = REVISION


def windows(cycles):
    if cycles == 8:
        return (4, 8)
    if cycles == 100:
        return tuple(offset + end for offset in range(0, 100, 20) for end in PERIOD)
    raise ValueError("unregistered cycle count")


def audit_marks(cycles):
    ranges = ((1, 4),) if cycles == 8 else AUDITED_WINDOWS
    return [i for first, last in ranges for i in range(first, last + 1)]


def limits(cycles):
    # First answers, before/after probes, teacher and train for each real backward,
    # and two witness reads per operating-system boundary.
    updates = cycles + len(windows(cycles))
    sequences = TASKS * cycles + 6 * updates + 14
    return {
        "forward_sequences": sequences, "forward_padded": LIMIT * sequences,
        "forward_tokens": LIMIT * sequences, "forward_calls": TASKS * cycles + 4 * updates + 14,
        "receipt_calls": TASKS * cycles, "retrieved_examples": 0,
        "backward_sequences": updates, "backward_padded": LIMIT * updates,
        "train_tokens": LIMIT * updates,
    }


def select(arm, seed, end, offer):
    if arm == "uniform":
        return Random(f"{VERSION}:{seed}:{end}:uniform").choice(offer)
    if arm == "risk":
        return min(offer, key=lambda row: (row["decision"]["risk"], row["source"]))
    if arm == "latest":
        return offer[-1]
    raise ValueError("unregistered ranking rule")
