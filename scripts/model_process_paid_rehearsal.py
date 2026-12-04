"""Causal replay selection and accounting for the matched neural comparison."""

from hashlib import sha256
from random import Random

from model_process.store import canonical
from scripts.run_model_process_step_feedback import units


CURRENT = "current-matched"
REPLAY = "paid-replay"
PRESERVE = "paid-replay-kl"
ARMS = (CURRENT, REPLAY, PRESERVE)
KL_WEIGHT = 0.1


def rehearsal_context(stream, seed, step, completed, first, receipt_for):
    """One earlier receipt, preferring a different protocol scope."""
    current = stream[step]
    previous = [event["step"] for event in completed if stream[event["step"]]["scope"] != current["scope"]]
    eligible = previous or [event["step"] for event in completed]
    if not eligible:
        return {"item": current, "replay": None}
    prior = Random(f"paid-rehearsal:{seed}:{step}").choice(eligible)
    assert 0 <= prior < step and first[prior]["step"] == prior
    receipt = receipt_for(prior)
    answer = first[prior]["answer"]
    teacher = {}
    for view, target in (("digit", receipt["digit"]), ("code", receipt["label"])):
        probabilities = answer[view]
        if max(range(4), key=probabilities.__getitem__) == target:
            teacher[view] = probabilities
    return {"item": current,
            "replay": {"step": prior, "item": stream[prior], "receipt": receipt, "teacher": teacher}}


def context_digest(context):
    return sha256(canonical(context)).hexdigest()


def training_cost(lengths, padded, passes=1):
    return units(lengths, padded, training=True) | {"forward_calls": passes}
