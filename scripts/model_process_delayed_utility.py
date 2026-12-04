"""Frozen design and legal predictors for the publication-utility study."""

from math import fsum

from scripts.calibrate_model_process_gate import gate_features, policy_decision
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash


VERSION = "delayed-publication-utility-v1"
ANCHORS = (13, 27, 41, 55, 69, 83)
HORIZONS = (1, 4, 12)
PANEL_CLOCKS = (0, 4, 12)
ARMS = ("submit", "retain")
FEATURES = ("current_loss_delta", "return_loss_delta", "probability_shift",
            "source_loss", "prior_released_accuracy", "known_protocol_phase")
RIDGE = (.02, .2, 2.)
POLICIES = ("always", "retain", "sentinel", "immediate", "delayed")


def features(gate, training, actual, source_label, previous_hits, anchor, calibration):
    before, after = gate
    raw = gate_features(before, after, actual, source_label)
    assert len(previous_hits) == 20 and all(type(value) is bool for value in previous_hits)
    vector = [raw[0],raw[1],raw[3],training["loss"],sum(previous_hits)/20,((anchor-1)%5)/4]
    scores = {"sentinel_risk":max(raw[:2])-.03,
              "immediate_risk":policy_decision("calibrated",raw,calibration)[1]}
    return {"inputs": [round(v,12) for v in vector], **{key:round(v,12) for key,v in scores.items()}}


def predict(payload, model):
    assert model["features"] == list(FEATURES)
    return round(model["intercept"] + fsum(
        (v-m)/s*w for v,m,s,w in zip(payload["inputs"],model["mean"],model["scale"],model["weight"],strict=True)
    ),12)


def actions(payload, model):
    value = predict(payload, model)
    return {"utility": value,
            "submit": {"always":True, "retain":False,
                       "sentinel":payload["sentinel_risk"]<=0.,
                       "immediate":payload["immediate_risk"]<=0.,
                       "delayed":value>0.}}


def interval(anchor):
    return range(anchor,anchor+HORIZONS[-1]+1)


def clock(cycle):
    return cycle*TASKS


def legal_receipt(ledger, offset, cycle):
    row = ledger[offset]
    assert row["step"] == offset and row["release_clock"] == offset+1+DELAY
    assert row["release_clock"] <= clock(cycle) and row["receipt"]["verified_target"]
    return row


def witness_code(paths):
    from pathlib import Path
    return {name:file_hash(Path(name)) for name in paths}
