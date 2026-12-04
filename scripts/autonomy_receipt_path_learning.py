"""Learn purchases and certificate writes from matched legal continuations."""

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_posterior import choices, score_set
from scripts.autonomy_composed_rank import CLOCK, PERIOD
from scripts.autonomy_composed_refresh_schedule import MASS, WIDTH
from scripts.autonomy_opening_parameter_control import (
    FOLDS, acquisition_features, fit_stage, pick, training_cards, value,
)


TRAIN = tuple(range(1, 5))
CHECK = tuple(range(5, 9))
LENGTH = len(TRAIN)
OFFER_FEATURES = 9
WRITE_FEATURES = 7
PROBE_MARGIN = .01


def answer_matrix(points, fields, ties, codes):
    return np.take_along_axis(codes, choices(points, fields, ties), axis=1)


def purchase_node(actor, factors, offerings, current, clock):
    base, raw = acquisition_features(actor, factors, offerings, current, clock)
    points, mass, law = factors.view(actor)
    fields, ties, codes = training_cards()
    predictions = answer_matrix(points, fields, ties, codes)
    # Shape (states, public queries * possible answers).
    ballots = np.eye(6)[predictions].reshape(len(points), -1)
    before = (mass @ ballots).reshape(-1, 6).max(axis=1).mean()
    for record, card in zip(raw, offerings, strict=True):
        verdict = card[4][choices(points, card[3], card[-1])]
        scenarios = mass[None, :] * (verdict == np.arange(6)[:, None])
        after = (scenarios @ ballots).reshape(6, -1, 6).max(axis=2).sum(axis=0).mean()
        gain = max(0., float(after - before))
        record.extend((round(gain, 8), round(gain * law[3], 8)))
    return {"base": base, "features": raw}


def choose_probe(node):
    values = np.asarray(node["features"])[:, OFFER_FEATURES - 2]
    base, best = node["base"], int(values.argmax())
    return best if values[best] > values[base] + PROBE_MARGIN else base


def write_node(actor, full, mass, law, inherited, current):
    fields, ties, codes = training_cards()
    ballots = answer_matrix(full, fields, ties, codes)
    probabilities = np.column_stack([(ballots == k) @ mass for k in range(6)])
    indexes = np.arange(len(fields))
    a, b = (score_set(head, MASS, fields, ties, codes) for head in (inherited, current))
    displacement = float((a != b).mean())
    quality_gap = float((probabilities[indexes, b] - probabilities[indexes, a]).mean())
    row = [1., np.log1p(law[2]), law[3], float(np.clip(law[4], -8., 8.)),
           float(actor.prior @ actor.rates), displacement, quality_gap]
    return {"base": 0, "features": [[0.] * WRITE_FEATURES, np.round(row, 8).tolist()]}


def sections(history):
    choices_by_tick = {str(c): [] for c in CLOCK}
    for root in history["roots"]:
        for node in root["menus"]:
            slot = choices_by_tick[str(node["clock"] % PERIOD)]
            slot.extend((node["decision"], [leaf["result"] for leaf in node["tails"][i]]) for i in TRAIN)
    choices_by_tick["write"] = [(r["write"], [r["matrix"][i]["result"] for i in (0, 1)])
                                for r in history["roots"]]
    return choices_by_tick


def fit_development(histories):
    grouped = [sections(h) for h in histories]
    names = (*map(str, CLOCK), "write")
    # An outer fold keeps entire histories out of both fitting and threshold selection.
    folds = [i // 3 % FOLDS for i in range(len(grouped))]
    audit = {}
    profile = {}
    for name in names:
        train = [parts[name] for parts in grouped]
        cells = []
        for fold in range(FOLDS):
            inner = [p for p, key in zip(train, folds, strict=True) if key != fold]
            model, _ = fit_stage(inner)
            outcomes = np.zeros(3, dtype=int)
            movements = 0
            for p, key in zip(train, folds, strict=True):
                if key != fold:
                    continue
                for node, realized in p:
                    move = pick(node, model)
                    movements += int(move != node["base"])
                    outcomes += np.asarray(realized[move]) - realized[node["base"]]
            cells.append({"fold": fold, "difference": outcomes.tolist(), "moves": movements,
                          "value": round(value(outcomes), 8)})
        profile[name], _ = fit_stage(train)
        audit[name] = cells
    return {"profile": profile, "outer": audit}
