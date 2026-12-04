"""Predict purchase utility by replaying the legal update rules on sampled protocols."""

from copy import deepcopy
from random import Random

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import choices, encode, prior_observations, score_set
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, TARGET, example, stamp
from scripts.autonomy_composed_receipt_model import count_loglaw, mismatch
from scripts.autonomy_composed_refresh_schedule import FIXED, MASS, WIDTH
from scripts.autonomy_hidden_table_live import table
from scripts.autonomy_opening_parameter_control import FOLDS, fit_stage, pick, value
from scripts.autonomy_receipt_path_learning import OFFER_FEATURES, purchase_node


DRAWS = 12
TRAIN_TAILS = (1, 2)
CHECK_TAILS = (3, 4)
TAILS = (0, *TRAIN_TAILS, *CHECK_TAILS)
FIRST_WINDOW = 4
MARGIN = .2
EXAM = 24
RECALL = 48
FEE_CAP = PERIOD + len(CLOCK)
PROBE_SCHEMA = "posterior-receipt-rollout-v1"
FEATURES = OFFER_FEATURES + 5


def forecast_key(actor, clock, menu, present):
    queue = [[t, None if q is None else encode(q), answer] for t, (q, answer) in sorted(actor.pending.items())]
    return stamp([PROBE_SCHEMA, clock, actor.scope, [encode(q) for q in menu], encode(present), queue])


def label(theta, item):
    return int(item[4][choices(theta, item[3], item[-1])[0]])


def test_set(count, seed, truth):
    fields, ties, codes = prior_observations(count, seed)
    labels = np.take_along_axis(codes, choices(truth, fields, ties), axis=-1)[:, 0]
    return fields, ties, codes, labels


def hypothesis(actor, theta, seed, clock, present):
    end = (actor.epoch + 1) * PERIOD
    rng = Random(seed)
    legal = actor.weak_history()
    belief = actor.prior
    if legal is not None:
        _, probabilities = count_loglaw(len(legal[0]), actor.rates, belief)
        belief = probabilities[mismatch(theta, legal)[0]]
    error_rate = rng.choices(actor.rates.tolist(), weights=belief.tolist(), k=1)[0]
    bad = {t for t in range(clock - DELAY + 1, end) if rng.random() < error_rate}
    layout = actor.epoch // 2 % 2

    def card(step, certificate=False):
        style = layout if step % 2 == 0 or certificate else 1 - layout
        return example({"date": actor.epoch, "selectors": actor.scope, "table": table(rng, style, certificate)})

    items = [present]
    for t in range(clock + 1, end):
        step = t % PERIOD
        items.append(None if step in (4, 9, 14, 19, 24) else card(step))
    rebuy = [card(CLOCK[1], True) for _ in range(4)] if clock % PERIOD == CLOCK[0] else []
    return items, bad, rebuy, test_set(EXAM, f"{seed}:assess", theta), test_set(RECALL, f"{seed}:recall", theta)


def count_support(points, mass, exam):
    fields, ties, codes, labels = exam
    return int((score_set(points, mass, fields, ties, codes) == labels).sum())


def branch(start, factors, clock, exact, theta, scenario):
    items, bad, rebuy, panel, recall = scenario
    actor = deepcopy(start)
    head = mass = None
    hits = short = 0
    reached = FEE_CAP
    for i, item in enumerate(items):
        t = clock + i
        offset = t % PERIOD
        if i:
            previous = t - DELAY
            q, answer = actor.pending[previous]
            current = q is not None and q[0] == actor.epoch
            receipt = bool(current and label(theta, q) == answer) ^ (previous in bad)
            if current:
                predictions = q[4][choices(head, q[3], q[-1])]
                rate = float(actor.rates @ actor.prior)
                mass *= np.where((predictions == answer) == receipt, 1. - rate, rate)
                mass /= mass.sum()
            actor.observe(previous, receipt)
        if i == 0 or offset in CLOCK:
            if i:
                chosen = int(first_passage(actor, rebuy, t)[1:, -2].argmin())
                exact = rebuy[chosen]
            actor.certify_raw(exact, label(theta, exact))
        if i == 0 or offset in (*CLOCK, *FIXED):
            points, weights, _ = factors.view(actor)
            head = reduced_support(points, weights, WIDTH)
            mass = MASS.copy()
        if item is None:
            answer = 0
        else:
            answer = int(score_set(head, mass, item[3], item[-1], item[4]))
            correct = int(answer == label(theta, item))
            hits += correct
            short += correct * int(i < FIRST_WINDOW)
        actor.store(t, item, answer)
        if reached == FEE_CAP and count_support(head, mass, panel) >= TARGET:
            reached = offset + 1 + sum(c <= offset for c in CLOCK)
    return [hits, reached, count_support(head, mass, recall), short]


def plan(actor, factors, menu, current, clock):
    """Forecast from the learner and public cards, with no access to the judge."""
    base_node = purchase_node(actor, factors, menu, current, clock)
    points, mass, _ = factors.view(actor)
    key = forecast_key(actor, clock, menu, current)
    rng = Random(key)
    targets = (np.arange(DRAWS) + rng.random()) / DRAWS
    sample = np.minimum(np.searchsorted(np.cumsum(mass), targets), len(mass) - 1)
    evidence = []
    for i, j in enumerate(sample):
        theta = points[j:j + 1]
        scenario = hypothesis(actor, theta, f"{key}:{i}", clock, current)
        evidence.append([branch(actor, factors, clock, current_offer, theta, scenario) for current_offer in menu])
    return base_node["base"], base_node["features"], evidence, key


def node(base, public, evidence, key):
    samples = np.asarray(evidence)
    means = samples.mean(axis=0)
    scores = np.asarray([[value(record[:3]) for record in scenario] for scenario in samples])
    relative = scores - scores[:, [base]]
    uncertainty = relative.std(axis=0)
    stable = (relative > 0.).mean(axis=0)
    forecast = [np.round([*row[:3], sigma, probability], 8).tolist()
                for row, sigma, probability in zip(means, uncertainty, stable, strict=True)]
    return {"base": base, "features": [a + b for a, b in zip(public, forecast, strict=True)],
            "scenarios": evidence, "visible": key}


def direct(record, short=False):
    simulated = np.asarray(record["scenarios"]).mean(axis=0)
    objective = simulated[:, 3] if short else np.asarray([value(row[:3]) for row in simulated])
    base, best = record["base"], int(objective.argmax())
    return best if objective[best] > objective[base] + MARGIN else base


def train(data):
    policy, outer = {}, {}
    folds = [i // 3 % FOLDS for i in range(len(data))]
    for offset in CLOCK:
        sections = []
        for history in data:
            section = []
            for root in history["menus"]:
                if root["clock"] % PERIOD != offset:
                    continue
                for i in TRAIN_TAILS:
                    section.append((root["forecast"], [leaf["result"] for leaf in root["tails"][i]]))
            sections.append(section)
        verify = []
        for fold in range(FOLDS):
            fit, _ = fit_stage([s for s, k in zip(sections, folds, strict=True) if k != fold])
            difference = np.zeros(3, dtype=int)
            moves = 0
            for section, group in zip(sections, folds, strict=True):
                if group != fold:
                    continue
                for state, realized in section:
                    base, chosen = state["base"], pick(state, fit)
                    difference += np.asarray(realized[chosen]) - realized[base]
                    moves += chosen != base
            verify.append({"fold": fold, "moves": moves, "difference": difference.tolist(),
                           "value": round(value(difference), 8)})
        policy[str(offset)], _ = fit_stage(sections)
        outer[str(offset)] = verify
    return {"profile": policy, "outer": outer}
