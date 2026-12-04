"""Allocate the early neural write and choose the second legal certificate."""

from random import Random

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_composed_rank import CLOCK, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_consolidation_timing import FEATURES, features


EARLY = 6
COMMON = 17
FINAL = PERIOD - 1
ARMS = ("early", "reserve", "random-reserve", "rule-reserve", "learned-reserve",
        "second-only", "joint")
PRIMARY = ARMS[-1]
REFERENCE = ARMS[0]
MENU = 4
OFFER_FEATURES = ("reach-now", "reach-1", "reach-2", "reach-3", "accuracy", "cost",
                  "largest-label-probability", "label-impurity")
ALLOCATION_FEATURES = FEATURES


def offer_features(actor, menu, clock):
    planner = first_passage(actor, menu, clock)[1:]
    base = int(planner[:, -2].argmin())
    lines = np.stack([task[3] for task in menu])
    ties = np.stack([task[-1] for task in menu])
    labels = choices(actor.points, lines, ties)
    law = (labels[:, :, None] == np.arange(6)) * actor.weights()[None, :, None]
    p = law.sum(axis=1)
    vectors = np.column_stack([planner[:, :-1], p.max(axis=1), 1. - (p * p).sum(axis=1)])
    assert vectors.shape == (MENU, len(OFFER_FEATURES))
    return base, np.round(vectors, 10).tolist()


def choose_offer(base, matrix, model):
    values = np.asarray(matrix)
    relative = (values - values[base]) / model["scale"]
    estimate = np.round(relative @ np.asarray(model["coef"]), 8)
    assert estimate[base] == 0.
    return (int(estimate.argmax()) if estimate.max() > 0. else base), estimate.tolist()


def choose_reserve(mode, vector, model, seed, clock):
    if mode in ("early", "second-only"):
        return False, None
    if mode == "reserve":
        return True, None
    if mode == "random-reserve":
        return bool(Random(f"reserved-write:{seed}:{clock}").randrange(2)), None
    if mode == "rule-reserve":
        return vector[2] <= .012, None
    assert mode in ("learned-reserve", PRIMARY)
    params = model["allocation"]["with-offer" if mode == PRIMARY else "fixed-offer"]
    normalized = (np.asarray(vector) - params["center"]) / params["scale"]
    score = round(float(np.r_[1., normalized] @ np.asarray(params["coef"])), 8)
    return score > 0., score


class Allocation:
    def setup_allocation(self, mode, model):
        assert mode in ARMS
        self.allocation_mode = mode
        self.allocation_model = model
        self.reserve_write = None
        self.allocations = []
        self.force_reserve = None
        self.force_offer = None

    def start(self, epoch, card):
        self.reserve_write = None
        super().start(epoch, card)

    def refresh(self, clock):
        offset = clock % PERIOD
        if offset == EARLY:
            values = features(self.learner, np.asarray(self.coefficients[self.active]), self.active_mass, clock)
            reserve, prediction = choose_reserve(self.allocation_mode, values, self.allocation_model,
                                                 self.seed, clock)
            if self.force_reserve is not None:
                assert self.force_reserve[0] == clock
                reserve = self.force_reserve[1]
                self.force_reserve = None
            self.reserve_write = reserve
            self.allocations.append([clock, reserve, values, prediction])
        selected = FINAL if self.reserve_write else EARLY
        if offset in (selected, COMMON):
            lane = int(offset == COMMON)
            assert lane not in self.write_windows
            self.train(clock, "ordinary", support(self.learner), window=lane)
            self.write_windows.add(lane)

    def buy(self, clock):
        if clock % PERIOD == CLOCK[0]:
            return super().buy(clock)
        assert clock % PERIOD == CLOCK[1]
        cards = self.world["offer"][str(clock)]
        menu = [example(card) for card in cards]
        base, vectors = offer_features(self.learner, menu, clock)
        action, estimate = base, None
        if self.allocation_mode in ("second-only", PRIMARY):
            action, estimate = choose_offer(base, vectors, self.allocation_model["offer"])
        if self.force_offer is not None:
            assert self.force_offer[0] == clock
            action = self.force_offer[1]
            self.force_offer = None
        detail = {"features": vectors, "prediction": estimate}
        verdict = independent_answer(cards[action], self.truth)
        self.learner.certify_raw(menu[action], verdict)
        self.certificates += 1
        self.cost += 1
        self.actions.append([clock, base, action, detail])
        self.train(clock, "certificate", support(self.learner), paid=action,
                   verdict=verdict, card=stamp(cards[action]))
        return action, verdict

    def checkpoint(self):
        assert self.force_reserve is None and self.force_offer is None
        return super().checkpoint() | {"allocation_mode": self.allocation_mode, "reserve_write": self.reserve_write}

    def restore(self, state):
        assert self.allocation_mode == state["allocation_mode"] and type(state["reserve_write"]) is bool
        self.reserve_write = state["reserve_write"]
        super().restore(state)
