"""Choose the final full write before publication from lawful online information."""

from random import Random

import numpy as np

from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_prospective_planner import ballot_map
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD
from scripts.autonomy_composed_refresh_schedule import MASS, support


TIMINGS = (17, 20, 24)
DECIDE = TIMINGS[0]
EARLY = 6
PROBE_COUNT = 48
PROBES = prior_observations(PROBE_COUNT, "autonomy-consolidation-timing-public-probes-v1")
FEATURES = (
    "confidence", "existing_regret", "refresh_advantage", "vote_shift", "top_margin",
    "effective_support", "noisy_receipt_rate", "pending_count", "pending_information",
    "queued_receipt_gain", "period_fraction",
)
REFERENCE = "fixed-17"
PRIMARY = "learned-timing"
FIXED = {f"fixed-{t}": t for t in TIMINGS}
MODES = (*FIXED, "random-timing", "rule-timing", PRIMARY, "marginal-17")
AUDIT_SIZE = 48
EXPECTED_REVISITS = 3.
FEE_WEIGHT = .25
COVERAGE_WEIGHT = .50
RIDGE = 4.


def features(actor, compact_points, compact_mass, clock):
    actual = actor.weights()
    votes = ballot_map(actor.points, PROBES)
    target = (actual @ votes).reshape(PROBE_COUNT, 6)
    frozen = (compact_mass @ ballot_map(compact_points, PROBES)).reshape(PROBE_COUNT, 6)
    fresh = (MASS @ ballot_map(support(actor), PROBES)).reshape(PROBE_COUNT, 6)
    row = np.arange(PROBE_COUNT)
    existing = target[row, frozen.argmax(axis=1)]
    fitted = target[row, fresh.argmax(axis=1)]
    ordered = np.sort(target, axis=1)
    rate = float(actor.rates @ actor.prior)
    queued = []
    for stamp, (item, answer) in sorted(actor.pending.items()):
        assert stamp < clock < stamp + DELAY
        if item is not None and item[0] == actor.epoch:
            agrees = item[4][choices(actor.points, item[3], item[-1])] == answer
            queued.append(rate + (1. - 2. * rate) * agrees)
    gain, info = 0., 0.
    for likelihood in queued:
        probability = float(actual @ likelihood)
        info += min(probability, 1. - probability)
        positive = ((actual * likelihood) @ votes).reshape(PROBE_COUNT, 6)
        negative = target - positive
        gain += float((positive.max(axis=1) + negative.max(axis=1) - target.max(axis=1)).mean())
    return np.round([
        float(ordered[:, -1].mean()), float((target.max(axis=1) - existing).mean()),
        float((fitted - existing).mean()), float(.5 * np.abs(target - frozen).sum(axis=1).mean()),
        float((ordered[:, -1] - ordered[:, -2]).mean()), 1. / float((actual @ actual) * len(actual)),
        rate, len(queued), info, gain, actor.epoch / 19.,
    ], 10).tolist()


def propose(mode, state, recipe, seed, clock):
    if mode in FIXED:
        return FIXED[mode], None
    if mode == "marginal-17":
        return DECIDE, None
    if mode == "random-timing":
        return Random(f"consolidation-timing:{seed}:{clock}").choice(TIMINGS), None
    if mode == "rule-timing":
        # A worthwhile immediate improvement wins. Otherwise wait for more
        # uncertain receipts when they offer a direct information gain.
        advantage, queued_gain = state[2], state[9]
        return (17 if advantage > .015 else 24 if queued_gain >= .01 else 20), None
    assert mode == PRIMARY
    centered = (np.asarray(state) - recipe["center"]) / recipe["scale"]
    relative = np.round(np.r_[0., np.r_[1., centered] @ np.asarray(recipe["coefficients"])], 8)
    return TIMINGS[int(relative.argmax())], relative.tolist()


class Timing:
    def setup_timing(self, mode, cfg):
        assert mode in MODES
        self.timing_mode = mode
        self.timing_model = cfg.get("timing_model")
        self.timing_log = []
        self.chosen_clock = None

    def start(self, epoch, card):
        self.chosen_clock = None
        super().start(epoch, card)

    def refresh(self, clock):
        offset = clock % PERIOD
        if offset == DECIDE:
            state = features(self.learner, np.asarray(self.coefficients[self.active]), self.active_mass, clock)
            self.chosen_clock, predicted = propose(self.timing_mode, state, self.timing_model, self.seed, clock)
            self.timing_log.append([clock, self.chosen_clock, state, predicted])
        if offset == EARLY or self.chosen_clock is not None and offset == self.chosen_clock:
            window = int(offset != EARLY)
            assert window not in self.write_windows
            assert self.certificates == (len(CLOCK) if window else 1)
            self.train(clock, "ordinary", support(self.learner), window=window)
            self.write_windows.add(window)

    def checkpoint(self):
        return super().checkpoint() | {"timing_mode": self.timing_mode, "chosen_clock": self.chosen_clock}

    def restore(self, state):
        assert self.timing_mode == state["timing_mode"] and state["chosen_clock"] in TIMINGS
        self.chosen_clock = state["chosen_clock"]
        super().restore(state)
