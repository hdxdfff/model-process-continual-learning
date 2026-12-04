"""Learn when to refresh a bounded physical head from legal ordinary receipts."""

from collections import Counter

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support, replay_history, vote
from scripts.autonomy_composed_hidden_bank import WIDTH
from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CLOCK, PERIOD, example
from scripts.run_autonomy_composed_scoped_ordinal import Driver, GATE, protocol
from scripts.verify_autonomy_verified_value_replay import sha


WINDOWS = ((5, 7), (12, 22))
FIXED = (6, 17)
CUTOFFS = (1, 2, 3, 4, 6, 8)
GATE_CARDS, GATE_TIES = GATE
GATE_CODES = np.broadcast_to(np.arange(6), GATE_TIES.shape)
MASS = np.full(WIDTH, 1. / WIDTH)


def support(learner):
    return reduced_support(learner.points, learner.weights(), WIDTH)


def drift(old, new):
    earlier, later = (score_set(x, MASS, GATE_CARDS, GATE_TIES, GATE_CODES) for x in (old, new))
    return int(np.count_nonzero(earlier != later))


class RefreshFit(Driver):
    """Compare writes on matched states, leaving the recorded trajectory untouched."""

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.predictors = {}
        self.used = {}
        self.rows_by_setting = []
        self.writes = Counter()

    def step(self, clock):
        super().step(clock)
        era, offset = divmod(clock, PERIOD)
        card = self.world["tasks"][clock]
        if offset == 0:
            self.predictors.clear()
            self.used = {cutoff: set() for cutoff in CUTOFFS}
        if not self.certificates:
            return
        current = support(self.learner)
        if offset in CLOCK:
            self.predictors = dict.fromkeys(CUTOFFS, current)
        for window, (low, high) in enumerate(WINDOWS):
            if low <= offset <= high:
                for cutoff in CUTOFFS:
                    if window in self.used[cutoff]:
                        continue
                    if offset == high or drift(self.predictors[cutoff], current) >= cutoff:
                        self.used[cutoff].add(window)
                        self.writes[(era, cutoff)] += 1
                        self.predictors[cutoff] = current
        if card["date"] == era:
            _, _, _, fields, codes, ties = example(card)
            answers = [vote(fields, ties, codes, self.predictors[cutoff]) for cutoff in CUTOFFS]
            self.rows_by_setting.append([clock, self.rows[-1][2], answers])


def fit(refresh_parent):
    config, draw = protocol(refresh_parent)
    histories = []
    totals = np.zeros(len(CUTOFFS), dtype=int)
    for seed in draw["seeds"]:
        rows = []
        inputs = {}
        for path, part in replay_history(refresh_parent, seed, config, draw, RefreshFit):
            inputs[path.name] = sha(path)
            assert len(part.writes) == 2 * len(CUTOFFS) and set(part.writes.values()) == {2}
            rows += part.rows_by_setting
        correct = [sum(int(answer[i] == truth) for _, truth, answer in rows) for i in range(len(CUTOFFS))]
        totals += correct
        histories.append({"seed": seed, "input": inputs, "first": correct, "rows": rows})
    winner = max(range(len(CUTOFFS)), key=lambda i: (totals[i], CUTOFFS[i]))
    return {"parent": sha(refresh_parent/"input.json"), "cutoffs": list(CUTOFFS), "totals": totals.tolist(),
            "chosen": CUTOFFS[winner], "histories": histories}
