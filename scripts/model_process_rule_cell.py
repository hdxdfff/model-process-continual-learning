"""Persistent numerical program parameters inferred from released traces."""

from collections import defaultdict
from functools import cache
from itertools import product
from json import loads

from model_process import BaseRef
from model_process.store import canonical
from scripts.model_process_numeric_cell import DSL, EMPTY, FILTER, REDUCE, SCOPES, inputs
from scripts.model_process_private_transfer import step_observations
from scripts.model_process_protocol_factor import PERMUTATIONS, compose, key


VERSION = "model-process-private-bilinear-rules-v1"
COEFFICIENTS = tuple(product(range(4), repeat=4))
FULL_RULES = (1 << len(COEFFICIENTS)) - 1
FULL_LABELS = (1 << len(PERMUTATIONS)) - 1
RULES_BY_RESULT = tuple(tuple(tuple(
    sum(1 << number for number, (bias, left, right, cross) in enumerate(COEFFICIENTS)
        if (bias + left * x + right * y + cross * x * y) % 4 == digit)
    for digit in range(4)) for y in range(4)) for x in range(4))
LABELS_BY_RESULT = tuple(tuple(
    sum(1 << number for number, rule in enumerate(PERMUTATIONS) if rule[digit] == label)
    for label in range(4)) for digit in range(4))


@cache
def label_probabilities(mask):
    count = mask.bit_count()
    return tuple(tuple((mask & matching).bit_count() / count for matching in row)
                 for row in LABELS_BY_RESULT)


def row_key_is_valid(item, outcome):
    if len(item) == 4 and item[0] == "arithmetic":
        _, op, argument, current = item
        return (0 <= op < len(DSL) and 0 <= argument < 4 and 0 <= current < 4
                and type(outcome) is int and 0 <= outcome < 4)
    if len(item) == 3 and item[0] in ("predicate", "reducer"):
        kind, op, argument = item
        span = 9 if kind == "predicate" else 24
        return (0 <= op < (len(FILTER) if kind == "predicate" else len(REDUCE))
                and 0 <= argument < span and type(outcome) is int and 0 <= outcome < 2)
    return False


class RuleCell:
    def __init__(self, strategy):
        if strategy not in ("independent", "bilinear", "frozen"):
            raise ValueError("unknown transition strategy")
        self.strategy = strategy
        self.base_ref = BaseRef("verified-private-rule-cell", VERSION, key([VERSION, strategy, COEFFICIENTS]))
        self.rows = {}
        self.rules = [FULL_RULES] * len(DSL)
        self.bindings = [FULL_LABELS] * SCOPES
        self.updates = 0
        self.conflict = False

    def row_distribution(self, transition, width):
        known = self.rows.get(transition)
        return ((1 / width,) * width if known is None else
                tuple(float(index == known) for index in range(width)))

    def arithmetic(self, initial, program):
        @cache
        def compose_suffix(step, value, hypotheses):
            if step == len(program):
                return tuple(float(digit == value) for digit in range(4))
            op, argument = program[step]
            mask = hypotheses[op]
            if self.strategy == "bilinear" and mask:
                feasible = tuple(mask & candidate for candidate in RULES_BY_RESULT[value][argument])
                transitions = [(digit, subset.bit_count() / mask.bit_count(),
                                hypotheses[:op] + (subset,) + hypotheses[op + 1:])
                               for digit, subset in enumerate(feasible) if subset]
            else:
                probabilities = self.row_distribution(("arithmetic", op, argument, value), 4)
                transitions = [(digit, weight, hypotheses) for digit, weight in enumerate(probabilities) if weight]
            posterior = [0.0] * 4
            for digit, weight, restricted in transitions:
                options = compose_suffix(step + 1, digit, restricted)
                for result, probability in enumerate(options):
                    posterior[result] += weight * probability
            return tuple(posterior)

        return compose_suffix(0, initial, tuple(self.rules))

    def table(self, reducer, predicate, rows):
        active = {EMPTY: 1.0}
        for difference, candidate in rows:
            accepted = self.row_distribution(("predicate", predicate, difference), 2)[1]
            if not accepted:
                continue
            after = defaultdict(float)
            for state, mass in active.items():
                relative = 23 if state == EMPTY else candidate - state + 11
                take = accepted * self.row_distribution(("reducer", reducer, relative), 2)[1]
                if take:
                    after[candidate] += mass * take
                if take < 1:
                    after[state] += mass * (1 - take)
            active = after
        result = [0.0] * 4
        for value, mass in active.items():
            result[value % 4] += mass
        return result

    def predict(self, item):
        domain, parts = inputs(item)
        numeric = self.arithmetic(*parts) if domain == "dsl" else self.table(*parts)
        binding = label_probabilities(self.bindings[item["scope"]])
        return {"digit": [round(probability, 12) for probability in numeric],
                "code": compose(numeric, binding), "binding": [list(row) for row in binding]}

    def infer(self, observation):
        item = loads(observation)
        if item == {"candidate_status": True}:
            return {"consistent": not self.conflict}
        if item.keys() == {"batch"}:
            return [self.predict(row) for row in item["batch"]]
        return self.predict(item)

    def update_fast(self, examples, steps):
        if steps != 1 or self.strategy == "frozen":
            raise ValueError("the registered learner accepts one verified receipt per update")
        example, = examples
        item, target = loads(example.prompt), loads(example.target)
        if item["task"]["task_id"] != target["id"] or item["scope"] != target["scope"]:
            raise ValueError("receipt does not identify this input and scope")
        rows = {}
        scope, digit, label = (target[name] for name in ("scope", "digit", "label"))
        if not 0 <= scope < SCOPES or not 0 <= digit < 4 or not 0 <= label < 4:
            raise ValueError("receipt outside registered label domains")
        binding = self.bindings[scope] & LABELS_BY_RESULT[digit][label]
        inconsistent = not binding
        for transition, outcome in step_observations(item, target):
            if not row_key_is_valid(transition, outcome):
                raise ValueError("receipt contains an invalid transition")
            prior = rows.get(transition, self.rows.get(transition, outcome))
            inconsistent |= prior != outcome
            rows[transition] = outcome
        self.conflict = bool(inconsistent)
        if inconsistent:
            return {"steps": 1, "source": target["id"], "transition_rows": len(rows),
                    "compatible_rules": [mask.bit_count() for mask in self.rules], "consistent": False}
        if self.strategy == "bilinear":
            for transition, outcome in rows.items():
                if transition[0] == "arithmetic":
                    _, op, argument, before = transition
                    self.rules[op] &= RULES_BY_RESULT[before][argument][outcome]
        self.rows.update(rows)
        self.bindings[scope] = binding
        self.updates += 1
        return {"steps": 1, "source": target["id"], "transition_rows": len(rows),
                "compatible_rules": [mask.bit_count() for mask in self.rules], "consistent": True}

    def snapshot(self):
        return {"private-rules.json": canonical({
            "strategy": self.strategy, "rules": self.rules, "bindings": self.bindings,
            "rows": [[list(transition), value] for transition, value in sorted(self.rows.items())],
            "updates": self.updates,
        })}

    def restore(self, snapshot):
        state = loads(snapshot["private-rules.json"])
        if state["strategy"] != self.strategy or type(state["updates"]) is not int or state["updates"] < 0:
            raise ValueError("incompatible numerical state")
        if (len(state["rules"]) != len(DSL)
                or any(type(mask) is not int or not 0 <= mask <= FULL_RULES for mask in state["rules"])
                or len(state["bindings"]) != SCOPES
                or any(type(mask) is not int or not 0 < mask <= FULL_LABELS for mask in state["bindings"])):
            raise ValueError("invalid private hypothesis masks")
        rows = {}
        for transition, value in state["rows"]:
            transition = tuple(transition)
            if not row_key_is_valid(transition, value) or transition in rows:
                raise ValueError("invalid restored transition")
            rows[transition] = value
        self.rows, self.rules, self.bindings = rows, state["rules"], state["bindings"]
        self.updates = state["updates"]
        self.conflict = False

    def unload(self):
        return None
