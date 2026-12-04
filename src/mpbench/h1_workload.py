"""Deterministic development tasks for the H1 continual-learning pilot.

Public records include only the input needed to solve a task and the allowed
output alphabet. The evaluator owns the semantic-family IDs and bindings.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from operator import add, mul, sub

from model_process.store import canonical

VERSION = "h1-development-v1"
LABELS = ("A", "B", "C", "D")
SEEDS = (1729, 2131, 2381)
CYCLES = (("first", "text"), ("changed", "text"),
          ("first", "json"), ("changed", "json"))
DSL = {
    "first": (("ADD", "MUL"), ("SUB", "ADD")),
    "changed": (("MUL", "SUB"), ("ADD", "SUB", "MUL")),
    "gate": (("MUL", "ADD", "SUB"), ("SUB", "MUL", "ADD")),
}
TABLE = {
    "first": (("SUM", "EQ"), ("COUNT", "GE")),
    "changed": (("SUM", "GE"), ("COUNT", "EQ")),
    "gate": (("MAX", "EQ"), ("MIN", "GE")),
}
OPS = {"ADD": add, "SUB": sub, "MUL": mul}
TABLE_REDUCE = {"SUM": sum, "COUNT": len, "MAX": lambda xs: max(xs, default=0),
                "MIN": lambda xs: min(xs, default=0)}


@dataclass(frozen=True)
class Task:
    task_id: str
    cycle: int
    domain: str
    protocol: str
    body: str

    def prompt(self):
        rules = (
            "Read START and apply ADD, SUB, MUL in order to the running integer."
            if self.domain == "dsl" else
            "Filter rows on key EQ (equal to) or GE (greater than or equal to) the argument. "
            "Apply SUM, COUNT, MAX or MIN to the resulting values. MAX and MIN of an empty list are 0."
        )
        return (
            f"{rules}\nTake the nonnegative remainder modulo 4. Use the label binding "
            f"for the {self.protocol} protocol. Output exactly one of {', '.join(LABELS)}.\n"
            f"{self.body}"
        )


@dataclass(frozen=True)
class Answer:
    task_id: str
    family: str
    remainder: int
    label: str


def rng_for(seed, purpose):
    return random.Random(hashlib.sha256(canonical([VERSION, seed, purpose])).digest())


def public_remainder(task):
    """Exact semantic interpreter for the public task. It cannot decode labels."""
    if task.protocol == "json":
        parsed = json.loads(task.body)
    elif task.protocol == "text":
        lines = task.body.splitlines()
        header = lines[0].split()
        values = [row.split() for row in lines[1:]]
        if task.domain == "dsl":
            parsed = [int(header[1]), [[operation, int(value)] for operation, value in values]]
        else:
            parsed = [*header[:2], int(header[2]),
                      [[int(key), int(value)] for key, value in values]]
    else:
        raise ValueError("unknown protocol")
    if task.domain == "dsl":
        current, instructions = parsed
        for operation, argument in instructions:
            current = OPS[operation](current, argument)
        return current % len(LABELS)
    operation, comparison, argument, rows = parsed
    if comparison == "EQ":
        selected = [value for key, value in rows if key == argument]
    elif comparison == "GE":
        selected = [value for key, value in rows if key >= argument]
    else:
        raise ValueError("unknown comparison")
    return TABLE_REDUCE[operation](selected) % len(LABELS)


def observed_dictionary(task, support):
    """Use only released task/label pairs to bind labels for the same protocol."""
    observed = {}
    for example, label in support:
        if example.protocol != task.protocol:
            continue
        remainder = public_remainder(example)
        if label not in LABELS or observed.get(remainder, label) != label:
            raise ValueError("inconsistent support label")
        observed[remainder] = label
    if len(set(observed.values())) != len(observed):
        raise ValueError("the support binding is not injective")
    remainder = public_remainder(task)
    if remainder in observed:
        return observed[remainder]
    return next(label for label in LABELS if label not in observed.values())


def _candidate(rng, domain, axis):
    if domain == "dsl":
        pattern = rng.choice(DSL[axis])
        start = rng.randrange(9)
        steps = [(name, rng.randrange(1, 9)) for name in pattern]
        current = start
        for operation, argument in steps:
            current = OPS[operation](current, argument)
        return "-".join(("dsl", *pattern)), (start, steps), current
    operation, comparison = rng.choice(TABLE[axis])
    argument = rng.randrange(3)
    rows = [(rng.randrange(3), rng.randrange(10)) for _ in range(7)]
    selected = []
    for key, value in rows:
        match = key == argument if comparison == "EQ" else key >= argument
        if match:
            selected.append(value)
    return "-".join(("table", operation, comparison)), (
        operation, comparison, argument, rows
    ), TABLE_REDUCE[operation](selected)


def _render(domain, protocol, payload):
    if protocol == "json":
        return json.dumps(payload, separators=(",", ":"))
    if domain == "dsl":
        start, steps = payload
        return "\n".join([f"START {start}", *(f"{name} {value}" for name, value in steps)])
    operation, comparison, argument, rows = payload
    return "\n".join([f"{operation} {comparison} {argument}",
                      *(f"{key} {value}" for key, value in rows)])


def development(seed):
    """Return paired public and evaluator lanes, with a separate dev gate."""
    order = list(CYCLES)
    if seed != SEEDS[0]:
        rng_for(seed, "cycle order").shuffle(order)
    bindings = {}
    for _, protocol in CYCLES:
        if protocol not in bindings:
            bindings[protocol] = rng_for(seed, f"binding:{protocol}").sample(LABELS, len(LABELS))
    seen = set()
    public, private = {}, {}
    for lane, count in (("stream", 25), ("gate", 8)):
        public[lane], private[lane] = [], []
        for cycle, (axis, protocol) in enumerate(order):
            rng = rng_for(seed, f"tasks:{lane}:{cycle}")
            cases = [("dsl" if n % 2 == 0 else "table", n // 2 % 4) for n in range(count)]
            rng.shuffle(cases)
            for index, (domain, desired) in enumerate(cases):
                for _ in range(10000):
                    family, payload, answer = _candidate(rng, domain, axis if lane == "stream" else "gate")
                    fingerprint = canonical([domain, payload])
                    remainder = answer % len(LABELS)
                    if remainder == desired and fingerprint not in seen:
                        break
                else:
                    raise RuntimeError("could not materialize the planned task distribution")
                seen.add(fingerprint)
                task_id = hashlib.sha256(canonical([VERSION, seed, lane, cycle, index])).hexdigest()[:24]
                body = _render(domain, protocol, payload)
                public[lane].append(Task(task_id, cycle, domain, protocol, body))
                private[lane].append(Answer(task_id, family, remainder, bindings[protocol][remainder]))
    return public, private
