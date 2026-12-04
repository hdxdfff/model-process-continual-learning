"""Paired DSL and table tasks for separating execution from label binding."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from model_process.store import canonical

FAMILIES = {
    "train": {"dsl": ("copy-last", "swap-read"), "table": ("team-high", "team-low")},
    "development": {"dsl": ("copy-chain", "write-after-copy"), "table": ("zone-high", "zone-low")},
}
PROTOCOLS = ("lines", "object")
DIGITS = ("0", "1", "2", "3")
LABELS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class Problem:
    id: str
    domain: str
    family: str
    body: dict


def evaluate(problem):
    body = problem.body
    if problem.domain == "dsl":
        state = dict(body["initial"])
        for command in body["steps"]:
            op, first, second = command
            if op == "COPY":
                state[second] = state[first]
            elif op == "SWAP":
                state[first], state[second] = state[second], state[first]
            elif op == "SET":
                state[first] = second
            else:
                raise ValueError("unknown DSL operation")
        return str(state[body["query"]])
    eligible = [row for row in body["rows"] if row[body["column"]] == body["match"]]
    select = {"min": min, "max": max}[body["rank"]]
    return str(select(eligible, key=lambda row: row["priority"])["value"])


def draw_body(rng, domain, family):
    if domain == "dsl":
        a, b, c, d = rng.sample("wxyz", 4)
        initial = {name: rng.randrange(4) for name in (a, b, c, d)}
        if family == "copy-last":
            steps, query = [("SET", d, rng.randrange(4)), ("COPY", a, b)], b
        elif family == "swap-read":
            steps, query = [("COPY", d, c), ("SWAP", a, b)], a
        elif family == "copy-chain":
            steps, query = [("COPY", a, b), ("COPY", b, c)], c
        elif family == "write-after-copy":
            steps, query = [("COPY", a, b), ("SET", a, rng.randrange(4))], b
        else:
            raise ValueError("unknown DSL family")
        return {"initial": initial, "steps": steps, "query": query}
    column, order = family.split("-")
    rows = [
        {"team": team, "zone": zone, "priority": priority, "value": rng.randrange(4)}
        for (team, zone), priority in zip(
            ((team, zone) for team in ("K", "N") for zone in ("L", "M")), rng.sample(range(1, 9), 4),
            strict=True,
        )
    ]
    rng.shuffle(rows)
    rank = {"high": "max", "low": "min"}[order]
    return {"rows": rows, "column": column, "match": rng.choice(("K", "N") if column == "team" else ("L", "M")),
            "rank": rank}


def make_problems(seed, lane, repeats):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("positive repeat count required")
    rng = random.Random(seed)
    problems = []
    seen = set()
    for domain, families in FAMILIES[lane].items():
        for family in families:
            for digit in DIGITS:
                for _ in range(repeats):
                    for _ in range(10000):
                        body = draw_body(rng, domain, family)
                        key = canonical([domain, body])
                        candidate = Problem(hashlib.sha256(key).hexdigest()[:24], domain, family, body)
                        if key not in seen and evaluate(candidate) == digit:
                            seen.add(key)
                            problems.append(candidate)
                            break
                    else:
                        raise RuntimeError("failed to draw a distinct balanced problem")
    rng.shuffle(problems)
    return problems


def render(problem, protocol):
    body = problem.body
    if problem.domain == "dsl":
        rules = (
            "Start with the stated register values. COPY a b copies the current value from a into b. "
            "SWAP a b exchanges their values. SET a n overwrites a. Run the steps in order."
        )
        lines = ["Initial values: " + ", ".join(f"{key}={value}" for key, value in body["initial"].items()),
                 *(" ".join(map(str, command)) for command in body["steps"]),
                 "Read register " + body["query"] + "."]
        structured = {"state": body["initial"], "program": body["steps"], "return_register": body["query"]}
    else:
        rules = (
            f"Keep only rows with {body['column']} equal to {body['match']}. "
            f"Choose the row with the {'highest' if body['rank'] == 'max' else 'lowest'} priority. "
            "Return that row's value."
        )
        lines = ["team | zone | priority | value", *(
            " | ".join(str(row[key]) for key in ("team", "zone", "priority", "value"))
            for row in body["rows"]
        )]
        structured = {"entries": body["rows"], "where": {body["column"]: body["match"]}, "order": body["rank"]}
    if protocol == "lines":
        text = "\n".join(lines)
    elif protocol == "object":
        text = json.dumps(structured, separators=(",", ":"))
    else:
        raise ValueError("unknown task protocol")
    return f"{rules}\n{text}"


def supports(seed, protocol):
    rng = random.Random(hashlib.sha256(canonical([seed, protocol])).digest())
    return list(zip(DIGITS, rng.sample(LABELS, 4), strict=True))


def binding_from_support(examples):
    mapping = dict(examples)
    if len(examples) != 4 or set(mapping) != set(DIGITS) or set(mapping.values()) != set(LABELS):
        raise ValueError("four distinct verified supports required")
    return mapping
