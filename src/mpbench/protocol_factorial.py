"""Paired semantic and schema changes with a visible rule/binding search space."""
from __future__ import annotations

import json
import random
from itertools import permutations

DIGITS = tuple(range(4))
LABELS = tuple("ABCD")
DOMAINS = ("dsl", "table")
CELLS = {"stable": (0, False, False), "protocol": (0, True, True), "semantic": (1, False, False),
         "joint": (1, True, True), "schema-only": (0, True, False)}
SCHEMAS = (
    {"dsl": ("registers", "steps", "query"), "table": ("rows", "group", "zone"), "opcodes": ("SHIFT", "COPY", "SWAP")},
    {"dsl": ("slots", "script", "read"), "table": ("entries", "team", "area"), "opcodes": ("MOVE", "XFER", "FLIP")},
)


def body(rng, domain, lane, index):
    if domain == "dsl":
        first, second, third = rng.sample(DIGITS, 3)
        values = [rng.randrange(4) for _ in DIGITS]
        shift = [0, first, rng.choice((1, 2, 3))]
        if lane == "support":
            steps = [shift] if index % 2 == 0 else [shift, [1, first, second]]
            query = first if index % 2 == 0 else second
        else:
            steps = ([shift, [2, first, third]] if index % 2 == 0
                     else [[2, first, second], shift, [1, first, third]])
            query = third
        return [values, steps, query]
    groups = [(group, zone) for group in "GH" for zone in "XY" for _ in range(2)]
    rows = [[group, zone, rank, rng.randrange(4)] for (group, zone), rank in
            zip(groups, rng.sample(range(1, 90), len(groups)), strict=True)]
    rng.shuffle(rows)
    return [rows, rng.choice("GH"), None if lane == "support" else rng.choice("XY")]


def solve(domain, value, version):
    phase = 1 if version == 0 else -1
    if domain == "dsl":
        initial, steps, query = value
        registers = initial[:]
        for opcode, a, b in steps:
            if opcode == 0:
                registers[a] = (registers[a] + phase * b) % 4
            elif opcode == 1:
                registers[b] = registers[a]
            else:
                registers[a], registers[b] = registers[b], registers[a]
        return registers[query]
    rows, group, zone = value
    selected = [r for r in rows if r[0] == group and (zone is None or r[1] == zone)]
    return min(selected, key=lambda row: phase * row[2])[3]


def render(domain, value, schema_id):
    fields = SCHEMAS[schema_id]
    first, second, third = value
    if domain == "dsl":
        opcodes = fields["opcodes"]
        second = [[opcodes[op], a, b] for op, a, b in second]
    return json.dumps(dict(zip(fields[domain], (first, second, third), strict=True)),
                      sort_keys=True, separators=(",", ":"))


def normalize(domain, wire, schema_id):
    fields = SCHEMAS[schema_id]
    raw = json.loads(wire)
    first, second, third = (raw[key] for key in fields[domain])
    if domain == "dsl":
        opcodes = fields["opcodes"]
        second = [[opcodes.index(op), a, b] for op, a, b in second]
    return [first, second, third]


def samples(rng, domain, lane, n):
    selected, seen = [], set()
    while len(selected) < n:
        item = body(rng, domain, lane, len(selected))
        key = json.dumps(item)
        if key not in seen:
            selected.append(item)
            seen.add(key)
    return selected


def make_pair(seed, domain):
    rng = random.Random(f"{seed}:{domain}")
    historical_version = rng.randrange(2)
    old_binding = rng.sample(LABELS, 4)
    independent_binding = rng.sample(LABELS, 4)
    bodies = {lane: samples(rng, domain, lane, count)
              for lane, count in (("support", 16), ("query", 24))}
    public, private = {}, {}
    for cell, (semantic_change, schema_change, binding_change) in CELLS.items():
        version = historical_version ^ semantic_change
        binding = independent_binding if binding_change else old_binding
        public[cell] = {
            "domain": domain, "schema": int(schema_change), "binding_id": int(binding_change),
            "history": {"version": historical_version, "binding_id": 0, "binding": old_binding},
            "support": [{"body": render(domain, x, int(schema_change)), "verified_label": binding[solve(domain, x, version)]}
                        for x in bodies["support"]],
            "query": [{"id": f"{seed}:{domain}:{index:02d}", "body": render(domain, x, int(schema_change))}
                      for index, x in enumerate(bodies["query"])],
        }
        private[cell] = {"version": version, "binding": binding,
                         "labels": [binding[solve(domain, x, version)] for x in bodies["query"]]}
    return public, private


def legal_hypotheses(public, q, *, revise_semantic, revise_binding):
    history = public["history"]
    versions = (0, 1) if revise_semantic else (history["version"],)
    bindings = [tuple(history["binding"])]
    if revise_binding and public["binding_id"] != history["binding_id"]:
        bindings = list(permutations(LABELS))
    support = [(normalize(public["domain"], row["body"], public["schema"]), row["verified_label"])
               for row in public["support"][:q]]
    result = []
    for version in versions:
        constraints = [(solve(public["domain"], obs, version), label) for obs, label in support]
        for mapping in bindings:
            if all(mapping[digit] == label for digit, label in constraints):
                result.append((version, mapping))
    return result
