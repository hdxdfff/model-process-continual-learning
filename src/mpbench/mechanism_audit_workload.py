"""New paired query families for the post-H1 mechanism audit."""
from __future__ import annotations

import hashlib
import json

from model_process.store import canonical
from mpbench.h1_audit_workload import draw_rng
from mpbench.mechanism_workload import DIGITS, LABELS, Problem, evaluate

FAMILIES = {"dsl": ("copy-swap", "swap-set"), "table": ("pair-high", "pair-low")}
PROTOCOLS = ("records-tsv", "wire-arrays")
OPCODES = {"COPY": "XFER", "SWAP": "FLIP", "SET": "PUT"}


def draw_body(rng, domain, family):
    if domain == "dsl":
        a, b, c, d = rng.sample("wxyz", 4)
        initial = {name: rng.randrange(4) for name in (a, b, c, d)}
        if family == "copy-swap":
            steps, query = [("COPY", a, b), ("SWAP", b, c)], c
        elif family == "swap-set":
            steps, query = [("SWAP", a, b), ("SET", b, rng.randrange(4))], a
        else:
            raise ValueError("unknown held-out DSL family")
        return {"initial": initial, "steps": steps, "query": query}
    if family not in FAMILIES["table"]:
        raise ValueError("unknown held-out table family")
    rows = [
        {"team": team, "zone": zone, "priority": rank, "value": rng.randrange(4)}
        for (team, zone), rank in zip(
            ((team, zone) for team in ("K", "N") for zone in ("L", "M") for _ in range(2)),
            rng.sample(range(1, 13), 8), strict=True,
        )
    ]
    rng.shuffle(rows)
    return {"rows": rows, "team": rng.choice(("K", "N")), "zone": rng.choice(("L", "M")),
            "rank": "max" if family == "pair-high" else "min"}


def solve(domain, family, body):
    if domain == "dsl":
        return evaluate(Problem("", domain, family, body))
    selected = [row for row in body["rows"]
                if row["team"] == body["team"] and row["zone"] == body["zone"]]
    choose = {"max": max, "min": min}[body["rank"]]
    return str(choose(selected, key=lambda row: row["priority"])["value"])


def normalized(domain, body):
    if domain == "dsl":
        from scripts.probe_mechanism_rendering import verbal_parts
        facts, question = verbal_parts(Problem("", domain, "", body))
        return "\n".join([*facts, question])
    facts = [
        f"Row {i}: team {row['team']}, zone {row['zone']}, priority {row['priority']}, value {row['value']}."
        for i, row in enumerate(body["rows"], 1)
    ]
    rank = "largest" if body["rank"] == "max" else "smallest"
    question = (f"Among rows whose team is {body['team']} and whose zone is {body['zone']}, "
                f"find the one with the {rank} priority. What is its value?")
    return "\n".join([*facts, question])


def raw_render(domain, body, protocol):
    if protocol not in PROTOCOLS:
        raise ValueError("unknown held-out serialization")
    if domain == "dsl":
        rules = ("Start from the given registers. XFER source destination copies the current source value. "
                 "FLIP exchanges the two values. PUT writes a number to its register. Run in order and read the requested register.")
        program = [[OPCODES[op], a, b] for op, a, b in body["steps"]]
        cells = list(body["initial"].items())
        if protocol == PROTOCOLS[0]:
            lines = ["Address\tReading", *(f"{a}\t{v}" for a, v in cells),
                     "Program", *("\t".join(map(str, step)) for step in program), "Read " + body["query"]]
            wire = "\n".join(lines)
        else:
            wire = json.dumps({"cells": cells, "commands": program, "destination": body["query"]},
                              separators=(",", ":"))
    else:
        rule = "largest" if body["rank"] == "max" else "smallest"
        rules = (f"Select rows with group {body['team']} and area {body['zone']}. "
                 f"Return the payload of the row with {rule} rank among them.")
        rows = [[r["zone"], r["priority"], r["team"], r["value"]] for r in body["rows"]]
        if protocol == PROTOCOLS[0]:
            wire = "\n".join(["Area\tRank\tGroup\tPayload", *("\t".join(map(str, row)) for row in rows)])
        else:
            wire = json.dumps({"fields": ["area", "rank", "group", "payload"], "entries": rows,
                               "conditions": [body["team"], body["zone"]], "order": body["rank"]},
                              separators=(",", ":"))
    return rules + "\n" + wire


def make_heldout(plan, nonce):
    if (tuple(plan["protocols"]) != PROTOCOLS or tuple(plan["domains"]) != tuple(FAMILIES) or
            plan["queries_per_domain_and_protocol"] != 2 * 4 * plan["per_value"]):
        raise ValueError("audit plan does not match the held-out workload")
    public, private = [], []
    for seed in plan["history_seeds"]:
        content = draw_rng(nonce, seed, "semantic")
        samples, used = [], set()
        for domain in plan["domains"]:
            for family in FAMILIES[domain]:
                for value in DIGITS:
                    for _ in range(plan["per_value"]):
                        for _ in range(10000):
                            body = draw_body(content, domain, family)
                            key = canonical([domain, body])
                            if key not in used and solve(domain, family, body) == value:
                                used.add(key)
                                case = hashlib.sha256(canonical([nonce, seed, domain, body])).hexdigest()[:24]
                                samples.append((case, domain, family, body, value))
                                break
                        else:
                            raise RuntimeError("could not generate a distinct held-out problem")
        for protocol in PROTOCOLS:
            rng = draw_rng(nonce, seed, protocol)
            mapping = dict(zip(DIGITS, rng.sample(LABELS, 4), strict=True))
            support = rng.sample(list(mapping.items()), 4)
            cue = list(DIGITS) * (len(samples) // len(DIGITS))
            rng.shuffle(cue)
            queries = []
            for (case, domain, family, body, value), probe in zip(samples, cue, strict=True):
                key = hashlib.sha256(canonical([case, protocol])).hexdigest()[:28]
                queries.append({"id": key, "pair": case, "domain": domain, "raw": raw_render(domain, body, protocol),
                                "normalized": normalized(domain, body), "binding_probe": probe})
                private.append({"id": key, "pair": case, "seed": seed, "domain": domain, "protocol": protocol,
                                "family": family, "digit": value, "label": mapping[value],
                                "binding_label": mapping[probe]})
            rng.shuffle(queries)
            public.append({"seed": seed, "protocol": protocol, "support": support, "queries": queries})
    return public, private
