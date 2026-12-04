"""Sealed query and support generation for the independent H1 audit."""
from __future__ import annotations

import hashlib
import json
import random

from model_process.store import canonical
from mpbench.h1_workload import LABELS, OPS

INSTRUCTIONS = {"ADD": "add", "SUB": "subtract", "MUL": "multiply-by"}
AUDIT_DSL = (("ADD", "ADD", "SUB"), ("MUL", "SUB", "SUB"))
AUDIT_TABLE = (("MAX", "GE"), ("MIN", "EQ"))


def draw_rng(nonce, *parts):
    return random.Random(hashlib.sha256(canonical([nonce, *parts])).digest())


def sample_task(rng, domain, protocol):
    if domain == "dsl":
        ops = rng.choice(AUDIT_DSL)
        start = rng.randrange(9)
        arguments = [rng.randrange(1, 9) for _ in ops]
        payload = [start, list(zip(ops, arguments))]
        current = start
        for op, argument in payload[1]:
            current = OPS[op](current, argument)
        if protocol == "keyed-lines":
            lines = [f"Initial register: {start}"]
            lines.extend(f"Instruction {number}: {INSTRUCTIONS[op]} {arg}"
                         for number, (op, arg) in enumerate(payload[1], 1))
            body = "\n".join(lines)
        else:
            body = json.dumps({"initial": start, "ordered_commands": [
                {"operation": INSTRUCTIONS[op], "argument": arg} for op, arg in payload[1]
            ]}, separators=(",", ":"))
        intro = "Start at the initial register and execute the listed instructions in order."
        family = "-".join((domain, *ops))
    else:
        operation, comparison = rng.choice(AUDIT_TABLE)
        threshold = rng.randrange(3)
        rows = [[rng.randrange(3), rng.randrange(10)] for _ in range(7)]
        payload = [operation, comparison, threshold, rows]
        if comparison == "GE":
            values = [value for key, value in rows if key >= threshold]
            condition = "at least"
        else:
            values = [value for key, value in rows if key == threshold]
            condition = "equal to"
        reduce = max if operation == "MAX" else min
        current = reduce(values, default=0)
        if protocol == "keyed-lines":
            body = "key | value\n" + "\n".join(f"{key} | {value}" for key, value in rows)
        else:
            body = json.dumps({"records": [{"key": key, "value": value} for key, value in rows]},
                              separators=(",", ":"))
        intro = (
            f"Keep records whose key is {condition} {threshold}. Return the {operation} of "
            "their values. Return zero if no record matches."
        )
        family = "-".join((domain, operation, comparison))
    fingerprint = canonical([domain, payload])
    return fingerprint, f"{intro}\n{body}\nTake the nonnegative remainder modulo 4.", current % 4, family


def _case(rng, domain, protocol, remainder, seen):
    for _ in range(10000):
        fingerprint, prompt, actual, family = sample_task(rng, domain, protocol)
        if actual == remainder and fingerprint not in seen:
            seen.add(fingerprint)
            return prompt, family
    raise RuntimeError("could not draw a distinct balanced audit task")


def make_audit(plan, nonce):
    """Return disjoint model-visible tasks and evaluator-only evidence."""
    public, private = [], []
    for seed in plan["history_seeds"]:
        seen = set()
        for protocol in plan["protocols"]:
            rng = draw_rng(nonce, seed, protocol)
            permutation = rng.sample(LABELS, len(LABELS))
            support = []
            for batch in range(max(plan["support_sizes"]) // len(LABELS)):
                classes = rng.sample(range(len(LABELS)), len(LABELS))
                for position, remainder in enumerate(classes):
                    domain = plan["domains"][(batch + position) % len(plan["domains"])]
                    prompt, _ = _case(rng, domain, protocol, remainder, seen)
                    support.append({"problem": prompt, "public_remainder": remainder,
                                    "verified_label": permutation[remainder]})
            queries = []
            for domain in plan["domains"]:
                desired = [n % len(LABELS) for n in range(plan["queries_per_domain_and_protocol"])]
                rng.shuffle(desired)
                for number, remainder in enumerate(desired):
                    prompt, family = _case(rng, domain, protocol, remainder, seen)
                    task_id = hashlib.sha256(
                        canonical([nonce, seed, protocol, domain, number])
                    ).hexdigest()[:28]
                    queries.append({"id": task_id, "domain": domain, "problem": prompt})
                    private.append({"id": task_id, "seed": seed, "protocol": protocol,
                                    "domain": domain, "family": family, "remainder": remainder,
                                    "label": permutation[remainder]})
            rng.shuffle(queries)
            public.append({"seed": seed, "protocol": protocol, "support": support, "queries": queries})
    return public, private


def query_prompt(record, task, q):
    """Expose exactly the identical fixed, normalized support to each arm."""
    controls = []
    if q:
        examples = [f"{item['public_remainder']} -> {item['verified_label']}"
                    for item in record["support"][:q]]
        controls.append("Use these verified remainder-to-label support examples: " + ", ".join(examples) + ".")
    else:
        controls.append("Use the current protocol's hidden remainder-to-label mapping.")
    return "\n".join([task["problem"], *controls, "Return exactly one of A, B, C, D."])
