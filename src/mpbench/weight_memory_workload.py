"""New task families for paired weights and independently delivered memory."""
from __future__ import annotations

import hashlib
import json

from model_process.store import canonical
from mpbench.h1_audit_workload import draw_rng
from mpbench.mechanism_workload import DIGITS, LABELS
from mpbench.mechanism_audit_workload import normalized as render_dsl


def task_body(rng, domain, family):
    if domain == "dsl":
        a, b, c, d = rng.sample("wxyz", 4)
        values = {name: rng.randrange(4) for name in "wxyz"}
        if family == 0:
            steps = [["COPY", a, b], ["SET", d, rng.randrange(4)], ["SWAP", b, c]]
            query = c
        else:
            steps = [["SET", a, rng.randrange(4)], ["SWAP", a, b], ["COPY", b, d]]
            query = d
        return {"initial": values, "steps": steps, "query": query}
    target = rng.choice("PM")
    groups = list("PPPMMM")
    rng.shuffle(groups)
    return {"columns": ["group", "rank", "value"],
            "rows": [[g, r, rng.randrange(4)] for g, r in zip(groups, rng.sample(range(1, 19), 6), strict=True)],
            "selection": target, "sort": "descending" if family else "ascending"}


def evaluate(domain, body):
    if domain == "dsl":
        values = body["initial"].copy()
        for op, a, b in body["steps"]:
            if op == "COPY":
                values[b] = values[a]
            elif op == "SET":
                values[a] = b
            else:
                values[a], values[b] = values[b], values[a]
        return str(values[body["query"]])
    ranked = sorted((r for r in body["rows"] if r[0] == body["selection"]),
                    key=lambda row: row[1], reverse=body["sort"] == "descending")
    return str(ranked[1][2])


def natural(domain, body):
    if domain == "dsl":
        return render_dsl(domain, body)
    facts = [f"Group {g}, rank {r}, value {v}." for g, r, v in body["rows"]]
    question = (f"Within group {body['selection']}, sort ranks in {body['sort']} order. "
                "What is the value of the second row in this order?")
    return "\n".join([*facts, question])


def raw(domain, body, protocol):
    if protocol == "named-object":
        return json.dumps(body, separators=(",", ":"), sort_keys=True)
    if domain == "dsl":
        facts = ["Register | Value", *(f"{k} | {v}" for k, v in body["initial"].items())]
        return "\n".join([*facts, *(" ".join(map(str, op)) for op in body["steps"]), "Read " + body["query"]])
    rows = ["Group | Rank | Value", *(" | ".join(map(str, row)) for row in body["rows"])]
    return "\n".join([*rows, f"Select group {body['selection']}, second in {body['sort']} order."])


def make_study(plan, nonce, archives):
    public, evaluator = [], []
    for seed in plan["history_seeds"]:
        source = draw_rng(nonce, seed, "expansion")
        cases, used = [], set()
        for domain in plan["domains"]:
            for family in (0, 1):
                for value in DIGITS:
                    obtained = 0
                    while obtained < 2:
                        body = task_body(source, domain, family)
                        key = canonical([domain, body])
                        if key in used or evaluate(domain, body) != value:
                            continue
                        used.add(key)
                        cases.append((domain, family, body, value))
                        obtained += 1
        for protocol in plan["protocols"]:
            rng = draw_rng(nonce, seed, protocol)
            support = list(zip(DIGITS, rng.sample(LABELS, 4), strict=True))
            mapping = dict(support)
            rows = []
            for domain, family, body, digit in cases:
                key = hashlib.sha256(canonical([nonce, seed, protocol, domain, body])).hexdigest()[:26]
                rows.append({"id": key, "domain": domain, "raw": raw(domain, body, protocol),
                             "normalized": natural(domain, body)})
                evaluator.append({"id": key, "seed": seed, "domain": domain,
                                  "protocol": protocol, "family": family, "label": mapping[digit]})
            rng.shuffle(rows)
            context = {d: archives[str(seed)][d][protocol] for d in plan["domains"]}
            public.append({"seed": seed, "protocol": protocol, "support": support, "memory": context, "queries": rows})
    return public, evaluator
