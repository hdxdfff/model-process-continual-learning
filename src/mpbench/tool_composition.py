"""Bounded pure-function sandbox for small tool composition experiments."""
from __future__ import annotations

from dataclasses import dataclass

PROTOCOLS = (
    {"load": "open_rows", "filter": "choose_rows", "scale": "multiply_rows", "offset": "shift_rows", "sum": "sum_rows"},
    {"load": "fetch", "filter": "screen", "scale": "amplify", "offset": "translate", "sum": "collect"},
)
CAP = 5


@dataclass(frozen=True)
class Result:
    value: int | None
    events: tuple


def execute(protocol, rows, fault, program):
    names = {value: key for key, value in PROTOCOLS[protocol].items()}
    state, trace = {}, []
    failed = False
    for call in program:
        name = names.get(call["op"])
        if name is None or len(trace) >= CAP:
            return Result(None, tuple(trace))
        if name == "load":
            state[call["out"]] = tuple(rows)
            trace.append((name, "ok"))
            continue
        values = state.get(call["in"])
        if not isinstance(values, tuple):
            trace.append((name, "dependency"))
            return Result(None, tuple(trace))
        if name == fault and not failed:
            trace.append((name, "transient"))
            failed = True
            if not call["retry"] or len(trace) >= CAP:
                return Result(None, tuple(trace))
        if name == "filter":
            result = tuple(n for n in values if n >= call["param"])
        elif name == "scale":
            result = tuple(n * call["param"] for n in values)
        elif name == "offset":
            result = tuple(n + call["param"] for n in values)
        else:
            result = sum(values)
        state[call["out"]] = result
        trace.append((name, "ok"))
    result = state.get(program[-1]["out"]) if program else None
    return Result(result if type(result) is int else None, tuple(trace))


def render(protocol, order, transform, amount, threshold, *, retry=True):
    steps = [{"op": PROTOCOLS[protocol]["load"], "in": None, "out": "base", "param": None, "retry": False}]
    for idx, name in enumerate((*order, "sum")):
        previous = steps[-1]["out"]
        parameter = threshold if name == "filter" else amount if name == transform else None
        steps.append({"op": PROTOCOLS[protocol][name], "in": previous, "out": f"h{idx}",
                      "param": parameter, "retry": retry and name == "filter"})
    return steps
