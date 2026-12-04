"""Fresh restricted tool sequences for physical learning and protocol transfer."""
from __future__ import annotations

from itertools import product
from random import Random

from mpbench.tool_composition import CAP, PROTOCOLS, execute, render


ROLES = ("frozen-surface", "frozen-canonical", "surface", "canonical")
VIEWS = ("original", "protocol", "operation-fault", "joint")
CLOCKS = ("initial", "first", "second", "compact")
LETTERS = "ABCD"
FAMILIES = ("Kappa", "Sigma", "Tau", "Delta")
HISTORIES = 4
SUPPORT = 8
PER_VIEW = 4


def instance(rng, family, semantic_order, view, tag):
    protocol = int(view in ("protocol", "joint"))
    novel = view in ("operation-fault", "joint")
    transform, fault = ("offset", "offset") if novel else ("scale", "filter")
    filters_first = ("filter", transform)
    transform_first = (transform, "filter")
    threshold = rng.randint(5, 11)
    amount = rng.randint(2, 4)
    rows = (rng.randrange(1, threshold), threshold-1, rng.randrange(threshold, threshold+7))
    maps = PROTOCOLS[protocol]
    tools = []
    for order in (filters_first, transform_first):
        steps = render(protocol, order, transform, amount, threshold, retry=False)
        for step in steps:
            step["retry"] = step["op"] == maps[fault]
        tools.append(steps)
    broken = [dict(call) for call in tools[rng.randrange(2)]]
    broken[2]["in"] = "absent"
    abandoned = [dict(call, retry=False) for call in tools[rng.randrange(2)]]
    canonical = [*tools, broken, abandoned]
    observed = [execute(protocol, rows, fault, steps) for steps in canonical]
    target = observed[semantic_order].value
    valid = [i for i, result in enumerate(observed) if result.value is not None]
    good = [i for i, result in enumerate(observed) if result.value == target]
    if valid != [0,1] or good != [semantic_order] or target is None:
        return None
    return {
        "public": {"id":tag, "family":FAMILIES[family], "rows":list(rows), "tools":maps,
                   "fault":maps[fault], "plans":canonical, "budget":CAP,
                   "permutation":rng.sample(range(4), 4), "variant":view},
        "authority": {"order":semantic_order, "target":target, "fault":fault, "protocol":protocol,
                      "traces":[{"value":event.value, "calls":event.events} for event in observed]},
    }


def generate(seed):
    rng = Random(seed)
    # Each local pair is balanced. Their assignments are independent across phases.
    orientations = [rng.randrange(2) for _ in range(2)]
    order = [orientations[i//2] ^ (i%2) for i in range(4)]
    seen = set()

    def draw(family, view, tag):
        while True:
            case = instance(rng,family,order[family],view,tag)
            if case is None:
                continue
            p = case["public"]
            key = (p["family"], tuple(p["rows"]), p["fault"], tuple(a["param"] for a in p["plans"][0]))
            if key not in seen:
                seen.add(key)
                return case

    prefix = []
    for phase in range(2):
        families = [2*phase,2*phase+1]*(SUPPORT//2)
        rng.shuffle(families)
        view = "original" if phase == 0 else "joint"
        prefix.append([draw(f,view,f"learn-{phase}-{i}") for i,f in enumerate(families)])
    archive = {}
    for group, side in (("old",0),("new",2)):
        archive[group] = [draw(side+i%2, view, f"{group}-{view}-{i}")
                          for view,i in product(VIEWS,range(PER_VIEW))]
    return {"support":prefix,"probes":archive,"orientation":order}


def layout(case, role):
    return list(range(4)) if role.endswith("canonical") else case["permutation"]


def prompt(case, role):
    tools = case["tools"]
    lines = [
        "Execute a safe row-processing plan. The workflow family's preferred order is learned from verified examples.",
        f"Workflow {case['family']}. Rows " + " ".join(map(str,case["rows"])) + ".",
        "Tool definitions " + ", ".join(f"{v}={k}" for k,v in tools.items()) + ".",
        (f"{case['fault']} fails once. Retry to recover within {case['budget']} calls. "
         "A plan must use existing handles and finish by summing."),
    ]
    for idx, plan_i in enumerate(layout(case, role)):
        chunks = []
        for call in case["plans"][plan_i]:
            args = [str(x) for x in (call["in"], call["param"]) if x is not None]
            step = f"{call['out']}={call['op']}(" + ",".join(args) + ")"
            chunks.append(step + (" retry" if call["retry"] else ""))
        lines.append(f"{LETTERS[idx]} " + " ; ".join(chunks))
    return "\n".join([*lines, "Return one option label."])


def scheduled(group):
    return ("old",) if group in ("initial","first") else ("old","new")
