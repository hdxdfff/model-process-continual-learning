"""Verified table-result re-encoding with independent execution inputs."""

from hashlib import sha256
from random import Random

from model_process.store import canonical


VALUES = tuple("0123")
HISTORIES = 8
STAGES = ("first", "second")
ARMS = ("reordered", "target-matched", "recoded")
OLD_COUNT = 8
TABLE_COUNT = 24
TOKEN_LIMIT = 1024


def docket(task):
    return sha256(canonical(task)).hexdigest()[:24]


def selected(task):
    options = task["rows"]
    if task["family"] == "ordered":
        eligible = [row for row in options if row[0] == "J" and row[1] == "K"]
        return min(eligible, key=lambda r: ((-1 if task["high"] else 1) * r[2], -r[3]))
    eligible = [row for row in options if (row[0] == "J" or row[1] == "K") and row[2] >= 2]
    return (max if task["high"] else min)(eligible, key=lambda r: r[3])


def verified(task):
    if task["family"] in ("ordered", "filtered"):
        return str(selected(task)[4])
    registers = dict(task["registers"])
    a, b, c = task["names"]
    if task["family"] == "old-copy":
        registers[b] = registers[a]
        registers[b], registers[c] = registers[c], registers[b]
        return str(registers[c])
    registers[a] = task["set"]
    registers[b] = registers[a]
    return str(registers[b])


def table(rng, family, view, high, target):
    positions = (("J","K"), ("J","K"), ("J","K"), ("P","K"), ("J","L"), ("P","L"))
    ranks = [2, 2, rng.choice((1, 3)), *rng.sample(range(4, 10), 3)]
    ties = rng.sample(range(1, 10), 6)
    rows = [[team, zone, rank, tie, rng.randrange(4)]
            for (team, zone), rank, tie in zip(positions, ranks, ties, strict=True)]
    task = {"family":family, "view":view, "high":high, "rows":rows}
    selected(task)[4] = int(target)
    rng.shuffle(rows)
    return task


def old_registers(rng, family, target):
    names = rng.sample(list("wxyz"), 3)
    values = {key:rng.randrange(4) for key in "wxyz"}
    if family == "old-copy":
        values[names[0]] = int(target)
    return {"family":family, "view":"prose", "names":names, "set":int(target),
            "registers":list(values.items())}


def prompt(task):
    family = task["family"]
    if family.startswith("old-"):
        a, b, c = task["names"]
        registers = ", ".join(f"{key}={value}" for key, value in task["registers"])
        operation = (f"Copy {a} into {b}. Exchange {b} and {c}. Read {c}." if family == "old-copy"
                     else f"Set {a} to {task['set']}. Copy {a} into {b}. Read {b}.")
        body = f"Initial registers: {registers}.\n{operation}"
    else:
        if task["view"] == "columns":
            facts = ["team | zone | rank | tie | value",
                     *(" | ".join(map(str, row)) for row in task["rows"])]
        else:
            facts = [f"Team {t}, zone {z}, rank {r}, tie {k}, value {v}."
                     for t, z, r, k, v in task["rows"]]
        direction = "largest" if task["high"] else "smallest"
        if family == "ordered":
            question = (f"Among rows of team J and zone K, select the {direction} rank. "
                        "When ranks tie select the larger tie number.")
        else:
            question = (f"Among rows of team J or zone K whose rank is at least 2, "
                        f"select the {direction} tie number.")
        body = "\n".join([*facts, question, "What is the value of the selected row?"])
    return body + "\nReturn the task result as a single digit."


def transformed(task, offset):
    assert task["family"] in ("ordered", "filtered") and 0 <= offset < 4
    rows = task["rows"]
    rotated = rows[2:] + rows[:2]
    return task | {"rows":[[*row[:4], (row[4] + offset) % 4] for row in rotated]}


def examples(receipts, offset, arm):
    if len(receipts) != 2 or arm not in ARMS:
        raise ValueError("two released supports and one registered replay action are required")
    primary, separate = receipts
    task, value = primary["task"], primary["target"]
    shifted = str((int(value) + offset) % 4)
    assert separate["target"] == shifted
    if arm == "reordered":
        replay = {"task":transformed(task, 0), "target":value}
    elif arm == "target-matched":
        replay = {"task":transformed(separate["task"], 0), "target":shifted}
    else:
        replay = {"task":transformed(task, offset), "target":shifted}
    return [primary, replay]


def make_world(seed, nonce):
    rng = Random(f"{seed}:{nonce}")
    coordinates = set()
    labels = {}
    tasks = {}

    def add(generate, target):
        for _ in range(1024):
            task = generate(target)
            ident = docket(task)
            contract = canonical(sorted(task["rows"]) if "rows" in task else task)
            if contract not in coordinates:
                coordinates.add(contract)
                assert ident not in tasks and verified(task) == target
                tasks[ident], labels[ident] = task, target
                return ident
        raise RuntimeError("could not obtain a distinct example")

    def make_table(family, view, high):
        return lambda digit: table(rng, family, view, high, digit)

    def make_old(family):
        return lambda digit: old_registers(rng, family, digit)

    anchor = add(make_old("old-copy"), rng.choice(VALUES))
    initial = [add(make_table("ordered","prose",False), rng.choice(VALUES)),
               add(make_table("ordered","prose",True), rng.choice(VALUES)), anchor]
    original = []
    for family in ("old-copy", "old-set"):
        original.extend(add(make_old(family), val) for val in VALUES)
    assert len(original) == OLD_COUNT
    sequences = []
    view = "prose"
    for i, phase in enumerate(STAGES):
        family = "ordered" if i == 0 else "filtered"
        high = bool(rng.randrange(2))
        v = rng.randrange(4)
        offset = rng.randrange(1, 4)
        receipts = [add(make_table(family, view, high), str(item)) for item in (v,(v+offset)%4)]
        candidates = []
        for candidate_family in ("ordered", "filtered"):
            for k in range(TABLE_COUNT // 2):
                displayed = "prose" if k % 3 == 0 else "columns"
                candidates.append(add(make_table(candidate_family, displayed, bool(k%2)), VALUES[k//3]))
        rng.shuffle(candidates)
        sequences.append({"stage":phase, "receipts":receipts, "offset":offset, "table":candidates})
        view = "columns"
    return {"seed":seed, "tasks":tasks, "initial":initial, "old":original, "sequences":sequences}, labels
