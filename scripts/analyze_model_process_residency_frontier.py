"""Bound deadline and occupancy tradeoffs with the identical registered task tape."""

from argparse import ArgumentParser
from functools import cache
from hashlib import sha256
from json import dumps, loads
from pathlib import Path


def read(path):
    return loads(path.read_bytes())


def available_masks(work, horizon):
    return [sum(1 << i for i, job in enumerate(work) if job["ready"] <= tick <= job["due"])
            for tick in range(horizon)] + [0]


def jobs_at(mask):
    while mask:
        first = mask & -mask
        yield first.bit_length() - 1
        mask ^= first


def fixed_replay(work, horizon, cold, timeout):
    """Chronological deadline policy, with separately chosen startup delay."""
    available = available_masks(work, horizon)
    active, cooling, idle, done, total, occupied = None, 0, 0, 0, 0, 0
    for tick in range(horizon):
        ready = available[tick] & ~done
        if cooling:
            cooling -= 1
        elif ready:
            i = min(jobs_at(ready), key=lambda j: (work[j]["due"], work[j]["actor"] != active, work[j]["id"]))
            actor = work[i]["actor"]
            idle = 0
            if actor != active:
                active, cooling = actor, cold - 1
            else:
                done |= 1 << i
                total += 1
        elif active is not None:
            if timeout is not None and idle >= timeout:
                active, idle = None, 0
            else:
                idle += 1
        occupied += active is not None
    return {"completed": total, "resident_quanta": occupied}


def frontier(work, horizon, cold, target):
    """Exact offline bound given complete arrival and deadline information.

    Actions still require released jobs. An idle slot can hibernate, a wake or
    switch occupies one clock, and no work is served during the cooldown.
    """
    available = available_masks(work, horizon)

    def choices(tick, active, cooling, done):
        retained = done & available[tick + 1]
        ready = available[tick] & ~done
        if cooling:
            yield "reload", None, active, cooling - 1, retained, 0, 1
            return
        yield "idle", None, active, 0, retained, 0, int(active is not None)
        if not ready and active is not None:
            yield "hibernate", None, None, 0, retained, 0, 0
        loads = set()
        for i in jobs_at(ready):
            job = work[i]
            actor = job["actor"]
            if actor == active:
                afterward = (done | 1 << i) & available[tick + 1]
                yield "service", job["id"], active, 0, afterward, 1, 1
            elif actor not in loads:
                loads.add(actor)
                yield "switch" if active is not None else "wake", job["id"], actor, cold - 1, retained, 0, 1

    @cache
    def attainable(tick, active, cooling, done):
        if tick == horizon:
            return ((0, 0),)
        best = {}
        for _, _, actor, elapsed, mask, served, cost in choices(tick, active, cooling, done):
            for future, occupied in attainable(tick + 1, actor, elapsed, mask):
                number = served + future
                value = cost + occupied
                if value < best.get(number, horizon + 1):
                    best[number] = value
        retained = []
        minimum = horizon + 1
        for number, occupied in sorted(best.items(), reverse=True):
            if occupied < minimum:
                retained.append((number, occupied))
                minimum = occupied
        return tuple(retained)

    all_choices = attainable(0, None, 0, 0)
    assert all_choices and all_choices[0][0] <= len(work)
    qualified = [(completed, cost) for completed, cost in all_choices if completed >= target]
    assert qualified
    maximal, optimal = min(qualified, key=lambda pair: (pair[1], -pair[0]))
    planned, remaining_cost = maximal, optimal
    actor, cooling, done = None, 0, 0
    trace = []
    for tick in range(horizon):
        for name, job, other, cd, mask, count, cost in choices(tick, actor, cooling, done):
            if (maximal-count, optimal-cost) in attainable(tick + 1, other, cd, mask):
                trace.append({"tick": tick, "action": name, "actor": other, "job": job})
                actor, cooling, done = other, cd, mask
                maximal -= count
                optimal -= cost
                break
        else:
            raise AssertionError("optimal sequence could not be reconstructed")
    assert maximal == optimal == 0
    return {"frontier": all_choices, "required": target, "witness": trace,
            "completed": planned, "resident_quanta": remaining_cost,
            "max_deadlines": all_choices[0][0], "dp_states": attainable.cache_info().currsize}


def analyze(root, scoring):
    results = read(scoring)
    registry = read(root / "registration.json")
    assert results["registration_sha256"] == sha256((root / "registration.json").read_bytes()).hexdigest()
    horizon = registry["plan"]["horizon"]
    cost = registry["plan"]["reload_ticks"]
    scores = {}
    for seed in registry["seeds"]:
        work = read(root / f"work-{seed}.json")
        pair = results["scores"][str(seed)]
        actual = {}
        instant = {}
        for arm, timeout in (("resident", None), ("break-even", cost)):
            observed = fixed_replay(work, horizon, cost, timeout)
            assert observed == {"completed": pair[arm]["deadlines"], "resident_quanta": pair[arm]["resident_quanta"]}
            actual[arm] = observed
            instant[arm] = fixed_replay(work, horizon, 1, timeout)
        target = max(r["completed"] for r in actual.values())
        regular_bound = frontier(work, horizon, cost, target)
        fast_bound = frontier(work, horizon, 1, target)
        assert regular_bound["max_deadlines"] <= fast_bound["max_deadlines"]
        scores[str(seed)] = {"matched_replay": actual, "one_tick_launch": instant,
                             "offline_three_ticks": regular_bound, "offline_one_tick": fast_bound}
    return {"registry": results["registration_sha256"], "scores": scores,
            "deed": "clairvoyant choices over released jobs only, no prefetch of unreleased jobs"}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("root", "scoring", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    results = analyze(a.root, a.scoring)
    with a.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(dumps(results, sort_keys=True, separators=(",", ":")) + "\n")
    for seed, row in results["scores"].items():
        print(seed, row["matched_replay"], row["one_tick_launch"])
        for label in ("offline_three_ticks", "offline_one_tick"):
            limit = row[label]
            print(label, "max", limit["max_deadlines"], "matched", limit["completed"], "cost", limit["resident_quanta"])
