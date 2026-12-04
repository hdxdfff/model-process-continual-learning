"""Run prospective, endpoint-matched interventions from two legal policy states."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_feasible import certified_value
from scripts.autonomy_composed_rank import example, make_world, stamp
from scripts.run_autonomy_composed_feasible import stream
from scripts.run_autonomy_composed_posterior_qwen import calls, committed
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import ci, read


WINDOW = 8
PER_QUARTER = 2


def scheduled(seed, label):
    rng = Random(f"composed-feasible-v2-fork:{seed}:{label}")
    return {k for base in range(0, 20, 5)
            for k in rng.sample(range(base, base + 5), PER_QUARTER)}


def forced_window(parent, method, name, state, choices):
    fork = stream(parent.seed, name, parent.world, parent.hidden, method, parent.readouts)
    fork.restore(state)
    assert fork.snapshot() == state
    start = state["clock"]
    end = start + WINDOW
    count = [0, 0, 0, 0]
    for t in range(start, end):
        if t != start:
            fork.begin()
        first, _, new = fork.move(choices.get(t))
        count[0] += first
        count[1] += 1
        count[2] += first * new
        count[3] += int(new)
    assert fork.t == end and not fork.ready
    era = start // PERIOD
    return {"origin": start, "end": end, "counts": count, "attainment": fork.milestones[era],
            "incurred": fork.cost - state["cost"], "records": fork.records,
            "pay": [[r[0], r[4], r[5]] for r in fork.records if r[4] is not None],
            "pending": [[k, b] for k, b in sorted(fork.replies.items())]}


def branches(seed, world, truth, raw, method, records):
    rows = {}
    for label, offset, source in (("update", CLOCK[0], "mix-fixed"),
                                   ("decision", CLOCK[1], "exact-fixed")):
        origin = stream(seed, source, world, truth, method, raw)
        selected = scheduled(seed, label)
        observations = []
        for t in range(STEPS):
            origin.begin()
            era, step = divmod(t, PERIOD)
            if step == offset and era in selected:
                state = origin.snapshot()
                card = world["offer"][str(t)]
                assert len(card) == 4 and t + WINDOW <= (era + 1) * PERIOD
                if label == "update":
                    required = {era * PERIOD + s: (era * PERIOD + s) // 2 % 4 for s in CLOCK}
                    result = {arm: forced_window(origin, method, arm, state, required)
                              for arm in ("mix-fixed", "exact-fixed")}
                    a, b = result["mix-fixed"], result["exact-fixed"]
                    assert a["pay"] == b["pay"] and a["incurred"] == b["incurred"]
                    result["prefix"] = stamp(state)
                else:
                    menu = [example(item) for item in card]
                    first, later, probability, base, pending = certified_value(
                        origin.actor, menu, t, method["target_weight"])
                    selected_index = int(later.argmax())
                    fixed = (t // 2) % len(card)
                    result = {"prefix": stamp(state), "choice": selected_index, "fixed": fixed,
                              "probability": probability.tolist(), "before": first.tolist(),
                              "later": later.tolist(), "base": [round(base, 10), round(pending, 10)]}
                    for arm, option in (("value", selected_index), ("fixed", fixed), ("wait", -1)):
                        result[arm] = forced_window(origin, method, source, state, {t: option})
                    assert result["value"]["incurred"] == result["fixed"]["incurred"]
                    assert result["value"]["incurred"] - result["wait"]["incurred"] == 1
                observations.append({"era": era, "clock": t, **result})
            origin.move()
            assert origin.records[-1] == records[source][t], (seed, source, t)
        rows[label] = observations
    return rows


def summary(data, method):
    n = len(data)
    rng = np.random.default_rng(method["bootstrap"] + 1)
    groups = [list(range(i, n, 3)) for i in range(3)]
    draw = np.hstack([rng.choice(g, size=(20000, len(g))) for g in groups])
    reports = {}
    for label, head, baseline in (("update", "exact-fixed", "mix-fixed"),
                                   ("decision", "value", "fixed"), ("decision", "value", "wait")):
        packs = [trial[label] for trial in data.values()]
        left = np.stack([np.sum([row[head]["counts"] for row in batch], axis=0) for batch in packs])
        right = np.stack([np.sum([row[baseline]["counts"] for row in batch], axis=0) for batch in packs])
        assert (left[:, 1::2] == right[:, 1::2]).all()
        measures = {}
        for point, name in ((0, "all"), (2, "current")):
            delta = left[:, point] - right[:, point]
            volume = left[:, point + 1]
            score = 100 * delta[draw].sum(axis=1) / volume[draw].sum(axis=1)
            measures[name] = {"observed": [int(left[:, point].sum()), int(right[:, point].sum()),
                                            int(volume.sum())],
                              "effect": ci(score, 100 * delta.sum() / volume.sum())}
        flattened = [row for batch in packs for row in batch]
        measures["windows"] = len(flattened)
        measures["post_trigger"] = [
            [sum(row[arm]["records"][i][1] == row[arm]["records"][i][2] for row in flattened)
             for i in range(WINDOW)] for arm in (head, baseline)]
        measures["window_attainment"] = [
            sum(row[arm]["attainment"] is not None and row[arm]["attainment"][0] >= row["clock"]
                for row in flattened) for arm in (head, baseline)]
        measures["paid"] = [sum(r[1] >= 0 for row in flattened for r in row[arm]["pay"])
                            for arm in (head, baseline)]
        if label == "decision":
            measures["choice_changes"] = sum(row["choice"] != row["fixed"] for row in flattened)
            measures["direction"] = [
                sum(row[head]["counts"][0] - row[baseline]["counts"][0] == d for row in flattened)
                if d == 0 else sum(d * (row[head]["counts"][0] - row[baseline]["counts"][0]) > 0
                                   for row in flattened) for d in (-1, 0, 1)]
        reports[f"{head}|{baseline}"] = measures
    return reports


def audit(root):
    method, nonce = committed(root)
    evidence = {}
    for seed in method["seeds"]:
        world, truth = make_world(seed, nonce, method["errors"][str(seed)])
        tapes = [read(root / f"{seed}-{p}.json")["arms"] for p in ("first", "last")]
        records = {a: tapes[0][a]["records"] + tapes[1][a]["records"] for a in ("mix-fixed", "exact-fixed")}
        raw = calls(root, seed, PART) | calls(root, seed, STEPS)
        evidence[str(seed)] = branches(seed, world, truth, raw, method, records)
        print("Verified paired prospective forks", seed, flush=True)
    return {"summary": summary(evidence, method), "branches": evidence}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    arg = p.parse_args()
    result = audit(arg.root)
    store(arg.out, result)
    print(result["summary"], flush=True)
