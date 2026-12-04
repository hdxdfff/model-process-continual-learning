"""Intervene on legal first and second certificate choices at the same real checkpoint."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import PART
from scripts.autonomy_composed_passage import CANDIDATE, MISS, local_choice
from scripts.autonomy_composed_rank import make_world
from scripts.diagnose_autonomy_composed_feasible import scheduled
from scripts.run_autonomy_composed_passage import study
from scripts.run_autonomy_composed_posterior_qwen import calls, committed
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import ci


CONTROLS = ("fixed", "random", "ranker", "rule", "accuracy", "paid", "active", "wait")
PAIR = (("paid", "fixed"), ("paid", "random"), ("paid", "ranker"),
        ("paid", "accuracy"), ("active", "paid"), ("paid", "wait"))


def actions(case, seed, method):
    t = case["clock"]
    clock = t % PERIOD
    fields = np.asarray(case["features"])
    basis = np.asarray(method["rank_recipe"]["weight"])
    ranking = np.round(fields[1:, :6] @ basis, 9) if clock == CLOCK[0] else np.asarray(case["value"])
    options = {"fixed": (t // 2) % 4, "random": Random(f"posterior-table-random:{seed}:{t}").randrange(4),
               "ranker": int(ranking.argmax()), "wait": -1}
    for key, arm, rate in (("rule", "passage-rule", method["rate"]), ("accuracy", "passage-accuracy", 0.),
                           ("paid", "passage-paid", method["rate"]), ("active", CANDIDATE, method["rate"])):
        options[key] = local_choice(fields, method["fit"], clock, arm, rate, method["margin"])[0]
    return options


def fees(item):
    return item["attained"][1] if item["attained"] is not None else MISS


def summarize(data, method):
    n = len(data)
    rng = np.random.default_rng(method["bootstrap"] + 1)
    index = np.hstack([rng.choice(np.arange(k, n, 3), size=(20000, n // 3)) for k in range(3)])
    tables = {}
    for clock in CLOCK:
        key = str(clock)
        levels = [[r for r in tape["cases"] if r["clock"] % PERIOD == clock] for tape in data]
        counts = np.asarray([sum(c["benefits"][0]["total"] for c in part) for part in levels])

        def branch(x, arm):
            return x["benefits"][x["actions"][arm] + 1]

        m = {}
        for arm in CONTROLS:
            hits = [branch(row, arm) for seq in levels for row in seq]
            m[arm] = {"correct": sum(h["correct"] for h in hits), "attained": sum(h["attained"] is not None for h in hits),
                      "miss_penalized_fee": sum(map(fees, hits)), "bought": sum(h["paid"] for h in hits)}
        costs = {}
        for first, ref in PAIR:
            correct, mask, payment, oracle = [], [], [], []
            for seq in levels:
                left = [branch(c, first) for c in seq]
                right = [branch(c, ref) for c in seq]
                correct.append(sum(a["correct"] - b["correct"] for a, b in zip(left, right, strict=True)))
                matched = [(a, b) for a, b in zip(left, right, strict=True)
                           if a["attained"] is not None and b["attained"] is not None]
                mask.append(len(matched))
                payment.append([sum(fees(a) for a, _ in matched), sum(fees(b) for _, b in matched)])
                oracle.append(sum(fees(b) - min(fees(p) for p in c["benefits"][1:])
                                  for c, b in zip(seq, right, strict=True) if b["attained"] is not None))
            effect = np.asarray(correct)
            pay = np.asarray(payment)
            total = pay.sum(axis=0)
            draws = pay[index].sum(axis=1)
            ok = draws[:, 1] > 0
            if total[1]:
                observed = 100 * (total[1] - total[0]) / total[1]
                saving = ci(100 * (draws[ok, 1] - draws[ok, 0]) / draws[ok, 1], observed)
            else:
                saving = None
            costs[first + "|" + ref] = {"delta_pp": ci(100 * effect[index].sum(axis=1) / counts[index].sum(axis=1),
                                                       100 * effect.sum() / counts.sum()),
                                         "matched": sum(mask), "feedback": total.tolist(), "saving": saving,
                                         "hindsight_fee_headroom_ref_attained": sum(oracle)}
        tables[key] = {"windows": sum(map(len, levels)), "first_denominator": int(counts.sum()), "arms": m, "pairs": costs}
    return tables


def evaluate(root):
    method, seal = committed(root)
    data = []
    for seed in method["seeds"]:
        w, h = make_world(seed, seal, method["errors"][str(seed)])
        readout = calls(root, seed, PART) | calls(root, seed, STEPS)
        sites = {t: scheduled(seed, f"passage-confirmation:{t}") for t in CLOCK}
        cases = study(seed, w, h, readout, sites, True)
        for case in cases:
            case["actions"] = actions(case, seed, method)
        data.append({"seed": seed, "cases": cases})
        print("Recorded full same-prefix cost trajectories", seed, flush=True)
    return {"summary": summarize(data, method), "histories": data}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    results = evaluate(a.root)
    store(a.out, results)
    print({k: v["pairs"]["paid|ranker"] for k, v in results["summary"].items()}, flush=True)
