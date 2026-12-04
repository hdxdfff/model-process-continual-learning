"""Learn a neural-loop receipt value from budget-matched, same-opening development branches."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.diagnose_autonomy_affine_budget_exchange import complete_tape
from scripts.diagnose_autonomy_affine_opening_exchange import play
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, OLD, STATES, VIEW
from scripts.run_autonomy_protected_affine_control import PORTS, fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_contiguous_belief import reuse
from scripts.verify_autonomy_affine_partial_proofs import REPLIES
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import apply_notice, condition, start_p

REGULARIZATION = (1., 10., 40.)
REWARD_QUALIFICATION = 3.
FEATURES = ("bias", "late_window", "noisy_regime", "certified_fraction", "expected_first_gain",
            "expected_qualification_gain", "opening_accuracy", "opening_qualification", "certainty",
            "other_minimum", "other_maximum", "retained", "public_frequency", "posterior_agrees")


def features(p, forms, active, stored, counts, cycle, window, available):
    post = p.astype(np.float32)
    panel = library(forms)
    accuracy = float((post @ VIEW[forms]).reshape(-1, 5).max(axis=1).mean())
    chance = panel.project(p)[1]
    remain = sum(t not in OLD for t in range(window + 2, 25))
    marginals = [np.bincount(STATES[:, r], weights=p, minlength=20) for r in range(3)]
    support = np.flatnonzero(p)
    conditioned = (PORTS[list(available)][:, :, support] * post[support]) @ VIEW[forms][support]
    correct = conditioned.reshape(len(available), 20, -1, 5).max(axis=3).sum(axis=1).mean(axis=1)
    certainties = [r.max() for r in marginals]
    result = []
    for k, port in enumerate(available):
        other = [certainties[r] for r in range(3) if r != port]
        part = active[port]
        retained = part in stored
        agreement = marginals[port][ATOMS.index(stored[part])] if retained else .05
        result.append((1., window / 7., float(cycle >= 10), (3 - len(available)) / 2.,
                       float((correct[k] - accuracy) * remain), float(panel.conditional(p, port) - chance),
                       accuracy, chance, float(certainties[port]), min(other), max(other),
                       float(retained), counts[part] / (cycle + 1), float(agreement)))
    return np.asarray(result)


def rewind(p, cycle, row, paid, clock):
    p = p.copy()
    for step in range(clock + 1):
        apply_notice(p, cycle, row["ticks"][step]["arrivals"])
        if step < clock and step in paid:
            port, kind, result = paid[step]
            condition(p, REPLIES[kind][:, port] == result, 0.)
    return p


def branches(seed, source, settings):
    frames = fixture_forms(seed, DEV)
    memory, past = {}, None
    seen = dict.fromkeys(range(12), 0)
    collection = []
    for cycle, (scene, logged) in enumerate(zip(frames, source["cycles"], strict=True)):
        active = scene["slots"]
        for part in active:
            seen[part] += 1
        p = start_p(active, memory)
        if past is not None:
            p, _ = reuse(*past, active, p, memory, cycle, settings)
        actual, closed = play(seed, cycle, scene, memory, logged, False, beliefs=p,
                              return_beliefs=True, forms=DEV)
        assert actual["first"] == logged["counts"]["first"]
        if cycle >= 3:
            contexts = [(0, (), ()), (7, (), ()), *((7, (0,), (i,)) for i in range(3))]
            for clock, times, ports in contexts:
                fixed = complete_tape(scene, times, ports)
                avail = tuple(j for j in range(3) if j not in ports)
                now = rewind(p, cycle, logged, fixed, clock)
                legal = features(now, DEV, active, memory, seen, cycle, clock, avail)
                base = play(seed, cycle, scene, memory, logged, False, fixed, beliefs=p, forms=DEV)
                offered = []
                for j in avail:
                    new = complete_tape(scene, (*times, clock), (*ports, j))
                    change = play(seed, cycle, scene, memory, logged, False, new, beliefs=p, forms=DEV)
                    offered.append([change["first"] - base["first"], change["qualified"] - base["qualified"]])
                collection.append({"cycle": cycle, "clock": clock, "ports": avail, "already": ports,
                                   "features": legal.tolist(), "differences": offered})
        memory = {k: tuple(a) for k, a, _w in logged["stored"]}
        past = active, closed
    return collection


def fit(packets, penalty):
    design = np.concatenate([q["features"] for q in packets])
    outputs = np.concatenate([q["differences"] for q in packets])
    weight = np.eye(design.shape[1])
    weight[0, 0] = 0.
    return np.linalg.solve(design.T @ design + penalty * weight, design.T @ outputs)


def predict(values, beta):
    both = values @ beta
    return both[:, 0] + REWARD_QUALIFICATION * both[:, 1]


def develop(path):
    source = read(path)
    assert source["fit_sha"] is None
    settings = source["chosen"]
    named = "bridge:" + ":".join(map(str, settings))
    samples = [branches(key, row[named], settings)
               for key, row in zip(source["seeds"], source["runs"], strict=True)]
    totals = []
    for penalty in REGULARIZATION:
        report = []
        for held, history in enumerate(samples):
            theta = fit([p for i, trials in enumerate(samples) if i != held for p in trials], penalty)
            result = np.zeros((4, 2), dtype=np.int64)
            errors = []
            for item in history:
                matrix = np.asarray(item["features"])
                truth = np.asarray(item["differences"])
                target = truth[:, 0] + REWARD_QUALIFICATION * truth[:, 1]
                scores = predict(matrix, theta)
                roles = (np.argmax(target), np.argmax(matrix[:, 4]),
                         np.argmax(matrix[:, 4] + REWARD_QUALIFICATION * matrix[:, 5]), np.argmax(scores))
                result += truth[list(roles)]
                errors.extend((scores - target)**2)
            report.append({"oracle": result[0].tolist(), "immediate": result[1].tolist(),
                           "immediate_panel": result[2].tolist(), "regression": result[3].tolist(),
                           "rmse": float(np.mean(errors)**.5)})
        totals.append({"penalty": penalty, "trials": report})
    def rank(record):
        cv = record["trials"]
        return sum(r["regression"][0] + REWARD_QUALIFICATION * r["regression"][1] for r in cv), -record["penalty"]
    best = max(totals, key=rank)["penalty"]
    beta = fit([phase for trial in samples for phase in trial], best)
    return {"inputs_sha": digest(path), "seeds": source["seeds"], "opening_reuse": settings,
            "local_reward_qualification_weight": REWARD_QUALIFICATION, "features": FEATURES,
            "regularization": best, "coefficients": beta.tolist(), "folds": totals, "samples": samples}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = develop(a.fit)
    save_json(a.output, result)
    for group in result["folds"]:
        keys = ("oracle", "immediate", "immediate_panel", "regression")
        print(group["penalty"], {k: np.asarray([r[k] for r in group["trials"]]).sum(axis=0).tolist()
                                 for k in keys})


if __name__ == "__main__":
    main()
