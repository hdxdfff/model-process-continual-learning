"""Reconstruct archived likelihoods, prove receipt legality and audit matched results."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.diagnose_autonomy_affine_opening_exchange import play
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, HELD, LOOKUP, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_gap_cold_holdout import RestartProof
from scripts.verify_autonomy_affine_gap_memory import GapReplay
from scripts.verify_autonomy_affine_paced_confirmation import paced
from scripts.verify_autonomy_affine_panel_policy import decide, panel
from scripts.verify_autonomy_affine_partial_proofs import REPLIES
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_affine_value_policy import INPUTS, replay, verify_learner
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay, start_p

SIZE = len(ATOMS)
ATOM = {value: index for index, value in enumerate(ATOMS)}
SETTINGS = {"separate-86": (.86, False), "join-86": (.86, True),
            "separate-94": (.94, False), "join-94": (.94, True)}
PRIMARY, RULE = "receipt-paced:16", "receipt-screened:16"
MEMORIES = {
    "gap-paced:16": (True, None),
    "gap-screened:16": (False, None),
    "evidence-paced:16": (True, "evidence"),
    "evidence-screened:16": (False, "evidence"),
    "pairs-paced:16": (True, "evidence-and-pairs"),
    "pairs-screened:16": (False, "evidence-and-pairs"),
}


def packet(epoch, ports, submitted):
    marks = []
    purchases = {}
    for event in submitted["ticks"]:
        marks.extend((form, x, value) for issued, old, form, x, value in event["arrivals"]
                     if issued == epoch and not old)
        proof = event.get("proof")
        if proof is not None:
            role, kind, value = proof
            purchases.setdefault(role, {})[kind] = value
    assert all(row.keys() == {"slope", "sum"} for row in purchases.values())
    return epoch, tuple(ports), marks, purchases


def tensor(entry, epoch, decay):
    when, _, marks, proof = entry
    err = .002 if when < 10 else .18
    factor = np.ones(len(STATES))
    for form, x, answer in marks:
        factor *= np.where(LOOKUP[form, x] == answer, 1 - err, err / 4)
    for role, pair in proof.items():
        for name, value in pair.items():
            factor *= REPLIES[name][:, role] == value
    transition = decay ** (epoch - when)
    k = transition * np.eye(SIZE) + (1-transition) / SIZE
    return np.einsum("ia,jb,kc,abc->ijk", k, k, k,
                     (factor / factor.mean()).reshape(SIZE, SIZE, SIZE), optimize=True)


def structural_prior(key, memory):
    prior = np.full(SIZE, .005 if key in memory else .05)
    if key in memory:
        prior[ATOM[tuple(memory[key])]] += .90
    return prior


def eliminate(cube, ports, keys, retained, extra=None):
    labels = "xyz"
    ensemble = [cube, labels]
    keep = []
    for index, part in enumerate(ports):
        label = labels[index]
        if part in keys:
            keep.append(label)
        elif part != extra:
            ensemble.extend([structural_prior(part, retained), label])
    suffix = "" if extra is None else labels[ports.index(extra)]
    if not keep:
        raise ValueError("archived evidence must touch a current unknown component")
    reduced = np.einsum(",".join(ensemble[1::2]) + "->" + "".join(keep) + suffix,
                        *ensemble[::2], optimize=True)
    scan = tuple(STATES[:, keys.index(ports[labels.index(label)])] for label in keep)
    return reduced[scan]


def project(prior, archive, epoch, keys, retained, variant):
    adjustment, permit = SETTINGS[variant]
    missing = set(keys).difference(retained)
    selected = []
    prior = prior.copy()
    for entry in archive:
        scope = entry[1]
        if missing & set(scope):
            full = tensor(entry, epoch, adjustment)
            likelihood = eliminate(full, scope, keys, retained)
            prior *= likelihood
            selected.append((scope, full, likelihood))
    prior /= prior.sum()
    joined = []
    if permit:
        for i, j in combinations(range(len(selected)), 2):
            a, x, first = selected[i]
            b, y, second = selected[j]
            overlap = (set(a) & set(b)).difference(keys)
            if len(overlap) != 1 or not (missing & (set(a) - set(b)) and missing & (set(b) - set(a))):
                continue
            shared = overlap.pop()
            left = eliminate(x, a, keys, retained, shared)
            right = eliminate(y, b, keys, retained, shared)
            together = np.einsum("az,az,z->a", left, right, structural_prior(shared, retained))
            candidate = prior * together / first / second
            candidate /= candidate.sum()
            contrast = float(np.linalg.norm(candidate - prior, 1))
            if contrast > 1e-9:
                joined.append((contrast, i, j, shared, candidate))
    if joined:
        _, i, j, shared, prior = max(joined, key=lambda row: (row[0], -row[1], -row[2]))
        return prior, [i, j, shared], len(selected)
    return prior, None, len(selected)


def cases(scenes, raw):
    archive = []
    chronological = []
    peak = 0
    for epoch, (scene, submitted) in enumerate(zip(scenes, raw["cycles"], strict=True)):
        if epoch in (0, 10):
            archive.clear()
        archive = [x for x in archive if epoch - x[0] <= 7]
        chronological.append(tuple(archive))
        completed = packet(epoch, scene["slots"], submitted)
        retained_bytes = sum(4 + 3 * (len(x[2]) + len(x[3])) for x in archive)
        peak = max(peak, retained_bytes + 4 + 3 * (len(completed[2]) + len(completed[3])))
        if completed[2] or completed[3]:
            archive.append(completed)
    return chronological, peak


def policy(which, inputs, pace):
    prior = inputs["prior"]["chosen"]
    if which:
        option = partial(paced, coefficients=np.asarray(inputs["teacher"]["coefficients"]), pacing=pace["pacing"])
        return "joint-value", pace["price"], prior["gate"], option
    return "screened-gain", prior["threshold"], prior["gate"], decide


def audit(seed, scenes, forms, raw, learned, inputs, pace, bridge):
    mode, fee, gate, option = policy(learned, inputs, pace)
    answer = assay(seed, scenes, forms, mode, fee, 0., 16, raw, gate=gate,
                   projection=panel, selector=option, bridge=bridge)
    assert all(answer["total"][k] == v for k,v in raw["scores"].items())
    return answer


def review_dev(job):
    seed, records, inputs, pace, fit, _ = job
    frames = fixture_forms(seed, DEV)
    totals = {}
    for name, history in records.items():
        raw = history["source"]
        model = tuple(GapReplay(inputs["teacher"]["opening_reuse"], fit, True) for _ in range(3))
        for path in model:
            path.initial(frames[0]["slots"])
        audit(seed, frames, DEV, raw, name == "learned", inputs, pace, model)
        archive, space = cases(frames, raw)
        assert space == history["peak_bytes"]
        memory = {}
        for epoch, (scene, trial, saved) in enumerate(zip(frames, raw["cycles"], history["phases"], strict=True)):
            keys = tuple(scene["slots"])
            prior = start_p(keys, memory)
            assert saved["past_bytes"] == sum(4 + 3 * (len(x[2]) + len(x[3])) for x in archive[epoch])
            for label in SETTINGS:
                update, edge, active = project(prior, archive[epoch], epoch, keys, memory, label)
                measures = play(seed, epoch, scene, memory, trial, False, beliefs=update, forms=DEV)
                assert saved["uses"][label] == {"joint": edge, "factors": active}
                assert measures == saved["metrics"][label]
            for label, measures in saved["metrics"].items():
                count = totals.setdefault(f"{name}:{label}", Counter())
                count.update(measures)
                count["joint_uses"] += int(saved["uses"].get(label, {}).get("joint") is not None)
                count["max_bytes"] = max(count["max_bytes"], space)
            memory = {part: tuple(atom) for part, atom, _ in trial["stored"]}
    return totals


class ReceiptProof:
    def __init__(self, archive, chosen):
        self.archive = archive
        self.chosen = chosen
        self.uses = [[0, None, 0]]

    def __call__(self, last_roles, last, roles, prior, stored, epoch):
        result, edge, count = project(prior, self.archive[epoch], epoch, tuple(roles), stored, self.chosen)
        self.uses.append([epoch, edge, count])
        return result, 0


def review_held(job):
    seed, records, sources, pace, fit, chosen = job
    only_legacy = {key: value for key,value in records.items() if key not in (PRIMARY, RULE, *MEMORIES)}
    checks = replay((seed, only_legacy, sources, pace["price"], sources["adjacent"]["table"]))
    frames = fixture_forms(seed, HELD)
    for name in (PRIMARY, RULE, *MEMORIES):
        raw = records[name]
        parameters = sources["teacher"]["opening_reuse"], fit
        if name in (PRIMARY, RULE):
            archive, peak = cases(frames, raw)
            bridges = tuple(ReceiptProof(archive, chosen) for _ in range(3))
            report = audit(seed, frames, HELD, raw, name == PRIMARY, sources, pace, bridges)
            assert raw["uses"] == bridges[0].uses and raw["memory_peak"] == peak
            report["receipt_metrics"] = {"peak_bytes": peak, "uses": bridges[0].uses}
        else:
            learned, recovery = MEMORIES[name]
            bridges = tuple(GapReplay(*parameters, True) if recovery is None else
                            RestartProof(*parameters, recovery) for _ in range(3))
            for path in bridges:
                path.initial(frames[0]["slots"])
            report = audit(seed, frames, HELD, raw, learned, sources, pace, bridges)
        checks[name] = report
    assert set(checks) == set(records)
    return checks


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("inputs", "fit", "dev", "frozen", "held", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    fit, dev, frozen, held = map(read, (a.fit, a.dev, a.frozen, a.held))
    sources = {k: read(a.inputs / f"{k}.json") for k in INPUTS}
    files = {k: digest(a.inputs / f"{k}.json") for k in (*INPUTS, "paced")}
    pace = read(a.inputs / "paced.json")
    assert files == dev["sources"] == held["input_shas"]
    assert dev["association_sha"] == held["fit_sha"] == digest(a.fit)
    assert held["frozen_sha"] == digest(a.frozen) and frozen["development_sha"] == digest(a.dev)
    assert len(set(dev["seeds"] + held["seeds"])) == 40
    verify_learner(sources["teacher"], sources["adjacent"])
    measured = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        fixed = [(seed, rows, sources, pace, fit["chosen"], frozen["setting"])
                 for seed,rows in zip(dev["seeds"], dev["runs"], strict=True)]
        for i, summary in enumerate(pool.map(review_dev, fixed)):
            for arm, counts in summary.items():
                c = measured.setdefault(arm, Counter())
                c.update({k: v for k,v in counts.items() if k != "max_bytes"})
                c["max_bytes"] = max(c["max_bytes"], counts["max_bytes"])
            print("development", i+1, flush=True)
        assert measured == dev["totals"]
        jobs = [(seed, records, sources, pace, fit["chosen"], frozen["setting"])
                for seed,records in zip(held["seeds"], held["runs"], strict=True)]
        totals, histories = {}, []
        for index, checks in enumerate(pool.map(review_held, jobs)):
            for key, row in checks.items():
                c = totals.setdefault(key, Counter())
                c.update(row["total"])
                c["qualifying_histories"] += row["total"]["qualified"] >= 18
                c["memory_peak"] = max(c["memory_peak"], row.get("receipt_metrics", {}).get("peak_bytes", 0))
            histories.append(checks)
            print("holdout", index+1, flush=True)
    for key, raw in held["totals"].items():
        assert all(totals[key][metric] == value for metric,value in raw.items())
    matching = tuple(k for k,v in totals.items() if k != PRIMARY and v["paid"] == 768)
    assert set(matching) == set(held["matched"])
    outcomes = {
        "strongest": max(matching, key=lambda k: totals[k]["first"]),
        "first": paired(histories, PRIMARY, matching, "first", .2),
        "same_receipt_memory": paired(histories, PRIMARY, (RULE,), "first", .2),
        "same_selector": paired(histories, PRIMARY, ("gap-paced:16",), "first", .2),
        "qualification": paired(histories, PRIMARY, matching, "qualified", 5.),
    }
    assert outcomes == held["outcomes"]
    save_json(a.output, {"development_sha": digest(a.dev), "held_sha": digest(a.held),
                         "development": measured, "totals": totals, "outcomes": outcomes,
                         "runs": histories})
    print(outcomes, flush=True)


if __name__ == "__main__":
    main()
