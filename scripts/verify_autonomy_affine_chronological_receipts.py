"""Verify the chronological archive replay, authorizations, and strongest paired comparison."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import DEV, HELD
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_gap_cold_holdout import RestartProof
from scripts.verify_autonomy_affine_receipt_graph import (
    SIZE, audit, eliminate, packet, project, review_held, tensor,
)
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_affine_value_policy import INPUTS
from scripts.verify_autonomy_packed_verdict import digest, read

METHODS = {"separate-reset": (False, False), "separate-recover": (False, True),
           "chronological-reset": (True, False), "chronological-recover": (True, True)}

def verify_archives(scenes, raw, recover):
    available = []
    selections = []
    sizes = []
    length = lambda record: 4 + 3 * (len(record[2]) + len(record[3]))
    checkpoint_size = 0
    for epoch, (scene, run) in enumerate(zip(scenes, raw["cycles"], strict=True)):
        available = [a for a in available if epoch-a[0] <= 7]
        if epoch == 10:
            if not recover:
                available.clear()
            checkpoint_size = sum(1 + length(a) for a in available)
        selections.append(tuple(available))
        evidence = packet(epoch, scene["slots"], run)
        sizes.append(sum(length(a) for a in available) + length(evidence))
        if evidence[2] or evidence[3]:
            available.append(evidence)
    return selections, checkpoint_size, max(sizes)


def temporal_transform(values, epochs):
    stay = .94 ** epochs
    matrix = stay * np.eye(SIZE) + (1 - stay) / SIZE
    return np.einsum("ia,jb,kc,abc->ijk", matrix, matrix, matrix, values, optimize=True)


class ArchiveProof:
    def __init__(self, archive, grouped):
        self.archive = archive
        self.grouped = grouped
        self.merges = 0

    def __call__(self, last_ports, last_state, active, prior, retained, epoch):
        records = self.archive[epoch]
        active = tuple(active)
        if not self.grouped:
            inferred, _, _ = project(prior, records, epoch, active, retained, "separate-94")
            return inferred, 0
        memory = defaultdict(list)
        missing = set(active).difference(retained)
        for rec in records:
            if missing.intersection(rec[1]):
                memory[rec[1]].append(rec)
        result = prior.copy()
        for scope, series in memory.items():
            clock = series[0][0]
            belief = tensor(series[0], clock, 1.)
            for rec in series[1:]:
                new = rec[0]
                belief = temporal_transform(belief, new - clock) * tensor(rec, new, 1.)
                belief /= belief.sum()
                clock = new
                self.merges += 1
            modeled = temporal_transform(belief, epoch - clock)
            result *= eliminate(modeled, scope, active, retained)
        result /= result.sum()
        return result, 0


def program(seed, scenes, forms, arm, trace, inputs, pace, fit):
    tag, variant = arm.split(":")
    if variant == "compressed-evidence":
        state = tuple(RestartProof(inputs["teacher"]["opening_reuse"], fit, "evidence") for _ in range(3))
        for bridge in state:
            bridge.initial(scenes[0]["slots"])
        report = audit(seed, scenes, forms, trace, tag == "learned", inputs, pace, state)
        return report, state[0].saved, 0, 0
    grouped, retained = METHODS[variant]
    archive, restored, peak = verify_archives(scenes, trace, retained)
    paths = tuple(ArchiveProof(archive, grouped) for _ in range(3))
    report = audit(seed, scenes, forms, trace, tag == "learned", inputs, pace, paths)
    return report, restored, paths[0].merges, peak


def review(task):
    seed, runs, sources, pace, fit, development = task
    forms = DEV if development else HELD
    scenes = fixture_forms(seed, forms)
    reports = {}
    old = {}
    prefix = ("learned:", "screened:")
    for arm, trace in runs.items():
        if arm.startswith(prefix):
            report, saved, merged, peak = program(seed, scenes, forms, arm, trace, sources, pace, fit)
            if development:
                assert saved == trace["archived_at_restart"] and merged == trace["chronological_merges"]
            else:
                assert saved == trace["snapshot_bytes"] and merged == trace["within_scope_merges"]
                assert peak == trace["peak_receipt_bytes"]
            report["archive"] = {"restored": saved, "merges": merged, "peak": peak}
            reports[arm] = report
        else:
            old[arm] = trace
    if old:
        reports.update(review_held((seed, old, sources, pace, fit, "separate-94")))
    return reports


def attainment(report):
    rewards = 0
    spent = 0
    for cycle, row in enumerate(report["phases"], 1):
        rewards += row["qualified"]
        spent += 2 * row.get("certificates", 0)
        if rewards == 18:
            return cycle, spent
    return None


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("inputs", "fit", "dev", "freeze", "raw", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    fit, dev, frozen, raw = map(read, (a.fit, a.dev, a.freeze, a.raw))
    files = {key: digest(a.inputs / f"{key}.json") for key in (*INPUTS, "paced")}
    assert files == raw["input_shas"] == dev["input_shas"]
    assert digest(a.fit) == dev["association_sha"] == raw["fit_sha"]
    assert digest(a.freeze) == raw["frozen_sha"] and digest(a.dev) == frozen["dev_sha"]
    assert len(set(dev["seeds"] + raw["seeds"])) == 36
    assert frozen["setting"] == dev["selected"] == "chronological-recover"
    sources = {k: read(a.inputs / f"{k}.json") for k in INPUTS}
    pace = read(a.inputs / "paced.json")
    with ProcessPoolExecutor(max_workers=a.workers) as workers:
        collections = []
        for test, label, expected in ((True, "development", dev), (False, "holdout", raw)):
            totals, histories = {}, []
            tickets = [(seed, ledger, sources, pace, fit["chosen"], test)
                       for seed, ledger in zip(expected["seeds"], expected["runs"], strict=True)]
            for index, arm_set in enumerate(workers.map(review, tickets)):
                histories.append(arm_set)
                for arm, item in arm_set.items():
                    measures = totals.setdefault(arm, Counter())
                    measures.update(item["total"])
                    restored = item.get("archive", {})
                    byte_key = "max_restart_bytes" if test else "snapshot_bytes"
                    half = "post_restart_first" if test else "after_restart_first"
                    measures[byte_key] = max(measures[byte_key], restored.get("restored", 0))
                    measures["merges"] += restored.get("merges", 0)
                    measures[half] += sum(row["first"] for row in item["phases"][10:])
                    measures["qualifying_histories"] += item["total"]["qualified"] >= 18
                print(label, index + 1, flush=True)
            assert all(all(totals[arm][k]==v for k,v in counts.items())
                       for arm,counts in expected["totals"].items())
            collections.append((totals, histories))
    totals, histories = collections[-1]
    main, ref = "learned:" + frozen["setting"], "screened:" + frozen["setting"]
    comparable = tuple(k for k,v in totals.items() if v["paid"] == 768 and k != main)
    assert set(comparable) == set(raw["matched"])
    contrasts = {
        "strongest": max(comparable, key=lambda x: totals[x]["first"]),
        "first": paired(histories, main, comparable, "first", .2),
        "same_memory": paired(histories, main, (ref,), "first", .2),
        "same_selector": paired(histories, main, ("receipt-paced:16",), "first", .2),
        "qualification": paired(histories, main, comparable, "qualified", 5.),
    }
    assert contrasts == raw["outcomes"]
    old = {}
    for report in histories:
        for family, loss in report[main]["losses"].items():
            old[family] = old.get(family, 0) + loss
    qualification = [[attainment(x[key]) for key in (main, "guard-risk:20")] for x in histories]
    save_json(a.output, {"raw_sha": digest(a.raw), "dev_sha": digest(a.dev), "totals": totals,
                         "development": collections[0][0], "outcomes": contrasts, "old_losses": old,
                         "qualified_attainment": qualification, "runs": histories})
    print(contrasts, flush=True)


if __name__ == "__main__":
    main()
