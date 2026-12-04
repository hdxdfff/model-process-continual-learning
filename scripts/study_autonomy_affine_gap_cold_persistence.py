"""Compare a bounded evidence-state restart to the transient-state reset."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import struct

import numpy as np

from scripts.autonomy_affine_associations import best_association, ingest
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV, STATES
from scripts.run_autonomy_affine_retention_value import make_controller
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import SIZE, fixture_forms, run_history
from scripts.study_autonomy_affine_gap_memory import DECAY, GapMemory
from scripts.study_autonomy_affine_trajectory_receipts import start_controller
from scripts.study_autonomy_affine_value_pacing import PacedValue
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

CHOICES = ("cleared", "evidence", "evidence-and-pairs")
HEADER = struct.Struct("<BB")
RECEIPT = struct.Struct("<BB")
PAIR = struct.Struct("<BBBd")
ARRAY = np.dtype("<f4")


def checkpoint(evidence, pairs):
    raw = bytearray(HEADER.pack(len(evidence), len(pairs)))
    for identity, (stamp, update) in sorted(evidence.items()):
        raw += RECEIPT.pack(identity, stamp)
        raw += np.asarray(update, dtype=ARRAY).tobytes()
    for (left, right), (stamp, score, weighted) in sorted(pairs.items()):
        raw += PAIR.pack(left, right, stamp, score)
        raw += np.asarray(weighted, dtype=ARRAY).tobytes()
    return bytes(raw)


def reopen(raw):
    n, k = HEADER.unpack_from(raw)
    cursor = HEADER.size
    evidence, pairs = {}, {}
    for _ in range(n):
        key, last = RECEIPT.unpack_from(raw, cursor)
        cursor += RECEIPT.size
        evidence[key] = (last, np.frombuffer(raw, dtype=ARRAY, count=SIZE, offset=cursor).copy())
        cursor += SIZE * ARRAY.itemsize
    for _ in range(k):
        left, right, last, score = PAIR.unpack_from(raw, cursor)
        cursor += PAIR.size
        weights = np.frombuffer(raw, dtype=ARRAY, count=SIZE**2, offset=cursor).copy().reshape(SIZE, SIZE)
        pairs[left, right] = (last, score, weights)
        cursor += SIZE**2 * ARRAY.itemsize
    assert cursor == len(raw)
    return evidence, pairs


class RecoveredGapMemory(GapMemory):
    def __init__(self, control, mix, cutoff, horizon, minimum, method):
        super().__init__(control, mix, cutoff, horizon, minimum, "accumulated")
        self.saved = method
        self.binary = 0
        self.reads = 0

    def begin(self, cycle, ports, retained, written):
        if cycle != 10 or self.saved == "cleared":
            return super().begin(cycle, ports, retained, written)
        self.remember(cycle)
        core = self.controller
        pairs = {}
        if self.saved == "evidence-and-pairs":
            counts = core.exposure.copy()
            counts.update(ports)
            pairs = ingest(self.factors, (core.active, core.p), cycle, self.mix, self.horizon, self.minimum, counts)
        raw = checkpoint(self.evidence, pairs)
        self.binary = len(raw)
        assert self.binary <= 5760 + HEADER.size + 12 * RECEIPT.size + 3 * PAIR.size
        super().begin(cycle, ports, retained, written)
        self.evidence, self.factors = reopen(raw)
        assert checkpoint(self.evidence, self.factors) == raw
        core.p, match = best_association(core.p, ports, retained, self.factors, cycle, .32)
        self.reads += int(match is not None)
        for role, key in enumerate(ports):
            if key in retained or key not in self.evidence:
                continue
            stamp, weights = self.evidence[key]
            amount = .72 * DECAY ** (cycle - stamp - 1)
            core.p *= np.exp(amount * weights[STATES[:, role]].astype(np.float64))
            self.reads += 1
        core.p /= core.p.sum()
        self.opening = self.marginals(core.p)


def work(job):
    seed, sources, recipe, pair = job
    scenes = fixture_forms(seed, DEV)
    records = {}
    for policy in ("learned", "screened"):
        for choice in CHOICES:
            if policy == "learned":
                core = start_controller(recipe, DEV, PacedValue).controller
            else:
                core = make_controller("screened-panel:16", sources, DEV, sources["adjacent"]["table"])
            actor = RecoveredGapMemory(core, *recipe["opening_reuse"], *pair, choice)
            row = run_history(seed, DEV, actor.method, actor.fee, actor.carry, actor.quota, scenes, actor)
            assert row["scores"]["paid"] == 32 and row["scores"]["primitives"] == 64
            row["saved_bytes"] = actor.binary
            row["first_restore_accesses"] = actor.reads
            records[f"{policy}:{choice}"] = row
    return records


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("dev", "interventions", "inputs", "association", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    default, intervention, fit = map(read, (a.dev, a.interventions, a.association))
    assert default["fit_sha"] == intervention["fit_sha"] == digest(a.association)
    assert default["source"] == {k: digest(a.inputs / f"{k}.json") for k in (*INPUTS, "paced")}
    inputs = {k: read(a.inputs / f"{k}.json") for k in INPUTS}
    seeds = [*default["seeds"], *intervention["seeds"]]
    assert len(set(seeds)) == len(seeds) == 20
    library(DEV)
    totals, histories = {}, []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed, cases in zip(seeds, pool.map(work, [
            (s, inputs, intervention["recipe"], fit["chosen"]) for s in seeds
        ]), strict=True):
            histories.append(cases)
            for tag, row in cases.items():
                t = totals.setdefault(tag, Counter())
                t.update(row["scores"])
                t["peak_saved_bytes"] = max(t["peak_saved_bytes"], row["saved_bytes"])
                t["restore_accesses"] += row["first_restore_accesses"]
                t["second_half_first"] += sum(c["counts"]["first"] for c in row["cycles"][10:])
            print(seed, {k: (v["scores"]["first"], v["scores"]["qualified"], v["saved_bytes"])
                         for k, v in cases.items()}, flush=True)
    baseline = totals["learned:cleared"]
    candidates = [choice for choice in CHOICES[1:] if
                  totals[f"learned:{choice}"]["first"] >= baseline["first"] + 25 and
                  totals[f"learned:{choice}"]["qualified"] >= baseline["qualified"]]
    chosen = max(candidates, key=lambda x: (totals[f"learned:{x}"]["first"], x)) if candidates else None
    print("selection", chosen)
    save_json(a.output, {"seeds": seeds, "dev_sha": digest(a.dev), "intervention_sha": digest(a.interventions),
                         "association_sha": digest(a.association), "chosen": chosen, "totals": totals,
                         "runs": histories})


if __name__ == "__main__":
    main()
