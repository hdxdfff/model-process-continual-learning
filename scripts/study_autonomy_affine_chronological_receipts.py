"""Separate receipt transport effects from cold recovery in a matched learning loop."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_affine_receipt_graph import COLD, FACTOR_BYTES, WINDOW, opening, likelihood, restrict
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_receipt_graph import ReceiptPolicy
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_affine_retention_value import make_controller
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.study_autonomy_affine_gap_cold_persistence import RecoveredGapMemory
from scripts.study_autonomy_affine_trajectory_receipts import start_controller
from scripts.study_autonomy_affine_value_pacing import PacedValue
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

SURVIVAL = .94
CONDITIONS = {
    "separate-reset": (False, False),
    "chronological-reset": (True, False),
    "separate-recover": (False, True),
    "chronological-recover": (True, True),
}


def evolve(tensor, survival):
    for axis in range(3):
        tensor = survival * tensor + (1 - survival) * tensor.mean(axis=axis, keepdims=True)
    return tensor


def sequential(prior, packets, phase, ports, retained, survival):
    """Use one filtered likelihood per exact historical scope."""
    scopes = defaultdict(list)
    missing = set(ports).difference(retained)
    for packet in packets:
        keys = tuple(packet[1:4])
        if missing.intersection(keys):
            scopes[keys].append(packet)
    result = prior.copy()
    for keys, records in scopes.items():
        last = records[0][0]
        mass = likelihood(records[0], 0, survival)
        for packet in records[1:]:
            mass = evolve(mass, survival ** (packet[0] - last)) * likelihood(packet, 0, survival)
            mass /= mass.mean()
            last = packet[0]
        mass = evolve(mass, survival ** (phase - last))
        result *= restrict(mass, keys, ports, retained)
    result /= result.sum()
    return result, sum(len(x) - 1 for x in scopes.values())


def pack(records):
    return b"".join(bytes((len(packet),)) + packet for packet in records)


def unpack(raw):
    cursor = 0
    packets = []
    while cursor < len(raw):
        length = raw[cursor]
        cursor += 1
        assert 4 < length <= len(raw) - cursor and (length - 4) % 3 == 0
        packets.append(raw[cursor:cursor + length])
        cursor += length
    return packets


class ChronologicalReceiptPolicy(ReceiptPolicy):
    def __init__(self, core, grouped, recover):
        super().__init__(core, SURVIVAL, False)
        self.grouped = grouped
        self.recover = recover
        self.saved = 0
        self.grouped_merges = 0

    def begin(self, phase, ports, retained, written):
        keys = tuple(ports)
        snapshot = b""
        if self.recover and phase == COLD:
            pending = bytes(self.archive.packet)
            archival = [record for record in (*self.archive.phases, pending)
                        if len(record) > 4 and phase - record[0] <= WINDOW]
            snapshot = pack(archival)
            self.saved = len(snapshot)
            assert self.saved <= FACTOR_BYTES
        self.archive.reopen(phase, keys)
        if snapshot:
            self.archive.phases = unpack(snapshot)
            assert pack(self.archive.phases) == snapshot
            self.archive.account()
        self.controller.begin(phase, keys, retained, written)
        if self.grouped:
            self.p, merges = sequential(self.p, self.archive.phases, phase, keys, retained, self.survival)
            self.grouped_merges += merges
        else:
            self.p, _, _ = opening(self.p, self.archive.phases, phase, keys, retained, self.survival, False)


def work(job):
    seed, data, recipe, fit = job
    scenes = fixture_forms(seed, DEV)
    output = {}
    for name in ("learned", "screened"):
        for arm in (*CONDITIONS, "compressed-evidence"):
            base = (start_controller(recipe, DEV, PacedValue).controller if name == "learned"
                    else make_controller("screened-panel:16", data, DEV, data["adjacent"]["table"]))
            if arm == "compressed-evidence":
                model = RecoveredGapMemory(base, *recipe["opening_reuse"], *fit["chosen"], "evidence")
            else:
                model = ChronologicalReceiptPolicy(base, *CONDITIONS[arm])
            row = run_history(seed, DEV, base.method, base.fee, base.carry, base.quota, scenes, model)
            assert row["scores"]["paid"] == 32 and row["scores"]["primitives"] == 64
            row["archived_at_restart"] = model.binary if arm == "compressed-evidence" else model.saved
            row["chronological_merges"] = getattr(model, "grouped_merges", 0)
            output[f"{name}:{arm}"] = row
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ("seeds", "inputs", "association", "prior_dev", "prior_held", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    seeds = list(map(int, a.seeds.read_text().split()))
    d, h, fit = map(read, (a.prior_dev, a.prior_held, a.association))
    inputs = {name: read(a.inputs / f"{name}.json") for name in INPUTS}
    hashes = {name: digest(a.inputs / f"{name}.json") for name in (*INPUTS, "paced")}
    assert hashes == d["sources"] == h["input_shas"]
    assert digest(a.association) == d["association_sha"] == h["fit_sha"]
    assert len(set(seeds)) == len(seeds) == 12 and set(seeds).isdisjoint(
        seed for item in (*inputs.values(), fit, d, h) for seed in item["seeds"])
    recipe = read(a.inputs / "paced.json") | {
        "gate": inputs["prior"]["chosen"]["gate"], "coefficients": inputs["teacher"]["coefficients"],
        "opening_reuse": inputs["teacher"]["opening_reuse"],
    }
    library(DEV)
    outcomes, records = {}, []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [(seed, inputs, recipe, fit) for seed in seeds]
        for seed, rows in zip(seeds, pool.map(work, jobs), strict=True):
            records.append(rows)
            for arm, row in rows.items():
                count = outcomes.setdefault(arm, Counter())
                count.update(row["scores"])
                count["post_restart_first"] += sum(c["counts"]["first"] for c in row["cycles"][10:])
                count["max_restart_bytes"] = max(count["max_restart_bytes"], row["archived_at_restart"])
                count["merges"] += row["chronological_merges"]
            print(seed, {k: (v["scores"]["first"], v["scores"]["qualified"])
                         for k,v in rows.items()}, flush=True)
    learned = outcomes["learned:separate-reset"]
    rule = outcomes["screened:separate-reset"]
    strongest = max(v["first"] for k,v in outcomes.items() if k.startswith("screened:"))
    options = []
    for name in ("chronological-reset", "separate-recover", "chronological-recover"):
        val = outcomes[f"learned:{name}"]
        ruler = outcomes[f"screened:{name}"]
        if (val["first"] >= learned["first"]+20 and val["qualified"] >= learned["qualified"]
                and ruler["qualified"] >= rule["qualified"]-2 and val["first"] > strongest):
            options.append((val["first"], val["qualified"], name))
    chosen = max(options)[-1] if options else None
    save_json(a.output, {"seeds": seeds, "seed_sha": digest(a.seeds),
                         "input_shas": hashes, "prior_dev_sha": digest(a.prior_dev),
                         "prior_held_sha": digest(a.prior_held), "association_sha": digest(a.association),
                         "totals": outcomes, "selected": chosen, "runs": records})
    print(outcomes, "selected", chosen, flush=True)


if __name__ == "__main__":
    main()
