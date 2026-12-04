"""Independently replay gap memory, answer choices and paid receipts."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import ATOMS, HELD, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_association_policy import Mirror
from scripts.verify_autonomy_affine_paced_confirmation import paced
from scripts.verify_autonomy_affine_panel_policy import decide, panel
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_affine_value_policy import INPUTS, replay, verify_learner
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay

CANDIDATE = "gap-learned:16"
RULE = "gap-screened:16"
REMOVAL = "association-paced:16"
ASSOCIATION_RULE = "association-screened:16"
TARGET = (CANDIDATE, RULE, REMOVAL, ASSOCIATION_RULE)
DECAY = .72
WIDTH = len(ATOMS)
INDICATORS = np.eye(WIDTH)[STATES.T]


class GapReplay(Mirror):
    def __init__(self, original, fit, enabled):
        super().__init__(original, *fit)
        self.enabled = enabled
        self.profile = np.full((3, WIDTH), 1 / WIDTH)
        self.increment = {}
        self.applied = []

    def __call__(self, prev_keys, prev_mass, keys, p, stored, cycle):
        if cycle == 10:
            self.increment.clear()
        elif self.enabled:
            post = INDICATORS.transpose(0, 2, 1) @ prev_mass
            self.increment = {key: record for key, record in self.increment.items()
                              if cycle - record[0] <= 7}
            for i, key in enumerate(prev_keys):
                prior = self.profile[i]
                if np.linalg.norm(post[i] - prior, 1) < .025:
                    continue
                valid = prior >= 1e-6
                log_likelihood = np.zeros(WIDTH)
                log_likelihood[valid] = np.log(np.clip(post[i, valid] / prior[valid], .03, 30))
                reference = self.increment.get(key)
                if reference is not None:
                    time, stored_increment = reference
                    log_likelihood += DECAY ** (cycle - time - 1) * stored_increment
                self.increment[key] = cycle - 1, np.clip(log_likelihood, -4, 4).astype(np.float32)
            assert sum(item.nbytes for _, item in self.increment.values()) <= 960
        p, n = super().__call__(prev_keys, prev_mass, keys, p, stored, cycle)
        if self.enabled:
            for i, key in enumerate(keys):
                if key in stored or key not in self.increment or cycle - self.increment[key][0] < 2:
                    continue
                origin, change = self.increment[key]
                p *= np.exp((DECAY ** (cycle - origin - 1)) * change[STATES[:, i]].astype(np.float64))
                self.applied.append([cycle, key, origin])
            p /= p.sum()
        self.profile = INDICATORS.transpose(0, 2, 1) @ p
        return p, n


def reconstruct(job):
    seed, recorded, inputs, pace, selected = job
    scenes = fixture_forms(seed, HELD)
    controls = {k: row for k, row in recorded.items() if k not in TARGET}
    reports = replay((seed, controls, inputs, pace["price"], inputs["adjacent"]["table"]))
    gate = inputs["prior"]["chosen"]
    for name in TARGET:
        enabled = name in (CANDIDATE, RULE)
        paths = tuple(GapReplay(inputs["teacher"]["opening_reuse"], selected, enabled) for _ in range(3))
        for path in paths:
            path.initial(scenes[0]["slots"])
        if name in (CANDIDATE, REMOVAL):
            selector = partial(paced, coefficients=np.asarray(inputs["teacher"]["coefficients"]),
                               pacing=pace["pacing"])
            mode, fee = "joint-value", pace["price"]
        else:
            selector, mode, fee = decide, "screened-gain", gate["threshold"]
        raw = recorded[name]
        report = assay(seed, scenes, HELD, mode, fee, 0., 16, raw, gate=gate["gate"],
                       projection=panel, selector=selector, bridge=paths)
        assert all(report["total"][key] == value for key, value in raw["scores"].items())
        assert paths[0].applied == raw["gap_uses"]
        report["total"]["gap_uses"] = len(paths[0].applied)
        reports[name] = report
    assert set(reports) == set(recorded)
    return {key: result["total"] for key, result in reports.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("seeds", "inputs", "fit", "dev", "audit", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    read_inputs = {key: read(a.inputs / f"{key}.json") for key in INPUTS}
    files = {key: digest(a.inputs / f"{key}.json") for key in (*INPUTS, "paced")}
    pace, fit, dev, audit = map(read, (a.inputs / "paced.json", a.fit, a.dev, a.audit))
    assert dev["source"] == audit["inputs"] == files and audit["fit_sha"] == dev["fit_sha"] == digest(a.fit)
    assert all(fit["source"][key] == val for key, val in files.items())
    assert audit["development_sha"] == digest(a.dev)
    verify_learner(read_inputs["teacher"], read_inputs["adjacent"])
    seeds = list(map(int, a.seeds.read_text().split()))
    assert seeds == audit["seeds"] and digest(a.seeds) == audit["seed_sha"]
    assert len(set(seeds)) == 24 and not set(seeds).intersection(
        s for item in (*read_inputs.values(), dev, fit) for s in item["seeds"])
    sums, histories = {}, []
    jobs = [(s, raw, read_inputs, pace, fit["chosen"]) for s, raw in zip(seeds, audit["runs"], strict=True)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for index, rows in enumerate(pool.map(reconstruct, jobs)):
            for name, result in rows.items():
                sums.setdefault(name, Counter()).update(result)
                sums[name]["qualifying_histories"] += result["qualified"] >= 18
            histories.append({k: {"total": row} for k, row in rows.items()})
            print("audited", index, flush=True)
    for name, reported in audit["totals"].items():
        assert all(sums[name][key] == value for key, value in reported.items())
    matched = tuple(name for name in sums if name != CANDIDATE and sums[name]["paid"] == 768)
    assert set(matched) == set(audit["matched"])
    statements = {
        "best": max(matched, key=lambda k: sums[k]["first"]),
        "first": paired(histories, CANDIDATE, matched, "first", .2),
        "same_controller": paired(histories, CANDIDATE, (REMOVAL,), "first", .2),
        "same_memory": paired(histories, CANDIDATE, (RULE,), "first", .2),
        "same_budget_qualification": paired(histories, CANDIDATE, matched, "qualified", 5.),
    }
    assert statements == audit["outcomes"]
    save_json(a.output, {"raw_sha": digest(a.audit), "stats": statements, "totals": sums, "runs": histories})


if __name__ == "__main__":
    main()
