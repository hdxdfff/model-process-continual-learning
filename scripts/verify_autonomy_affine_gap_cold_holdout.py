"""Independently replay the altered cold opening and acquired evidence."""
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
from scripts.verify_autonomy_affine_gap_memory import GapReplay, INDICATORS, WIDTH
from scripts.verify_autonomy_affine_paced_confirmation import paced
from scripts.verify_autonomy_affine_panel_policy import decide, panel
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_affine_value_policy import INPUTS, replay, verify_learner
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import assay

LEARN = "learned:evidence-and-pairs"
RULE = "screened:evidence-and-pairs"
CLEAR = "learned:cleared"
TARGET = {f"{policy}:{method}" for policy in ("learned", "screened")
          for method in ("cleared", "evidence", "evidence-and-pairs")}


class RestartProof(GapReplay):
    def __init__(self, settings, pair, restore):
        super().__init__(settings, pair, True)
        self.restore = restore
        self.saved = 0
        self.touches = 0

    def __call__(self, last_keys, last_mass, keys, opening, stored, phase):
        if phase != 10 or self.restore == "cleared":
            return super().__call__(last_keys, last_mass, keys, opening, stored, phase)
        self.requests.update(keys)
        posterior = INDICATORS.transpose(0, 2, 1) @ last_mass
        readings = {key: row for key, row in self.increment.items() if phase - row[0] <= 7}
        for role, name in enumerate(last_keys):
            old = self.profile[role]
            new = posterior[role]
            if np.sum(np.abs(new - old)) < .025:
                continue
            ratios = np.ones(WIDTH)
            allowed = old >= 1e-6
            ratios[allowed] = np.clip(new[allowed] / old[allowed], .03, 30.)
            change = np.log(ratios)
            if name in readings:
                origin, evidence = readings[name]
                change += .72 ** (9 - origin) * evidence
            readings[name] = (9, np.clip(change, -4., 4.).astype(np.float32))
        self.increment = readings
        if self.restore == "evidence-and-pairs":
            ranked = self.collect(last_keys, last_mass, 10)
            def importance(item):
                (m,n), (stamp, score, _factors) = item
                support = min(self.requests[m], self.requests[n])
                return score * .70 ** (9 - stamp) * (1.+support / 12), (m,n)
            self.cache = dict(sorted(ranked.items(), key=importance, reverse=True)[:3])
        else:
            self.cache = {}
        self.saved = 2 + len(readings) * (2 + WIDTH*4) + len(self.cache) * (11 + WIDTH*WIDTH*4)
        assert self.saved <= 5819
        proposals = []
        for (a,b), (stamp, strength, factor) in self.cache.items():
            if a in keys and b in keys and (a not in stored or b not in stored):
                weights = factor[STATES[:,keys.index(a)], STATES[:,keys.index(b)]]
            elif a in keys and a not in stored and b not in keys and b in stored:
                weights = factor[STATES[:,keys.index(a)], ATOMS.index(stored[b])]
            elif b in keys and b not in stored and a not in keys and a in stored:
                weights = factor[ATOMS.index(stored[a]), STATES[:,keys.index(b)]]
            else:
                continue
            weight = .32 * .70 ** (9 - stamp)
            vector = opening * (1 - weight + weight * weights.astype(np.float64))
            vector /= vector.sum()
            shifted = float(np.sum(np.abs(vector-opening)))
            if shifted > 1e-6:
                proposals.append((shifted, strength, a, b, stamp, vector))
        if proposals:
            opening = max(proposals, key=lambda q: q[:5])[-1]
            self.touches += 1
        for i,name in enumerate(keys):
            if name in stored or name not in readings:
                continue
            stamp, evidence = readings[name]
            opening *= np.exp(.72 ** (10-stamp) * evidence[STATES[:,i]].astype(np.float64))
            self.touches += 1
        opening /= opening.sum()
        self.profile = INDICATORS.transpose(0, 2, 1) @ opening
        return opening, 0


def verify_one(request):
    seed, trace, sources, pace, selected = request
    other = {k: v for k,v in trace.items() if k not in TARGET}
    checks = replay((seed, other, sources, pace["price"], sources["adjacent"]["table"]))
    scenes = fixture_forms(seed, HELD)
    gate = sources["prior"]["chosen"]
    recipe = sources["teacher"]
    for name in sorted(TARGET):
        policy, method = name.split(":")
        if policy == "learned":
            chooser = partial(paced, coefficients=np.asarray(recipe["coefficients"]), pacing=pace["pacing"])
            mode, fee = "joint-value", pace["price"]
        else:
            chooser, mode, fee = decide, "screened-gain", gate["threshold"]
        bridges = tuple(RestartProof(recipe["opening_reuse"], selected, method) for _ in range(3))
        for replay_path in bridges:
            replay_path.initial(scenes[0]["slots"])
        recorded = trace[name]
        check = assay(seed, scenes, HELD, mode, fee, 0., 16, recorded, gate=gate["gate"],
                      projection=panel, selector=chooser, bridge=bridges)
        assert all(check["total"][key] == val for key, val in recorded["scores"].items())
        assert recorded["saved_bytes"] == bridges[0].saved and recorded["restore_accesses"] == bridges[0].touches
        check["total"].update(saved_bytes=bridges[0].saved, restore_accesses=bridges[0].touches)
        checks[name] = check
    assert set(trace) == set(checks)
    return {k: v["total"] for k,v in checks.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("seeds","inputs","fit","dev","earlier","raw","output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    fit, dev, earlier, raw = map(read, (args.fit, args.dev, args.earlier, args.raw))
    assert raw["fit_sha"] == dev["association_sha"] == digest(args.fit)
    assert raw["dev_sha"] == digest(args.dev) and raw["earlier_sha"] == digest(args.earlier)
    files = {k: digest(args.inputs / f"{k}.json") for k in (*INPUTS, "paced")}
    assert files == raw["hashes"] and all(fit["source"][k] == f for k,f in files.items())
    sources = {k: read(args.inputs / f"{k}.json") for k in INPUTS}
    pace = read(args.inputs / "paced.json")
    verify_learner(sources["teacher"], sources["adjacent"])
    seeds = list(map(int, args.seeds.read_text().split()))
    assert seeds == raw["seeds"] and raw["seed_sha"] == digest(args.seeds)
    assert len(set(seeds)) == 24 and set(seeds).isdisjoint(
        seed for item in (*sources.values(), dev, fit, earlier) for seed in item["seeds"])
    totals, histories = {}, []
    jobs = [(s, trace, sources, pace, fit["chosen"]) for s,trace in zip(seeds, raw["runs"], strict=True)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for index, measures in enumerate(pool.map(verify_one, jobs)):
            histories.append({tag: {"total": record} for tag, record in measures.items()})
            for tag, record in measures.items():
                observed = totals.setdefault(tag, Counter())
                observed.update({k: v for k, v in record.items() if k != "saved_bytes"})
                observed["saved_bytes"] = max(observed["saved_bytes"], record.get("saved_bytes", 0))
                observed["qualified_histories"] += record["qualified"] >= 18
            print("verified", index, flush=True)
    assert all(all(totals[tag][key] == value for key,value in r.items()) for tag,r in raw["totals"].items())
    matched = tuple(k for k, item in totals.items() if k != LEARN and item["paid"] == 768)
    assert set(matched) == set(raw["matched"])
    contrasts = {"first": paired(histories, LEARN, matched, "first", .2),
                 "same_control": paired(histories, LEARN, (CLEAR,), "first", .2),
                 "same_evidence": paired(histories, LEARN, (RULE,), "first", .2),
                 "qualification": paired(histories, LEARN, matched, "qualified", 5.)}
    assert contrasts == raw["contrasts"]
    save_json(args.output, {"raw_sha": digest(args.raw), "totals": totals, "matched": matched,
                            "contrasts": contrasts, "runs": histories})


if __name__ == "__main__":
    main()
