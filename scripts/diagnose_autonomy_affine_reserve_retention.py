"""Fork the actual continuation at a legal full-capacity eviction."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import LEGACY, ProgramStore, fixture_forms, omission, run_history
from scripts.study_autonomy_affine_receipt_reserve import method
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read

METRICS = ("first","qualified","old","ordinary_writes","paid","primitives")


def copy_policy(actor):
    saved = object.__new__(type(actor))
    saved.__dict__.update(deepcopy(vars(actor)))
    return saved



def history(job):
    seed,sources,recipe,parameters = job
    scenes = fixture_forms(seed,DEV)
    agent = method(recipe,DEV,sources,True,12.,parameters)
    core = agent.controller
    anchors,events = {},{}

    def capture(phase, actor, bank, queue):
        anchors[phase] = copy_policy(actor), deepcopy(bank), dict(queue)

    def record(written, active):
        chosen = omission(written,active)
        possible = sorted(part for part in written if part not in LEGACY and part not in active)
        if len(possible) >= 2:
            half = core.cycle >= 10
            events.setdefault(half, {"phase":core.cycle, "chosen":chosen, "eligible":possible,
                                     "written":dict(written), "exposure":dict(core.exposure),
                                     "before":store.read_atoms()})
        return chosen

    store = ProgramStore(record)
    full = run_history(seed,DEV,core.method,core.fee,core.carry,core.quota,scenes,agent,store,
                       capture=capture)
    assert full["scores"]["paid"] == 32 and full["scores"]["primitives"] == 64
    results = {}
    for half,eviction in events.items():
        phase,baseline = eviction["phase"], eviction["chosen"]
        saved,bank,queue = anchors[phase]
        options = {}
        for replacement in eviction["eligible"]:
            actor,store = copy_policy(saved),deepcopy(bank)
            altered = False

            def branch(written,active):
                nonlocal altered
                feasible = sorted(part for part in written if part not in LEGACY and part not in active)
                if actor.controller.cycle == phase and not altered and len(feasible) >= 2:
                    assert eviction["written"] == written and store.read_atoms() == eviction["before"]
                    assert feasible == eviction["eligible"] and replacement in feasible
                    altered = True
                    return replacement
                return omission(written,active)

            store.choose = branch
            c = actor.controller
            before = c.spent
            replay = run_history(seed,DEV,c.method,c.fee,c.carry,c.quota,scenes,actor,store,
                                 from_cycle=phase, delayed=queue)
            assert altered
            assert replay["scores"]["paid"]+2*before == 32
            assert replay["scores"]["primitives"]+4*before == 64
            assert all(value == old["answer"] for value,old in zip(
                (r["answer"] for r in replay["cycles"][0]["ticks"]),
                full["cycles"][phase]["ticks"],strict=True))
            if replacement == baseline:
                assert replay["cycles"] == full["cycles"][phase:]
            options[replacement] = {"scores":{k:replay["scores"][k] for k in METRICS},"trace":replay}
        eligible = eviction["eligible"]
        least_seen = min(eligible,key=lambda k:(eviction["exposure"].get(k,0), eviction["written"][k], k))
        latest = min(eligible,key=lambda k:(-eviction["written"][k], k))
        qualified = options[baseline]["scores"]["qualified"]
        oracle = max((k for k in eligible if options[k]["scores"]["qualified"]>=qualified),
                     key=lambda k:(options[k]["scores"]["first"],options[k]["scores"]["qualified"],-k))
        results[str(int(half))] = eviction | {"rules":{"default":baseline,"least_seen":least_seen,
                                                      "latest":latest,"hindsight":oracle},"options":options}
    return {"seed":seed,"actual":full,"interventions":results}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("seeds","exclusions","inputs","fit","freeze","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    seeds, exclude = (list(map(int,p.read_text().split())) for p in (args.seeds,args.exclusions))
    assert len(seeds)==len(set(seeds))==12 and set(seeds).isdisjoint(exclude)
    fit, frozen = read(args.fit),read(args.freeze)
    assert frozen["fit_sha"] == digest(args.fit) and frozen["selected"] == "learned:12.0"
    sources = {k:read(args.inputs/f"{k}.json") for k in INPUTS}
    files = {k:digest(args.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    assert files == fit["input_shas"]
    assert set(seeds).isdisjoint(fit["trained_seeds"])
    assert set(seeds).isdisjoint(seed for source in sources.values() for seed in source["seeds"])
    recipe = read(args.inputs/"paced.json") | {
        "gate":sources["prior"]["chosen"]["gate"],"coefficients":sources["teacher"]["coefficients"],
        "opening_reuse":sources["teacher"]["opening_reuse"]}
    parameters = [np.asarray(x) for x in fit["coefficients"]], np.asarray(fit["continuation"]["learned:12.0"])
    library(DEV)
    records = []
    summaries = [Counter(),Counter()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(history,[(s,sources,recipe,parameters) for s in seeds]):
            records.append(row)
            for half,event in row["interventions"].items():
                summary = summaries[int(half)]
                opt, rules = event["options"],event["rules"]
                summary.update(events=1,branches=len(opt))
                base = opt[rules["default"]]["scores"]
                for method_name,victim in rules.items():
                    for metric in METRICS:
                        summary[f"{method_name}_{metric}"] += opt[victim]["scores"][metric]-base[metric]
            print(row["seed"],{k:(v["phase"],len(v["eligible"])) for k,v in row["interventions"].items()},flush=True)
    save_json(args.output,{"seeds":seeds,"input_shas":files,"freeze_sha":digest(args.freeze),
                           "summaries":summaries,"runs":records})
    print([dict(x) for x in summaries],flush=True)


if __name__ == "__main__":
    main()
