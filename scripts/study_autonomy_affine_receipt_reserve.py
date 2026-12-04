"""Fit a fixed-budget finite-horizon receipt allocator using only development branches."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

import numpy as np

from scripts.diagnose_autonomy_affine_opening_exchange import play
from scripts.diagnose_autonomy_physical_receipt_qualification import tape
from scripts.fit_autonomy_affine_receipt_value import features
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_protected_affine_control import fixture_forms, run_history
from scripts.study_autonomy_affine_chronological_receipts import ChronologicalReceiptPolicy
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_chronological_receipts import ArchiveProof, verify_archives
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import start_p

START, END, BALANCE = 3, 20, 13
CHOICES = ((), (0,), (1,), (2,), *permutations(range(3), 2))
COST = np.asarray([len(choice) for choice in CHOICES])
QUAL_WEIGHTS = (3., 7., 12.)
METRICS = ("first","qualified")
CASES = tuple((learned, q) for learned in (True, False) for q in QUAL_WEIGHTS)


def predictors(p, forms, keys, memory, written, seen, phase, historical):
    matrix = features(p, forms, keys, memory, seen, phase, 0, (0,1,2))
    local = []
    for i, key in enumerate(keys):
        related = [period for period, ports in historical if key in ports]
        count = len(related)
        distance = phase-related[-1] if related else 8
        local.append((count/7.,distance/8.,(phase-written.get(key,0))/20.))
    return np.column_stack((matrix, local))


def features_by_choice(local):
    return (local, np.stack([np.r_[local[a], local[b,1:]] for a,b in CHOICES[4:]]))


def analyze(request):
    seed, logged = request
    scenes = fixture_forms(seed, DEV)
    archive, _, _ = verify_archives(scenes, logged, True)
    agent = ArchiveProof(archive, True)
    last = None
    memory, written, seen = {}, {}, Counter()
    rows = []
    for phase, (scene, record) in enumerate(zip(scenes, logged["cycles"], strict=True)):
        keys = scene["slots"]
        seen.update(keys)
        opening = start_p(keys, memory)
        if last is not None:
            opening, _ = agent(*last, keys, opening, memory, phase)
        factual, posterior = play(seed,phase,scene,memory,record,False,beliefs=opening,
                                  return_beliefs=True,forms=DEV)
        assert all(factual[k] == record["counts"].get(k,0) for k in ("first","qualified","old"))
        if phase >= START:
            local = predictors(opening,DEV,keys,memory,written,seen,phase,
                               [(entry[0],entry[1]) for entry in archive[phase]])
            checks=[]
            for roles in CHOICES:
                schedule=(0,7)[:len(roles)]
                replay=play(seed,phase,scene,memory,record,False,tape(scene,schedule,roles),
                            beliefs=opening,forms=DEV)
                checks.append([replay[k] for k in METRICS])
            rows.append({"phase":phase,"features":local.tolist(),"scores":checks})
        memory = {key: tuple(atom) for key,atom,_ in record["stored"]}
        written = {key: at for key,_,at in record["stored"]}
        last = keys, posterior
    return {"seed":seed,"rows":rows}


def fit(table):
    blocks = [[],[]]
    goals = [[],[]]
    for history in table:
        for row in history["rows"]:
            x = features_by_choice(np.asarray(row["features"]))
            y = np.asarray(row["scores"])
            for k, learned in enumerate(x):
                blocks[k].append(learned)
                scores = y[1:4] if k == 0 else y[4:]
                goals[k].append(scores - y[0])
    coefficients = []
    for block, goal in zip(blocks, goals, strict=True):
        x, y = np.vstack(block), np.vstack(goal)
        regular = np.diag(np.r_[0., np.full(x.shape[1]-1,10.)])
        coefficients.append(np.linalg.solve(x.T @ x + regular, x.T @ y))
    return coefficients


def values(local, learned, parameters, q):
    if learned:
        single, pair = features_by_choice(local)
        change = np.vstack((np.zeros((1,2)),single @ parameters[0],pair @ parameters[1]))
        return change[:,0] + q*change[:,1]
    value = local[:,4] + q*local[:,5]
    pair = [local[left,4] + .60*local[right,4] +
            q*min(1-local[left,7],local[left,5]+.75*local[right,5]) for left,right in CHOICES[4:]]
    return np.r_[0.,value,pair]


def continuations(table, learned, parameters, q):
    counts = len(table)
    evolution = np.full((END+1,BALANCE+1), -1e6)
    evolution[END,0] = 0.
    for phase in range(END-1,START-1,-1):
        candidates = np.asarray([values(np.asarray(h["rows"][phase-START]["features"]),learned,parameters,q) for h in table])
        assert len(candidates) == counts
        for budget in range(min(BALANCE,2*(END-phase))+1):
            legal = COST <= budget
            evolution[phase,budget] = (candidates[:,legal] + evolution[phase+1,budget-COST[legal]]).max(axis=1).mean()
    return evolution


class ReserveValue(ChronologicalReceiptPolicy):
    def __init__(self, core, learned, q, parameters, schedule):
        super().__init__(core, True, True)
        self.use_learned = learned
        self.q = q
        self.parameters = parameters
        self.schedule = schedule
        self.plan=()
        self.decisions=[]

    def select(self, tick):
        core = self.controller
        if core.cycle < START:
            return core.select(tick)
        if tick == 0:
            remaining=core.quota-core.spent
            local=predictors(core.p,core.forms,core.active,core.stored,core.written,core.exposure,core.cycle,
                             [(row[0],row[1:4]) for row in self.archive.phases])
            payoff=values(local,self.use_learned,self.parameters,self.q)
            admissible=(COST <= remaining) & (remaining-COST <= 2*(END-core.cycle-1))
            indices=np.flatnonzero(admissible)
            rich=payoff[indices]+self.schedule[core.cycle+1,remaining-COST[indices]]
            self.plan=CHOICES[indices[int(np.argmax(np.round(rich,9)))]]
            self.decisions.append([core.cycle,remaining,list(self.plan)])
            if self.plan:
                return self.plan[0], "reserve-first"
        if tick == 7 and len(self.plan) == 2:
            return self.plan[1], "reserve-second"
        return None,"reserve-pass"


def method(recipe, forms, sources, learned, q, fitted):
    core=controllers(recipe,forms,sources,learned)
    if q is None:
        return ChronologicalReceiptPolicy(core,True,True)
    return ReserveValue(core,learned,q,*fitted)


def test(item):
    seed, sources, recipe, fitted = item
    scenes=fixture_forms(seed,DEV)
    records={}
    for learned,q in ((True,None),(False,None),*CASES):
        tag=f"{'learned' if learned else 'rule'}:{q if q is not None else 'frozen'}"
        agent=method(recipe,DEV,sources,learned,q,fitted.get(tag))
        c=agent.controller
        result=run_history(seed,DEV,c.method,c.fee,c.carry,c.quota,scenes,agent)
        assert result["scores"]["paid"]==32 and result["scores"]["primitives"]==64
        result["budget_plan"]=getattr(agent,"decisions",[])
        records[tag]=result
    return records


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("seeds","inputs","window","transfer","fit","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    window, transfer=map(read,(a.window,a.transfer))
    assert transfer["previous_sha"] == digest(a.window)
    sources={k:read(a.inputs/f"{k}.json") for k in INPUTS}
    hashes={k:digest(a.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    assert hashes==window["input_shas"]==transfer["input_shas"]
    seeds=list(map(int,a.seeds.read_text().split()))
    assert len(set(seeds))==len(seeds)==16 and set(seeds).isdisjoint(
        s for item in (*sources.values(),window,transfer) for s in item["seeds"])
    assert not set(window["seeds"]).intersection(transfer["seeds"])
    recipe=read(a.inputs/"paced.json") | {
        "gate":sources["prior"]["chosen"]["gate"],"coefficients":sources["teacher"]["coefficients"],
        "opening_reuse":sources["teacher"]["opening_reuse"],
    }
    library(DEV)
    paired=[(s,row["learned:frozen"]) for domain in (window,transfer)
            for s,row in zip(domain["seeds"],domain["runs"],strict=True)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        table=list(pool.map(analyze,paired))
    params=fit(table)
    fitted={}
    for mode,q in CASES:
        tag=f"{'learned' if mode else 'rule'}:{q}"
        fitted[tag]=(params,continuations(table,mode,params,q))
    save_json(a.fit,{"source_sha":[digest(a.window),digest(a.transfer)],"input_shas":hashes,
                     "trained_seeds":[row["seed"] for row in table],"table":table,
                     "coefficients":[x.tolist() for x in params],
                     "continuation":{k:v[1].tolist() for k,v in fitted.items()}})
    totals={}
    paths=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for seed,rows in zip(seeds,pool.map(test,[(s,sources,recipe,fitted) for s in seeds]),strict=True):
            paths.append(rows)
            for name,result in rows.items():
                count=totals.setdefault(name,Counter())
                count.update(result["scores"])
                count["attained"]+=result["scores"]["qualified"]>=18
            print(seed,{k:(v["scores"]["first"],v["scores"]["qualified"]) for k,v in rows.items()},flush=True)
    baseline=totals["learned:frozen"]
    strong=max(v["first"] for k,v in totals.items() if k.startswith("rule:"))
    eligible=[(v["first"],v["qualified"],k) for k,v in totals.items() if k.startswith("learned:")
              and v["first"]>=baseline["first"]+35 and v["qualified"]>=baseline["qualified"] and v["first"]>strong]
    selected=max(eligible)[-1] if eligible else None
    save_json(a.output,{"input_shas":hashes,"fit_sha":digest(a.fit),"seeds":seeds,"seed_sha":digest(a.seeds),
                        "totals":totals,"selected":selected,"runs":paths})
    print({k:(v["first"],v["qualified"],v["attained"]) for k,v in totals.items()},selected,flush=True)

if __name__ == "__main__":
    main()
