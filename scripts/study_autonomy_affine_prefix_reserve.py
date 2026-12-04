"""Keep the fitted reservation schedule while spending actual receipt credits."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts.fit_autonomy_affine_prefix_codec import change
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import DEV
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.study_autonomy_affine_prefix_budget import (
    PayperReceipt, affordable_code, marginal, play,
)
from scripts.study_autonomy_affine_proof_with_side_receipt import controls
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_receipt_reserve import predictors, values
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_prefix_budget import reductions
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

PRIMARY = "reflow-26"
BASELINE = "reserve-32"
ARMS = {
    BASELINE: (32,16,"fixed",False,False),
    "reserve-26": (26,13,"fixed",False,False),
    "prefix-plan-32": (32,16,"short",False,False),
    "prefix-plan-26": (26,16,"short",False,False),
    "coded-plan-26": (26,16,"short",True,False),
    PRIMARY: (26,16,"short",True,True),
    "reflow-25": (25,16,"short",True,True),
    "anchor-plan-26": (26,16,"anchor",False,False),
}


class Reflow(PayperReceipt):
    def __init__(self, seed, core, params, rates, config, codec):
        limit, appointments, style, calibrated, reflow = config
        super().__init__(seed,core,params,rates,("reserve",limit,style))
        self.plan_count = appointments
        self.controller.quota = appointments
        self.codec = codec if calibrated else None
        self.reflow = reflow

    def quote(self, role):
        remain = self.limit - self.receipts
        mass = marginal(self.p,role)
        identity = self.active[role]
        if self.codec is not None and identity in self.stored and remain >= 2:
            latest = self.stored[identity],self.written[identity]
        else:
            latest = None
        p = change(mass,latest,self.cycle,self.codec) if self.codec is not None and remain >= 2 else mass
        book, shape = affordable_code(p,remain,self.style)
        # Price the plan against the causal posterior, not the encoding transform.
        cost = sum(len(path)*mass[i] for i,path in enumerate(book))
        return book,shape,cost

    def select_receipt(self, tick):
        role, reason, initial = super().select_receipt(tick)
        if role is None or self.cycle < 3 or self.style == "fixed":
            return role,reason,initial
        if not self.reflow:
            return role,reason,self.quote(role)[:2]
        core = self.controller
        local = predictors(self.p,DEV,self.active,self.stored,self.written,self.exposure,self.cycle,
                           [(row[0],row[1:4]) for row in self.archive.phases])
        payoff = values(local,True,self.parameters,12.)[1:4]
        excluded = set(self.certified)
        if tick == 0 and len(self.plan)==2:
            excluded.add(self.plan[1])
        eligible = [key for key in range(3) if key not in excluded
                    and (key==role or payoff[key]>=max(0.,.55*payoff[role]))]
        quotes = {key:self.quote(key) for key in eligible}
        budget_path = 6+(self.limit-6)*(self.cycle-3+tick/25)/17
        unit_price = 2.+.15*max(0.,self.receipts-budget_path)
        best = max(eligible,key=lambda key:(round(payoff[key]-unit_price*quotes[key][2],9),key==role))
        return best,reason if best==role else "receipt-reassigned",quotes[best][:2]


def work(job, codec):
    seed, source, _, params, tuning = job
    scenes, outcomes, recipe = controls(job)
    for tag, rule in ARMS.items():
        actor = Reflow(seed,controllers(recipe,DEV,source,True),params,tuning,rule,codec)
        outcomes[tag] = play(seed,scenes,actor)
    return outcomes


def target(trace):
    if "cap" in trace:
        return trace["attainment"]
    paid = ordinary = qualifying = 0
    for phase, cycle in enumerate(trace["cycles"]):
        counter = cycle["counts"]
        paid += counter["certificates"] * 2
        ordinary += counter.get("released",0)
        qualifying += counter.get("qualified",0)
        if qualifying == 18:
            return [phase,paid,ordinary]
    return None


def summaries(runs):
    totals = {}
    paths = []
    for arms in runs:
        row = {}
        for name,trace in arms.items():
            score = trace["scores"]
            totals.setdefault(name,{})
            for key,value in score.items():
                totals[name][key] = totals[name].get(key,0)+value
            totals[name]["attained"] = totals[name].get("attained",0)+int(score["qualified"]>=18)
            row[name] = {"total":score,"target":target(trace)}
        paths.append(row)
    arms = tuple(k for k,info in ARMS.items() if k!=PRIMARY and info[0]==26)
    spread = paired(paths,PRIMARY,arms,"first",.2)
    cost = {tag: reductions(paths,tag,BASELINE) for tag in ARMS if tag!=BASELINE}
    envelope = reductions(paths,PRIMARY,(BASELINE,"graph","scalar-durable","relation-durable"))
    return totals,spread,cost,envelope


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("seeds","exclusions","inputs","fit","frozen","calibration","codec","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    seeds,old = (list(map(int,f.read_text().split())) for f in (a.seeds,a.exclusions))
    assert len(seeds)==len(set(seeds))==24 and set(seeds).isdisjoint(old)
    fit, freeze, cal, coder = map(read,(a.fit,a.frozen,a.calibration,a.codec))
    assert freeze["fit_sha"] == digest(a.fit) and cal["frozen_sha"]==digest(a.frozen)
    assert set(seeds).isdisjoint(fit["trained_seeds"]+cal["seeds"]+coder["seeds"])
    data = {key:read(a.inputs/f"{key}.json") for key in INPUTS}
    evidence = {key:digest(a.inputs/f"{key}.json") for key in (*INPUTS,"paced")}
    assert evidence==fit["input_shas"]==cal["input_shas"]
    assert set(seeds).isdisjoint(s for run in data.values() for s in run["seeds"])
    recipe = read(a.inputs/"paced.json") | {"gate":data["prior"]["chosen"]["gate"],
              "coefficients": data["teacher"]["coefficients"],"opening_reuse":data["teacher"]["opening_reuse"]}
    params = ([np.asarray(v) for v in fit["coefficients"]],np.asarray(fit["continuation"]["learned:12.0"]))
    library(DEV)
    jobs = [(s,data,recipe,params,cal["forecasts"]["calibrated-split"]) for s in seeds]
    runs = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for seed,row in zip(seeds,pool.map(partial(work,codec=coder["chosen"]),jobs),strict=True):
            runs.append(row)
            print(seed,{name:(log["scores"]["first"],log["scores"]["paid"]) for name,log in row.items()},flush=True)
    totals,contrast,cost,envelope = summaries(runs)
    save_json(a.output,{"seeds":seeds,"runs":runs,"totals":totals,"contrast":contrast,
                        "cost":cost,"envelope":envelope,"codec":digest(a.codec),"basis":evidence,
                        "calibration":digest(a.calibration)})
    print({k:tuple(v.get(key,0) for key in ("first","qualified","attained","paid","short","long","completed","receipt-reassigned"))
           for k,v in totals.items()},flush=True)
    print(contrast,cost,envelope,flush=True)


if __name__ == "__main__":
    main()
