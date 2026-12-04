"""Compare equal-width projected predictors on identical legally reached states."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from json import loads
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import choices, prior_observations, score_set
from scripts.autonomy_composed_prospective_planner import ballot_map
from scripts.autonomy_composed_rank import CLOCK, PERIOD, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import FIXED, MASS, WIDTH, support
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_rank import store
from scripts.run_autonomy_composed_receipt_model import Driver, inputs
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.verify_autonomy_verified_value_replay import read, sha


ARM="numeric-adaptive-noise"
PROJECT_CLOCKS=tuple(sorted((*CLOCK,*FIXED)))
PROBE_COUNT=48


@lru_cache(maxsize=1)
def proxies():
    return (prior_observations(PROBE_COUNT,"compact-predictive-herding-public-v1"),
            prior_observations(PROBE_COUNT,"compact-predictive-herding-diagnostic-v1"))


def coreset(actor):
    """Approximate posterior row-vote probabilities at the same fixed width."""
    fields,_=proxies()
    points=actor.points
    feature=ballot_map(points,fields)
    target=actor.weights()@feature
    residual=np.zeros(len(target))
    chosen=[]
    # Every feature group has exactly one one-hot coordinate. Its norm is
    # constant, so this greedily minimizes squared error of the cumulative vote.
    for k in range(WIDTH):
        index=int(np.round(feature@(target-residual),10).argmax())
        residual+=feature[index]-target
        chosen.append(index)
    return np.round(points[chosen],6)


class ProbeDriver(Driver):
    def __init__(self,*args):
        super().__init__(*args)
        self.witness=[]
        self.clock=-1
        self.book={}
        self.discrepancy=[]

    def step(self, clock):
        self.clock=clock
        super().step(clock)

    def prediction(self,card,closed=False):
        real,route=super().prediction(card,closed)
        if card["date"]!=self.epoch or not self.certificates:
            return real,route
        desired=support(self.learner)
        if self.clock%PERIOD in PROJECT_CLOCKS:
            assert self.clock not in self.book
            optimized=coreset(self.learner)
            self.held=(desired,optimized)
            self.book[self.clock]=self.held
            _,report=proxies()
            expected=self.learner.weights()@ballot_map(self.learner.points,report)
            l1=[round(float(np.abs((MASS@ballot_map(q,report))-expected).sum())/(2*PROBE_COUNT),10)
                for q in self.held]
            self.discrepancy.append(l1)
        q=example(card)
        preds=[int(score_set(p,MASS,q[3],q[-1],q[4])) for p in (desired,*self.held)]
        right=independent_answer(card,self.truth)
        self.witness.append([self.clock,right,real,*preds])
        return real,route


def history(root,cfg,draw,seed):
    reference=load_gzip(root/f"run-{seed}.json.gz")[ARM]
    start=[]
    output=[]
    state=None
    for lo,hi in ((0,MID),(MID,STEPS)):
        model=ProbeDriver(seed,ARM,*binding(draw,seed),cfg)
        if state is not None:
            model.restore(state)
        for clock in range(lo,hi):
            model.step(clock)
        state=loads(canonical(model.checkpoint()))
        assert model.rows==reference["rows"][lo:hi]
        assert model.actions==reference["actions"][lo//PERIOD*2:hi//PERIOD*2]
        output.extend(model.witness)
        start.extend(model.discrepancy)
    assert state==reference["terminal"] and len(start)==80
    return {"seed":seed,"same_state":output,"forecast_discrepancy":start}


def audit(root,output,jobs):
    cfg,draw=inputs(root)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks=[pool.submit(history,root,cfg,draw,seed) for seed in draw["seeds"]]
        histories=[task.result() for task in tasks]
    summary=Counter()
    windows={}
    forecast=[]
    for lane in histories:
        forecast.extend(lane["forecast_discrepancy"])
        for t,truth,*choices in lane["same_state"]:
            assert len(choices)==4
            role="first" if t%PERIOD<CLOCK[1] else "second"
            local=windows.setdefault(role,Counter())
            for bucket in (summary,local):
                bucket["total"]+=1
                bucket.update({name:int(pred==truth) for name,pred in
                               zip(("numeric","fresh24","held24","optimized-held24"),choices,strict=True)})
    result={"parent":sha(root/"input.json"),"arm":ARM,"counts":dict(summary),
            "by_certificate":{k:dict(v) for k,v in windows.items()},
            "expected_total_variation":np.round(np.mean(forecast,axis=0),9).tolist(),
            "cohort":histories}
    store(output,result)
    print(result["counts"],result["by_certificate"],result["expected_total_variation"],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=lambda v:Path(v).resolve())
    p.add_argument("out",type=lambda v:Path(v).resolve())
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    audit(a.root,a.out,a.jobs)
