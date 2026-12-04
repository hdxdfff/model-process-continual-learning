"""Closed numerical and projected-factor ablations of exact noisy feedback."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from json import loads
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_receipt_model import CHORD, FIXED, MIXED, ReceiptLearner
from scripts.autonomy_composed_receipt_planning import receipt_passage
from scripts.autonomy_composed_refresh_schedule import support
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_prospective import ProjectedDriver
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL
from scripts.run_autonomy_hidden_rank_bank import FullDriver, MID, STEPS, binding, numeric_run
from scripts.verify_autonomy_verified_value_replay import read, sha


STUDY="exact-noisy-receipt-development-v1"
SOFT="projected-soft"
PLAN="numeric-conditional-plan"
FINAL="projected-conditional-plan"
BASE={
    "numeric-fixed-noise":FIXED, "numeric-adaptive-noise":MIXED, "numeric-conditional":CHORD,
    PLAN:CHORD, FINAL:CHORD,
}
ARMS=(SOFT,*BASE)
COUNT=18
RANGE=(3_981_000_000,3_982_000_000)
SOURCES=(
    "scripts/run_autonomy_composed_receipt_model.py","scripts/autonomy_composed_receipt_model.py",
    "scripts/autonomy_composed_receipt_planning.py","scripts/run_autonomy_composed_prospective.py",
    "scripts/autonomy_composed_feasible.py","scripts/autonomy_composed_rank.py",
    "docs/autonomy-composed-receipt-model.md",
)


def prepare(root, prior):
    assert not check_output(["git","status","--porcelain","--",*SOURCES],text=True).strip()
    root.mkdir()
    cfg={"name":STUDY,"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
         "files":{p:sha(Path(p)) for p in SOURCES},"parent":sha(prior/"input.json"),
         "price":read(prior/"method.json")["price"],"arms":[*ARMS,*NUMERICAL],"tasks":STEPS,
         "phases":EPOCHS,"resume":MID,"bootstrap":1843540117}
    durable(root/"method.json",cfg)
    seeds=draw_history_keys(RANGE,COUNT)
    durable(root/"draw.json",{"seeds":seeds,"errors":{str(s):16*(i%3) for i,s in enumerate(seeds)},"nonce":token_hex(24)})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{p:sha(root/p) for p in ("method.json","draw.json")})
    print("Frozen exact receipt experiment",sha(root/"input.json"),flush=True)


def inputs(root):
    assert all(sha(root/k)==v for k,v in read(root/"input.json").items())
    cfg,draw=(read(root/x) for x in ("method.json","draw.json"))
    assert cfg["name"]==STUDY and cfg["arms"]==[*ARMS,*NUMERICAL]
    assert cfg["tasks"]==STEPS and cfg["phases"]==EPOCHS and cfg["resume"]==MID
    assert len(set(draw["seeds"]))==COUNT and sorted(draw["errors"].values())==[16*i for i in range(3) for _ in range(COUNT//3)]
    assert all(sha(Path(p))==d for p,d in cfg["files"].items())
    return cfg,draw


class Driver(ProjectedDriver):
    def __init__(self,seed,arm,world,truth,faults,cfg):
        super().__init__(seed,arm,world,truth,faults,cfg)
        self.physical=arm in (SOFT,FINAL)
        if arm in BASE:
            self.learner=ReceiptLearner(seed,cfg["price"],BASE[arm])
        self.actions=[]

    def buy(self,clock):
        cards=self.world["offer"][str(clock)]
        menu=[example(x) for x in cards]
        old=int(first_passage(self.learner,menu,clock)[1:,-2].argmin())
        if self.arm in (PLAN,FINAL):
            scores=receipt_passage(self.learner,menu,clock)[:,-1]
            chosen=old if scores[old]==scores.min() else int(scores.argmin())
            numbers=scores.tolist()
        else:
            chosen=old
            numbers=None
        verdict=independent_answer(cards[chosen],self.truth)
        self.learner.certify_raw(menu[chosen],verdict)
        self.certificates+=1
        self.cost+=1
        self.actions.append([clock,old,chosen,numbers])
        if self.physical:
            self.train(clock,"certificate",support(self.learner),paid=chosen,verdict=verdict,card=stamp(cards[chosen]))
        return chosen,verdict

    def prediction(self, card, closed=False):
        if self.physical:
            return super().prediction(card,closed)
        assert not closed
        if card["date"]<0:
            return independent_answer(card,None),"dsl"
        return self.learner.predict(example(card)),"numeric"

    def refresh(self,clock):
        if self.physical:
            super().refresh(clock)

    def release(self,clock,panel):
        if self.physical:
            return super().release(clock,panel)
        return FullDriver.release(self,clock,panel)

    def panel(self,era,closed=False):
        if self.physical:
            return super().panel(era,closed)
        assert not closed
        x,ties,codes,truth=self.grading[era]
        return int((score_set(*self.learner.distribution(era),x,ties,codes)==truth).sum())

    def checkpoint(self):
        if self.physical:
            return super().checkpoint()
        assert self.active is None
        return {"epoch":self.epoch,"agent":self.learner.save(),"pending":list(map(list,sorted(self.pending.items()))),
                "released":self.released.copy(),"cost":self.cost,"milestone":self.milestones.copy()}

    def restore(self,state):
        if self.physical:
            return super().restore(state)
        self.epoch=state["epoch"]
        self.learner.restore(state["agent"])
        self.pending=dict(state["pending"])
        self.released=state["released"].copy()
        self.cost=state["cost"]
        self.milestones=state["milestone"].copy()
        assert self.checkpoint()==state


def closed(cfg,draw,seed,arm):
    if arm in NUMERICAL:
        return numeric_run(cfg,draw,seed,arm)
    driver=Driver(seed,arm,*binding(draw,seed),cfg)
    for clock in range(MID):
        driver.step(clock)
    prefix,old_actions,old_events=driver.rows,driver.actions,driver.events
    frozen=loads(canonical(driver.checkpoint()))
    driver=Driver(seed,arm,*binding(draw,seed),cfg)
    driver.restore(frozen)
    assert driver.checkpoint()==frozen
    for clock in range(MID,STEPS):
        driver.step(clock)
    if driver.physical:
        assert [driver.panel(era,closed=True) for era in range(EPOCHS)]==[driver.released[str(i)] for i in range(EPOCHS)]
    return {"rows":prefix+driver.rows,"milestones":driver.milestones,"actions":old_actions+driver.actions,
            "events":old_events+driver.events,"mid":stamp(frozen),"terminal":driver.checkpoint()}


def work(root,cfg,draw,seed):
    start=monotonic()
    results={arm:closed(cfg,draw,seed,arm) for arm in cfg["arms"]}
    path=root/f"run-{seed}.json.gz"
    save_gzip(path,results)
    return {"seed":seed,"seconds":round(monotonic()-start,6),"file":sha(path)}


def run(root,jobs):
    cfg,draw=inputs(root)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures=[pool.submit(work,root,cfg,draw,s) for s in draw["seeds"]]
        done=[]
        for future in as_completed(futures):
            row=future.result()
            done.append(row)
            print("Exact-noise development complete",row,flush=True)
    durable(root/"capture.json",{"jobs":jobs,"history":sorted(done,key=lambda q:q["seed"])})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","run"))
    p.add_argument("root",type=lambda x:Path(x).resolve())
    p.add_argument("--prior",type=lambda x:Path(x).resolve())
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    if args.command=="prepare":
        prepare(args.root,args.prior)
    else:
        run(args.root,args.jobs)
