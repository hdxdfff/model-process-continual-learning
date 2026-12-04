"""Exercise frozen two-stage planning on new full-length closed development flows."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_finite_prior import FiniteLearner
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_prospective_planner import ADAPTIVE, SHORT, prospects, value
from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import FIXED, MASS, support
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL, scope
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, ZERO, answer_with_support, binding, numeric_run
from scripts.run_autonomy_output_factor_bank import OutputDriver
from scripts.train_autonomy_composed_prospective import choose, fit, matrix
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME="composed-two-stage-predictive-development-v1"
ARMS=("project-rule","project-one","project-two","finite-rule","finite-one","finite-two","fitted-two")
CANDIDATE=ARMS[-1]
COUNT=18
RANGE=(3_980_000_000,3_981_000_000)
SOURCE=(
 "scripts/run_autonomy_composed_prospective.py","scripts/train_autonomy_composed_prospective.py",
 "scripts/autonomy_composed_prospective_planner.py","scripts/autonomy_composed_finite_prior.py",
 "scripts/run_autonomy_output_factor_bank.py","scripts/autonomy_composed_rank.py",
 "docs/autonomy-composed-prospective.md",
)


def prepare(root, prior, profile, causal):
    assert not check_output(["git","status","--porcelain","--",*SOURCE],text=True).strip()
    observed=read(profile/"views.json")
    trained=read(profile/"fit.json")
    assert trained==fit(observed,read(causal))
    reference=read(prior/"method.json")
    calibration=list(trained["calibration"].values())
    finite_answer=sum(q["brier"][1] for q in calibration)<sum(q["brier"][0] for q in calibration)
    root.mkdir()
    durable(root/"fit.json",trained)
    cfg={"name":NAME,"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
         "files":{k:sha(Path(k)) for k in SOURCE},"training":sha(profile/"views.json"),"causal":sha(causal),
         "physical_parent":sha(prior/"input.json"),"price":reference["price"],"finite_answer":finite_answer,
         "arms":[*ARMS,*NUMERICAL],"tasks":STEPS,"phases":EPOCHS,"restart":MID,
         "simulated_writes_only":True,"qualifying_panel":TARGET,"bootstrap":1561734223}
    durable(root/"method.json",cfg)
    seeds=draw_history_keys(RANGE,COUNT)
    durable(root/"draw.json",{"seeds":seeds,"errors":{str(s):16*(i%3) for i,s in enumerate(seeds)},"nonce":token_hex(24)})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{k:sha(root/k) for k in ("fit.json","method.json","draw.json")})
    print("Frozen prospective development draw",sha(root/"input.json"),flush=True)


def inputs(root):
    assert all(sha(root/k)==v for k,v in read(root/"input.json").items())
    cfg,draw,profile=(read(root/k) for k in ("method.json","draw.json","fit.json"))
    assert cfg["name"]==NAME and cfg["simulated_writes_only"]
    assert cfg["tasks"]==STEPS and cfg["phases"]==EPOCHS and cfg["restart"]==MID
    assert cfg["arms"]==[*ARMS,*NUMERICAL]
    assert all(sha(Path(k))==v for k,v in cfg["files"].items())
    assert len(set(draw["seeds"]))==COUNT and sorted(draw["errors"].values())==[16*i for i in range(3) for _ in range(COUNT//3)]
    return cfg|{"profile":profile},draw


class ProjectedDriver(OutputDriver):
    """Use the existing closed driver and an explicit numerical compact readout."""

    def __init__(self, seed, mode, world, truth, faults, cfg):
        super().__init__(seed,"output-rule",world,truth,faults,cfg,None)
        self.arm=mode
        self.fake_factors={}
        self.use_finite=mode.startswith("finite-") or mode==CANDIDATE and cfg["finite_answer"]
        if self.use_finite or mode==CANDIDATE:
            self.learner=FiniteLearner(seed,cfg["price"])
        self.planning_usage=np.zeros(2,dtype=int)
        self.forecasts=[]
        self.grading=[]
        for panel in world["panel"]:
            a=[example(card) for card in panel]
            self.grading.append((*(np.stack([q[i] for q in a]) for i in (3,5,4)),
                                 np.asarray([independent_answer(card,truth) for card in panel])))

    def call(self, action, **fields):
        if action=="start":
            assert fields["scope"]==self.active
            return ZERO
        if action=="fit":
            return {"support":fields["support"],"max_error":0.}
        if action=="recall":
            return self.fake_factors[fields["scope"]]
        assert action=="commit"
        pos=fields["slot"]
        slots=self.slots.copy()
        prior=slots[pos]
        if prior is not None:
            del self.fake_factors[prior]
        slots[pos]=self.active
        now=self.coefficients[self.active]
        self.fake_factors[self.active]=now
        return {"evicted":prior,"support":now,"slots":slots}

    def emission(self):
        return self.learner.view()[0] if self.use_finite else self.learner

    def buy(self, clock):
        raw=self.world["offer"][str(clock)]
        legal=[example(c) for c in raw]
        public=self.world["tasks"][clock]
        original=self.learner
        if self.arm==CANDIDATE:
            reference,features,charge=matrix(original,original,legal,public,clock)
            chosen,scores=choose(self.recipe["profile"],clock,reference,features)
            self.planning_usage+=np.asarray(charge[0])+np.asarray(charge[1])
        else:
            reference=int(first_passage(original,legal,clock)[1:,-2].argmin())
            lane=self.emission()
            if self.arm.endswith("-rule"):
                chosen=reference if lane is original else int(first_passage(lane,legal,clock)[1:,-2].argmin())
                scores=None
            else:
                mode=SHORT if self.arm.endswith("-one") else ADAPTIVE
                latent,usage=prospects(lane,legal,public,clock,second=mode==ADAPTIVE)
                scores=value(latent,clock,mode).tolist()
                self.planning_usage+=usage
                chosen=reference if scores[reference]==max(scores) else int(np.argmax(scores))
        self.forecasts.append([clock,reference,chosen,scores])
        verdict=independent_answer(raw[chosen],self.truth)
        self.learner.certify_raw(legal[chosen],verdict)
        self.certificates+=1
        self.cost+=1
        self.train(clock,"certificate",support(self.emission()),paid=chosen,verdict=verdict,card=stamp(raw[chosen]))
        return chosen,verdict

    def refresh(self, clock):
        offset=clock%PERIOD
        if offset in FIXED:
            slot=FIXED.index(offset)
            self.train(clock,"ordinary",support(self.emission()),window=slot)
            self.write_windows.add(slot)

    def prediction(self, card, closed=False):
        assert not closed
        if self.use_finite and self.certificates==0 and card["date"]==self.epoch:
            return self.learner.prediction(example(card)),"numeric"
        return super().prediction(card)

    def panel(self, era, closed=False):
        row,offset,codes,truth=self.grading[era]
        if closed:
            points=self.fake_factors[scope(self.world["panel"][era][0])]
            pred=score_set(np.asarray(points),MASS,row,offset,codes)
        elif self.certificates:
            pred=score_set(np.asarray(self.coefficients[self.active]),MASS,row,offset,codes)
        else:
            view=self.emission()
            pred=score_set(view.points,view.weights(),row,offset,codes)
        return int((pred==truth).sum())

    def checkpoint(self):
        base=super().checkpoint()
        return base|{"simulated_output":self.fake_factors.copy(),"forecast_budget":self.planning_usage.tolist()}

    def restore(self, prior):
        self.fake_factors=prior["simulated_output"].copy()
        self.planning_usage=np.asarray(prior["forecast_budget"],dtype=int)
        super().restore(prior)


def run_program(cfg, draw, seed, arm):
    if arm in NUMERICAL:
        return numeric_run(cfg,draw,seed,arm)
    driver=ProjectedDriver(seed,arm,*binding(draw,seed),cfg)
    front=[]
    events=[]
    forecasts=[]
    checkpoint=None
    for t in range(STEPS):
        driver.step(t)
        if t==MID-1:
            checkpoint=driver.checkpoint()
            front=driver.rows
            events=driver.events
            forecasts=driver.forecasts
            driver=ProjectedDriver(seed,arm,*binding(draw,seed),cfg)
            driver.restore(checkpoint)
            assert driver.checkpoint()==checkpoint
    state=driver.checkpoint()
    assert [driver.panel(era,closed=True) for era in range(EPOCHS)]==list(driver.released.values())
    return {"rows":front+driver.rows,"events":events+driver.events,"decisions":forecasts+driver.forecasts,
            "milestones":driver.milestones,"mid":stamp(checkpoint),"terminal":state}


def history(root, cfg, draw, seed):
    start=monotonic()
    capture={}
    for arm in cfg["arms"]:
        record=run_program(cfg,draw,seed,arm)
        capture[arm]=record
    save_gzip(root/f"run-{seed}.json.gz",capture)
    return {"seed":seed,"seconds":round(monotonic()-start,6),"file":sha(root/f"run-{seed}.json.gz")}


def run(root, jobs):
    cfg,draw=inputs(root)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending=[pool.submit(history,root,cfg,draw,seed) for seed in draw["seeds"]]
        costs=[]
        for f in as_completed(pending):
            cost=f.result()
            costs.append(cost)
            print("Independent 500-query development study",cost,flush=True)
    durable(root/"capture.json",{"jobs":jobs,"history":sorted(costs,key=lambda q:q["seed"])})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","run"))
    p.add_argument("root",type=lambda q:Path(q).resolve())
    for field in ("prior","profile","causal"):
        p.add_argument("--"+field,type=lambda q:Path(q).resolve())
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    if args.command=="prepare":
        prepare(args.root,args.prior,args.profile,args.causal)
    else:
        run(args.root,args.jobs)
