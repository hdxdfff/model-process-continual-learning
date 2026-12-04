"""Match full matrix writes while testing fast lawful reweighting of projected support."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from json import loads
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.audit_autonomy_composed_projection_freshness import coreset
from scripts.autonomy_composed_posterior import choices, score_set
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, canonical, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import MASS, WIDTH
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import Driver as ReceiptDriver, closed as receipt_closed
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL, scope
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.verify_autonomy_verified_value_replay import read, sha


STUDY="same-width-and-fast-feedback-weight-development-v1"
ARMS=("quantile","geometric","quantile-fast","geometric-fast")
PRIMARY=ARMS[-1]
NUMERIC="numeric-adaptive-noise"
COUNT=18
RANGE=(3_982_000_000,3_983_000_000)
FILES=(
 "scripts/run_autonomy_composed_weight_refresh.py","scripts/audit_autonomy_composed_projection_freshness.py",
 "scripts/run_autonomy_composed_receipt_model.py","scripts/autonomy_composed_receipt_model.py",
 "docs/autonomy-composed-weight-refresh.md",
)


def prepare(root,parent):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    root.mkdir()
    cfg={"name":STUDY,"source":check_output(["git","rev-parse","HEAD"],text=True).strip(),
         "files":{k:sha(Path(k)) for k in FILES},"parent":sha(parent/"input.json"),
         "price":read(parent/"method.json")["price"],"arms":[*ARMS,NUMERIC,*NUMERICAL],
         "tasks":STEPS,"phases":EPOCHS,"resume":MID,"width":WIDTH,"bootstrap":1863713289}
    durable(root/"method.json",cfg)
    seeds=draw_history_keys(RANGE,COUNT)
    durable(root/"draw.json",{"seeds":seeds,"errors":{str(s):16*(i%3) for i,s in enumerate(seeds)},"nonce":token_hex(24)})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{k:sha(root/k) for k in ("method.json","draw.json")})
    print("Frozen support and fast weight experiment",sha(root/"input.json"),flush=True)


def inputs(root):
    assert all(sha(root/k)==h for k,h in read(root/"input.json").items())
    cfg,draw=(read(root/k) for k in ("method.json","draw.json"))
    assert cfg["name"]==STUDY and cfg["arms"]==[*ARMS,NUMERIC,*NUMERICAL]
    assert (cfg["tasks"],cfg["phases"],cfg["resume"],cfg["width"])==(STEPS,EPOCHS,MID,WIDTH)
    assert all(sha(Path(k))==h for k,h in cfg["files"].items())
    assert len(set(draw["seeds"]))==COUNT and sorted(draw["errors"].values())==[16*i for i in range(3) for _ in range(COUNT//3)]
    return cfg,draw


class WeightDriver(ReceiptDriver):
    def __init__(self,seed,mode,world,truth,faults,cfg):
        super().__init__(seed,NUMERIC,world,truth,faults,cfg)
        assert mode in ARMS
        self.arm=mode
        self.physical=True
        self.active_mass=MASS.copy()
        self.published_mass={}
        self.weight_updates=0

    def step(self,clock):
        bit=self.pending.get(clock)
        if (self.arm.endswith("-fast") and bit is not None and self.active is not None and
                self.certificates and self.epoch==clock//PERIOD):
            item,answer=self.learner.pending[clock-DELAY]
            if item is not None and item[0]==self.epoch:
                theta=np.asarray(self.coefficients[self.active])
                expected=item[4][choices(theta,item[3],item[-1])]==answer
                err=float(self.learner.rates@self.learner.prior)
                self.active_mass*=np.where(expected==bit,1.-err,err)
                self.active_mass/=self.active_mass.sum()
                self.weight_updates+=1
        super().step(clock)

    def train(self,clock,evidence,points,**fields):
        if self.arm.startswith("geometric"):
            points=coreset(self.learner)
        self.active_mass=MASS.copy()
        super().train(clock,evidence,points,**fields)

    def prediction(self,card,closed=False):
        assert not closed
        if card["date"]<0:
            return independent_answer(card,None),"dsl"
        key=scope(card)
        if key in self.slots:
            support=self.fake_factors[key]
            assert stamp(support)==self.published_hashes[key]
            mass=np.asarray(self.published_mass[key])
        elif key==self.active and self.certificates:
            support=self.coefficients[key]
            mass=self.active_mass
        else:
            return self.learner.predict(example(card)),"numeric"
        item=example(card)
        return int(score_set(np.asarray(support),mass,item[3],item[-1],item[4])),"parameters"

    def panel(self,era,closed=False):
        x,tie,codes,truth=self.grading[era]
        if closed:
            key=scope(self.world["panel"][era][0])
            theta=np.asarray(self.fake_factors[key])
            mass=np.asarray(self.published_mass[key])
        elif self.certificates:
            theta=np.asarray(self.coefficients[self.active])
            mass=self.active_mass
        else:
            theta,mass=self.learner.distribution(era)
        return int((score_set(theta,mass,x,tie,codes)==truth).sum())

    def release(self,clock,panel):
        key=self.active
        super().release(clock,panel)
        self.published_mass[key]=self.active_mass.tolist()
        self.active_mass=MASS.copy()

    def checkpoint(self):
        base=super().checkpoint()
        return base|{"published_mass":self.published_mass.copy(),"weight_updates":self.weight_updates}

    def restore(self,prior):
        self.published_mass=prior["published_mass"].copy()
        self.weight_updates=prior["weight_updates"]
        super().restore(prior)


def evaluate(cfg,draw,seed,arm):
    if arm not in ARMS:
        return receipt_closed(cfg,draw,seed,arm)
    world,truth,faults=binding(draw,seed)
    driver=WeightDriver(seed,arm,world,truth,faults,cfg)
    for i in range(MID):
        driver.step(i)
    first,actions,events=driver.rows,driver.actions,driver.events
    mid=loads(canonical(driver.checkpoint()))
    driver=WeightDriver(seed,arm,world,truth,faults,cfg)
    driver.restore(mid)
    assert driver.checkpoint()==mid
    for i in range(MID,STEPS):
        driver.step(i)
    assert [driver.panel(j,closed=True) for j in range(EPOCHS)]==[driver.released[str(j)] for j in range(EPOCHS)]
    return {"rows":first+driver.rows,"actions":actions+driver.actions,"events":events+driver.events,
            "milestones":driver.milestones,"mid":stamp(mid),"terminal":driver.checkpoint()}


def record(root,cfg,draw,seed):
    start=monotonic()
    block={k:evaluate(cfg,draw,seed,k) for k in cfg["arms"]}
    path=root/f"run-{seed}.json.gz"
    save_gzip(path,block)
    return {"seed":seed,"seconds":round(monotonic()-start,6),"file":sha(path)}


def run(root,jobs):
    cfg,draw=inputs(root)
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        pending=[workers.submit(record,root,cfg,draw,k) for k in draw["seeds"]]
        data=[]
        for done in as_completed(pending):
            result=done.result()
            data.append(result)
            print("Reweighted 500-task development history",result,flush=True)
    durable(root/"capture.json",{"jobs":jobs,"history":sorted(data,key=lambda x:x["seed"])})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","run"))
    p.add_argument("root",type=lambda v:Path(v).resolve())
    p.add_argument("--parent",type=lambda v:Path(v).resolve())
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    if a.command=="prepare":
        prepare(a.root,a.parent)
    else:
        run(a.root,a.jobs)
