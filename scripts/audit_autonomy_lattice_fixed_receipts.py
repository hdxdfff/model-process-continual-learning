"""Apply alternative post-certificate fits to the exact receipts in the physical archive."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, example
from scripts.autonomy_composed_refresh_schedule import MASS
from scripts.autonomy_conditional_lattice import ROUTES, alternatives
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_physical_reserved_write import ARMS, Driver, inputs
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_physical_late_receipts import Trace
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import posterior_for


REFITS = (CLOCK[1],17)
MODES = ("actual","uncompressed",*ROUTES)
BOOTSTRAP = 345917820


class Shadow(Driver):
    def __init__(self,*args,library):
        super().__init__(*args)
        self.lattice_library=library
        self.models={}
        self.observations=[]
        self.work=[]

    def start(self,era,card):
        self.models.clear()
        super().start(era,card)

    def step(self,clock):
        self.clock=clock
        bit=self.pending.get(clock)
        if bit is not None and self.models and clock//PERIOD==self.epoch:
            item,answer=self.learner.pending[clock-DELAY]
            if item is not None and item[0]==self.epoch:
                earlier=self.world["tasks"][clock-DELAY]
                error=float(self.learner.rates@self.learner.prior)
                self.models={key:(p,posterior_for(earlier,p,answer,bit,m,error,1.)[0])
                             for key,(p,m) in self.models.items()}
        super().step(clock)

    def train(self,clock,evidence,points,**fields):
        super().train(clock,evidence,points,**fields)
        if clock % PERIOD in REFITS:
            fits,bill=alternatives(self.learner,clock,self.lattice_library)
            actual=np.asarray(self.coefficients[self.active])
            self.models={key:(fits.get(key,actual),MASS.copy()) for key in ROUTES}
            self.work.append([clock,sum(not e for _,_,e in self.learner.samples),bill])

    def prediction(self,card,closed=False):
        answer,route=super().prediction(card,closed)
        if card["date"]==self.epoch and self.clock%PERIOD>=CLOCK[1]:
            assert self.models and route=="parameters"
            item=example(card)
            numeric=self.learner.predict(item)
            compared=[int(score_set(*self.models[key],item[3],item[-1],item[4])) for key in ROUTES]
            self.observations.append((self.clock,[answer,numeric,*compared]))
        return answer,route


def measure(root,cfg,draw,capture,seed,library):
    fixture=binding(draw,seed)
    groups={}
    for arm in ARMS:
        prior=None
        cells,bills=[],[]
        for half in (0,1):
            f=root/f"run-{seed}-{arm}-{half}.json.gz"
            assert sha(f)==capture["records"][f.name]
            original=load_gzip(f)
            trace=Trace(original)
            agent=Shadow(seed,arm,*fixture,cfg,trace,library=library)
            if prior is None:
                assert agent.call("reset") is True
            else:
                agent.restore(prior["state"])
                assert agent.call("restore",name=f"{seed}-{arm}-{MID}")==agent.slots
                assert agent.call("audit")==prior["audit"]
            for t in range(half*MID,(half+1)*MID):
                agent.step(t)
            assert agent.rows==original["rows"] and agent.events==original["events"]
            assert agent.actions==original["actions"] and agent.allocations==original["allocations"]
            assert agent.checkpoint()==original["state"] and agent.call("audit")==original["audit"]
            assert agent.call("save",name=f"{seed}-{arm}-{(half+1)*MID}")==original["weights"]
            trace.complete()
            for t,answers in agent.observations:
                graded=original["rows"][t-half*MID]
                assert answers[:2]==[graded[1],graded[8]] and graded[0]==t
                cells.append([t,graded[2],answers])
            bills.extend(agent.work)
            prior=original
        groups[arm]={"rows":cells,"work":bills}
    print("Fixed GPU evidence receipts verified",seed,flush=True)
    return {"seed":seed,"error_count":len(fixture[-1]),"cohort":"conditional-lattice-shadow","arms":groups}


def report(root,draw,data,out):
    assert [r["seed"] for r in data]==draw["seeds"]
    sampled=samples_by_history(data,BOOTSTRAP)
    groups={}
    for arm in ARMS:
        rows=[v["arms"][arm]["rows"] for v in data]
        count=np.asarray([len(r) for r in rows])
        scores=np.asarray([[sum(pred[i]==label for _,label,pred in r) for i in range(len(MODES))] for r in rows])
        work=np.asarray([line[2] for h in data for line in h["arms"][arm]["work"]])
        common=[[pred for _,label,pred in r if pred[0]!=label and pred[1]!=label] for r in rows]
        made_good={key:sum(pred[i]==label and pred[0]!=label and pred[1]!=label
                           for r in rows for _,label,pred in r) for i,key in enumerate(MODES)}
        measures={}
        for i,key in enumerate(MODES):
            gap=scores[:,i]-scores[:,0]
            measures[key]={"first":[int(scores[:,i].sum()),int(count.sum())],
                           "effect":ci(100.*gap[sampled].sum(axis=1)/count[sampled].sum(axis=1),
                                       100.*gap.sum()/count.sum())}
        groups[arm]={"conditions":measures,"both_wrong":sum(map(len,common)),
                     "fixed_errors":made_good,"refits":len(work),"no_integer_start":int((work[:,0]==0).sum()),
                     "work":work.sum(axis=0).tolist()}
    value={"parent":sha(root/"input.json"),"audit":sha(root/"audit.json"),"groups":groups,"histories":data}
    durable(out,value)
    print(groups,flush=True)


def run(root,library,out,jobs,recorded):
    cfg,draw=inputs(root)
    assert read(root/"audit.json")["input"]==sha(root/"input.json")
    if recorded is None:
        capture=read(root/"capture.json")
        n=len(draw["seeds"])
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            data=list(pool.map(measure,[root]*n,[cfg]*n,[draw]*n,[capture]*n,draw["seeds"],[library]*n))
    else:
        frozen=read(recorded)
        assert frozen["parent"]==sha(root/"input.json") and frozen["audit"]==sha(root/"audit.json")
        data=frozen["histories"]
    report(root,draw,data,out)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--library",type=Path)
    p.add_argument("--jobs",type=int,default=6)
    p.add_argument("--recorded",type=Path)
    a=p.parse_args()
    run(a.root,a.library,a.out,a.jobs,a.recorded)
