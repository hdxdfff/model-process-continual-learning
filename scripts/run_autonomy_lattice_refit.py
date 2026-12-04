"""Evaluate a legal integer evidence refit in new 500-task development histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from json import loads
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, canonical, stamp
from scripts.autonomy_composed_refresh_schedule import FIXED
from scripts.autonomy_conditional_lattice import BOUND, ROUNDS, ROUTES, alternatives
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_composed_receipt_model import closed
from scripts.run_autonomy_composed_scoped_ordinal import NUMERICAL
from scripts.run_autonomy_composed_weight_refresh import NUMERIC, WeightDriver
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME = "same-legal-evidence-integer-refit-v1"
REFERENCE = "uniform-reference"
PRIMARY = "mixed"
MODES = (REFERENCE,*ROUTES)
CONTROLS = (NUMERIC,*NUMERICAL)
ARMS = (*MODES,*CONTROLS)
COUNT = 24
RANGE = (3_995_000_000,3_996_000_000)
REFITS = (CLOCK[1],FIXED[-1])
SOURCES = ("scripts/autonomy_conditional_lattice.cpp","scripts/autonomy_conditional_lattice.py",
           "scripts/run_autonomy_lattice_refit.py","scripts/audit_autonomy_lattice_fixed_receipts.py",
           "docs/autonomy-conditional-lattice.md","scripts/run_autonomy_composed_weight_refresh.py",
           "scripts/autonomy_composed_finite_prior.py","scripts/autonomy_composed_receipt_model.py",
           "scripts/autonomy_composed_rank.py")


class Lattice:
    def setup_lattice(self,mode,library):
        assert mode in MODES
        self.lattice_mode=mode
        self.lattice_library=library

    def train(self,clock,evidence,points,**fields):
        if clock % PERIOD in REFITS:
            fitted,work=alternatives(self.learner,clock,self.lattice_library)
            points=fitted.get(self.lattice_mode,points)
            fields|={"lattice_work":work,"weak_processed":sum(not e for _,_,e in self.learner.samples),
                     "used_lattice":self.lattice_mode in fitted}
        super().train(clock,evidence,points,**fields)

    def checkpoint(self):
        return super().checkpoint()|{"lattice_mode":self.lattice_mode}

    def restore(self,state):
        assert state["lattice_mode"]==self.lattice_mode
        super().restore(state)


class Driver(Lattice,WeightDriver):
    def __init__(self,seed,mode,world,truth,errors,cfg):
        super().__init__(seed,"quantile-fast",world,truth,errors,cfg)
        self.setup_lattice(mode,cfg["library"])


def prepare(root,parent,library):
    assert not check_output(["git","status","--porcelain","--",*SOURCES])
    cfg={"name":NAME,"git":check_output(["git","rev-parse","HEAD"],text=True).strip(),
         "files":{p:sha(Path(p)) for p in SOURCES},"parent":sha(parent/"input.json"),
         "price":read(parent/"method.json")["price"],"library_sha":sha(library),"arms":list(ARMS),
         "tasks":STEPS,"cycles":EPOCHS,"restart":MID,"count":COUNT,"bound":BOUND,"rounds":ROUNDS,
         "refits":list(REFITS),"bootstrap":234171103}
    root.mkdir()
    durable(root/"method.json",cfg)
    keys=draw_history_keys(RANGE,COUNT)
    durable(root/"draw.json",{"seeds":keys,"nonce":token_hex(24),
                             "errors":{str(k):16*(i%3) for i,k in enumerate(keys)}})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{p:sha(root/p) for p in ("method.json","draw.json")})
    print("Sealed integer evidence fit",sha(root/"input.json"),flush=True)


def inputs(root,library=None):
    seal=read(root/"input.json")
    assert set(seal)=={"method.json","draw.json"} and all(sha(root/p)==h for p,h in seal.items())
    cfg,draw=(read(root/f) for f in ("method.json","draw.json"))
    assert cfg["name"]==NAME and cfg["arms"]==list(ARMS)
    assert (cfg["tasks"],cfg["cycles"],cfg["restart"],cfg["count"])==(STEPS,EPOCHS,MID,COUNT)
    assert cfg["bound"]==BOUND and cfg["rounds"]==ROUNDS and cfg["refits"]==list(REFITS)
    assert all(sha(Path(p))==h for p,h in cfg["files"].items())
    assert len(set(draw["seeds"]))==COUNT and all(RANGE[0]<=k<RANGE[1] for k in draw["seeds"])
    assert set(draw["errors"])==set(map(str,draw["seeds"]))
    assert sorted(draw["errors"].values())==[16*i for i in range(3) for _ in range(COUNT//3)]
    if library is not None:
        assert cfg["library_sha"]==sha(library)
        cfg["library"]=str(library.resolve())
    return cfg,draw


def closed_history(cfg,draw,seed,mode):
    if mode in CONTROLS:
        return closed(cfg,draw,seed,mode)
    fixture=binding(draw,seed)
    old=Driver(seed,mode,*fixture,cfg)
    for t in range(MID):
        old.step(t)
    middle=loads(canonical(old.checkpoint()))
    new=Driver(seed,mode,*fixture,cfg)
    new.restore(middle)
    assert new.checkpoint()==middle
    for t in range(MID,STEPS):
        new.step(t)
    final=[new.panel(e,closed=True) for e in range(EPOCHS)]
    assert final==[new.released[str(e)] for e in range(EPOCHS)]
    return {"rows":old.rows+new.rows,"events":old.events+new.events,"actions":old.actions+new.actions,
            "milestones":new.milestones,"mid":stamp(middle),"terminal":new.checkpoint(),"closed":final}


def save(root,cfg,draw,seed):
    start=monotonic()
    contents={arm:closed_history(cfg,draw,seed,arm) for arm in ARMS}
    p=root/f"run-{seed}.json.gz"
    save_gzip(p,contents)
    print("Closed lattice development world",seed,flush=True)
    return {"seed":seed,"file":sha(p),"seconds":round(monotonic()-start,6)}


def capture(root,library,jobs):
    cfg,draw=inputs(root,library)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows=list(pool.map(save,[root]*COUNT,[cfg]*COUNT,[draw]*COUNT,draw["seeds"]))
    durable(root/"capture.json",{"history":rows,"jobs":jobs})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","capture"))
    p.add_argument("root",type=Path)
    p.add_argument("--library",type=Path,required=True)
    p.add_argument("--parent",type=Path)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    if a.command=="prepare":
        prepare(a.root,a.parent,a.library)
    else:
        capture(a.root,a.library,a.jobs)
