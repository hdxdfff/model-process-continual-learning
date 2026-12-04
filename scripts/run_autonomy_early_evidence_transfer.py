"""Run an inherited-shape intervention before the first current-scope proof."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_evidence_transfer import (
    CURRENT, PRIMARY, REFERENCE, TransferState, fit, install, laws, select,
)
from scripts.autonomy_late_conditional_receipts import PUBLIC as LATE, PRIMARY as LATE_LEARNED
from scripts.autonomy_disagreement_calibration import CALIBRATED, RAW
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_late_conditional_receipts import (
    CAP, CONTROLS, MID, STEPS, FILES as ANCESTORS, TAPES as PREVIOUS_TAPES,
    Driver as LateDriver, arguments as late_args, binding, inputs as late_inputs,
    physical_part as late_physical, records, scope, trace as earlier,
)
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.autonomy_composed_refresh_schedule import support
from scripts.run_autonomy_physical_projection_init import device
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "early-evidence-shape-transfer-v1"
COMPARATORS = (LATE, "late-parent", LATE_LEARNED, RAW, CALIBRATED, "causal-disagreement",
               "support-coordinates", "line-vote")
PROGRAM = (*CURRENT, *COMPARATORS, *CONTROLS)
RANGES = {"development": (4_064_000_000,4_065_000_000), "program": (4_065_000_000,4_066_000_000),
          "cuda": (4_066_000_000,4_067_000_000)}
COUNTS = {"development":36, "program":24, "cuda":6}
BOOTSTRAP = 117567921
TAPES = (*PREVIOUS_TAPES,"transfer_open","transfer_proof","transfer_updates")
FILES = (
    "docs/autonomy-early-evidence-transfer.md", "scripts/autonomy_early_evidence_transfer.py",
    "scripts/run_autonomy_early_evidence_transfer.py", "scripts/verify_autonomy_early_evidence_transfer.py", *ANCESTORS,
)


class Driver(LateDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed,LATE,world,truth,faults,cfg,invoke)
        self.transfer_arm=arm
        self.trained_shape=TransferState(seed)
        self.transfer_open,self.transfer_proof,self.transfer_updates=[],[],[]
        self.transfer_active=None
        self.fixed_shape=self.fixed_first=None
        self.fixed_submissions={}

    def start(self, era, card):
        family=scope(card).rsplit(":",1)[0]
        new=all(not k or k.rsplit(":",1)[0]!=family for k in self.slots)
        super().start(era,card)
        actor=self.learner
        rec=self.trained_shape.choose_inputs(actor,example(card),era,new)
        picked,scores=select(self.transfer_arm,rec,self.seed,self.recipe.get("early_fit"))
        if self.fixed_shape is not None:
            assert rec["eligible"] and picked==0
            picked,self.fixed_shape=self.fixed_shape,None
        if picked:
            install(actor,np.asarray(rec["shapes"][picked]))
            self.opening_model=(actor.points.copy(),self.opening_model[1])
        rec|={"selected":picked,"scores":scores,"installed":stamp(actor.chol.tolist())}
        self.transfer_open.append(rec)
        self.transfer_active=rec,actor.prior.copy(),None

    def prediction(self, card, closed=False):
        vote,route=super().prediction(card,closed)
        if not closed and self.clock in self.fixed_submissions:
            chosen=self.fixed_submissions.pop(self.clock)
            assert self.clock%PERIOD<CLOCK[0] and card["date"]==self.epoch
            assert chosen in example(card)[4]
            self.opening_votes[-1]["chosen"]=chosen
            return chosen,"inference" if chosen!=vote else route
        return vote,route

    def buy(self, clock):
        if clock%PERIOD!=CLOCK[0]:
            return super().buy(clock)
        rec,rate,old=self.transfer_active
        assert old is None
        menu=[example(x) for x in self.world["offer"][str(clock)]]
        shapes=np.asarray(rec["shapes"])
        forecast=[laws(shapes,item,self.seed,self.epoch,17275+q) for q,item in enumerate(menu)]
        if self.fixed_first is None:
            picked,verdict=super().buy(clock)
        else:
            picked,self.fixed_first=self.fixed_first,None
            base=int(first_passage(self.learner,menu,clock)[1:,-2].argmin())
            if picked==base:
                action,verdict=super().buy(clock)
                assert action==picked
            else:
                q=self.world["offer"][str(clock)][picked]
                verdict=independent_answer(q,self.truth)
                self.learner.certify_raw(menu[picked],verdict)
                self.certificates+=1
                self.cost+=1
                self.actions.append([clock,base,picked,None])
                self.train(clock,"certificate",support(self.learner),paid=picked,verdict=verdict,card=stamp(q))
        self.transfer_active=rec,rate,[m[verdict] for m in forecast[picked]]
        self.transfer_proof.append({"clock":clock,"purchase":picked,"label":verdict,"law":forecast})
        return picked,verdict

    def release(self, clock, panel):
        rec,rate,verdict=self.transfer_active
        action=self.trained_shape.seal(self.learner,self.epoch,rec["fresh"],verdict,rate)
        if action is not None:
            self.transfer_updates.append({"clock":clock,"rate":rate.tolist(),**action})
        self.transfer_active=None
        super().release(clock,panel)

    def checkpoint(self):
        assert self.transfer_active is self.fixed_shape is self.fixed_first is None and not self.fixed_submissions
        return super().checkpoint() | {"transfer_arm":self.transfer_arm,"transfer":self.trained_shape.stamp()}

    def restore(self, state):
        assert state["transfer_arm"]==self.transfer_arm
        self.trained_shape.restore(state["transfer"])
        super().restore(state)


def make(cfg, draw, seed, arm, call=None):
    return Driver(seed,arm,*binding(draw,seed),cfg,call)


def fork(actor):
    keep=(actor.world,actor.truth,actor.faults,actor.recipe,actor.grading)
    memo={id(o):o for o in keep}
    for key in set(TAPES) | {"openings","choices","transport","rpcs"}:
        if hasattr(actor,key):
            tape=getattr(actor,key)
            memo[id(tape)]=[]
    return deepcopy(actor,memo)


def value(rows, mark, head, board, truth):
    signs=[r[1]==r[2] for r in rows]
    return [sum(signs[:2]),sum(signs[2:7]),sum(signs[7:]),
            CAP if mark is None else mark[1],assess(board,*map(np.asarray,head),truth)]


def compare(origin, actor, saved, draw, seed):
    era=actor.epoch
    t=era*PERIOD
    rec=[q for q in actor.transfer_open if q["clock"]==t][-1]
    assert rec["eligible"] and rec["selected"]==0
    card=actor.world["tasks"][t]
    anchor=witness(draw,seed,era,card)
    key=scope(card)
    first=saved[CLOCK[0]][4]
    submitted={q[0]:q[1] for q in saved[:CLOCK[0]]}
    options=[]
    for mode, fix in ((1,False),(2,False),(1,True),(2,True)):
        unit=fork(origin)
        unit.fixed_shape=mode
        if fix:
            unit.fixed_first=first
            unit.fixed_submissions=submitted.copy()
        for clock in range(t,t+PERIOD):
            unit.step(clock)
        assert unit.fixed_shape is unit.fixed_first is None and not unit.fixed_submissions
        g,=unit.transfer_open
        assert rec|{"selected":mode,"installed":g["installed"]}==g
        mark=unit.milestones[era]
        head=[unit.fake_factors[key],unit.published_mass[key]]
        options.append({"rows":unit.rows,"opening":g,"proof":unit.transfer_proof[0],"mark":mark,"head":head,
                        "value":value(unit.rows,mark,head,anchor,unit.truth)})
    stock=value(saved,actor.milestones[era],[actor.fake_factors[key],actor.published_mass[key]],anchor,actor.truth)
    return {"record":rec,"alternatives":options,"values":[stock,*[q["value"] for q in options]]}


def simulate(cfg, draw, seed, arm, developing=False):
    def creator():
        return make(cfg,draw,seed,arm)
    actor,interventions=creator(),[]
    origin=None
    for t in range(STEPS):
        if t==MID:
            left=actor
            actor,digest=switch_session(actor,creator)
        if developing and t%PERIOD==0:
            origin=fork(actor)
        actor.step(t)
        if developing and t%PERIOD==PERIOD-1 and actor.transfer_open[-1]["eligible"]:
            assert origin is not None
            interventions.append(compare(origin,actor,actor.rows[-PERIOD:],draw,seed))
    tape={k:getattr(left,k)+getattr(actor,k) for k in TAPES}
    return tape | {"mid":digest,"terminal":actor.checkpoint(),"milestones":actor.milestones,
                   "closed":[actor.panel(k,closed=True) for k in range(EPOCHS)],"interventions":interventions}


def reference_config(args):
    method,_,cfg=late_inputs(args.late_study,args)
    result=read(args.late_study / "audit.json")
    tag=sha(args.late_study / "input.json")
    assert method["stage"]=="program" and result["input"]==tag and result["best"]==LATE
    keep=("geometry","geometry_score","base","library","line_library","support_library","previous_support","previous_score")
    return {k:method[k] for k in keep} | {"late_study":tag,"late_score":sha(args.late_study/"audit.json")},cfg


def physical_arms(score):
    candidates=[a for a in PROGRAM if a not in (*CONTROLS,REFERENCE,PRIMARY,LATE)]
    chosen=sorted(candidates,key=lambda a:(-score["arms"][a]["first"][0],PROGRAM.index(a)))[:3]
    return (REFERENCE,PRIMARY,LATE,*chosen)


def specification(stage, device_arms=()):
    arms=(REFERENCE,) if stage=="development" else PROGRAM if stage=="program" else (*device_arms,*CONTROLS)
    return {"name":NAME,"stage":stage,"count":COUNTS[stage],"range":list(RANGES[stage]),"tasks":STEPS,
            "periods":EPOCHS,"mid":MID,"bootstrap":BOOTSTRAP,"arms":list(arms),"physical_arms":list(device_arms),
            "manual_per_task":0}


def gate(held):
    g=read(held/"mechanism.json")
    assert g["cuda_entry"] and g["input"]==sha(held/"input.json")
    return [g["input"],sha(held/"mechanism.json"),sha(held/"audit.json")],physical_arms(read(held/"audit.json"))


def inputs(root,args):
    method,draw=(read(root/k) for k in ("method.json","draw.json"))
    stage=method["stage"]
    names=("method.json","draw.json") if stage=="development" else ("method.json","draw.json","fit.json")
    assert read(root/"input.json")=={k:sha(root/k) for k in names}
    tags,cfg=reference_config(args)
    arms=()
    if stage=="cuda":
        entry,arms=gate(args.held)
        assert method["entry"]==entry
    assert all(method[k]==v for k,v in (specification(stage,arms)|tags).items())
    assert method["files"]=={k:sha(Path(k)) for k in FILES}
    seeds=draw["seeds"]
    assert len(seeds)==len(set(seeds))==COUNTS[stage] and all(s in range(*RANGES[stage]) for s in seeds)
    assert len(draw["nonce"])==48 and draw["errors"]=={str(s):16*(i%3) for i,s in enumerate(seeds)}
    if stage!="development":
        cfg["early_fit"]=read(root/"fit.json")
    return method,draw,cfg


def fit_saved(root,draw):
    histories=[]
    for _,d in records(root,draw,"development"):
        histories.append({"interventions":[{"record":v["record"],"values":v["values"]} for v in d["interventions"]]})
    return fit(histories)


def prepare(args):
    stage,root=args.stage,args.root
    tags,_=reference_config(args)
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    arms,entry=(),{}
    if stage=="cuda":
        designation,arms=gate(args.held)
        entry={"entry":designation}
    method=specification(stage,arms)|tags|entry|{
        "git":check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "files":{k:sha(Path(k)) for k in FILES},
    }
    names=["method.json","draw.json"]
    if stage!="development":
        original,_,_=inputs(args.development,args)
        assert original["stage"]=="development" and original["files"]==method["files"]
        recipe=args.development/"fit.json"
        tag={"input":sha(args.development/"input.json"),"capture":sha(args.development/"capture.json")}
        assert read(args.development/"fit-verified.json")==tag|{"fit":sha(recipe)}
        method|={"development":tag["input"],"training":tag["capture"]}
        names.append("fit.json")
    root.mkdir()
    if stage!="development":
        durable(root/"fit.json",read(recipe))
    durable(root/"method.json",method)
    seeds=draw_history_keys(RANGES[stage],COUNTS[stage])
    durable(root/"draw.json",{"seeds":seeds,"nonce":token_hex(24),"errors":{str(s):16*(i%3) for i,s in enumerate(seeds)}})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{k:sha(root/k) for k in names})
    print("Sealed opening transfer history cohort",stage,sha(root/"input.json"),flush=True)


def trace(cfg,draw,s,arm):
    return simulate(cfg,draw,s,arm) if arm in CURRENT else earlier(cfg,draw,s,arm)


def program(root,cfg,draw,seed,stage):
    begin=monotonic()
    durations={}
    if stage=="development":
        output=simulate(cfg,draw,seed,REFERENCE,True)
    else:
        output={}
        for arm in (PROGRAM if stage=="program" else CONTROLS):
            start=monotonic()
            output[arm]=trace(cfg,draw,seed,arm)
            durations[arm]=round(monotonic()-start,6)
    path=root/f'{"branch" if stage=="development" else "run"}-{seed}.json.gz'
    save_gzip(path,output)
    print("Captured opening transfer",stage,seed,flush=True)
    return {"seed":seed,"file":sha(path),"seconds":round(monotonic()-begin,6),"arms":durations}


def physical_part(cfg,draw,seed,arm,part,call,before=None):
    if arm not in CURRENT:
        return late_physical(cfg,draw,seed,arm,part,call,before)
    actor=make(cfg,draw,seed,arm,call)
    if part:
        actor.restore(before["state"])
        assert actor.checkpoint()==before["state"]
        assert actor.call("restore",name=f"{seed}-{arm}-{MID}")==actor.slots
        assert actor.call("audit")==before["audit"]
    else:
        assert before is None and actor.call("reset") is True
    for t in range(part*MID,(part+1)*MID):
        actor.step(t)
    state,status=physical_state(actor)
    weights=actor.call("save",name=f"{seed}-{arm}-{(part+1)*MID}")
    return {"seed":seed,"arm":arm,"part":part,"state":state,"audit":status,"rpcs":actor.rpcs,"weights":weights}|{
        k:getattr(actor,k) for k in TAPES
    }


def hardware(args,method,draw,cfg):
    root,files,workers=args.root,{},[]
    (root/"weights").mkdir()

    def save(name,content):
        path=root/name
        save_gzip(path,content)
        files[name]=sha(path)

    for part in (0,1):
        with device(args,part,method) as (worker,call):
            workers.append(worker)
            for seed in draw["seeds"]:
                for arm in method["physical_arms"]:
                    key=f"{seed}-{arm}"
                    first=load_gzip(root/f"{key}-0.json.gz") if part else None
                    save(f"{key}-{part}.json.gz",physical_part(cfg,draw,seed,arm,part,call,first))
                    print("Captured active opening shape",part,seed,arm,flush=True)
    with device(args,2,method) as (worker,call):
        workers.append(worker)
        for seed in draw["seeds"]:
            for arm in method["physical_arms"]:
                key=f"{seed}-{arm}"
                last=load_gzip(root/f"{key}-1.json.gz")
                save(f"{key}-readback.json.gz",readback(call,draw,seed,arm,last))
                if arm==PRIMARY:
                    save(f"{seed}-pressure.json.gz",run_pressure(draw,seed,arm,last,call))
    return files,workers


def capture(args):
    start=monotonic()
    method,draw,cfg=inputs(args.root,args)
    assert method["stage"]==args.stage and not (args.root/"capture.json").exists()
    device_files,workers={},[]
    if args.stage=="cuda":
        assert all(sha(args.source/f)==h for f,h in method["files"].items())
        device_files,workers=hardware(args,method,draw,cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        work=[pool.submit(program,args.root,cfg,draw,s,args.stage) for s in draw["seeds"]]
        histories=[f.result() for f in work]
    durable(args.root/"capture.json",{"input":sha(args.root/"input.json"),"history":histories,
                                         "physical":device_files,"workers":workers,"seconds":round(monotonic()-start,6)})


def arguments(parser):
    late_args(parser)
    parser.add_argument("--late-study",type=Path)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","capture"))
    arguments(p)
    p.add_argument("stage",choices=RANGES)
    for n in ("source","model","launcher"):
        p.add_argument("--"+n,type=Path)
    p.add_argument("--site",action="append",default=[])
    args=p.parse_args()
    (prepare if args.command=="prepare" else capture)(args)
