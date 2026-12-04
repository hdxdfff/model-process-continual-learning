"""Run a matched intervention on the first proof, its answer and receipt-driven write."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_conditioned_protocol_projection import project
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import CALIBRATED, TARGETED, proof_pick, proof_values
from scripts.autonomy_first_proof_probe import (
    PROOF_GRID, REPLY_GRID, REFRESH_GRID, WRITE_SHARE, best_reply, forecast, proof_choice, refresh_head, tree_inputs, updated,
)
from scripts.autonomy_hard_count_direction import HORIZON
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_coupled_factor_bank import (
    FILES as ANCESTORS, JOINT as PREVIOUS_WRITE, SMOOTHER, arguments as older_arguments,
    binding, inputs as older_inputs, trace as older_trace,
)
from scripts.run_autonomy_early_contest import CONTROLS, TAPES, Driver as Reference, fork
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_prepulse_direction import MID
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME="first-proof-and-released-probe-v1"
PRIMARY="proof-probe-learned"
FULL="proof-probe-fixed"
PROOF="proof-probe-buy-only"
REPLY="proof-probe-reply-only"
WRITE="proof-probe-write-only"
SHADOW="proof-probe-development"
NEW=(PRIMARY,FULL,PROOF,REPLY,WRITE)
PROGRAM=(*NEW,TARGETED,PREVIOUS_WRITE,SMOOTHER,CALIBRATED,"conditional-margin","line-vote","calibrated-confidence",*CONTROLS)
RANGES={"development":(4_081_000_000,4_082_000_000),"program":(4_082_000_000,4_083_000_000)}
COUNT={"development":12,"program":24}
FIRST=CLOCK[0]
REFRESH=FIRST+DELAY
ANCHORS=SHIFTS
BOOTSTRAP=742201054
FIELDS=("probe_plans","probe_replies","probe_refreshes")
FILES=("docs/autonomy-first-proof-probe.md","scripts/autonomy_first_proof_probe.py",
       "scripts/run_autonomy_first_proof_probe.py","scripts/verify_autonomy_first_proof_probe.py",*ANCESTORS)


class Driver(Reference):
    def __init__(self,seed,arm,world,truth,faults,cfg,invoke=None):
        super().__init__(seed,TARGETED,world,truth,faults,cfg,invoke)
        self.probe_arm=arm
        self.probe_plans,self.probe_replies,self.probe_refreshes=[],[],[]
        self.preproof=None
        self.probe_actual=None
        self.probe_forced=None
        self.received_probe=[]
        self.probe_write=None
        self.work_peak=0

    def thresholds(self):
        if self.probe_arm==PRIMARY:
            return self.recipe["probe_fit"]["policy"]
        if self.probe_arm==SHADOW:
            return (None,None,None)
        return (.02 if self.probe_arm in (FULL,PROOF) else None,
                .015 if self.probe_arm in (FULL,REPLY) else None,
                5. if self.probe_arm in (FULL,WRITE) else None)

    def buy(self,t):
        if t%PERIOD!=FIRST or self.epoch not in ANCHORS:
            return super().buy(t)
        actor=self.learner
        offer=[example(q) for q in self.world["offer"][str(t)]]
        card=example(self.world["tasks"][t])
        outstanding=[(item,reply) for old,(item,reply) in sorted(actor.pending.items())
                     if item is not None and item[0]==self.epoch and old+DELAY>t]
        assert len(outstanding)==2 and self.preproof is None
        theta,prob=actor.points.copy(),actor.weights().copy()
        error=float(actor.rates@actor.prior)
        rate=round(error,12)
        base=int(first_passage(actor,offer,t)[1:,-2].argmin())
        raw,_=proof_values(theta,prob,offer,card,outstanding,error)
        reference=proof_pick(raw,base)
        inputs=tree_inputs(theta,prob,offer,card,outstanding,rate)
        values=forecast(inputs)
        cut,reply_cut,_=self.thresholds()
        chosen,margin=proof_choice(values,reference,cut,reply_cut is not None)
        if self.probe_forced is not None:
            assert self.probe_forced[0]==t
            chosen=self.probe_forced[1]
        if chosen!=reference:
            self.forced_ticket=t,chosen
        self.received_probe=[]
        self.work_peak=max(self.work_peak,theta.nbytes+prob.nbytes)
        paid,verdict=super().buy(t)
        assert paid==chosen
        self.preproof=theta,prob,rate,offer[paid],verdict
        self.probe_actual=t,values["values"][paid][verdict]
        self.probe_plans.append({"clock":t,"reference":reference,"paid":paid,"award":verdict,
                                 "prior":[theta.tolist(),prob.tolist()],"design":inputs,"values":values,
                                 "margin":margin,"board":"public, independent"})
        return paid,verdict

    def prediction(self,card,closed=False):
        current,route=super().prediction(card,closed)
        if closed or self.probe_actual is None or self.probe_actual[0]!=self.clock or card["date"]!=self.epoch:
            return current,route
        t,vectors=self.probe_actual
        cutoff=self.thresholds()[1] if self.probe_forced is None else self.probe_forced[2]
        proposed,delta=best_reply(vectors,current,0.)
        elected,margin=best_reply(vectors,current,cutoff)
        assert delta==margin and elected in example(card)[4]
        self.probe_replies.append({"clock":t,"base":current,"proposal":proposed,"answer":elected,"margin":margin})
        if elected!=current:
            self.opinions[-1]["submitted"]=elected
            return elected,"mixed-active"
        return elected,route

    def update_receipt(self,clock,item,answer,bit):
        super().update_receipt(clock,item,answer,bit)
        if self.preproof is not None and DELAY<=clock%PERIOD<=REFRESH:
            self.received_probe.append((item,answer,bit))

    def train(self,t,evidence,points,**detail):
        if t%PERIOD!=REFRESH or self.preproof is None:
            return super().train(t,evidence,points,**detail)
        theta,prior,rate,paid,verdict=self.preproof
        assert len(self.received_probe)==3
        law,params=updated(theta,prior,(paid,verdict),self.received_probe,rate)
        cut=self.thresholds()[2] if self.probe_forced is None else self.probe_forced[3]
        adopted=cut is not None and law is not None and params[1]>=cut
        self.probe_write=(theta,law if adopted else None,None)
        try:
            result=super().train(t,evidence,points,**detail)
            _,_,record=self.probe_write
            assert record is not None
            old,head=record
            if adopted:
                values,mass=head
                self.active_mass=np.asarray(mass)
                last=self.events[-1]
                assert last["clock"]==t and self.coefficients[self.active]==values
                last["support_sha"]=last["prediction_sha"]=stamp(values)
                last["support"]=values
                last["start_mass"]=last["initial_mass"]=mass
            self.probe_refreshes.append({"clock":t,"stats":params,"used":bool(adopted),"base":old,"head":head,
                                         "bits":[bit for _,_,bit in self.received_probe],
                                         "submissions":[a for _,a,_ in self.received_probe]})
            return result
        finally:
            self.probe_write=None

    def call(self,op,**packet):
        if op!="fit" or self.probe_write is None:
            return super().call(op,**packet)
        theta,law,done=self.probe_write
        assert done is None
        stock=np.asarray(packet["support"])
        mass=packet.get("initial_mass")
        if mass is None and self.use_head:
            base,weight,summary=self.early.view(self.learner)
            projected,_,_=project(self.learner,base,weight,summary)
            expected,mass=projected[SCHEDULE[self.clock%PERIOD]]
            assert np.array_equal(expected,stock)
        stock_mass=np.asarray(self.active_mass if mass is None else mass)
        old=[stock.tolist(),stock_mass.tolist()]
        if law is None:
            expected,weights=stock,stock_mass
        else:
            expected,weights=refresh_head(stock,stock_mass,theta,law)
            packet=packet | {"support":expected.tolist(),"initial_mass":weights.tolist()}
        result=super().call(op,**packet)
        assert np.allclose(result["support"],expected,rtol=0.,atol=2e-5)
        self.probe_write=(theta,law,(old,[result["support"],weights.tolist()]))
        return result

    def release(self,clock,panel):
        super().release(clock,panel)
        self.preproof=self.probe_actual=self.probe_forced=None
        self.received_probe=[]

    def checkpoint(self):
        assert self.preproof is self.probe_actual is self.probe_forced is self.probe_write is None
        return super().checkpoint() | {"probe_arm":self.probe_arm,"probe_storage":self.work_peak}

    def restore(self,state):
        assert state["probe_arm"]==self.probe_arm
        self.work_peak=state["probe_storage"]
        super().restore(state)


def child(model):
    other=fork(model)
    other.probe_plans,other.probe_replies,other.probe_refreshes=[],[],[]
    return other


def branch(model,draw,seed,clock,choice,reply):
    t=clock
    finish=(t//PERIOD+1)*PERIOD
    target=child(model)
    target.probe_forced=(t,choice,reply,None)
    for moment in range(t,t+DELAY):
        target.step(moment)
    plan=target.probe_plans[0]
    response=target.probe_replies[0]
    prefix=target.rows.copy()
    era=t//PERIOD
    first=target.world["tasks"][era*PERIOD]
    probe=witness(draw,seed,era,first)
    versions=[]
    for refresh in (None,0.):
        trial=child(target)
        trial.probe_forced=(t,choice,reply,refresh)
        for moment in range(t+DELAY,finish):
            trial.step(moment)
        rows=prefix+trial.rows
        assert len(rows)==finish-t
        key=trial.slots[era]
        head=trial.fake_factors[key],trial.published_mass[key]
        mark=trial.milestones[era]
        score=[sum(q[1]==q[2] for q in rows),
               mark[1] if mark is not None else PERIOD+len(CLOCK),
               assess(probe,*map(np.asarray,head),trial.truth)]
        versions.append({"rows":rows,"mark":mark,"score":score,"head":head,"refresh":trial.probe_refreshes[0]})
    return {"award":plan["award"],"reply":response,"versions":versions,
            "before":stamp([target.probe_plans[0]["prior"],target.probe_plans[0]["design"]])}


def simulate(cfg,draw,seed,arm):
    def create():
        return Driver(seed,arm,*binding(draw,seed),cfg)

    live=create()
    collection=[]
    for t in range(HORIZON):
        if t==MID:
            starting=live
            live,digest=switch_session(starting,create)
        if arm==SHADOW and t%PERIOD==FIRST and t//PERIOD in ANCHORS:
            cases=[[branch(live,draw,seed,t,j,reply) for reply in (None,0.)] for j in range(4)]
            collection.append({"clock":t,"cases":cases})
        live.step(t)
    tapes={name:getattr(starting,name)+getattr(live,name) for name in (*TAPES,*FIELDS)}
    return tapes | {"matched":collection,"mid":digest,"terminal":live.checkpoint(),"milestones":live.milestones,
                    "closed":[live.panel(e,closed=True) for e in range(EPOCHS)]}


def trace(cfg,draw,seed,arm):
    return simulate(cfg,draw,seed,arm) if arm in (*NEW,SHADOW) else older_trace(cfg,draw,seed,arm)


def authority(args):
    option=copy(args)
    option.root=args.coupled_bank
    meta,_,cfg=older_inputs(option)
    result=read(option.root/"program.json")
    pinned=sha(option.root/"input.json")
    assert meta["stage"]=="program" and pinned==result["input"]
    return {"coupled_input":pinned,"coupled_report":sha(option.root/"program.json")},cfg


def registered(stage):
    return {"name":NAME,"stage":stage,"range":list(RANGES[stage]),"count":COUNT[stage],
            "tasks":HORIZON,"periods":EPOCHS,"mid":MID,"bootstrap":BOOTSTRAP,"anchors":list(ANCHORS),
            "grids":[list(PROOF_GRID),list(REPLY_GRID),list(REFRESH_GRID)],"share":WRITE_SHARE,
            "arms":[SHADOW] if stage=="development" else list(PROGRAM),
            "files":{name:sha(Path(name)) for name in FILES}}


def inputs(args):
    root=args.root
    anchor,cfg=authority(args)
    method,draw,identity=(read(root/name) for name in ("method.json","draw.json","input.json"))
    stage=method["stage"]
    for name,value in (registered(stage)|anchor).items():
        assert method[name]==value,name
    needed=["method.json","draw.json"]
    if stage=="program":
        needed.append("fit.json")
        cfg["probe_fit"]=read(root/"fit.json")
    assert identity=={n:sha(root/n) for n in needed}
    keys=draw["seeds"]
    assert len(keys)==len(set(keys))==COUNT[stage] and all(k in range(*RANGES[stage]) for k in keys)
    assert len(draw["nonce"])==48 and draw["errors"]=={str(k):16*(i%3) for i,k in enumerate(keys)}
    return method,draw,cfg


def prepare(args):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    stage,root=args.stage,args.root
    base,_=authority(args)
    method=registered(stage)|base|{"git":check_output(["git","rev-parse","HEAD"],text=True).strip()}
    data=["method.json","draw.json"]
    root.mkdir()
    if stage=="program":
        origin=args.development
        tags={n:sha(origin/f"{n}.json") for n in ("input","capture","fit")}
        assert tags==read(origin/"verified-fit.json")
        method|={"development":tags["input"],"development_capture":tags["capture"]}
        durable(root/"fit.json",read(origin/"fit.json"))
        data.append("fit.json")
    durable(root/"method.json",method)
    keys=draw_history_keys(RANGES[stage],COUNT[stage])
    durable(root/"draw.json",{"seeds":keys,"nonce":token_hex(24),"errors":{str(s):16*(i%3) for i,s in enumerate(keys)}})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{n:sha(root/n) for n in data})
    print("Registered proof-probe",stage,sha(root/"input.json"),flush=True)


def artifact(root,seed):
    return root/f"history-{seed}.json.gz"


def run_history(root,cfg,draw,seed,arms):
    begin=monotonic()
    path=artifact(root,seed)
    assert not path.exists()
    save_gzip(path,{arm:trace(cfg,draw,seed,arm) for arm in arms})
    print("Captured proof-probe",seed,len(arms),round(monotonic()-begin,2),flush=True)
    return {"seed":seed,"file":sha(path)}


def capture(args):
    method,draw,cfg=inputs(args)
    n=len(draw["seeds"])
    assert not (args.root/"capture.json").exists()
    begin=monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        entries=list(pool.map(run_history,[args.root]*n,[cfg]*n,[draw]*n,draw["seeds"],[method["arms"]]*n))
    durable(args.root/"capture.json",{"input":sha(args.root/"input.json"),"histories":entries,
                                      "seconds":round(monotonic()-begin,6)})


def arguments(parser):
    older_arguments(parser)
    parser.add_argument("--coupled-bank",type=Path,required=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("command",choices=("prepare","capture"))
    parser.add_argument("stage",choices=RANGES)
    args=parser.parse_args()
    (prepare if args.command=="prepare" else capture)(args)
