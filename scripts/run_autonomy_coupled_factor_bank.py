"""Test product-conditioned candidate search through existing bank write slots."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, EPOCHS, PERIOD, decode, example, stamp
from scripts.autonomy_conditioned_protocol_projection import project
from scripts.autonomy_coupled_factor_bank import GATES, MODE, RATIO, choose, infer, mixture
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import CALIBRATED, TARGETED, probabilities
from scripts.autonomy_hard_count_direction import HORIZON, from_table, hard_posterior, label_law, lawful_groups
from scripts.autonomy_prepulse_direction import ENTRY_BYTES, MIN_HISTORY, coverage, encode, fit, unpack_ledger
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_early_contest import CONTROLS, TAPES, fork
from scripts.run_autonomy_hard_count_direction import (
    FILES as ANCESTORS, FIXED as OLD_FIXED, SMOOTHER, arguments as older_arguments,
    binding, inputs as older_inputs, trace as older_trace,
)
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_prepulse_direction import MID, SHADOW as PREPULSE_SHADOW, Driver as Ledger, Reference
from scripts.run_autonomy_protocol_candidate_transport import SCHEDULE
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "product-conditioned-search-and-bank-writes-v1"
PRIMARY = "coupled-bank-learned"
JOINT = "coupled-bank-fixed"
LOCAL = "local-bank-fixed"
SHADOW = "coupled-bank-development"
NEW = (PRIMARY, JOINT, LOCAL)
ROSTER = (*NEW, TARGETED, OLD_FIXED, CALIBRATED, SMOOTHER, "line-vote", "calibrated-confidence",
          "conditional-margin", *CONTROLS)
RANGES = {"development": (4_079_000_000, 4_080_000_000), "program":(4_080_000_000, 4_081_000_000)}
COUNT = {"development": 12, "program": 24}
WRITES = (CLOCK[1], 17)
BOOTSTRAP = 739045672
FIELDS = ("coupled_states","coupled_votes","coupled_writes")
FILES = ("docs/autonomy-coupled-factor-bank.md", "scripts/autonomy_coupled_factor_bank.cpp",
         "scripts/autonomy_coupled_factor_bank.py", "scripts/run_autonomy_coupled_factor_bank.py",
         "scripts/verify_autonomy_coupled_factor_bank.py", *ANCESTORS)


class Driver(Ledger):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, PREPULSE_SHADOW, world, truth, faults, cfg, invoke)
        self.policy = arm
        self.modes = MODE if arm == SHADOW else ("local" if arm == LOCAL else "joint",)
        self.open_search = {}
        self.proof_margin = {}
        self.coupled_states, self.coupled_votes, self.coupled_writes = [], [], []
        self.coupled_fit_request = None
        self.coupled_forced = None
        self.peak_projection_bytes = 0

    def start(self, era, card):
        Reference.start(self, era, card)
        key = decode(card["selectors"])
        can, connected = coverage(self.direction_keys, key)
        self.open_search = {}
        self.proof_margin = {}
        if era >= MIN_HISTORY and can and key not in self.direction_keys:
            lawful = unpack_ledger(self.direction_ledger)
            trained = fit(lawful, self.direction_keys, "marginal", self.direction_state.get("marginal", ()))
            initial = [theta.tolist() for theta, _ in trained]
            self.direction_state["marginal"] = initial
            now = infer(self.recipe["coupled_library"], self.direction_keys, self.direction_ledger, key, initial, self.modes)
            report = {}
            for mode, (model, minimum, work) in now.items():
                report[mode] = {"factors": model.state.tolist(), "minimum": minimum,
                                "observed": model.observed, "work": work}
                if connected:
                    self.open_search[mode] = model
            amount = sum(st.state.nbytes+st.polynomial.nbytes+st.iid.nbytes for st in self.open_search.values())
            self.peak_projection_bytes = max(self.peak_projection_bytes, amount)
            self.coupled_states.append({"clock": era*PERIOD, "pair":list(key), "connected":connected,
                                        "ledger":sha256(self.direction_ledger).hexdigest(),
                                        "records":len(lawful), "search":report})
        self.direction_keys.append(key)

    def release(self, clock, panel):
        super().release(clock, panel)
        self.open_search = {}
        self.proof_margin = {}

    def search_posterior(self, tape):
        book = lawful_groups(tape, self.epoch+1)[-1]
        target = self.direction_keys[-1]
        return {mode: (points, posterior["count"]) for mode, ctx in self.open_search.items()
                for points, posterior in [hard_posterior(ctx.state, target, ctx.polynomial, ctx.iid, ctx.observed, book)]}

    def prediction(self, card, closed=False):
        chosen, reason = Reference.prediction(self, card, closed)
        if (self.policy == SHADOW and not closed and self.open_search
                and card["date"] == self.epoch and self.clock%PERIOD < CLOCK[1]):
            target=from_table(card["table"])
            law={k:label_law(p,m,target) for k,(p,m) in self.search_posterior(self.direction_ledger).items()}
            self.coupled_votes.append({"clock":self.clock,"law":law,"base":chosen})
        return chosen, reason

    def train(self, clock, evidence, points, **detail):
        tick=clock%PERIOD
        if tick not in WRITES or not self.open_search:
            return super().train(clock, evidence, points, **detail)
        tape=self.direction_ledger
        information=None
        if tick==CLOCK[1]:
            card=self.world["offer"][str(clock)][detail["paid"]]
            verdict=detail["verdict"]
            q=from_table(card["table"])
            baseline=probabilities(np.asarray(self.coefficients[self.active]),self.active_mass,example(card))
            before=self.search_posterior(tape)
            self.proof_margin={}
            information={}
            for mode,(fact,weight) in before.items():
                chance=label_law(fact,weight,q)
                self.proof_margin[mode]=None if chance is None else round(chance[verdict]-baseline[verdict],10)
                information[mode]=[round(float(baseline[verdict]),10),None if chance is None else chance[verdict]]
            tape=bytes(tape)+encode(card,verdict,2)
        possibilities=self.search_posterior(tape)
        features={mode:{"modes":int((m.sum(axis=1)>0.).sum()),"margin":self.proof_margin[mode]}
                  for mode,(_,m) in possibilities.items()}
        wanted=None
        if self.coupled_forced is not None and self.coupled_forced[0]==clock:
            _,mode=self.coupled_forced
            self.coupled_forced=None
            if features[mode]["modes"]:
                wanted=mode
        elif self.policy!=SHADOW:
            mode=self.modes[0]
            gate=self.recipe["coupled_fit"]["gates"][str(tick)] if self.policy==PRIMARY else "available"
            if choose(gate,features[mode]["margin"],features[mode]["modes"]):
                wanted=mode
        self.coupled_fit_request=(possibilities,wanted,None)
        try:
            result=super().train(clock,evidence,points,**detail)
            _,_,recorded=self.coupled_fit_request
            assert recorded is not None
            base,delivered=recorded
            if wanted is not None:
                head,mass=delivered
                self.active_mass=np.asarray(mass)
                event=self.events[-1]
                assert event["clock"]==clock and "write" in event and self.coefficients[self.active]==head
                event["support_sha"]=stamp(head)
                event["prediction_sha"]=stamp(head)
                event["support"]=head
                event["start_mass"]=event["initial_mass"]=mass
            self.coupled_writes.append({"clock":clock,"used":wanted,"features":features,"proof":information,
                                         "legal":sha256(tape).hexdigest(),"base":base,"head":delivered})
            return result
        finally:
            self.coupled_fit_request=None

    def call(self, op, **packet):
        if op!="fit" or self.coupled_fit_request is None:
            return super().call(op,**packet)
        forecasts,mode,done=self.coupled_fit_request
        assert done is None
        stock=np.asarray(packet["support"])
        mass=packet.get("initial_mass")
        if mass is None:
            prior,weights,summary=self.early.view(self.learner)
            projected,_,_=project(self.learner,prior,weights,summary)
            expected,mass=projected[SCHEDULE[self.clock%PERIOD]]
            assert np.array_equal(expected,stock)
        weights=np.asarray(mass)
        old=[stock.tolist(),weights.tolist()]
        if mode is None:
            head=old
        else:
            points,p=forecasts[mode]
            proposed,w=mixture(stock,weights,points.reshape(-1,stock.shape[1]),p.ravel())
            packet=packet | {"support":proposed.tolist(),"initial_mass":w.tolist()}
            head=[packet["support"],packet["initial_mass"]]
        release=super().call(op,**packet)
        assert np.allclose(release["support"],head[0],rtol=0.,atol=2e-5)
        head=[release["support"],head[1]]
        self.coupled_fit_request=(forecasts,mode,(old,head))
        return release

    def checkpoint(self):
        assert self.coupled_fit_request is self.coupled_forced is None and not self.open_search
        return super().checkpoint() | {"coupled_policy":self.policy,"coupled_peak":self.peak_projection_bytes}

    def restore(self, saved):
        assert self.policy==saved["coupled_policy"]
        self.peak_projection_bytes=saved["coupled_peak"]
        super().restore(saved)


def checkpoint_id(model):
    return stamp([model.learner.save(),model.active_mass.tolist(),model.direction_ledger.hex(),
                  model.coefficients[model.active],list(model.direction_keys)])


def outcome(model, draw, seed, era, first, start):
    limit=(era+1)*PERIOD
    rows=[q for q in model.rows if start<=q[0]<limit]
    assert len(rows)==limit-start
    key=model.slots[era]
    head=model.fake_factors[key],model.published_mass[key]
    old=assess(witness(draw,seed,era,first),*map(np.asarray,head),model.truth)
    mark=model.milestones[era]
    first_score=sum(row[1]==row[2] for row in rows)
    return {"score":[first_score,mark[1] if mark else PERIOD+len(CLOCK),old],
            "rows":rows,"head":head,"mark":mark}


def matched(model, clock, draw, seed):
    era=clock//PERIOD
    first=model.world["tasks"][era*PERIOD]
    node={"clock":clock,"before":checkpoint_id(model),"paths":{}}
    for mode in MODE:
        trial=fork(model)
        trial.coupled_states,trial.coupled_votes,trial.coupled_writes=[],[],[]
        assert node["before"]==checkpoint_id(trial)
        trial.coupled_forced=clock,mode
        for t in range(clock,(era+1)*PERIOD):
            trial.step(t)
        node["paths"][mode]=outcome(trial,draw,seed,era,first,clock) | {"write":trial.coupled_writes[0]}
    return node


def simulate(cfg, draw, seed, arm):
    def create():
        return Driver(seed,arm,*binding(draw,seed),cfg)

    live=create()
    branches=[]
    ref=[]
    for t in range(HORIZON):
        if t==MID:
            starting=live
            live,digest=switch_session(live,create)
        measured=arm==SHADOW and live.open_search and t%PERIOD in WRITES
        if measured:
            node=matched(live,t,draw,seed)
            ref.append(node)
        live.step(t)
        if arm==SHADOW and t%PERIOD==PERIOD-1:
            era=t//PERIOD
            first=live.world["tasks"][era*PERIOD]
            for n in ref:
                n["reference"]=outcome(live,draw,seed,era,first,n["clock"])
                branches.append(n)
            ref=[]
    data={name:getattr(starting,name)+getattr(live,name) for name in (*TAPES,*FIELDS)}
    return data | {"matched":branches,"mid":digest,"terminal":live.checkpoint(),"milestones":live.milestones,
                   "closed":[live.panel(e,closed=True) for e in range(EPOCHS)]}


def trace(cfg, draw, seed, arm):
    return simulate(cfg,draw,seed,arm) if arm in (*NEW,SHADOW) else older_trace(cfg,draw,seed,arm)


def anchor(args):
    a=copy(args)
    a.root=args.hard_count
    bound,_,cfg=older_inputs(a)
    result=read(a.root/"program.json")
    pinned=sha(a.root/"input.json")
    assert bound["stage"]=="program" and result["input"]==pinned
    tags={"strict_input":pinned,"strict_result":sha(a.root/"program.json")}
    if args.coupled_library:
        cfg["coupled_library"]=str(args.coupled_library)
        tags["coupled_kernel"]=sha(args.coupled_library)
    return tags,cfg


def registered(stage):
    return {"label":NAME,"stage":stage,"range":list(RANGES[stage]),"n":COUNT[stage],"tasks":HORIZON,
            "periods":EPOCHS,"mid":MID,"writes":list(WRITES),"gates":list(GATES),"ratio":RATIO,
            "bootstrap":BOOTSTRAP,"arms":[SHADOW] if stage=="development" else list(ROSTER),
            "files":{p:sha(Path(p)) for p in FILES}}


def inputs(args):
    root=args.root
    tags,cfg=anchor(args)
    plan,draw,identity=(read(root/name) for name in ("method.json","draw.json","input.json"))
    stage=plan["stage"]
    for key,value in (registered(stage)|tags).items():
        assert plan[key]==value,key
    use=["method.json","draw.json"]
    if stage=="program":
        use.append("fit.json")
        cfg["coupled_fit"]=read(root/"fit.json")
    assert identity=={x:sha(root/x) for x in use}
    keys=draw["seeds"]
    assert len(set(keys))==len(keys)==COUNT[stage] and all(k in range(*RANGES[stage]) for k in keys)
    assert len(draw["nonce"])==48 and draw["errors"]=={str(s):16*(i%3) for i,s in enumerate(keys)}
    return plan,draw,cfg


def prepare(args):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    assert args.coupled_library and args.constraint_library
    tags,_=anchor(args)
    stage,root=args.stage,args.root
    method=registered(stage)|tags|{"git":check_output(["git","rev-parse","HEAD"],text=True).strip()}
    files=["method.json","draw.json"]
    root.mkdir()
    if stage=="program":
        old=args.development
        seal={name:sha(old/f"{name}.json") for name in ("input","capture","fit")}
        assert seal==read(old/"verified-fit.json")
        method |= {"development":seal["input"],"development_capture":seal["capture"]}
        durable(root/"fit.json",read(old/"fit.json"))
        files.append("fit.json")
    durable(root/"method.json",method)
    keys=draw_history_keys(RANGES[stage],COUNT[stage])
    durable(root/"draw.json",{"seeds":keys,"nonce":token_hex(24),"errors":{str(s):16*(i%3) for i,s in enumerate(keys)}})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{n:sha(root/n) for n in files})
    print("Registered coupled bank",stage,sha(root/"input.json"),flush=True)


def artifact(root, seed):
    return root/f"history-{seed}.json.gz"


def run_history(root, cfg, draw, seed, arms):
    begun=monotonic()
    path=artifact(root,seed)
    assert not path.exists()
    save_gzip(path,{k:trace(cfg,draw,seed,k) for k in arms})
    print("Captured coupled bank",seed,len(arms),round(monotonic()-begun,2),flush=True)
    return {"seed":seed,"file":sha(path)}


def capture(args):
    plan,draw,cfg=inputs(args)
    n=len(draw["seeds"])
    assert not (args.root/"capture.json").exists()
    begun=monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        rows=list(workers.map(run_history,[args.root]*n,[cfg]*n,[draw]*n,draw["seeds"],[plan["arms"]]*n))
    durable(args.root/"capture.json",{"input":sha(args.root/"input.json"),"histories":rows,
                                         "seconds":round(monotonic()-begun,6)})


def arguments(parser):
    older_arguments(parser)
    parser.add_argument("--hard-count",type=Path,required=True)
    parser.add_argument("--coupled-library",type=Path)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("command",choices=("prepare","capture"))
    p.add_argument("stage",choices=tuple(RANGES))
    args=p.parse_args()
    (prepare if args.command=="prepare" else capture)(args)
