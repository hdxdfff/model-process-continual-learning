"""Run same-state early choices and complete streams with a frozen causal selector."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_passage import first_passage
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_conditional_margin_projection import WRITES
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import (
    ARMS, OFFSETS, PRIMARY, REFERENCE, TARGETED, choices_for, contest, fit, probabilities, proof_pick,
    proof_values, row_labels,
)
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.autonomy_receipt_temperature import POWERS, effective_error
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_conditional_margin_projection import (
    CAP, CONTROLS, FILES as ANCESTORS, MID, STEPS, TAPES as OLD_TAPES, Driver as MarginDriver,
    arguments as margin_arguments, binding, fork as margin_fork, inputs as margin_inputs,
    physical_part as old_part, published, records, scope, trace as old_trace, visit_score,
)
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_physical_projection_init import device
from scripts.verify_autonomy_verified_value_replay import read, sha


NAME="early-contested-submission-and-proof-v1"
COMPARATORS=("margin-learned","conditional-margin","causal-disagreement","support-coordinates","line-vote",
             "late-learned-full","raw-confidence","calibrated-confidence","opening-joint-shape")
PROGRAM=(*ARMS,*COMPARATORS,*CONTROLS)
TAPES=(*OLD_TAPES,"contests","contest_proofs")
PROOF_PERIODS=(2,5,8,11,14,17)
RANGES={"development":(4_070_000_000,4_071_000_000), "program":(4_071_000_000,4_072_000_000),
        "cuda":(4_072_000_000,4_073_000_000)}
COUNTS={"development":24,"program":24,"cuda":6}
BOOTSTRAP=391877029
FILES=("docs/autonomy-early-contest.md","scripts/autonomy_early_contest.py",
       "scripts/run_autonomy_early_contest.py","scripts/verify_autonomy_early_contest.py",
       "scripts/check_autonomy_early_contest_device.py",*ANCESTORS)


class Driver(MarginDriver):
    def __init__(self,seed,arm,world,truth,faults,cfg,invoke=None):
        super().__init__(seed,"reference",world,truth,faults,cfg,invoke)
        self.contest_arm=arm
        self.contests,self.contest_proofs=[],[]
        self.shadow=None
        self.forced_contest,self.forced_ticket=None,None

    def call(self,op,**packet):
        if op=="fit" and self.margin_pending is not None:
            clock,_=self.margin_pending
            actor=self.learner
            if self.use_head:
                points,mass,_=self.early.view(actor)
            else:
                points,mass=actor.points,actor.weights()
            self.shadow=(clock,points.copy(),mass.copy())
        return super().call(op,**packet)

    def update_receipt(self,clock,item,answer,bit):
        super().update_receipt(clock,item,answer,bit)
        if self.shadow is None or self.shadow[0]//PERIOD!=clock//PERIOD or clock%PERIOD>=CLOCK[1]:
            return
        origin,points,mass=self.shadow
        rec=self.receipts[-1]
        assert origin<clock and rec["clock"]==clock and rec["bit"] is bit
        power=POWERS[rec["action"]]
        if power:
            err=effective_error(rec["error"],power)
            consistent=(row_labels(points,item)==answer)==bit
            mass*=np.where(consistent,1.-err,err)
            mass/=mass.sum()

    def prediction(self,card,closed=False):
        answer,route=super().prediction(card,closed)
        now=self.clock
        if closed or now%PERIOD not in OFFSETS or card["date"]!=self.epoch:
            return answer,route
        first,points,mass=self.shadow
        assert first//PERIOD==self.epoch and first%PERIOD==WRITES[int(now%PERIOD>=WRITES[1])]
        actor=self.learner
        opinion=self.opinions[-1]
        assert opinion["clock"]==now and opinion["submitted"]==answer
        law=[*opinion["laws"],probabilities(points,mass,example(card)).round(11).tolist()]
        incoming=sum(not exact for _,_,exact in actor.samples)
        recur=any(p is not None and p.rsplit(":",1)[0]==self.active.rsplit(":",1)[0] for p in self.slots)
        info=contest(now,answer,law,opinion["error"],incoming,recur)
        chosen=choices_for(self.contest_arm,info,self.recipe.get("contest_fit"),self.seed)
        if self.forced_contest is not None:
            assert self.forced_contest==now
            self.forced_contest=None
            chosen=int(bool(info["features"]))
        label=info["pair"][chosen]
        self.contests.append(info|{"chosen":chosen,"first":first,"receipt_count":incoming,"recurring":recur})
        if chosen:
            opinion["submitted"]=label
            route="mixed-active"
        return label,route

    def buy(self,clock):
        if clock%PERIOD!=CLOCK[0]:
            return super().buy(clock)
        card=self.world["tasks"][clock]
        menu=[example(q) for q in self.world["offer"][str(clock)]]
        actor=self.learner
        base=int(first_passage(actor,menu,clock)[1:,-2].argmin())
        waiting=[(item,answer) for t,(item,answer) in sorted(actor.pending.items())
                 if item is not None and item[0]==self.epoch and t+DELAY>clock]
        assert len(waiting)==CLOCK[0]
        rate=float(actor.rates@actor.prior)
        values,pair=proof_values(actor.points,actor.weights(),menu,example(card),waiting,rate)
        selected=proof_pick(values,base) if self.contest_arm in (PRIMARY,TARGETED) else base
        if self.forced_ticket is not None:
            t,selected=self.forced_ticket
            assert t==clock and 0<=selected<len(menu)
            self.forced_ticket=None
        if selected!=base:
            self.fixed_first=selected
        paid,verdict=super().buy(clock)
        assert paid==selected
        self.contest_proofs.append({"clock":clock,"base":base,"choice":selected,"values":values,
                                    "pair":pair,"verdict":verdict,"error":round(rate,12)})
        return paid,verdict

    def checkpoint(self):
        assert self.forced_contest is self.forced_ticket is None
        return super().checkpoint()|{"contest_arm":self.contest_arm}

    def restore(self,state):
        assert state["contest_arm"]==self.contest_arm
        super().restore(state)


def make(cfg,draw,seed,arm,call=None):
    return Driver(seed,arm,*binding(draw,seed),cfg,call)


def fork(live):
    other=margin_fork(live)
    other.contests,other.contest_proofs=[],[]
    return other


def anchor(seed,era):
    return era*PERIOD+OFFSETS[(seed+era)%len(OFFSETS)]


def end_of_window(t):
    return min(((t//PERIOD)+2)*PERIOD,STEPS)


def branch(origin,draw,seed,clock,*,proof=None,reply=False):
    actor=fork(origin)
    if proof is not None:
        actor.forced_ticket=clock,proof
    if reply:
        actor.forced_contest=clock
    end=end_of_window(clock)
    for t in range(clock,end):
        actor.step(t)
    era=clock//PERIOD
    card=actor.world["tasks"][era*PERIOD]
    head=published(actor,card)
    marks=actor.milestones[era:end//PERIOD]
    board=witness(draw,seed,era,card)
    proof_info=actor.contest_proofs[0] if proof is not None else None
    reply_info=actor.contests[0] if reply else None
    return {"rows":actor.rows,"marks":marks,"head":head,"proof":proof_info,"reply":reply_info,
            "value":visit_score(actor.rows,marks,board,head,actor.truth)}


def simulate(cfg,draw,seed,arm,development=False):
    def create():
        return make(cfg,draw,seed,arm)

    live=create()
    pairs,menus=[],[]
    for t in range(STEPS):
        if t==MID:
            first=live
            live,middle=switch_session(live,create)
        era,tick=divmod(t,PERIOD)
        reply=development and t==anchor(seed,era)
        proof=development and era in PROOF_PERIODS and tick==CLOCK[0]
        saved=fork(live) if reply or proof else None
        live.step(t)
        if reply and live.contests[-1]["features"]:
            facts=live.contests[-1]
            assert facts["clock"]==t and facts["chosen"]==0
            pairs.append({"info":{k:v for k,v in facts.items() if k!="chosen"},
                          "alternative":branch(saved,draw,seed,t,reply=True)})
        if proof:
            seen=live.contest_proofs[-1]
            assert seen["clock"]==t and seen["base"]==seen["choice"]
            menus.append({"info":seen,"alternatives":{str(i):branch(saved,draw,seed,t,proof=i)
                         for i in range(4) if i!=seen["base"]}})
    result={key:getattr(first,key)+getattr(live,key) for key in TAPES}
    rows=result["rows"]
    for case in (*pairs,*menus):
        t=case["info"]["clock"]
        era=t//PERIOD
        end=end_of_window(t)
        card=live.world["tasks"][era*PERIOD]
        head=published(live,card)
        board=witness(draw,seed,era,card)
        base=visit_score(rows[t:end],live.milestones[era:end//PERIOD],board,head,live.truth)
        if "alternative" in case:
            alt=case["alternative"]
            assert {k:v for k,v in alt["reply"].items() if k!="chosen"}==case["info"]
            idx=t+DELAY
            case["bits"]=[rows[idx][3],alt["rows"][DELAY][3]]
            case["values"]=[base,alt["value"]]
        else:
            case["reference"]=base
    return result|{"mid":middle,"terminal":live.checkpoint(),"milestones":live.milestones,
                   "closed":[live.panel(i,closed=True) for i in range(EPOCHS)],"matches":pairs,"menus":menus}


def trace(cfg,draw,seed,arm):
    return simulate(cfg,draw,seed,arm) if arm in ARMS else old_trace(cfg,draw,seed,arm)


def base(args):
    method,_,cfg=margin_inputs(args.margin_study,args)
    audit=read(args.margin_study/"audit.json")
    assert method["stage"]=="program" and audit["input"]==sha(args.margin_study/"input.json")
    tags={k:method[k] for k in ("base","library","line_library","support_library")}
    return tags|{"margin_study":audit["input"],"margin_score":sha(args.margin_study/"audit.json")},cfg


def gate(root):
    tag=sha(root/"input.json")
    result,mechanism=(read(root/k) for k in ("audit.json","mechanism.json"))
    assert result["input"]==mechanism["input"]==tag and mechanism["cuda_entry"]
    prior=sorted(COMPARATORS,key=lambda x:(-result["arms"][x]["first"][0],COMPARATORS.index(x)))
    fixed=sorted((TARGETED, "early-contest-learned"),key=lambda x:-result["arms"][x]["first"][0])
    return {"input":tag,"mechanism":sha(root/"mechanism.json")},(REFERENCE,PRIMARY,fixed[0],*prior[:2])


def specification(stage,physical=()):
    return {"name":NAME,"stage":stage,"range":list(RANGES[stage]),"count":COUNTS[stage],
            "tasks":STEPS,"periods":EPOCHS,"resume":MID,"physical_arms":list(physical),
            "arms":list((REFERENCE,) if stage=="development" else PROGRAM if stage=="program" else (*physical,*CONTROLS)),
            "proof_periods":list(PROOF_PERIODS),"anchor_offsets":list(OFFSETS),"bootstrap":BOOTSTRAP}


def inputs(root,args):
    method,draw=(read(root/n) for n in ("method.json","draw.json"))
    stage=method["stage"]
    names=("method.json","draw.json")+(("fit.json",) if stage!="development" else ())
    assert read(root/"input.json")=={k:sha(root/k) for k in names}
    tags,cfg=base(args)
    physical=()
    if stage=="cuda":
        entry,physical=gate(args.held)
        assert method["entry"]==entry
    assert all(method[k]==v for k,v in (specification(stage,physical)|tags).items())
    assert method["files"]=={k:sha(Path(k)) for k in FILES}
    seeds=draw["seeds"]
    assert len(seeds)==len(set(seeds))==COUNTS[stage] and all(s in range(*RANGES[stage]) for s in seeds)
    assert len(draw["nonce"])==48 and draw["errors"]=={str(s):16*(i%3) for i,s in enumerate(seeds)}
    if stage!="development":
        cfg["contest_fit"]=read(root/"fit.json")
    return method,draw,cfg


def fit_saved(root,draw):
    return fit([{"seed":seed,"matches":[{k:d[k] for k in ("info","bits","values")} for d in raw["matches"]]}
                for seed,raw in records(root,draw,"development")])


def prepare(args):
    stage,out=args.stage,args.root
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    tags,_=base(args)
    physical=()
    entry={}
    if stage=="cuda":
        stamp0,physical=gate(args.held)
        entry={"entry":stamp0}
    method=specification(stage,physical)|tags|entry|{
        "git":check_output(["git","rev-parse","HEAD"],text=True).strip(),"files":{k:sha(Path(k)) for k in FILES},
    }
    names=["method.json","draw.json"]
    if stage!="development":
        parent,_,_=inputs(args.development,args)
        assert parent["stage"]=="development" and parent["files"]==method["files"]
        model=args.development/"fit.json"
        verified={"input":sha(args.development/"input.json"),"capture":sha(args.development/"capture.json")}
        assert read(args.development/"fit-verified.json")==verified|{"fit":sha(model)}
        method|={"development":verified["input"],"training":verified["capture"]}
        names.append("fit.json")
    out.mkdir()
    if stage!="development":
        durable(out/"fit.json",read(model))
    durable(out/"method.json",method)
    seeds=draw_history_keys(RANGES[stage],COUNTS[stage])
    durable(out/"draw.json",{"seeds":seeds,"nonce":token_hex(24),"errors":{str(s):16*(i%3) for i,s in enumerate(seeds)}})
    (out/"draw.json").chmod(0o600)
    durable(out/"input.json",{key:sha(out/key) for key in names})
    print("Sealed early contest cohort",stage,sha(out/"input.json"),flush=True)


def history(root,cfg,draw,seed,stage):
    begun=monotonic()
    elapsed={}
    if stage=="development":
        trace0=simulate(cfg,draw,seed,REFERENCE,True)
    else:
        trace0={}
        for arm in PROGRAM if stage=="program" else CONTROLS:
            start=monotonic()
            trace0[arm]=trace(cfg,draw,seed,arm)
            elapsed[arm]=round(monotonic()-start,6)
    path=root/f'{"branch" if stage=="development" else "run"}-{seed}.json.gz'
    save_gzip(path,trace0)
    print("Captured early contest",stage,seed,flush=True)
    return {"seed":seed,"file":sha(path),"seconds":round(monotonic()-begun,6),"arms":elapsed}


def physical_part(cfg,draw,seed,arm,part,call,before=None):
    if arm not in ARMS:
        return old_part(cfg,draw,seed,arm,part,call,before)
    live=make(cfg,draw,seed,arm,call)
    assert (before is None)==(part==0)
    if before is None:
        assert live.call("reset") is True
    else:
        live.restore(before["state"])
        assert live.checkpoint()==before["state"]
        assert live.call("restore",name=f"{seed}-{arm}-{MID}")==live.slots
        assert live.call("audit")==before["audit"]
    for t in range(part*MID,(part+1)*MID):
        live.step(t)
    state,audit=physical_state(live)
    saved=live.call("save",name=f"{seed}-{arm}-{(part+1)*MID}")
    return {"seed":seed,"arm":arm,"part":part,"state":state,"audit":audit,"weights":saved,"rpcs":live.rpcs,
            **{k:getattr(live,k) for k in TAPES}}


def hardware(args,cfg,method,draw):
    assert all(sha(args.source/k)==h for k,h in method["files"].items())
    (args.root/"weights").mkdir()
    phases,files=[],{}

    def save(name,raw):
        path=args.root/f"{name}.json.gz"
        save_gzip(path,raw)
        files[path.name]=sha(path)

    for p in range(3):
        with device(args,p,cfg|{"base":method["base"]}) as (metadata,call):
            phases.append(metadata)
            for seed in draw["seeds"]:
                for arm in method["physical_arms"]:
                    key=f"{seed}-{arm}"
                    if p<2:
                        before=load_gzip(args.root/f"{key}-0.json.gz") if p else None
                        save(f"{key}-{p}",physical_part(cfg,draw,seed,arm,p,call,before))
                    else:
                        last=load_gzip(args.root/f"{key}-1.json.gz")
                        save(f"{key}-readback",readback(call,draw,seed,arm,last))
                        if arm==PRIMARY:
                            save(f"{seed}-pressure",run_pressure(draw,seed,arm,last,call))
                print("Captured physical early contest",seed,p,flush=True)
    return phases,files


def capture(args):
    method,draw,cfg=inputs(args.root,args)
    assert method["stage"]==args.stage and not (args.root/"capture.json").exists()
    start=monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as work:
        seeds=draw["seeds"]
        n=len(seeds)
        entries=list(work.map(history,[args.root]*n,[cfg]*n,[draw]*n,seeds,[args.stage]*n))
    processes,device_data=hardware(args,cfg,method,draw) if args.stage=="cuda" else ([],{})
    durable(args.root/"capture.json",{"input":sha(args.root/"input.json"),"history":entries,
                                     "processes":processes,"device":device_data,"seconds":round(monotonic()-start,6)})
    if args.stage=="development":
        durable(args.root/"fit.json",fit_saved(args.root,draw))


def arguments(parser):
    margin_arguments(parser)
    parser.add_argument("--margin-study",type=Path,required=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","capture"))
    arguments(p)
    p.add_argument("stage",choices=tuple(RANGES))
    for name in ("source","model","launcher"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--site",type=Path,action="append",default=[])
    args=p.parse_args()
    (prepare if args.command=="prepare" else capture)(args)
