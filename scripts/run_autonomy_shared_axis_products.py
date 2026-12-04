"""Run legal shared-axis estimation with same-period matched action branches."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_candidate_line_integral import proof_features, public_probes
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, decode, stamp
from scripts.autonomy_direction_credit import MIX_BANK, guarded_mass
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_hard_count_direction import from_table, lawful_groups
from scripts.autonomy_prepulse_direction import coverage, encode
from scripts.autonomy_shared_axis_products import (
    current_weights, fit_candidates, fitted_span, joined_bank, measurements, probability_law,
    repair_basis, row_indices,
)
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_direction_credit import (
    FILES as ANCESTORS, FIELDS as OLD_FIELDS, SINGLE, Driver as AxisDriver, arguments as axis_arguments,
    inputs as axis_inputs, trace as previous_trace,
)
from scripts.run_autonomy_candidate_geometry import CAP, TAPES, scope
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_opening_reissue_prior import MID, STEPS, binding
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


KEEP = "shared-axes-keep"
FLAT = "shared-axes-independent"
GRAPH = "shared-axes-products"
BUY = "shared-axes-buy"
WRITE = "shared-axes-write"
FULL = "shared-axes-full"
RULE = "shared-axes-rule"
RANDOM = "shared-axes-random"
PRIMARY = "shared-axes-learned"
OPTIONS = (KEEP, FLAT, GRAPH, BUY, WRITE, FULL)
NEW = (PRIMARY, *OPTIONS, RULE, RANDOM)
OLD = (SINGLE, "axes-learned", "axes-equal", "line-vote", "early-contest-targeted-proof",
       "calibrated-confidence", "proof-probe-write-only", "numeric-adaptive-noise", "fixed", "random", "rule")
PROGRAM = (*NEW, *OLD)
RANGES = {"development": (4_085_000_000, 4_086_000_000), "program": (4_086_000_000, 4_087_000_000)}
COUNTS = {"development": 12, "program": 24}
REFITS = (6, 8, 10, 12, 14)
ACTIVE = tuple(range(6, 15))
MODE = "lawful-shared-axis-products-v1"
BOOTSTRAP = 318027405
FIELDS = ("basis_cases", "basis_votes", "basis_purchases")
FILES = ("docs/autonomy-shared-axis-products.md", "scripts/autonomy_shared_axis_products.py",
         "scripts/run_autonomy_shared_axis_products.py", "scripts/verify_autonomy_shared_axis_products.py",
         *ANCESTORS)
REPLY_MIX = (.65, .45)
BUY_MARGIN = .025


@lru_cache(maxsize=1)
def board():
    fields, ids, codes = public_probes()
    exact = np.rint(fields * np.array([90,90,90,90,81,81,81])).astype(np.int64)
    return exact, np.rint(ids/1.e-5).astype(np.int64), codes


def label_matrix(points, fields, ids, codes):
    index = row_indices(points, fields, ids)
    return codes[np.arange(len(ids)), index]


def proxy_laws(points, weights):
    labels = label_matrix(points, *board()).reshape(-1, len(board()[0]))
    return np.stack([np.bincount(a, weights=weights.ravel(), minlength=6) for a in labels.T])


def joint_laws(points, weights, atom, menu):
    f, i, c = board()
    f, i, c = (np.concatenate((np.stack([getattr(p,key) for p in (atom,*menu)]), value))
               for key,value in (("fields",f),("ids",i),("codes",c)))
    labels = label_matrix(points, f, i, c).reshape(-1, len(i))
    focus = labels[:, [0, *range(5,len(i))]]
    pair = np.zeros((4, focus.shape[1], 6, 6))
    for j in range(len(menu)):
        groups = labels[:,j+1,None]*6+focus
        pair[j] = np.stack([np.bincount(k,weights=weights.ravel(),minlength=36).reshape(6,6) for k in groups.T])
    return pair[0].sum(axis=-2), pair


def blend_label(old, alternative, base, tick):
    if alternative is None:
        return int(base)
    mix = REPLY_MIX[int(tick >= CLOCK[1])]
    return int(((1. - mix) * old + mix * alternative).round(11).argmax())


class Driver(AxisDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, call=None):
        super().__init__(seed, SINGLE, world, truth, faults, cfg, call)
        self.shared_arm = arm
        self.shared_mode = KEEP
        self.shared_keys = []
        self.shared_ledger = bytearray()
        self.shared_queue = {}
        self.shared_axes = []
        self.shared_context = None
        self.shared_banks = {}
        self.shared_cache = None
        self.basis_cases, self.basis_votes, self.basis_purchases = [], [], []
        self.shared_peak = 0
        self.shared_evaluations = [0,0,0]

    def prepare_period(self, t):
        era = t//PERIOD
        current_card = self.world["tasks"][t]
        key = decode(current_card["selectors"])
        if era in ACTIVE:
            assert key not in self.shared_keys
            groups = lawful_groups(self.shared_ledger, era)
            tested, loss = 0, None
            if era in REFITS:
                head = [np.asarray(self.published_mass[k]) @ np.asarray(self.fake_factors[k]) for k in self.slots[:era]]
                loss, fitted = fitted_span(groups, head)
                axes, tested = repair_basis(fitted, groups, self.shared_axes)
                self.shared_axes = axes.tolist()
            scored, ranked = fit_candidates(self.shared_axes, groups, self.shared_keys, key)
            selected = ranked[:4]
            for mode in (FLAT, GRAPH):
                points, mass = joined_bank(scored, selected, mode != FLAT, common=True)
                self.shared_banks[mode] = points, mass.round(12)
            n = sum(len(g[0]) for g in groups)
            self.shared_evaluations[0] += tested*216*n
            self.shared_evaluations[1] += len(scored)*3240*n
            _, connected = coverage(self.shared_keys,key)
            merit = [round(sum(scored[i][-2:]),10) for i in ranked]
            self.shared_context = 2*int(connected) + int(merit[0]-merit[3] >= 2.)
            self.basis_cases.append({
                "clock": t, "key": list(key), "context": self.shared_context, "selected": selected,
                "ledger": sha256(self.shared_ledger).hexdigest(), "records": n,
                "tested": tested, "fit_loss": None if loss is None else round(loss,10), "quality": merit,
                "axes": self.shared_axes, "prior": {label: self.shared_banks[label][1].round(12).tolist() for label in (FLAT,GRAPH)},
            })
        self.shared_keys.append(key)

    def policy(self, t):
        if not self.shared_banks:
            return KEEP
        if self.shared_arm == PRIMARY:
            return self.recipe["shared_products_fit"]["policy"][self.shared_context]
        if self.shared_arm == RANDOM:
            return Random(f"shared-axis-product-random-v1:{self.seed}:{t}").choice(OPTIONS)
        if self.shared_arm == RULE:
            return FULL if self.shared_context == 3 else GRAPH
        return self.shared_arm

    def posterior(self, mode):
        model = FLAT if mode == FLAT else GRAPH
        if not self.shared_banks:
            return None
        tag = (len(self.shared_ledger),model)
        if self.shared_cache is not None and self.shared_cache[0] == tag:
            return self.shared_cache[1]
        points, prior = self.shared_banks[model]
        group = lawful_groups(self.shared_ledger, self.epoch+1)[-1]
        hard, weak, _, n = measurements(points,group)
        weight = current_weights(hard==0,weak,n,prior)
        total = weight.sum()
        self.shared_evaluations[2] += len(group[0])*len(weight)*weight.shape[1]
        result = None if total <= 0. else (points, weight/total, float(total))
        self.shared_cache = (tag,result)
        return result

    def step(self, t):
        if t%PERIOD == 0:
            if len(self.shared_keys) == t//PERIOD:
                self.prepare_period(t)
            self.shared_mode = self.policy(t)
        sent = self.shared_queue.pop(t, None)
        if sent is not None:
            actual = self.pending[t]
            assert type(actual) is bool
            sent[2] = int(actual)
            self.shared_ledger.extend(sent)
        super().step(t)
        card = self.world["tasks"][t]
        if card["date"] >= 0:
            self.shared_queue[t+DELAY] = bytearray(encode(card,self.rows[-1][1],0))
        size = len(self.shared_ledger)+sum(map(len,self.shared_queue.values()))+3*7*len(self.shared_axes)+2*len(self.shared_keys)
        self.shared_peak = max(self.shared_peak,size)
        assert self.shared_peak <= 32768

    def release(self,t,panel):
        super().release(t,panel)
        self.shared_banks = {}
        self.shared_cache = None
        self.shared_context = None

    def buy(self,t):
        selected, label = super().buy(t)
        offer = self.world["offer"][str(t)][selected]
        self.shared_ledger.extend(encode(offer,label,2))
        return selected,label

    def plan(self,t,menu,current):
        former = super().plan(t,menu,current)
        if not self.shared_banks:
            return former
        post = self.posterior(self.shared_mode)
        score, best, support = [], former["original"], False
        joint_new = []
        lane = self.axis_proofs[-1]["lanes"][0]
        if post is not None and lane["law"] is not None:
            points, weight, _ = post
            task = from_table(self.world["tasks"][t]["table"])
            offered = [from_table(q["table"]) for q in self.world["offer"][str(t)]]
            shape, joint = joint_laws(points,weight,task,offered)
            joint_new = joint.round(12).tolist()
            mixture = .55*np.asarray(joint_new) + .45*np.asarray(lane["joint"])
            law = mixture[0].sum(axis=1)
            np.testing.assert_allclose(law,(.55*shape+.45*np.asarray(lane["law"])),atol=4.e-12,rtol=0.)
            draft = self.axis_proofs[-1]
            score, option, _ = proof_features(law,mixture,former["original"],self.epoch,draft["recurring"],draft["weak"],draft["risk"])
            support = True
            if self.shared_mode in (BUY,FULL) and score[option] - score[best] > BUY_MARGIN:
                best = option
        self.basis_purchases.append({"clock": t, "mode": self.shared_mode, "base": former["original"],
                                     "choice": best, "scores": score, "new_joint": joint_new, "has_joint": support})
        return former | {"proposal": best}

    def prediction(self, card, closed=False):
        base, route = super().prediction(card,closed)
        if closed or card["date"]!=self.epoch or not self.shared_banks:
            return base,route
        vote = self.axis_votes[-1]
        clock = self.clock
        assert vote["clock"] == clock and vote["label"] == base
        lane = vote["lanes"][0]["law"]
        former = np.asarray(vote["head"]) if lane is None else (
            MIX_BANK*np.asarray(vote["head"])+(1.-MIX_BANK)*np.asarray(lane[0]))
        post = self.posterior(self.shared_mode)
        alternative = None if post is None else probability_law(post[0],post[1],from_table(card["table"])).round(12)
        chosen = base if self.shared_mode==KEEP else blend_label(former,alternative,base,clock%PERIOD)
        if self.certificates:
            self.opinions[-1]["submitted"] = chosen
        self.basis_votes.append({"clock": clock, "mode": self.shared_mode, "base": base,
                                 "label": chosen, "former": former.round(12).tolist(),
                                 "alternate": None if alternative is None else alternative.tolist()})
        return chosen, "integrated-active" if self.certificates and chosen!=base else route

    def consolidation(self,t,points,weights):
        former = super().consolidation(t,points,weights)
        if not self.shared_banks:
            return former
        post = self.posterior(self.shared_mode)
        if post is None:
            return former | {"basis_target": [], "basis_error": [], "basis_candidate": former["former"],
                             "basis_used": False, "basis_mode": self.shared_mode}
        target = proxy_laws(post[0],post[1]).round(12)
        proposal,error,better = guarded_mass(np.asarray(points),np.asarray(weights),target)
        use = bool(self.shared_mode in (WRITE,FULL) and better)
        return former | {"mass": proposal if use else former["mass"], "used": use,
                         "basis_target": target.tolist(), "basis_error": error, "basis_candidate": proposal,
                         "basis_used": use, "basis_mode": self.shared_mode}

    def checkpoint(self):
        assert not self.shared_banks and self.shared_cache is None
        return super().checkpoint() | {
            "shared_arm": self.shared_arm, "shared_keys": [list(p) for p in self.shared_keys],
            "shared_ledger": self.shared_ledger.hex(), "shared_axes": self.shared_axes,
            "shared_queue": {str(t):p.hex() for t,p in self.shared_queue.items()},
            "shared_evaluations": self.shared_evaluations, "shared_peak": self.shared_peak,
        }

    def restore(self, state):
        assert state["shared_arm"] == self.shared_arm
        self.shared_keys = [tuple(p) for p in state["shared_keys"]]
        self.shared_ledger = bytearray.fromhex(state["shared_ledger"])
        self.shared_axes = state["shared_axes"]
        self.shared_queue = {int(t):bytearray.fromhex(p) for t,p in state["shared_queue"].items()}
        self.shared_peak = state["shared_peak"]
        self.shared_evaluations = state["shared_evaluations"]
        super().restore(state)


def branch(model, draw, seed, t, mode):
    shared = (model.world,model.truth,model.faults,model.recipe,model.grading,model.shared_banks)
    memo = {id(p):p for p in shared}
    clean = {*TAPES,*OLD_FIELDS,*FIELDS,"openings","choices","transport","rpcs"}
    memo.update({id(getattr(model,x)):[] for x in clean if hasattr(model,x)})
    runner = deepcopy(model,memo)
    runner.shared_arm = mode
    era = t//PERIOD
    for clock in range(t,t+PERIOD):
        runner.step(clock)
    card = runner.world["tasks"][t]
    key = scope(card)
    head = runner.fake_factors[key],runner.published_mass[key]
    probe = witness(draw,seed,era,card)
    mark = runner.milestones[era]
    score = [sum(q[1]==q[2] for q in runner.rows), CAP if mark is None else mark[1],
             assess(probe,*map(np.asarray,head),runner.truth)]
    return {"rows":runner.rows,"head":head,"mark":mark,"score":score,"votes":runner.basis_votes,
            "proofs":runner.basis_purchases,"write":runner.line_writes[0],
            "base_votes":runner.axis_votes,"base_plans":runner.axis_proofs}


def trace(cfg,draw,seed,arm,development=False):
    if arm not in NEW:
        return previous_trace(cfg,draw,seed,arm)
    def create():
        return Driver(seed,arm,*binding(draw,seed),cfg)
    live, parts = create(), []
    for t in range(STEPS):
        if t==MID:
            early=live
            live,mid=switch_session(live,create)
        if development and t%PERIOD==0 and t//PERIOD in ACTIVE:
            live.prepare_period(t)
            prefix=live.basis_cases[-1]
            branches={m:branch(live,draw,seed,t,m) for m in OPTIONS}
            parts.append({"clock":t,"context":prefix["context"],"branches":branches})
        live.step(t)
    result={key:getattr(early,key)+getattr(live,key) for key in (*TAPES,*OLD_FIELDS,*FIELDS)}
    for anchor in parts:
        t=anchor["clock"]
        assert anchor["branches"][KEEP]["rows"]==result["rows"][t:t+PERIOD]
    return result | {"mid":mid,"terminal":live.checkpoint(),"milestones":live.milestones,
                     "matched":parts,"closed":[live.panel(e,closed=True) for e in range(EPOCHS)]}


def authority(args):
    old=copy(args)
    old.root=args.direction_study
    recipe,_,cfg=axis_inputs(old)
    sealed=sha(old.root/"input.json")
    assert recipe["stage"]=="program" and read(old.root/"program.json")["input"]==sealed
    return {"direction_input":sealed,"direction_score":sha(old.root/"program.json")},cfg


def registered(stage):
    return {"name":MODE,"stage":stage,"count":COUNTS[stage],"range":list(RANGES[stage]),"bootstrap":BOOTSTRAP,
            "tasks":STEPS,"periods":EPOCHS,"mid":MID,"positions":list(ACTIVE),"refits":list(REFITS),
            "arms":[KEEP] if stage=="development" else list(PROGRAM),"actions":list(OPTIONS),
            "files":{p:sha(Path(p)) for p in FILES},"manual_per_task":0}


def inputs(args):
    root=args.root
    anchor,cfg=authority(args)
    method,draw,identity=(read(root/f) for f in ("method.json","draw.json","input.json"))
    stage=method["stage"]
    assert all(method[k]==v for k,v in (registered(stage)|anchor).items())
    names=["method.json","draw.json"]
    if stage=="program":
        cfg["shared_products_fit"]=read(root/"fit.json")
        names.append("fit.json")
    assert identity=={k:sha(root/k) for k in names}
    keys=draw["seeds"]
    assert len(keys)==len(set(keys))==COUNTS[stage] and all(s in range(*RANGES[stage]) for s in keys)
    assert len(draw["nonce"])==48 and draw["errors"]=={str(s):16*(i%3) for i,s in enumerate(keys)}
    return method,draw,cfg


def prepare(args):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    prior,_=authority(args)
    root,stage=args.root,args.stage
    root.mkdir()
    method=registered(stage)|prior|{"git":check_output(["git","rev-parse","HEAD"],text=True).strip()}
    names=["method.json","draw.json"]
    if stage=="program":
        dev=args.development
        sealed={k:sha(dev/(k+".json")) for k in ("input","capture","fit")}
        assert sealed==read(dev/"verified-fit.json")
        durable(root/"fit.json",read(dev/"fit.json"))
        method |= {"development":sealed["input"],"development_capture":sealed["capture"]}
        names.append("fit.json")
    durable(root/"method.json",method)
    seeds=draw_history_keys(RANGES[stage],COUNTS[stage])
    durable(root/"draw.json",{"seeds":seeds,"nonce":token_hex(24),"errors":{str(k):16*(i%3) for i,k in enumerate(seeds)}})
    (root/"draw.json").chmod(0o600)
    durable(root/"input.json",{k:sha(root/k) for k in names})
    print("Registered shared-axis products",stage,sha(root/"input.json"),flush=True)


def artifact(root,seed):
    return root/f"history-{seed}.json.gz"


def work(root,cfg,draw,method,seed):
    begin=monotonic()
    path=artifact(root,seed)
    assert not path.exists()
    save_gzip(path,{arm:trace(cfg,draw,seed,arm,method["stage"]=="development") for arm in method["arms"]})
    print("Captured shared-axis products",seed,len(method["arms"]),round(monotonic()-begin,2),flush=True)
    return {"seed":seed,"file":sha(path)}


def capture(args):
    method,draw,cfg=inputs(args)
    assert args.stage==method["stage"] and not (args.root/"capture.json").exists()
    n=len(draw["seeds"])
    begin=monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        cases=list(pool.map(work,[args.root]*n,[cfg]*n,[draw]*n,[method]*n,draw["seeds"]))
    durable(args.root/"capture.json",{"input":sha(args.root/"input.json"),"histories":cases,
                                      "seconds":round(monotonic()-begin,6)})


def arguments(parser):
    axis_arguments(parser)
    parser.add_argument("--direction-study",type=Path,required=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("command",choices=("prepare","capture"))
    parser.add_argument("stage",choices=RANGES)
    args=parser.parse_args()
    (prepare if args.command=="prepare" else capture)(args)
