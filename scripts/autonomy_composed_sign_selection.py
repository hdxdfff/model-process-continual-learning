"""Route a first certificate using unresolved signs in lawful fitted rules."""

from itertools import product
from random import Random

import numpy as np

from scripts.autonomy_composed_acquisition import CAP, CLOCK, PERIOD
from scripts.autonomy_composed_calibrated import row_law
from scripts.autonomy_composed_joint_prior import STEPS as FIT_STEPS, WIDTH, fit, pack_history, summary_source, unpack_history, weight_cost
from scripts.autonomy_composed_passage import PassageLearner, PassageStream
from scripts.autonomy_composed_posterior import AIR, BASE_WIDTH, DIM, choices, stable_prob
from scripts.autonomy_composed_rank import RANK, SIDES, decode


REFERENCE = "passage-rule"
ROUTING = "sign-routing"
BELIEF = "sign-conditioning"
BOTH = "sign-routing-conditioning"
ENTROPY = "continuous-entropy"
FIXED = "fixed-first"
RANDOM = "random-first"
ARMS = (REFERENCE, ENTROPY, FIXED, RANDOM, ROUTING, BELIEF, BOTH)
USING_SIGNS = (ROUTING, BELIEF, BOTH)
SIGNS = np.asarray(tuple(product((-1, 1), repeat=RANK)))
PULSES = np.vstack((np.zeros(DIM), 6 * np.eye(DIM), -6 * np.eye(DIM)))
PULSE_MASS = np.array([.5] + [.5/(2*DIM)]*(2*DIM))
START_MASS = .25
CERT_FLOOR = .01


def components(scopes):
    roots = list(range(2*SIDES))
    seen = set()
    for labels in scopes:
        a, b = decode(labels)
        b += SIDES
        first, second = roots[a], roots[b]
        roots = [first if v == second else v for v in roots]
        seen.update((a,b))
    return roots, seen


def eligible(bank, scope):
    roots, seen = components(row[0] for row in bank.values())
    a, b = decode(scope)
    b += SIDES
    return a in seen and b in seen and roots[a] != roots[b]


def entropy(distribution):
    p = np.asarray(distribution)
    return float(-np.sum(p * np.log2(np.maximum(p,1e-40))))


class Hypotheses:
    def __init__(self, points, mass, odds):
        self.points = points
        self.mass = mass
        self.odds = odds

    @classmethod
    def from_factors(cls, model, scope):
        left,right,basis,loss,_ = model
        a,b = decode(scope)
        parts = left[:,a,:,None] * right[:,b,:,None] * basis * BASE_WIDTH
        centers = np.einsum("sr,mrd->msd", SIGNS, parts)
        points = np.round(centers[:,:,None,:]+PULSES,8).reshape(-1,DIM)
        mass = (stable_prob(-9*loss)[:,None,None] * np.ones((1,len(SIGNS),1))
                * PULSE_MASS / len(SIGNS)).reshape(-1)
        return cls(points,mass,START_MASS/(1-START_MASS))

    def information(self, item):
        codes = choices(self.points,item[3],item[-1]).reshape(WIDTH,len(SIGNS),len(PULSES))
        mass = self.mass.reshape(codes.shape)
        total = 0.
        for rows, weights in zip(codes,mass,strict=True):
            overall = weights.sum()
            votes = np.bincount(rows.ravel(), weights=weights.ravel(), minlength=6)
            if overall <= 0.:
                continue
            total += overall*entropy(votes/overall)
            for row, w in zip(rows,weights,strict=True):
                p = w.sum()
                if p > 0.:
                    total -= p*entropy(np.bincount(row,weights=w,minlength=6)/p)
        return round(max(0.,total),10)

    def observe(self, item, mask, exact, base):
        if exact:
            likelihood = mask[choices(self.points,item[3],item[-1])].astype(float)
            normal = float(base.weights() @ mask[choices(base.points,item[3],item[-1])])
        else:
            likelihood = AIR + (1-2*AIR)*row_law(item,self.points)[:,mask].sum(axis=1)
            normal = float(base.weights() @ (AIR+(1-2*AIR)*row_law(item,base.points)[:,mask].sum(axis=1)))
        p = float(self.mass @ likelihood)
        if p == 0.:
            self.mass = np.zeros(len(self.points))
            self.odds = 0.
        else:
            self.mass = self.mass*likelihood/p
            self.odds = min(1.,self.odds*p/max(CERT_FLOOR,normal))
        return p, normal

    def save(self):
        return {"points":self.points.tolist(),"mass":self.mass.tolist(),"odds":self.odds}


class SignLearner(PassageLearner):
    def __init__(self, seed, method, name):
        super().__init__(seed,REFERENCE,method)
        self.name = name
        self.history = {}
        self.hypotheses = None
        self.first_arrived = False
        self.feedback_trace = []
        self.trace = None
        self.peak = 0

    def open(self, era, selectors):
        super().open(era,selectors)
        self.hypotheses = None
        self.first_arrived = False
        self.feedback_trace = []

    def publish(self):
        super().publish()
        if self.name in USING_SIGNS:
            roots,_ = components(row[0] for row in self.bank.values())
            if len(set(roots)) == 1:
                self.history = {}
            else:
                self.history[self.epoch] = summary_source(self.scope,self.samples)
        self.cost()

    def buy(self, cards, t):
        base = super().buy(cards,t)
        if t%PERIOD != CLOCK[0] or not eligible(self.bank,self.scope):
            return base
        original = []
        for item in self.raw_menu:
            row = choices(self.points,item[3],item[-1])
            original.append(round(entropy(np.bincount(row,weights=self.weights(),minlength=6)),10))
        score = []
        if self.name in USING_SIGNS:
            assert len(self.history)==self.epoch
            factors = fit(self.history,self.seed)
            cloud = Hypotheses.from_factors(factors,self.scope)
            score = [cloud.information(item) for item in self.raw_menu]
            self.stats["fitted_row_updates"] += FIT_STEPS*WIDTH*sum(len(e[1]) for e in self.history.values())
            self.stats["sign_particles"] += len(cloud.points)
            if self.name in (BELIEF,BOTH):
                self.hypotheses = cloud
        result = base
        if self.name in (ROUTING,BOTH):
            result = int(np.argmax(score))
        elif self.name == ENTROPY:
            result = int(np.argmax(original))
        elif self.name == FIXED:
            result = (t//2)%len(cards)
        elif self.name == RANDOM:
            result = Random(f"sign-matched-first:{self.seed}:{t}").randrange(len(cards))
        self.stats["sign_menu"] += 1
        self.stats["first_changed"] += int(result!=base)
        self.trace = {"time":t,"baseline":base,"selected":result,"base_entropy":original,"sign_information":score}
        self.cost()
        return result

    def learn(self, item, mask, exact):
        active = self.hypotheses
        if active is not None and active.odds>0. and (exact or (mask.any() and not mask.all())):
            p,b = active.observe(item,mask,exact,self)
            self.feedback_trace.append([exact,round(p,10),round(b,10),round(active.odds,10)])
            self.stats["sign_receipts"] += 1
            self.stats["sign_support_lost"] += int(p==0.)
            self.first_arrived = True
        super().learn(item,mask,exact)

    def result(self, era, fields, tie, codes, erase=False):
        cloud = self.hypotheses
        if erase or cloud is None or not self.first_arrived or era!=self.epoch or self.closed or cloud.odds==0.:
            return super().result(era,fields,tie,codes,erase)
        base = np.take_along_axis(codes,choices(self.points,fields,tie),axis=-1)
        other = np.take_along_axis(codes,choices(cloud.points,fields,tie),axis=-1)
        votes = np.stack([((base==i)*self.weights()).sum(axis=-1) +
                          cloud.odds*((other==i)*cloud.mass).sum(axis=-1) for i in range(6)],axis=-1)
        return np.round(votes/(1+cloud.odds),11).argmax(axis=-1)

    def save(self):
        return super().save() | {"lawful":pack_history(self.history),"sign_peak":self.peak,
                                  "hypotheses":None if self.hypotheses is None else self.hypotheses.save(),
                                  "first_arrived":self.first_arrived,"sign_receipts":self.feedback_trace.copy()}

    def restore(self, state):
        super().restore(state)
        self.history = unpack_history(state.get("lawful",[]))
        self.peak = state.get("sign_peak",0)
        cloud = state.get("hypotheses")
        self.hypotheses = None if cloud is None else Hypotheses(np.asarray(cloud["points"]),np.asarray(cloud["mass"]),cloud["odds"])
        self.first_arrived = state.get("first_arrived",False)
        self.feedback_trace = state.get("sign_receipts",[]).copy()

    def cost(self):
        super().cost()
        cloud = self.hypotheses
        live = 0 if cloud is None else cloud.points.nbytes + cloud.mass.nbytes + 16
        used = self.bytes+self.group.nbytes+self.extra_mean.nbytes+self.extra_chol.nbytes
        used += weight_cost(self.history)+32*len(self.open_log)+live+32*len(self.feedback_trace)+150
        self.peak = max(self.peak,used)
        assert self.peak<=CAP


class SignStream(PassageStream):
    def __init__(self,seed,name,world,truth,method,raw):
        super().__init__(seed,REFERENCE,world,truth,method,raw)
        self.actor = SignLearner(seed,method,name)
        self.selection_log = []
        self.phase_evidence = []

    def move(self, option=None):
        step = self.t%PERIOD
        outcome = super().move(option)
        if self.actor.trace is not None:
            self.selection_log.append(self.actor.trace)
            self.actor.trace = None
        if step == PERIOD-1:
            self.phase_evidence.append([self.t//PERIOD-1,self.actor.feedback_trace.copy()])
        return outcome

    def cost_state(self):
        super().cost_state()
        self.max_bytes = max(self.max_bytes,self.actor.peak)

    def finish(self):
        return super().finish() | {"sign_menus":self.selection_log,"orbit_feedback":self.phase_evidence}
