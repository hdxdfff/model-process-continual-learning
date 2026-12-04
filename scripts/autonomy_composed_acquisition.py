"""Retain compact historical parameters and choose legal table certificates."""

from collections import Counter
from copy import deepcopy
import json
from random import Random

import numpy as np

from scripts.autonomy_composed_rank import (
    CAP, CLOCK, DELAY, DIM, EPOCHS, GRID, PERIOD, SLOTS, TARGET, Learner,
    canonical, decode, example, independent_answer, posterior, soft, stamp, verifier,
)
from scripts.run_autonomy_composed_rank import result_on


ARMS = ("original", "precision", "retained", "warm-rule", "fixed", "random", "entropy",
        "threshold", "learned-paid", "learned")
WARM = ARMS[3:]
ARCHIVE = ARMS[2:]
CHOICES = (-1, 0, 1, 2, 3)
PROFILE = GRID[2]
HEAD_CAP = SLOTS * (2 * DIM * 8 + 24)
STEPS = EPOCHS * PERIOD


class RetainedLearner(Learner):
    def __init__(self, method, seed, controller=None, autodiff=False):
        assert method in ARMS
        super().__init__("factor-rule", seed, PROFILE, autodiff)
        self.method = method
        self.controller = controller
        self.retired = {}
        self.head_bytes = 0

    def remember(self, era, slot):
        scope = slot["scope"]
        i, j = decode(scope)
        weights = (self.weight((era, i, j))).astype(np.float32)
        self.retired[era] = (scope.copy(), weights)
        self.stats["retired"] += 1

    def recurrent(self, scope):
        for era, slot in reversed(list(self.live.items())):
            if slot["scope"] == scope:
                return self.weight((era, *decode(scope)))
        for old_scope, weights in reversed(list(self.retired.values())):
            if old_scope == scope:
                return weights.astype(np.float64)
        return None

    def open(self, era, visible):
        previous = self.recurrent(visible) if self.method in WARM else None
        if self.method in ARCHIVE and len(self.live) == SLOTS:
            oldest = min(self.live)
            self.remember(oldest, self.live[oldest])
        super().open(era, visible)
        slot = self.live[era]
        if previous is not None:
            slot["fast"] = np.clip(.75*(previous-self.weight((era,*decode(visible)))), -8.,8.)
            self.stats["warm_starts"] += 1
        self.compact(slot)
        self.measure()

    def compact(self, slot):
        if self.method != "original":
            for name in ("fast", "grad"):
                slot[name] = slot[name].astype(np.float32, copy=False)

    def learn(self, item, mask, cert):
        super().learn(item, mask, cert)
        if item[0] in self.live:
            self.compact(self.live[item[0]])

    def replace_shared(self, updated):
        super().replace_shared(updated)
        for slot in self.live.values():
            self.compact(slot)

    def weight(self, sample, erase=False, only_slow=False):
        era = sample[0]
        assert not (era in self.retired and era in self.live and only_slow)
        if era in self.retired and era not in self.live and not (erase or only_slow):
            return self.retired[era][1].astype(np.float64)
        return super().weight(sample, erase, only_slow)

    def measure(self):
        past, self.bytes = self.bytes, 0
        super().measure()
        retired_bytes = sum(w.nbytes + 8 for _, w in self.retired.values())
        live_bytes = sum(s["fast"].nbytes + s["grad"].nbytes + 24 for s in self.live.values())
        # Use the projected stored representation at an epoch transition, before the cast.
        compressed_live = live_bytes if self.method=="original" else len(self.live)*(2*DIM*4 + 24)
        self.head_bytes = max(self.head_bytes, compressed_live + retired_bytes)
        controller_bytes = 0
        if self.controller:
            controller_bytes = sum(8 * np.asarray(self.controller[k]).size for k in ("coefficients","scale","tradeoff"))
        self.bytes = max(past,self.bytes + retired_bytes + controller_bytes)
        assert self.bytes <= CAP and self.head_bytes <= HEAD_CAP

    def buy(self, cards, clock):
        if self.method == "fixed":
            return (clock//2) % len(cards)
        if self.method == "random":
            return Random(f"composed-acquisition:{self.seed}:{clock}").randrange(len(cards))
        if self.method == "entropy":
            matrix = features(self, cards, clock)
            return int(matrix[1:,1].argmax())
        ranked = super().buy(cards, clock)
        if self.method == "threshold":
            matrix = features(self, cards, clock)
            return -1 if matrix[ranked+1,2] >= self.controller["threshold"] else ranked
        if self.method in ("learned-paid", "learned"):
            return learned_choice(self, cards, clock)
        return ranked

    def save(self):
        return super().save() | {"retired":[[e, scope, v.tolist()] for e,(scope,v) in self.retired.items()],
                                  "head_bytes":self.head_bytes}

    def restore(self, snap):
        super().restore(snap)
        self.retired = {e:(list(scope),np.asarray(v,dtype=np.float32)) for e,scope,v in snap["retired"]}
        self.head_bytes = snap["head_bytes"]
        for slot in self.live.values():
            self.compact(slot)


def entropy(weights):
    return float(-weights @ np.log(np.maximum(weights,1e-40)))


def features(actor, cards, clock):
    """Describe only the authorized menu and the current model's lawful evidence."""
    assert len(cards)==4
    precision = np.eye(DIM)*.25
    recent = []
    for sample, mask, certified in actor.current:
        x = sample[3]
        p = posterior(actor.weight(sample),x,sample[-1])
        centered = x-p@x
        precision += centered.T @ (centered*p[:,None]) * (1. if certified else .35)
        recent.append(float(p[mask].sum()))
    covariance = np.linalg.inv(precision)
    support = float(np.mean(recent)) if recent else .5
    era, offset = divmod(clock,PERIOD)
    tenure = len(actor.current)/8
    marker = float(offset==CLOCK[0])
    beta = PROFILE["perspective"]
    active_scope = actor.live[era]["scope"]
    earlier = float(any(scope==active_scope for scope,_ in actor.retired.values()))
    all_rows = []
    for item in cards:
        _,i,j,x,_,tie = item
        w = actor.weight(item)
        p = posterior(w,x,tie)
        ordered = np.sort(p)
        centered = x-p@x
        var = centered.T @ (centered*p[:,None])
        eigens = np.linalg.eigvalsh(var)
        uncertainty = entropy(p)
        dispersion = float(np.trace(var))
        novelty = float(np.sum(var*covariance))
        scale = 1.+np.linalg.norm(actor.theta["U"][i]*actor.theta["V"][j])
        direction = float(np.linalg.norm(w))
        signal = float(np.linalg.norm(centered*covariance.diagonal(),ord="fro"))
        top = float(ordered[-1])
        all_rows.append([1.,uncertainty,top,top-ordered[-2],dispersion,novelty,eigens[-1],signal,
                         uncertainty+beta*dispersion*scale,direction/5,marker,tenure,support,
                         earlier,
                         novelty*marker,top*tenure,dispersion*support])
    return np.round(np.vstack((np.zeros(len(all_rows[0])),all_rows)),10)


def learned_choice(actor, cards, clock):
    cfg = actor.controller
    matrix = features(actor,cards,clock)
    expected = (matrix / np.asarray(cfg["scale"])) @ np.asarray(cfg["coefficients"])
    trade, price = cfg["tradeoff"]
    values = expected[:,0] + trade*expected[:,1] - price*matrix[:,0]
    allowed = slice(1,None) if actor.method=="learned-paid" else slice(None)
    return CHOICES[int(np.round(values[allowed],10).argmax())+(1 if actor.method=="learned-paid" else 0)]


def independent_panels(world, hidden):
    panels = []
    for rows in world["panel"]:
        items = [example(row) for row in rows]
        fields = np.stack([x[3] for x in items])
        tie = np.stack([x[-1] for x in items])
        codes = np.eye(6)[np.stack([x[4] for x in items])]
        labels = np.array([independent_answer(q,hidden) for q in rows])
        panels.append((items[0],fields,tie,codes,labels))
    return panels


class Stream:
    """Keep the environment's in-flight replies separate from policy state."""

    def __init__(self, seed, method, world, hidden, controller=None, autodiff=False, panels=None):
        self.seed, self.world, self.hidden = seed, world, hidden
        self.actor = RetainedLearner(method,seed,controller,autodiff)
        self.samples = [example(q) if q["date"]>=0 else None for q in world["tasks"]]
        self.offers = {int(t):[example(q) for q in menu] for t,menu in world["offer"].items()}
        self.panels = independent_panels(world,hidden) if panels is None else panels
        self.faults = set(hidden["flipped"])
        self.t = 0
        self.cost = 0
        self.replies = {}
        self.ready = False
        self.recorded_receipt = None
        self.milestones = [None]*EPOCHS
        self.released = []
        self.scores = Counter()
        self.records = []

    def begin(self):
        assert not self.ready and 0 <= self.t < STEPS
        era, offset = divmod(self.t, PERIOD)
        if offset == 0:
            self.cost = 0
        feedback = self.replies.pop(self.t,None)
        self.recorded_receipt = feedback
        if feedback is not None:
            self.actor.observe(self.t-DELAY,feedback)
            self.cost += 1
        if offset == 0:
            self.actor.open(era,self.world["tasks"][self.t]["selectors"])
        self.ready = True

    def move(self, option=None):
        assert self.ready
        t = self.t
        era, offset = divmod(t,PERIOD)
        ticket = None
        cards = self.offers.get(t)
        if cards is not None:
            option = self.actor.buy(cards,t) if option is None else option
            assert option in CHOICES
            if option >= 0:
                ticket = verifier(self.world["offer"][str(t)][option],self.hidden)
                self.actor.certify(cards[option],ticket)
                self.cost += 1
            else:
                self.actor.stats["passes"] += 1
        else:
            assert option is None
        panel_value = result_on(self.actor,self.panels[era])
        if self.milestones[era] is None and panel_value>=TARGET:
            self.milestones[era] = [t,self.cost]
        task, sample = self.world["tasks"][t], self.samples[t]
        correct = verifier(task,self.hidden)
        answer = independent_answer(task,None) if sample is None else self.actor.predict(sample)
        self.replies[t+DELAY] = (answer==correct) ^ (t in self.faults)
        self.actor.store(t,sample,answer)
        date = task["date"]
        family = ("dsl" if date<0 else "repeat" if date==era and self.hidden["repeat"][era] else
                  "novel" if date==era else "old-1-4" if era-date<=4 else "old-5-12")
        self.scores.update({"first":int(answer==correct),family+":n":1,family+":ok":int(answer==correct)})
        self.records.append([t,answer,correct,self.recorded_receipt,option,ticket])
        if offset==PERIOD-1:
            before = result_on(self.actor,self.panels[era])
            self.actor.publish()
            at_publish = result_on(self.actor,self.panels[era])
            assert abs(at_publish-before)<=1
            self.released.append(at_publish)
        self.ready = False
        self.t += 1
        return int(answer==correct), panel_value, date==era

    def snapshot(self):
        return {"actor":self.actor.save(),"clock":self.t,"cost":self.cost,
                "replies":list(map(list,self.replies.items())),"ready":self.ready,
                "receipt":self.recorded_receipt,"attainment":deepcopy(self.milestones),
                "released":self.released.copy(),"scores":dict(self.scores)}

    def restore(self, snapshot):
        self.actor.restore(snapshot["actor"])
        self.t = snapshot["clock"]
        self.cost = snapshot["cost"]
        self.replies = dict(snapshot["replies"])
        self.ready = snapshot["ready"]
        self.recorded_receipt = snapshot["receipt"]
        self.milestones = deepcopy(snapshot["attainment"])
        self.released = snapshot["released"].copy()
        self.scores = Counter(snapshot["scores"])

    def fork(self, snapshot):
        branch = object.__new__(Stream)
        branch.__dict__.update(self.__dict__)
        branch.actor = RetainedLearner(self.actor.method,self.seed,self.actor.controller,
                                       self.actor.autodiff)
        branch.records = []
        branch.restore(snapshot)
        return branch

    def finish(self):
        assert self.t == STEPS and not self.ready
        for t,ok in sorted(self.replies.items()):
            self.actor.observe(t-DELAY,ok)
        self.replies.clear()
        stats = self.actor.stats
        assert stats["paid"]+stats["passes"] == len(self.offers) and stats["ordinary"]==STEPS
        panel_values = [result_on(self.actor,p) for p in self.panels]
        erased = [result_on(self.actor,p,erase=True) for p in self.panels]
        return {"scores":dict(self.scores),"records":self.records,"published":self.released,
                "final":panel_values,"erased":erased,"cost":dict(stats),"attainment":self.milestones,
                "weights":self.actor.save()}


def one_history(seed, world, hidden, arm, controller=None, autodiff=False, panels=None):
    stream = Stream(seed,arm,world,hidden,controller,autodiff,panels)
    boundary = {}
    for t in range(STEPS):
        stream.begin()
        stream.move()
        if t+1==250:
            snapshot = stream.snapshot()
            raw = canonical(snapshot)
            decisions = stream.records.copy()
            stream = stream.fork(json.loads(raw))
            assert raw == canonical(stream.snapshot())
            stream.records = decisions
            boundary = {"sha":stamp(snapshot),"clock":stream.t,"due":len(stream.replies)}
    return stream.finish() | {"checkpoint":boundary}
