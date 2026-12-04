"""Predict first-certificate value with the same update used after a real receipt."""

from math import comb

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, PERIOD
from scripts.autonomy_composed_calibrated import row_law
from scripts.autonomy_composed_coupled import EXTENDED_WIDTH, FUTURE, features as old_features
from scripts.autonomy_composed_feasible import FeasibleLearner, FeasibleStream
from scripts.autonomy_composed_passage import attributes
from scripts.autonomy_composed_posterior import AIR, choices, prior_observations, stable_prob
from scripts.autonomy_composed_rank import TARGET, stamp


CANDIDATE = "preview-learned"
MODES = (CANDIDATE, "preview-rule", "conditioned-learned", "conditioned-rule", "descriptor-refit")
REAL = (CANDIDATE, "preview-rule")
CONDITIONED = ("conditioned-learned", "conditioned-rule")
CHECK = prior_observations(24, "first-update-policy-independent-evaluation-v1")
EXTRA = 96
FRACTION = .20
METRICS = 6
OUTCOME_WIDTH = EXTENDED_WIDTH + METRICS
Q = len(CHECK[0])
_p = np.arange(Q + 1, dtype=float) / Q
TAIL = sum(comb(24, k) * _p**k * (1-_p)**(24-k) for k in range(TARGET, 25))


def evaluation_population(actor):
    """Legal posterior plus independent prior proposals weighted by known evidence."""
    count = EXTRA
    group = (np.arange(count) % (2 if actor.enabled else 1)).astype(np.int16)
    m0, chol = actor.prior_for(group)
    probe = actor.rng(119).normal(size=m0.shape)
    drawn = np.round(m0 + np.einsum("nij,nj->ni", chol, probe), 8)
    weak = stable_prob(actor.weak_likelihood(drawn,actor.weak_history()))
    return (np.vstack((actor.points,drawn)),
            np.concatenate(((1-FRACTION)*actor.weights(),FRACTION*weak)))


def predictions(points):
    fields, ties, codes = CHECK
    labels = np.take_along_axis(codes,choices(points,fields,ties),axis=1).T
    return labels,np.eye(6,dtype=float)[labels].reshape(len(points),-1)


def projection(table, beliefs, targets, truth):
    """A policy acts under one belief and is scored on a fixed separate law."""
    reply = (beliefs@table).reshape(len(beliefs),Q,6).argmax(axis=-1)
    hits = np.sum(reply[:,None,:] == targets[None,:,:],axis=-1)
    return (np.sum(truth*hits,axis=-1)/Q,np.sum(truth*TAIL[hits],axis=-1))


def likely_receipt(item, answer, points):
    selected = item[4] == answer
    return AIR+(1-2*AIR)*row_law(item,points)[:,selected].sum(axis=1)


def branch_value(actor, points, truth, post, mass):
    observed, _ = predictions(points)
    modeled, shadow = predictions(post)
    accuracy, crossing = [float(x[0]) for x in projection(shadow,mass[None,:],
                                                          observed,truth[None,:])]

    # Only already submitted tasks are eligible for the hypothetical ordinary
    # releases. Their actual bits have not been requested by the planner.
    a,b = truth[None,:],mass[None,:]
    for _,(item, answer) in sorted(actor.pending.items()):
        if item is not None and item[0] == actor.epoch:
            x,y = likely_receipt(item,answer,points),likely_receipt(item,answer,post)
            a = np.concatenate((a*(1-x),a*x),axis=0)
            b = np.concatenate((b*(1-y),b*y),axis=0)
    delayed, later_crossing = (float(x.sum()) for x in projection(shadow,b,observed,a))

    # Future alternatives are public synthetic cards. Pick the second card
    # using the clone's predictive belief, then score on the original law.
    fields, ties, _ = FUTURE
    classes = np.arange(6)[None,:,None]
    beliefs = (choices(post,fields,ties)[:,None,:] == classes)*mass
    worlds = (choices(points,fields,ties)[:,None,:] == classes)*truth
    scores, target = projection(shadow,beliefs.reshape(-1,len(post)),modeled,beliefs.reshape(-1,len(post)))
    expected = np.round((scores+.2*target).reshape(2,4,6).sum(axis=-1),10)
    second = expected.argmax(axis=1) + np.array([0,4])
    selected_beliefs = beliefs[second].reshape(-1,len(post))
    selected_beliefs = np.where(selected_beliefs.sum(axis=1,keepdims=True)>1e-15,selected_beliefs,mass)
    shots, reached = projection(shadow,selected_beliefs,observed,worlds[second].reshape(-1,len(points)))
    assert abs(a.sum()-1.) < 2e-10 and abs(b.sum()-1.) < 2e-10
    return np.asarray((accuracy,delayed,crossing,later_crossing,shots.sum()/2,reached.sum()/2))


def transition_key(actor):
    arrays = (actor.points,actor.log_weight,actor.likelihood,actor.group)
    return stamp([x.tolist() for x in arrays]+[len(actor.samples)])


def preview(actor, raw, with_update):
    """Run one lawful numerical transition per supported hypothetical outcome."""
    assert not any(exact for _,_,exact in actor.samples)
    saved = actor.save() if with_update else None
    population, probability = evaluation_population(actor)
    result, trace = [], []
    operations = 0
    for card in raw:
        answer_ranks = choices(population,card[3],card[-1])
        calc = np.zeros(METRICS)
        entries = []
        for rank, value in enumerate(card[4]):
            condition = answer_ranks == rank
            weight = float(probability[condition].sum())
            if weight <= 0:
                continue
            counterfactual = population[condition]
            law = probability[condition]/weight
            key = None
            if with_update:
                child = FeasibleLearner(actor.seed,"active-paid",actor.price,0.)
                child.restore(saved)
                child.certify_raw(card,int(value))
                post, posterior = child.points,child.weights()
                key = transition_key(child)
                sweeps=child.stats["chord_proposals"]-actor.stats["chord_proposals"]
                operations+=sweeps
                assert child.stats["paid"] == actor.stats["paid"]+1 and len(child.samples)==len(actor.samples)+1
            else:
                post, posterior, sweeps = counterfactual,law,0
            output = branch_value(actor,counterfactual,law,post,posterior)
            calc += weight*output
            entries.append([int(value),round(weight,10),round(float(law@law),10),int(sweeps),
                            np.round(output,10).tolist(),key])
        assert abs(sum(row[1] for row in entries)-1)<5e-10
        result.append(calc)
        trace.append(entries)
    if with_update:
        assert actor.save()==saved
    return np.round(np.stack(result),10),trace,operations


def menu_features(actor, raw, t, forecast, arm):
    if t % PERIOD == CLOCK[1]:
        return attributes(actor,raw,t,forecast),[],0
    base = old_features(actor,raw,t,forecast)[1:]
    if arm == "descriptor-refit":
        return base,[],0
    sim, trace, effort = preview(actor,raw,arm in REAL)
    return np.column_stack((base,sim)),trace,effort


def score(fields, method, arm):
    fallback = -fields[:,11]
    if arm.endswith("-rule"):
        return np.round(.35*fields[:,20]+.15*fields[:,22]+.35*fields[:,23]
                        +.15*fields[:,24]+.04*fallback,9)
    fit = method["preview_recipe"][arm]
    coeff = np.asarray(fit["terms"]["quality"])+fit["rate"]*np.asarray(fit["terms"]["feedback"])
    q = np.round(fields@coeff,9)
    incumbent=int(fallback.argmax())
    if q.max()-q[incumbent] <= fit["margin"]:
        q[incumbent] = q.max()+1.
    return q


class PreviewLearner(FeasibleLearner):
    def __init__(self, seed, arm, method):
        super().__init__(seed,"active-paid",method["price"],0.)
        self.name=arm
        self.method=method
        self.preview_action=None

    def buy(self, cards, t):
        super().buy(cards,t)
        x,branches,attempts=menu_features(self,self.raw_menu,t,self.last_forecast,self.name)
        values = score(x,self.method,self.name) if t%PERIOD==CLOCK[0] else -x[1:,11]
        selected = int(values.argmax())
        self.preview_action=[t,selected,x.tolist(),np.round(values,10).tolist(),branches,attempts]
        self.stats["preview_outcomes"]+=sum(map(len,branches))
        self.stats["preview_chord_proposals"]+=attempts
        return selected


class PreviewStream(FeasibleStream):
    def __init__(self, seed, arm, world, truth, method, raw):
        super().__init__(seed,"exact-paid",world,truth,method["price"],0.,raw)
        self.actor=PreviewLearner(seed,arm,method)
        self.name=arm
        self.previews=[]

    def move(self, option=None):
        value=super().move(option)
        if self.actor.preview_action is not None:
            self.previews.append(self.actor.preview_action)
            self.actor.preview_action=None
        return value

    def finish(self):
        return super().finish() | {"previews":self.previews}
