"""Calibrate a contest between two legal labels using paired delayed reports."""

from functools import lru_cache
from itertools import product
from random import Random

import numpy as np

from scripts.autonomy_composed_posterior import choices, prior_observations
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD
from scripts.autonomy_opening_parameter_control import value


OFFSETS = (2, 3, 5, 6, 7)
REFERENCE = "early-contest-reference"
RAW = "early-contest-raw"
CALIBRATED = "early-contest-calibrated"
LEARNED = "early-contest-learned"
RANDOM = "early-contest-random"
TARGETED = "early-contest-targeted-proof"
PRIMARY = "early-contest-combined"
ARMS = (REFERENCE, RAW, CALIBRATED, LEARNED, RANDOM, TARGETED, PRIMARY)
EPS = 1.e-4
L2 = .035
VALUE_L2 = .15
MARGINS = (0., .15, .35, .65, None)
PROOF_MARGIN = .005


def row_labels(points, item):
    return item[4][choices(points, item[3], item[-1])]


def probabilities(points, mass, item):
    return np.bincount(row_labels(points, item), weights=mass, minlength=6)


def contest(clock, base, law, rate, receipts, recurring):
    """Choose the strongest rival supported by the three lawful readouts."""
    assert clock % PERIOD in OFFSETS
    bank, live, full = np.asarray(law, dtype=float).round(11)
    pool = np.round(.25 * bank + .30 * live + .45 * full, 11)
    rival_pool = pool.copy()
    rival_pool[base] = -1.
    rival = int(rival_pool.argmax())
    pair = [base, rival]
    if pool[rival] <= EPS:
        return {"clock": clock, "pair": pair, "law": np.asarray(law).round(11).tolist(),
                "features": [], "offset": [], "error": round(rate, 12)}
    both = np.asarray([bank, live, full])[:, pair]
    cover = both.sum(axis=1)
    ratio = both[:, 1] / cover.clip(EPS)
    ratio = np.where(cover > EPS, ratio, .5)
    mass = float(pool[pair].sum())
    vote = float(pool[rival] / mass)
    phase = (clock % PERIOD - CLOCK[0]) / (CLOCK[1] - CLOCK[0])
    disagree = float(bank.argmax() != full.argmax())
    tv = float(np.abs(bank-full).sum()/2.)
    info = np.r_[1., cover - mass, ratio - vote,
                 tv, disagree, phase, receipts / DELAY, float(recurring),
                 (ratio[1] - ratio[2]) * phase, (vote - .5) * tv, (mass - .75)*phase]
    return {"clock": clock, "pair": pair, "law": np.asarray(law).round(11).tolist(),
            "features": info.round(10).tolist(),
            "offset": np.round([mass, vote],10).tolist(), "error": round(rate, 12)}


def logit(p):
    x=np.clip(p, EPS, 1.-EPS)
    return np.log(x) - np.log1p(-x)


def sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -32., 32.)))


def fit_probability(rows, column):
    """Bernoulli likelihood with the declared symmetric bit-error channel."""
    design = np.asarray([r["info"]["features"] for r in rows])
    offset = logit(np.asarray([r["info"]["offset"][column] for r in rows]))
    b = np.asarray([r["bits"] for r in rows], dtype=bool)
    inside = b[:,0] != b[:,1]
    if column == 0:
        target,err = inside.astype(float),np.zeros(len(b))
    else:
        assert inside.any()
        design,offset=design[inside],offset[inside]
        target=b[inside,1].astype(float)
        err=np.asarray([r["info"]["error"] for r in rows])[inside]
    beta=np.zeros(design.shape[1])

    def quality(coef):
        p=sigmoid(offset+design@coef)
        q=np.clip(err+(1.-2.*err)*p, EPS, 1.-EPS)
        loss=-np.mean(target*np.log(q)+(1.-target)*np.log1p(-q))
        vector=((q-target)/(q*(1.-q)))*(1.-2.*err)*p*(1.-p)
        gradient=design.T@vector/len(vector)+L2*coef
        return loss+.5*L2*float(coef@coef),gradient

    for _ in range(100):
        score,gradient=quality(beta)
        step=2.
        for _ in range(8):
            proposed=beta-step*gradient
            if quality(proposed)[0] <= score + 1.e-14:
                beta=proposed
                break
            step *= .5
    return beta.round(10).tolist()


def calibrate(records):
    rows=[r for h in records for r in h["matches"]]
    return [fit_probability(rows, column) for column in (0,1)]


def forecast(info, weights=None):
    u,v=info["offset"]
    if weights is not None:
        z=logit(np.asarray([u,v]))+np.asarray(weights)@info["features"]
        u,v=sigmoid(z)
    return np.round([u*(1.-v),u*v,1.-u],10).tolist()


def action_features(info,p):
    raw=forecast(info)
    return np.r_[1.,p[1]-p[0],raw[1]-raw[0],p[2],raw[2],
                 info["features"][7:12],(p[1]-p[0])*info["features"][10],
                 (p[2]-raw[2])*info["features"][9]].round(10)


def choices_for(arm, info, learned, seed):
    if not info["features"] or arm in (REFERENCE, TARGETED):
        return 0
    if arm == RANDOM:
        return Random(f"early-pair-control:{seed}:{info['clock']}").randrange(2)
    if arm == RAW:
        a,b,_=forecast(info)
        return int(b-a>.015)
    assert learned is not None
    p=forecast(info,learned["calibration"])
    if arm == CALIBRATED:
        return int(p[1]-p[0]>.015)
    assert arm in (LEARNED,PRIMARY)
    margin=learned["margin"]
    utility=float(action_features(info,p)@np.asarray(learned["action"]))
    return int(margin is not None and round(utility,9)>margin)


def group_at(index):
    return index//3%4


def split_groups(histories):
    keys=sorted({h["fold"] for h in histories})
    for g in keys:
        yield [h for h in histories if h["fold"]!=g],[h for h in histories if h["fold"]==g]


def train_models(histories):
    contrast,utility=[],[]
    for training,held in split_groups(histories):
        model=calibrate(training)
        for entry in held:
            for r in entry["matches"]:
                p=forecast(r["info"],model)
                contrast.append(action_features(r["info"],p))
                utility.append(value(r["values"][1])-value(r["values"][0]))
    x=np.asarray(contrast)
    gram=x.T @ x / len(x) + VALUE_L2*np.eye(x.shape[1])
    action=np.linalg.solve(gram,x.T@utility/len(x))
    return {"calibration":calibrate(histories),"action":action.round(10).tolist()}


def assess(histories,model,margin):
    change=0
    delta=np.zeros(3,dtype=int)
    brier=np.zeros(3)
    count=0
    for h in histories:
        for r in h["matches"]:
            info=r["info"]
            p=forecast(info,model["calibration"])
            raw=forecast(info)
            error=info["error"]
            event=int(r["bits"][0]!=r["bits"][1])
            brier[0]+=(p[2]-(1-event))**2
            brier[1]+=(raw[2]-(1-event))**2
            brier[2]+=sum((x-y)**2 for x,y in zip(r["bits"],[error+(1-2*error)*v for v in p[:2]],strict=True))
            a=choices_for(LEARNED,info,model|{"margin":margin},h["seed"])
            change+=a
            delta+=np.asarray(r["values"][a])-r["values"][0]
            count+=1
    return {"changes":change,"delta":delta.tolist(),"utility":round(value(delta),8),
            "loss":brier.round(8).tolist(),"count":count}


def tune(history):
    models=[(held,train_models(training)) for training,held in split_groups(history)]
    records=[]
    for margin in MARGINS:
        scores=[assess(h,m,margin) for h,m in models]
        score={"margin":margin,"changes":sum(s["changes"] for s in scores),
               "delta":np.asarray([s["delta"] for s in scores]).sum(axis=0).tolist()}
        score["utility"]=round(value(score["delta"]),8)
        records.append(score)
    winner=max(records,key=lambda r:(r["utility"],r["delta"][0],-r["delta"][1],-r["changes"]))
    return train_models(history)|{"margin":winner["margin"],"grid":records}


def fit(histories):
    groups=[x|{"fold":group_at(i)} for i,x in enumerate(histories)]
    outer=[]
    for training,held in split_groups(groups):
        fitted=tune(training)
        outer.append(assess(held,fitted,fitted["margin"]))
    return tune(groups)|{"outer":outer}


@lru_cache(maxsize=1)
def proxy_board():
    return prior_observations(12,"early-contest-proof-board-v1")


def proof_values(points,mass,menu,present,waiting,rate):
    """Value legal proof categories for the present task and a frozen proxy board."""
    card=row_labels(points,present)
    original=np.bincount(card,weights=mass,minlength=6)
    pair=np.argsort(-original.round(11),kind="stable")[:2]
    pending=[row_labels(points,item)==answer for item,answer in waiting]
    weights=[]
    for pattern in product((False,True),repeat=len(pending)):
        w=mass.copy()
        for labels,bit in zip(pending,pattern,strict=True):
            w*=np.where(labels==bit,1.-rate,rate)
        weights.append(w)
    assert abs(sum(float(v.sum()) for v in weights)-1.)<1.e-9
    x,tie,codes=proxy_board()
    probes=np.take_along_axis(codes,choices(points,x,tie),axis=1)
    boards=np.r_[card[None],probes]
    q=np.arange(len(boards))[:,None]*6
    table=[]
    for offer in menu:
        outcome=row_labels(points,offer)
        category=q+boards+(6*len(boards))*outcome[None,:]
        joint=np.bincount((card+6*outcome).ravel(),mass,minlength=36).reshape(6,6)
        duel=float(joint[:,pair].max(axis=1).sum())
        immediate=float(joint.max(axis=1).sum())
        after=0.
        for w in weights:
            sums=np.bincount(category.ravel(),np.tile(w,len(boards)),minlength=6*6*len(boards))
            after+=float(sums.reshape(6,len(boards),6).max(axis=2)[:,1:].sum()/len(probes))
        table.append([duel,immediate,after])
    return np.round(table,10).tolist(),pair.tolist()


def proof_pick(values,base):
    score=np.asarray(values) @ np.array([.44,.21,.35])
    target=int(score.round(10).argmax())
    return target if round(float(score[target]-score[base]),10)>PROOF_MARGIN else base
