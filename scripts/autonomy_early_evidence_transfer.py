"""Learn and select opening geometry using past certificate and receipt likelihoods."""

from hashlib import sha256

import numpy as np

from scripts.autonomy_composed_posterior import BASE_WIDTH, choices, stable_prob
from scripts.autonomy_composed_rank import DIM, PERIOD
from scripts.autonomy_composed_receipt_model import LEVELS, count_loglaw
from scripts.autonomy_covariance_calibration import angular_density
from scripts.autonomy_second_proof_readout import estimate


REFERENCE = "opening-reference"
ERASED = "opening-isotropic"
CERT = "opening-certificate-shape"
JOINT = "opening-joint-shape"
RANDOM = "opening-shape-random"
RULE = "opening-shape-rule"
PRIMARY = "opening-shape-learned"
CURRENT = (REFERENCE, ERASED, CERT, JOINT, RANDOM, RULE, PRIMARY)
ACTIONS = ("original", "certificates", "all-released", "isotropic")
MIN_SEEN = 3
SIZE = 384
FLOOR = .02
RATE = .46
LOW = .16
HIGH = 4.
RIDGES = (.5, 3., 12.)
MARGINS = (.025, .10, .22)
OBJECTIVE = np.array([1., 1., 1., -.35, .05])


def unit_trace(cov):
    out = (cov + cov.T) * .5
    return out * (DIM / np.trace(out))


def correction(origin, evidence):
    weight, directions = np.linalg.eigh(origin)
    root = (directions*np.sqrt(weight)) @ directions.T
    level, spread = np.linalg.eigh(evidence)
    relative = (spread*np.power(level,.44)) @ spread.T
    return unit_trace(root @ relative @ root)


def normalized(draws, cov):
    points = draws @ np.linalg.cholesky(cov).T
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def noise(seed, era, source, length):
    return np.random.default_rng([seed, era, source]).normal(size=(length, DIM))


def observe(points, samples, ages):
    missed = np.zeros(len(points), dtype=int)
    exact = np.zeros(len(points))
    weak = 0
    proofs = 0
    for item, allowed, certificate in samples:
        matches = allowed[choices(points, item[3], item[-1])]
        if certificate:
            exact += np.log(np.where(matches, 1.-FLOOR+FLOOR/6., FLOOR/6.))
            proofs += 1
        elif not allowed.all() and allowed.any():
            missed += ~matches
            weak += 1
    assert 0<=proofs<=2
    ordinary = count_loglaw(weak, LEVELS, np.asarray(ages))[0][missed] if weak else np.zeros(len(points))
    return exact, exact + ordinary, weak, proofs


def move(cov, seed, era, samples, rates, use_ordinary, seen):
    """A finite-bank angular marginal-likelihood step, centered at its own proposal measure."""
    identity = np.eye(DIM)
    z = noise(seed, era, 173277, SIZE*2)
    angles = np.concatenate((normalized(z[:SIZE], identity), normalized(z[SIZE:], cov)))
    loglaw = angular_density(np.stack((identity,cov)), angles)
    logprior = loglaw[1] - np.logaddexp(loglaw[0],loglaw[1])
    cert, joint, weak, proofs = observe(angles*(BASE_WIDTH*np.sqrt(DIM)),samples,rates)
    assert proofs==2
    before = stable_prob(logprior)
    after = stable_prob(logprior + (joint if use_ordinary else cert))
    chol = np.linalg.cholesky(cov)
    h = np.linalg.solve(chol,angles.T).T
    h /= np.linalg.norm(h,axis=1,keepdims=True)
    grad = DIM * ((h.T * (after-before)) @ h)
    eig, axes = np.linalg.eigh((grad+grad.T)*.5)
    score = np.clip(eig,-1.6,1.6)
    step = RATE / np.sqrt(1.+seen/5.)
    proposal = chol @ ((axes*np.exp(step*score)) @ axes.T) @ chol.T
    level, directions = np.linalg.eigh(unit_trace(proposal))
    new = unit_trace((directions*np.clip(level,LOW,HIGH)) @ directions.T)
    eyes = (.985*new + .015*identity).round(10)
    bill = [len(angles), weak, float(1./(after@after)), float(np.linalg.norm(grad))]
    return eyes, [int(bill[0]),int(bill[1]),*np.round(bill[2:],8).tolist()]


def laws(shapes, item, seed, era, source):
    z = noise(seed,era,source,SIZE)
    z = np.concatenate((z,-z))
    reports=[]
    for cov in shapes:
        points = normalized(z,cov) * (BASE_WIDTH*np.sqrt(DIM))
        handles = choices(points,item[3],item[-1])
        counts = np.bincount(item[4][handles],minlength=6)
        reports.append((counts/len(points)).tolist())
    return reports


def feature_matrix(shapes, trust, opening, seen, era):
    values=[]
    base = np.asarray(opening[0])
    for cov, evidence, row in zip(shapes,trust,opening,strict=True):
        vals = np.linalg.eigvalsh(cov)
        rank = np.sort(row)
        values.append([1., evidence, float(seen)/PERIOD, era/19., float(vals[-1])/DIM,
                       float(vals[-3:].sum())/DIM, np.linalg.norm(cov-shapes[0])/DIM,
                       float(rank[-1]),float(rank[-1]-rank[-2]),
                       float(np.abs(np.asarray(row)-base).sum()/2.),
                       float(np.argmax(row) == np.argmax(base)), float(evidence*rank[-1])])
    x=np.asarray(values)
    return (x-x[:1]).round(9).tolist()


def select(arm, rec, seed, recipe):
    if not rec["eligible"] or arm==REFERENCE:
        return 0,[]
    if arm in (CERT,JOINT,ERASED):
        return (CERT,JOINT,ERASED).index(arm)+1,[]
    if arm==RANDOM:
        h=sha256(f"early-evidence-shape-v1:{seed}:{rec['clock']}".encode()).digest()
        return int.from_bytes(h[:8],"big") % 3,[]
    if arm==RULE:
        table=rec["trust"][:3]
        best=int(np.argmax(table))
        return (best if table[best]>.10 else 0),table
    assert arm==PRIMARY and recipe is not None
    scores=(np.asarray(rec["features"])[:3] @ np.asarray(recipe["coef"])).round(9)
    best=int(scores.argmax())
    return (best if scores[best]>recipe["margin"] else 0),scores.tolist()


class TransferState:
    """Persist two learned covariance parameters and prequential proof scores."""
    def __init__(self, seed):
        self.seed=seed
        self.cert=np.eye(DIM)
        self.joint=np.eye(DIM)
        self.trust=np.zeros(len(ACTIONS))
        self.seen=0

    def choose_inputs(self, actor, item, era, fresh):
        original=unit_trace(actor.chol@actor.chol.T)
        shapes=np.stack((original,correction(original,self.cert),correction(original,self.joint),np.eye(DIM))).round(10)
        distribution=laws(shapes,item,self.seed,era,8703)
        score=self.trust.tolist()
        return {"clock":era*PERIOD,"eligible":bool(fresh and self.seen>=MIN_SEEN),"fresh":bool(fresh),
                "seen":self.seen,"shapes":shapes.tolist(),"trust":score,"prior_laws":distribution,
                "features":feature_matrix(shapes,score,distribution,self.seen,era)}

    def seal(self, actor, era, fresh, forecast, rate):
        if not fresh:
            return None
        before=self.stamp()
        self.cert,cost_a = move(self.cert,self.seed,era,actor.samples,rate,False,self.seen)
        self.joint,cost_b = move(self.joint,self.seed,era,actor.samples,rate,True,self.seen)
        self.seen+=1
        if forecast is not None:
            p=np.asarray(forecast)
            loss=np.log((1.-FLOOR)*p+FLOOR/6.)
            self.trust=(.84*self.trust+np.clip(loss-loss[0],-.60,.60)).round(10)
        return {"old":before,"new":self.stamp(),"cost":[cost_a,cost_b]}

    def stamp(self):
        return {"seen":self.seen,"cert":self.cert.tolist(),"joint":self.joint.tolist(),
                "trust":self.trust.tolist()}

    def restore(self, doc):
        self.seen=doc["seen"]
        self.cert=np.asarray(doc["cert"])
        self.joint=np.asarray(doc["joint"])
        self.trust=np.asarray(doc["trust"])


def install(actor, cov):
    """Use the same latent draws and preserve the original trace and mixture assignments."""
    group=actor.group==0
    old=actor.chol
    natural=np.linalg.solve(old,(actor.points[group]-actor.prior_mean).T).T
    chol=np.linalg.cholesky(cov*(np.trace(old@old.T)/DIM))
    actor.points[group]=(actor.prior_mean+natural@chol.T).round(8)
    actor.chol=chol


def fit(histories):
    cases=[a for h in histories for a in h["interventions"]]
    data=np.asarray([a["record"]["features"][:3] for a in cases])
    results=np.asarray([a["values"] for a in cases])
    y=results[:,:3]-results[:,:1]
    fold=np.asarray([(i//3)%4 for i,h in enumerate(histories) for _ in h["interventions"]])
    index=np.arange(len(cases))

    def coefficients(subset, penalty):
        train=data[subset].reshape(-1,data.shape[-1])
        score=(y[subset]@OBJECTIVE).reshape(-1)
        return estimate(train,score,penalty).round(9)

    def prediction(coef, chosen, margin):
        scores=(data[chosen]@coef).round(9)
        idx=scores.argmax(axis=1)
        return np.where(scores[np.arange(len(idx)),idx]>margin,idx,0)

    def scored(mask, acts):
        by=y[index[mask],acts]
        return [int(np.count_nonzero(acts)),*by.sum(axis=0).tolist()]

    def tune(mask):
        records=[]
        for ridge in RIDGES:
            models=[(mask & (fold==i),coefficients(mask & (fold!=i),ridge))
                    for i in range(4) if (mask & (fold==i)).any()]
            for margin in MARGINS:
                moves=np.zeros(len(cases),dtype=int)
                for active,co in models:
                    moves[active]=prediction(co,active,margin)
                result=scored(mask,moves[mask])
                value=round(float(np.asarray(result[1:])@OBJECTIVE),8)
                records.append([value,sum(result[1:4]),-result[4],-result[0],margin,ridge,result])
        return max(records),records

    used=np.ones(len(cases),dtype=bool)
    outer=np.zeros(len(cases),dtype=int)
    nested=[]
    for i in range(4):
        actual=fold==i
        chosen,_=tune(~actual)
        margin,ridge=chosen[4:6]
        outer[actual]=prediction(coefficients(~actual,ridge),actual,margin)
        nested.append([i,margin,ridge,scored(actual,outer[actual])])
    frozen,grid=tune(used)
    margin,ridge=frozen[4:6]
    return {"coef":coefficients(used,ridge).tolist(),"ridge":ridge,"margin":margin,
            "outer":scored(used,outer),"nested":nested,"grid":grid,"cases":len(cases)}
