"""Learn a mixture of memory and noise models solely from released receipts."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from math import log
from pathlib import Path

import numpy as np

from scripts.autonomy_affine_receipt_graph import FORMS, LABELS
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, LOOKUP, STATES
from scripts.run_autonomy_protected_affine_control import CLEAN, NOISY, fixture_forms
from scripts.study_autonomy_affine_prefix_budget import affordable_code, marginal
from scripts.study_autonomy_affine_prefix_reserve import Reflow
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_proof_with_side_receipt import start
from scripts.verify_autonomy_affine_temporal_studies import update
from scripts.verify_autonomy_packed_verdict import digest, read

LABELS_MODEL=("archive","cache","refresh0","refresh1","refresh2")
WIDTH=len(ATOMS)
PARTS=len(LABELS_MODEL)
N=2*PARTS
RATES=((CLEAN,.10),(NOISY,.42))


def centers(prior,slots,retained):
    cache=np.full((3,WIDTH),1./WIDTH)
    for axis,part in enumerate(slots):
        if part in retained:
            cache[axis]*=.1
            cache[axis,ATOMS.index(tuple(retained[part]))]+=.9
    base=cache[np.arange(3)[:,None],STATES.T].prod(axis=0)
    cube=prior.reshape((WIDTH,)*3)
    changes=[np.broadcast_to(cube.mean(axis=axis,keepdims=True),cube.shape).ravel()
             for axis in range(3)]
    return np.stack((prior,base,*changes))


def rates(phase):
    a,b=RATES[int(phase>=10)]
    return np.r_[np.full(PARTS,a),np.full(PARTS,b)]


class Banks:
    """Keep exact proofs common to all models. Ordinary labels update model credibility."""
    def __init__(self,prior,slots,retained,phase,weights):
        initial=centers(prior,slots,retained)
        self.rows=np.tile(initial,(2,1))*np.asarray(weights)[:,None]
        self.rows/=self.rows.sum()
        self.rates=rates(phase)
        self.log_mass=0.
        self.events=0

    def apply(self,mask,ordinary):
        if ordinary:
            ratio=self.rates / (4*(1-self.rates))
            self.rows *= np.where(mask[None,:],(1-self.rates)[:,None],(ratio*(1-self.rates))[:,None])
        else:
            self.rows[:,~mask]=0.
        step=float(self.rows.sum())
        assert step>0.
        self.rows/=step
        self.log_mass+=log(step)
        self.events+=1

    def readout(self):
        return self.rows.sum(axis=0)

    def uncertainty(self,key):
        tags=LOOKUP[key]
        out=np.asarray([np.bincount(tags,weights=member,minlength=5) for member in self.rows])
        totals=out.sum(axis=1)
        channel=1.-1.25*self.rates
        next_symbol=out*channel[:,None]+(self.rates*totals/4.)[:,None]
        average=next_symbol.sum(axis=0)
        ratio=np.divide(next_symbol,totals[:,None]*average[None,:],
                        out=np.ones_like(next_symbol),where=(next_symbol>0.))
        # Information about which model is currently supported, in natural-log units.
        return float(np.sum(next_symbol*np.log(ratio)))


def stable_quote(actor,role):
    mass=marginal(actor.p,role).round(12)
    mass/=mass.sum()
    book,shape=affordable_code(mass,actor.limit-actor.receipts,actor.style)
    return book,shape,sum(len(path)*mass[k] for k,path in enumerate(book))


class MixtureActor(Reflow):
    def __init__(self,seed,core,params,rates,weights):
        super().__init__(seed,core,params,rates,(32,16,"short",False,False),None)
        self.weights=weights
        self.model=None
        self.phase_likelihood=[]
        self.acquired=defaultdict(int)

    def begin(self,phase,ports,retained,written):
        if self.model is not None:
            self.close_phase()
        super().begin(phase,ports,retained,written)
        self.model=Banks(self.p,ports,retained,phase,self.weights[int(phase>=10)])
        self.p=self.model.readout()

    def quote(self,role):
        return stable_quote(self,role)

    def close_phase(self):
        self.phase_likelihood.append({
            "phase":self.cycle,"events":self.model.events,"log_mass":round(self.model.log_mass,8),
            "model_mass":self.model.rows.sum(axis=1).round(8).tolist(),
        })

    def observe(self,arrivals):
        for stamp,old,form,x,value in arrivals:
            if stamp==self.cycle and not old:
                self.model.apply(LOOKUP[form,x]==value,True)
                self.archive.ordinary(form,x,value)
                self.p=self.model.readout()
                self.acquired["ordinary"]+=1

    def condition(self,allowed):
        self.model.apply(allowed,False)
        self.p=self.model.readout()
        self.acquired["paid"]+=1


def train_row(item,schedule):
    seed,trace=item
    # Slot identities are announced publicly. All predictive evidence below is taken
    # from the previously independently verified ledger, never an unreleased label.
    scopes=[tuple(c["slots"]) for c in fixture_forms(seed,DEV)]
    archive=[]
    cache={}
    result=[]
    for phase,(slots,cycle) in enumerate(zip(scopes,trace["cycles"],strict=True)):
        archive=[v for v in archive if phase-v[0]<=7]
        root=start(archive,phase,slots,cache,schedule)
        models=np.tile(centers(root,slots,{k:v[0] for k,v in cache.items()}),(2,1))
        models/=models.sum(axis=1,keepdims=True)
        measured=np.zeros(N)
        rate=rates(phase)
        events=0
        offer=None
        packet=bytearray((phase,*slots))
        for row in cycle["ticks"]:
            for stamp,old,form,x,value in row["arrivals"]:
                if stamp==phase and not old:
                    legal=LOOKUP[form,x]==value
                    models*=np.where(legal[None,:],(1.-rate)[:,None],(rate/4)[:,None])
                    mass=models.sum(axis=1)
                    assert np.all(mass>0)
                    measured+=np.log(mass)
                    models/=mass[:,None]
                    packet.extend((LABELS[form],x,value))
                    events+=1
            if "offer" in row:
                assert offer is None
                role,_,book=row["offer"]
                offer=(role,tuple(map(tuple,book)),())
            if "receipt" not in row:
                continue
            role,book,words=offer
            words+=row["receipt"],
            possible=tuple(k for k,path in enumerate(book) if path[:len(words)]==words)
            models[:,~np.isin(STATES[:,role],possible)]=0.
            mass=models.sum(axis=1)
            assert np.all(mass>0)
            measured+=np.log(mass)
            models/=mass[:,None]
            events+=1
            if len(possible)==1:
                index=possible[0]
                selected,atom,evicted=row["write"]
                assert selected==role and tuple(atom)==ATOMS[index]
                update(cache,phase,slots[role],atom,evicted)
                packet.extend((len(FORMS),role,index))
                offer=None
            elif len(words)==max(len(book[k]) for k in possible):
                assert "write" not in row
                offer=None
            else:
                offer=(role,book,words)
        assert offer is None
        assert cycle["stored"]==[[k,*cache[k]] for k in sorted(cache)]
        if len(packet)>4:
            archive.append(bytes(packet))
        result.append({"phase":phase,"events":events,"log_evidence":measured.round(8).tolist()})
    return {"seed":seed,"phases":result}


def solve(matrix):
    relative=np.exp(matrix-matrix.max(axis=1,keepdims=True))
    probabilities=np.full(N,1./N)
    for _ in range(256):
        credit=relative*probabilities
        estimate=(credit/credit.sum(axis=1,keepdims=True)).sum(axis=0)+1.
        probabilities=estimate/estimate.sum()
    return probabilities.round(10).tolist()


def uniform_models():
    balanced=np.tile(np.r_[.5,np.full(4,.125)],2)*.5
    noisy=np.zeros(N)
    noisy[PARTS]=1.
    drift=balanced.copy()
    drift[PARTS:]=0.
    drift*=2.
    return {"static":[balanced.tolist(),balanced.tolist()],
            "wide":[np.eye(N)[0].tolist(),noisy.tolist()],
            "drift":[drift.tolist(),drift.tolist()]}


def fit(rows):
    logs=np.asarray([[p["log_evidence"] for p in row["phases"]] for row in rows])
    def segment(data,era):
        return data[:,10*era:10*(era+1)].reshape((-1,N))
    folds=[]
    for fold in range(4):
        training=logs[np.arange(len(logs))%4!=fold]
        control=logs[fold::4]
        for era in (0,1):
            found=solve(segment(training,era))
            held=segment(control,era)
            likelihood=lambda w:float(np.logaddexp.reduce(held+np.log(np.maximum(w,1e-300)),axis=1).sum())
            fixed=uniform_models()["static"][era]
            folds.append({"fold":fold,"era":era,"phases":len(held),
                          "archive":round(float(held[:,0].sum()),8),
                          "static":round(likelihood(fixed),8),
                          "learned":round(likelihood(found),8)})
    return {"learned":[solve(segment(logs,j)) for j in (0,1)],"cross_validation":folds,
            "experts":[f"{kind}/{family}" for family in ("nominal","robust") for kind in LABELS_MODEL]}


def main():
    p=ArgumentParser(description=__doc__)
    for key in ("source","independent","calibration","training","fitted"):
        p.add_argument(key,type=Path)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    log,checked,cal=map(read,(a.source,a.independent,a.calibration))
    assert checked["results_sha"]==digest(a.source)
    assert log["calibration"]==digest(a.calibration)
    assert len(log["runs"])==len(set(log["seeds"]))==36
    source=zip(log["seeds"],(row["causal-floor-58"] for row in log["runs"]),strict=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(partial(train_row,schedule=cal["forecasts"]["calibrated-split"]),source))
    save_json(a.training,{"sha":digest(a.source),"seeds":log["seeds"],"rows":rows,
                         "calibration":digest(a.calibration)})
    found=fit(rows)|{"seeds":log["seeds"],"training":digest(a.training)}
    save_json(a.fitted,found)
    for era in (0,1):
        print("era",era,found["learned"][era],
              {k:round(sum(r[k] for r in found["cross_validation"] if r["era"]==era),5)
               for k in ("archive","static","learned")},flush=True)


if __name__=="__main__":
    main()
