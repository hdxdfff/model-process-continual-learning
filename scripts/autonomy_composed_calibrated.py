"""Calibrate model readouts from legal certificates and plan around pending weak evidence."""

import numpy as np

from scripts.autonomy_composed_acquisition import CAP, CLOCK, DELAY, PERIOD
from scripts.autonomy_composed_posterior import (
    AIR, FLOOR, PROXIES, TEMPERATURE, PosteriorStream, choices, example, stable_prob,
)


ARMS = {
    "zero-entropy": ("zero","entropy"),
    "fixed-entropy": ("fixed","entropy"),
    "zero-value": ("zero","value"),
    "fixed-value": ("fixed","value"),
    "calibrated-fixed": ("calibrated","fixed"),
    "calibrated-random": ("calibrated","random"),
    "calibrated-entropy": ("calibrated","entropy"),
    "calibrated-value": ("calibrated","value"),
    "calibrated-soft": ("calibrated","soft"),
    "calibrated-pending-paid": ("calibrated","pending-paid"),
    "zero-pending": ("zero","pending"),
    "calibrated-pending": ("calibrated","pending"),
}
CANDIDATE = "calibrated-pending"
ALPHA = np.asarray((-.32,-.12,0.,.12,.32))
PRIOR = np.asarray((.10,.16,.48,.16,.10))
ALPHA_DENOMINATOR = 250
DISCOUNT = .72
CALIBRATION_DECAY = .97
PART = 250


def row_direction(raw):
    z=np.asarray(raw,dtype=np.float64)
    assert z.shape==(6,) and np.isfinite(z).all()
    return np.clip((z-z.mean())/3.,-1.,1.)


def augmented(item, offset, direction):
    return (*item[:-1],np.round(item[-1]-offset*direction,10))


class CertificateCalibration:
    def __init__(self):
        self.margin=np.zeros(len(ALPHA))
        self.observations=0

    def weights(self):
        return stable_prob(np.log(PRIOR)+self.margin)

    def current(self):
        return int(np.rint((self.weights() @ ALPHA)*ALPHA_DENOMINATOR))

    @staticmethod
    def forecasts(actor, source, direction):
        low=source[3] @ actor.points.T-source[-1][:,None]
        hypotheses=low[None,:,:]+ALPHA[:,None,None]*direction[None,:,None]
        row=stable_prob(hypotheses.transpose(0,2,1)/TEMPERATURE)
        score=np.einsum("akj,k->aj",row,actor.weights())
        probability=(FLOOR+(1-FLOOR)*score)/(1+5*FLOOR)
        assert probability.shape==(len(ALPHA),6)
        return probability

    def learn(self, foreseen):
        assert np.all((0<foreseen)&(foreseen<1))
        self.margin=np.round(CALIBRATION_DECAY*self.margin+np.log(foreseen/foreseen[2]),10)
        self.observations+=1


def row_law(item,particles):
    return stable_prob(((item[3] @ particles.T-item[-1][:,None])/TEMPERATURE).T)


def waiting_laws(actor, now):
    """Predict the bits for already submitted current-era jobs from the lawful queue."""
    future=[]
    for source,(item,answer) in sorted(actor.pending.items()):
        if item is not None and item[0]==actor.epoch:
            assert source<now and source+DELAY>now
            p=row_law(item,actor.points)
            expected=p[:,item[4]==answer].sum(axis=1)
            future.append(AIR+(1-2*AIR)*expected)
    assert len(future)<=3
    laws=np.ones((1,len(actor.points)))
    for bit in future:
        laws=np.concatenate((laws*(1-bit),laws*bit),axis=0)
    assert np.max(np.abs(laws.sum(axis=0)-1))<1e-11
    return laws,len(future)


def value_tables(actor,menu,now):
    """Compute certificate value before and after scheduled current-era weak bits."""
    x,tie,codes=PROXIES
    pts=actor.points
    mass=actor.weights()
    labels=np.take_along_axis(codes,choices(pts,x,tie),axis=1)
    probes=np.eye(6)[labels].transpose(1,0,2).reshape(len(pts),-1)
    laws,pending=waiting_laws(actor,now)

    def score(members):
        # Each row is a joint probability over observations and latent rule.
        confidence=members @ probes
        return float(confidence.reshape(-1,len(x),6).max(axis=-1).sum(axis=0).mean())

    history=mass[None,:]*laws
    base_before=score(mass[None,:])
    base_after=score(history)
    before,after=[],[]
    for card in menu:
        predicted=(FLOOR+(1-FLOOR)*row_law(card,pts)).T/(1+5*FLOOR)
        before.append(score(predicted*mass)-base_before)
        conditional=(predicted[:,None,:]*history[None,:,:]).reshape(-1,len(pts))
        after.append(score(conditional)-base_after)
    current=np.maximum(0.,np.round(before,10))
    complement=np.maximum(0.,np.round(after,10))
    return current,np.round((1-DISCOUNT)*current+DISCOUNT*complement,10),pending


class ReadoutStream(PosteriorStream):
    def __init__(self,seed,arm,world,hidden,price,readouts):
        calibration,policy=ARMS[arm]
        super().__init__(seed,policy if policy in ("fixed","random","entropy","value") else "value",
                         world,hidden,price)
        self.name=arm
        self.trust=calibration
        self.policy=policy
        self.filter=CertificateCalibration()
        self.closed_alpha=[]
        self.calibration_log=[]
        self.query_log=[]
        self.max_bytes=0
        self.readouts=readouts
        self.directions={k:row_direction(v["logits"]) for k,v in readouts.items()}
        self.panel_directions=[np.stack([self.directions[f"panel:{e}:{i}"] for i in range(len(rows))])
                              if f"panel:{e}:0" in readouts else None
                              for e,rows in enumerate(world["panel"])]

    def active(self):
        if self.trust=="zero":
            return 0
        if self.trust=="fixed":
            return 30
        return self.filter.current()

    def coefficient(self,era):
        return self.closed_alpha[era] if era<len(self.closed_alpha) else self.active()

    def cost_state(self):
        # The old head's final flag byte stores the signed coefficient after publication.
        private=self.actor.bytes+len(ALPHA)*16+16
        assert private<=CAP
        self.max_bytes=max(self.max_bytes,private)

    def panel(self,era,erase=False):
        _,x,tie,codes,gold=self.panels[era]
        bias=np.round(tie-self.coefficient(era)/ALPHA_DENOMINATOR*self.panel_directions[era],10)
        return int((self.actor.result(era,x,bias,codes.argmax(axis=-1),erase)==gold).sum())

    def move(self, option=None):
        t=self.t
        era,offset=divmod(t,PERIOD)
        number=self.active()
        source=self.world["tasks"][t]
        if source["date"]>=0:
            coeff=self.coefficient(source["date"])
            self.samples[t]=augmented(example(source),coeff/ALPHA_DENOMINATOR,self.directions[f"main:{t}"])
        raw=self.world["offer"].get(str(t))
        predictions=None
        if raw is not None:
            bases=[example(card) for card in raw]
            directions=[self.directions[f"menu:{t}:{i}"] for i in range(len(bases))]
            menu=[augmented(item,number/ALPHA_DENOMINATOR,d) for item,d in zip(bases,directions,strict=True)]
            self.offers[t]=menu
            immediate,pending,count=value_tables(self.actor,menu,t)
            if self.policy in ("soft","pending","pending-paid"):
                value=immediate if self.policy=="soft" else pending
                chosen=int(value.argmax())
                gate=self.policy!="pending-paid" and value[chosen]<=self.actor.price[CLOCK.index(offset)]
                planned=-1 if gate else chosen
            else:
                planned=self.actor.buy(menu,t)
            if option is not None:
                planned=option
            if planned>=0:
                predictions=self.filter.forecasts(self.actor,bases[planned],directions[planned])
                exposure=self.filter.weights()
            self.query_log.append([t,planned,number,count,immediate.tolist(),pending.tolist()])
            option=planned
        if offset==PERIOD-1:
            assert len(self.closed_alpha)==era
            self.closed_alpha.append(number)
        scores=super().move(option)
        if predictions is not None:
            card=self.offers[t][option]
            result=self.records[-1][-1]
            winner=int(np.nonzero(card[4]==result)[0][0])
            before=predictions[:,winner]
            self.filter.learn(before)
            self.calibration_log.append([t,option,result,number,self.active(),before.tolist(),float(exposure @ before)])
        self.cost_state()
        return scores

    def snapshot(self):
        return super().snapshot()|{"calibration":self.filter.margin.tolist(),
                                  "cert_updates":self.filter.observations,
                                  "closed_alpha":self.closed_alpha.copy(),"physical_peak":self.max_bytes}

    def restore(self,snapshot):
        super().restore(snapshot)
        self.filter.margin=np.asarray(snapshot["calibration"])
        self.filter.observations=snapshot["cert_updates"]
        self.closed_alpha=snapshot["closed_alpha"].copy()
        self.max_bytes=snapshot["physical_peak"]

    def finish(self):
        stats=super().finish()
        assert self.filter.observations==stats["cost"].get("paid",0)
        return stats|{"calibration":self.calibration_log,"queries":self.query_log,"closed_alpha":self.closed_alpha,
                      "calibration_state":self.filter.margin.tolist(),"physical_peak":self.max_bytes}
