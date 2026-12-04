"""Integrate honest queued bits over the joint rule and corruption posterior."""

import numpy as np

from scripts.autonomy_composed_passage import POPULATION, PUBLIC, TAIL
from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_composed_rank import DELAY
from scripts.autonomy_composed_receipt_model import count_loglaw, mismatch


def receipt_passage(actor, menu, clock):
    points=actor.points
    known=actor.weak_history()
    if known is None:
        rates=np.broadcast_to(actor.prior,(len(points),len(actor.rates)))
    else:
        _,probability=count_loglaw(len(known[0]),actor.rates,actor.prior)
        rates=probability[mismatch(points,known)]
    alive=actor.weights()[:,None]*rates
    fields,offsets,codes=PUBLIC
    labels=np.take_along_axis(codes,choices(points,fields,offsets),axis=1).T
    ballots=np.eye(6)[labels].reshape(len(points),-1)
    queue=[]
    for sent,(item,answer) in sorted(actor.pending.items()):
        assert sent<clock<sent+DELAY
        if item is None or item[0]!=actor.epoch:
            queue.append(None)
        else:
            observed=item[4][choices(points,item[3],item[-1])]==answer
            queue.append(np.where(observed[:,None],1.-actor.rates,actor.rates))
    assert len(queue)<DELAY

    def measure(joint):
        peak=np.zeros(joint.shape[:2])
        curve=[]
        for i in range(len(queue)+1):
            marginal=joint.sum(axis=-1)
            predicted=(marginal@ballots).reshape(-1,POPULATION,6).argmax(axis=2)
            hits=(predicted[:,None,:]==labels[None,:,:]).sum(axis=2)
            peak=np.maximum(peak,TAIL[hits])
            curve.append(float((peak*marginal).sum()))
            if i<len(queue) and queue[i] is not None:
                law=queue[i]
                joint=np.concatenate((joint*(1.-law),joint*law),axis=0)
                peak=np.concatenate((peak,peak),axis=0)
        assert abs(float(joint.sum())-1.)<1e-10
        assert np.min(np.diff(curve),initial=0.)>=-1e-10
        return [*curve,1.+sum(1.-x for x in curve[:-1])+4.*(1.-curve[-1])]

    scores=[]
    for item in menu:
        winners=choices(points,item[3],item[-1])
        mask=np.arange(6)[:,None]==winners
        scores.append(measure(mask[:,:,None]*alive))
    return np.round(np.asarray(scores),10)
