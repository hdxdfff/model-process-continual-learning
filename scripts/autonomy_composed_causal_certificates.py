"""Fit compact-head and receipt-timing aware purchases on legal paired suffixes."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.autonomy_composed_causal_refresh import FIXED, MARGINS, RIDGES, Suffix, predicted, regress, replay_anchors, transplant
from scripts.autonomy_composed_passage import PUBLIC, first_passage
from scripts.autonomy_composed_posterior import choices, score_set
from scripts.autonomy_composed_rank import CLOCK, DELAY, PERIOD, TARGET, example, independent_answer, stamp
from scripts.autonomy_composed_refresh_schedule import MASS, WIDTH, support
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read


PRICE_OF_WAIT = .25
FIELDS = ("passage_immediate","passage_later","passage_accuracy","passage_receipts",
          "compact_proxy_accuracy","compact_visible_accuracy","outcome_entropy")


def ballots(actor, menu, public, clock):
    fields,tie,codes=PUBLIC
    query=example(public)
    fields=np.concatenate((fields,query[3][None]))
    tie=np.concatenate((tie,query[-1][None]))
    codes=np.concatenate((codes,query[4][None]))
    points,mass=actor.points,actor.weights()
    exact=np.take_along_axis(codes,choices(points,fields,tie),axis=1)
    baseline=first_passage(actor,menu,clock)[1:]
    rule=int(baseline[:,-2].argmin())
    rows=[]
    for case,passage in zip(menu,baseline,strict=True):
        winners=choices(points,case[3],case[-1])
        probability=np.bincount(winners,weights=mass,minlength=6)
        score=np.zeros(len(fields))
        for outcome in np.flatnonzero(probability>0):
            subset=mass*(winners==outcome)
            compressed=reduced_support(points,subset/probability[outcome],WIDTH)
            decision=score_set(compressed,MASS,fields,tie,codes)
            score+=(exact==decision[:,None])@subset
        entropy=float(-probability@np.log(np.maximum(probability,1e-40)))
        rows.append([passage[0],passage[3],passage[-3],passage[-2],float(score[:-1].mean()),float(score[-1]),entropy])
    return rule,np.round(np.asarray(rows),9)


class CertificateSuffix(Suffix):
    def buy(self, clock):
        if clock != self.intervention:
            return super().buy(clock)
        cards=self.world["offer"][str(clock)]
        choice=self.option
        card=cards[choice]
        verdict=independent_answer(card,self.truth)
        self.learner.certify_raw(example(card),verdict)
        self.certificates+=1
        self.cost+=1
        self.train(clock,"certificate",support(self.learner),paid=choice,card=stamp(card),verdict=verdict)
        return choice,verdict

    def panel(self, era, closed=False):
        rows,ties,codes,truth=self.judgement
        predictions=score_set(np.asarray(self.coefficients[self.active]),MASS,rows,ties,codes)
        return int((predictions==truth).sum())


def at_purchase(run, clock):
    if clock%PERIOD not in CLOCK:
        return None
    base=transplant(run,CertificateSuffix)
    if clock in base.pending:
        base.learner.observe(clock-DELAY,base.pending[clock])
    choices_now=run.world["offer"][str(clock)]
    menu=[example(q) for q in choices_now]
    public=run.world["tasks"][clock]
    rule,legal=ballots(base.learner,menu,public,clock)
    era=clock//PERIOD
    cards=run.world["panel"][era]
    observed=[example(c) for c in cards]
    rows,ties,codes=(np.stack([q[i] for q in observed]) for i in (3,5,4))
    truth=[independent_answer(c,run.truth) for c in cards]
    labels=[]
    for option in range(len(menu)):
        branch=transplant(run,CertificateSuffix)
        branch.judgement=(rows,ties,codes,np.asarray(truth))
        branch.intervention,branch.option=clock,option
        branch.write_timing=FIXED
        for t in range(clock,(era+1)*PERIOD):
            branch.step(t)
        reached=branch.milestones[era]
        answers=[[r[0],r[1],r[2],r[3],r[4],r[5],r[6]] for r in branch.rows]
        labels.append({"option":option,"first":sum(r[1]==r[2] for r in answers),
                       "arrival":reached,"cost":reached[-1] if reached else PERIOD+len(CLOCK),"rows":answers})
    return {"clock":clock,"seed":run.seed,"rule":rule,"features":legal.tolist(),"labels":labels}


def cohort(ledger, offset):
    rows=[q for q in ledger["rows"] if q["clock"]%PERIOD==offset]
    seeds=np.asarray([q["seed"] for q in rows])
    owner=np.asarray([q["rule"] for q in rows])
    cases=np.arange(len(rows))
    x=np.asarray([q["features"] for q in rows])
    x=x-x[cases,owner,None,:]
    first=np.asarray([[a["first"] for a in q["labels"]] for q in rows])
    cost=np.asarray([[a["cost"] for a in q["labels"]] for q in rows])
    first=first-first[cases,owner,None]
    saved=cost[cases,owner,None]-cost
    return seeds,owner,x,first,saved


def fit(ledger):
    profile={}
    for offset in CLOCK:
        seeds,owner,x,first,saved=cohort(ledger,offset)
        source=first+PRICE_OF_WAIT*saved
        cases=np.arange(len(owner))
        grids=[]
        for ridge in RIDGES:
            hold=np.zeros(x.shape[:2])
            for seed in np.unique(seeds):
                test=seed==seeds
                train=regress(x[~test].reshape(-1,x.shape[-1]),source[~test].reshape(-1),ridge)
                hold[test]=predicted(train,x[test])
            hold=hold-hold[cases,owner,None]
            best=hold.argmax(axis=1)
            score=hold[cases,best]
            for margin in MARGINS:
                pick=np.where(score>=margin,best,owner)
                grids.append((float(source[cases,pick].sum()),ridge,margin,
                              int(first[cases,pick].sum()),int(saved[cases,pick].sum()),int(np.count_nonzero(pick!=owner))))
        reward,ridge,margin,up,less,choices=max(grids)
        profile[str(offset)]={"ridge":ridge,"margin":margin,"cv_utility":reward,"cv_first":up,
                              "cv_saved":less,"cv_changes":choices,"oracle_first":int(first.max(axis=1).sum()),
                              "oracle_saved":int(saved.max(axis=1).sum()),"cases":len(owner),
                              "regression":regress(x.reshape(-1,x.shape[-1]),source.reshape(-1),ridge)}
    return {"source":ledger["parent"],"fields":list(FIELDS),"wait_weight":PRICE_OF_WAIT,"slots":profile}


def choose(recipe, clock, rule, matrix):
    profile=recipe["slots"][str(clock%PERIOD)]
    values=predicted(profile["regression"],matrix-matrix[rule])
    values=np.round(values-values[rule],8)
    best=int(values.argmax())
    changed = profile["cv_utility"]>0 and values[best]>=profile["margin"]
    return (best if changed else rule),values.tolist()


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("parent","ledger","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    rows=replay_anchors(args.parent,at_purchase)
    if args.replay:
        assert rows==read(args.ledger)
    else:
        store(args.ledger,rows)
    result=fit(rows)
    store(args.out,result)
    print({k:{a:b for a,b in v.items() if a!="regression"} for k,v in result["slots"].items()},flush=True)
