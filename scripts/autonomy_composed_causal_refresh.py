"""Fit refresh timing from paired suffixes with independently generated feedback."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import DELAY, PERIOD, stamp
from scripts.autonomy_composed_refresh_schedule import FIXED, GATE_CARDS, GATE_CODES, GATE_TIES, MASS, WINDOWS, support
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_rank import store
from scripts.run_autonomy_composed_scoped_ordinal import GATE, teacher
from scripts.run_autonomy_hidden_rank_bank import FullDriver, MID, STEPS, binding, inputs
from scripts.verify_autonomy_hidden_rank_bank import Replay
from scripts.verify_autonomy_composed_scoped_ordinal import verify_replayed_record
from scripts.verify_autonomy_verified_value_replay import read, sha


PARENT_ARM = "fixed-refresh"
OFFSETS = ((5,6,7),(12,17,22))
RIDGES = (.25,1.,4.,16.,64.)
MARGINS = (.05,.20,.45,.75)
FIELDS = (
    "epoch_fraction", "soft_improvement", "old_regret", "new_regret",
    "policy_disagreement", "row_separation", "top_confidence", "posterior_effective_mass",
)
ACTIVE_STATE = ("epoch","active","certificates","cost","pending","slots","coefficients",
                "released","milestones","write_windows")


def features(actor, deployed):
    fresh = support(actor)
    old,new = (score_set(x,MASS,GATE_CARDS,GATE_TIES,GATE_CODES) for x in (np.asarray(deployed),fresh))
    law = teacher(actor,GATE)
    rows = np.arange(len(law))
    best = np.max(law,axis=1)
    separation = np.sort(law,axis=1)[:,-2]
    previous = law[rows,old]
    updated = law[rows,new]
    mass = actor.weights()
    return np.round([
        actor.epoch/19., np.mean(updated-previous), np.mean(best-previous), np.mean(best-updated),
        np.mean(new!=old), np.mean(best-separation), np.mean(best), 1./(len(mass)*(mass@mass)),
    ],9)


class Suffix(FullDriver):
    """Run a compact numerical output surrogate and score new receipts branch by branch."""

    def call(self, command, **fields):
        if command == "fit":
            return {"support":fields["support"],"max_error":0.}
        assert command=="commit"
        position = fields["slot"]
        slots = self.slots.copy()
        retired, slots[position] = slots[position], self.active
        return {"evicted":retired,"slots":slots,"support":self.coefficients[self.active]}

    def panel(self, era, closed=False):
        # Interim auditor scores never enter a learning or timing rule.
        return 0


def transplant(run, factory=Suffix):
    branch = factory(run.seed,PARENT_ARM,run.world,run.truth,run.faults,run.recipe,None)
    for field in ACTIVE_STATE:
        setattr(branch,field,deepcopy(getattr(run,field)))
    state = run.learner.save()
    branch.learner.restore(state)
    assert branch.learner.save()==state
    return branch


def paired_suffixes(run, clock, window):
    offset=clock%PERIOD
    assert offset==WINDOWS[window][0]
    profile=transplant(run)
    arrival=profile.pending[clock]
    profile.learner.observe(clock-DELAY,arrival)
    x=features(profile.learner,profile.coefficients[profile.active]).tolist()
    labels=[]
    for action in OFFSETS[window]:
        branch=transplant(run)
        schedule=list(FIXED)
        schedule[window]=action
        branch.write_timing=tuple(schedule)
        for t in range(clock,clock-offset+PERIOD):
            branch.step(t)
        receipt_log=[[r[0],r[3],r[4],r[5]] for r in branch.rows]
        answers=[[r[0],r[1],r[2]] for r in branch.rows]
        labels.append({"write":action,"correct":sum(row[1]==row[2] for row in answers),
                       "feedback":receipt_log,"answers":answers,"receipt_sha":stamp(receipt_log)})
    return {"seed":run.seed,"clock":clock,"window":window,"features":x,"labels":labels}


def replay_anchors(root, sample):
    cfg,draw=inputs(root)
    ledger=[]
    roots={}
    for seed in draw["seeds"]:
        previous=None
        for part,start,end in ((0,0,MID),(1,MID,STEPS)):
            name=f"run-{seed}-{PARENT_ARM}-{part}.json.gz"
            original=load_gzip(root/name)
            roots[name]=sha(root/name)
            replay=Replay(original["rpcs"])
            run=FullDriver(seed,PARENT_ARM,*binding(draw,seed),cfg,replay)
            if previous is None:
                assert run.call("reset") is True
            else:
                run.restore(previous["state"])
                assert run.call("restore",name=f"{seed}-{PARENT_ARM}-{start}")==run.coefficients
            for clock in range(start,end):
                result = sample(run,clock)
                if result is not None:
                    ledger.append(result)
                run.step(clock)
            state=run.checkpoint()
            weights=run.call("save",name=f"{seed}-{PARENT_ARM}-{end}")
            assert run.call("audit",erase=False)==run.coefficients
            assert all(not np.count_nonzero(v) for v in run.call("audit",erase=True).values())
            panel=[run.panel(e,closed=True) for e in range(end//PERIOD)]
            replay.consumed()
            check={"seed":seed,"arm":PARENT_ARM,"part":part,"rows":run.rows,"events":run.events,"rpcs":run.rpcs,
                   "state":state,"weights":weights,"panel":panel,"peak":run.peak}
            verify_replayed_record(check,original)
            previous=original
        print("Branched closed history",seed,flush=True)
    return {"parent":sha(root/"input.json"),"files":roots,"rows":ledger}


def collect(root):
    def sample(run, clock):
        for window,(low,_high) in enumerate(WINDOWS):
            if clock%PERIOD==low:
                return paired_suffixes(run,clock,window)
        return None
    return replay_anchors(root,sample) | {"fields":list(FIELDS),"offsets":[list(x) for x in OFFSETS]}


def regress(x, y, ridge):
    center=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),1e-7)
    design=(x-center)/scale
    intercept=y.mean(axis=0)
    coefficients=np.linalg.solve(design.T@design+ridge*np.eye(x.shape[-1]),design.T@(y-intercept))
    return {"center":np.round(center,10).tolist(),"scale":np.round(scale,10).tolist(),
            "mean":np.round(intercept,10).tolist(),"weights":np.round(coefficients,10).tolist()}


def predicted(profile, values):
    center,scale,mean,weights=(np.asarray(profile[k]) for k in ("center","scale","mean","weights"))
    return np.round((np.asarray(values)-center)/scale@weights+mean,8)


def choose(fit, window, values):
    profile=fit["windows"][window]
    estimates=predicted(profile["regression"],values)
    estimates[1]=0.
    pick=int(estimates.argmax())
    if estimates[pick]<profile["margin"]:
        pick=1
    return OFFSETS[window][pick],estimates.tolist()


def fit(ledger):
    assert ledger["fields"]==list(FIELDS) and ledger["offsets"]==[list(x) for x in OFFSETS]
    saved=[]
    for window in range(len(OFFSETS)):
        rows=[row for row in ledger["rows"] if row["window"]==window]
        seeds=np.asarray([row["seed"] for row in rows])
        x=np.asarray([row["features"] for row in rows])
        score=np.asarray([[v["correct"] for v in row["labels"]] for row in rows])
        gain=score-score[:,1,None]
        candidates=[]
        for ridge in RIDGES:
            hold=np.zeros_like(gain,dtype=float)
            for seed in np.unique(seeds):
                test=seeds==seed
                hold[test]=predicted(regress(x[~test],gain[~test],ridge),x[test])
            hold[:,1]=0.
            best=hold.argmax(axis=1)
            value=hold[np.arange(len(hold)),best]
            for margin in MARGINS:
                actions=np.where(value>=margin,best,1)
                assigned=gain[np.arange(len(hold)),actions]
                candidates.append((int(assigned.sum()),ridge,margin,int(np.count_nonzero(actions!=1))))
        gain_cv,ridge,margin,changed=max(candidates)
        saved.append({"ridge":ridge,"margin":margin,"cv_delta":gain_cv,"cv_changes":changed,
                      "oracle_delta":int(gain.max(axis=1).sum()),"fixed_delta":gain.sum(axis=0).tolist(),
                      "cases":len(rows),"regression":regress(x,gain,ridge)})
    return {"parent":ledger["parent"],"fields":list(FIELDS),"windows":saved}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path,required=True)
    parser.add_argument("--ledger",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    ledger=collect(args.parent)
    if args.replay:
        assert ledger==read(args.ledger)
    else:
        store(args.ledger,ledger)
        ledger=read(args.ledger)
    fitted=fit(ledger)
    store(args.out,fitted)
    print(fitted["windows"],flush=True)
