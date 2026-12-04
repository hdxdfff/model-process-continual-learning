"""Regrade first responses, host work and cold retention from new trajectories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import PARTICLES
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, stamp
from scripts.autonomy_composed_receipt_model import LEVELS, WEIGHT
from scripts.autonomy_composed_refresh_schedule import FIXED, MASS, WIDTH
from scripts.autonomy_conditional_lattice import BOUND, ROUNDS
from scripts.autonomy_consolidation_timing import AUDIT_SIZE
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_hidden_rank_bank import STEPS, ZERO, binding
from scripts.run_autonomy_lattice_refit import ARMS, CONTROLS, PRIMARY, REFERENCE, REFITS, closed_history, inputs
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_composed_scoped_ordinal import feedback
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS, tally
from scripts.verify_autonomy_verified_value_replay import ci, read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess, posterior_for


CAP = PERIOD + len(CLOCK)


def check_archive(arm, record, draw, seed, world, truth, selected=None):
    end = record["terminal"]
    assert end["lattice_mode"] == arm and len(record["mid"]) == 64 and not end["readout"]
    reads = end["simulated_output"]
    rows = record["rows"]
    writes = {node["clock"]:node for node in record["events"] if "write" in node}
    commits = {node["clock"]:node for node in record["events"] if "published_sha" in node}
    assert len(writes)==4*EPOCHS and len(commits)==len(reads)==EPOCHS
    assert set(writes)=={t for t in range(STEPS) if t%PERIOD in (*CLOCK,*FIXED)}
    assert record["actions"]==[[row[0],row[4],row[4],None] for row in rows if row[4] is not None]
    prior = np.asarray([WEIGHT.tolist(),*end["agent"]["receipt_model"]["trace"]])
    used, stalls, weak = 0, 0, 0
    work = np.zeros(5,dtype=np.int64)
    probes,erased,keys,published=[],[],[],[]
    for clock,row in enumerate(rows):
        era,step=divmod(clock,PERIOD)
        if step==0:
            weak=0
        if clock>=DELAY:
            source=clock-DELAY
            card=world["tasks"][source]
            if card["date"]==era:
                accepted=[(entry[-1]==rows[source][1])==row[3] for entry in card["table"]["rows"]]
                weak+=int(any(accepted) and not all(accepted))
        if step in REFITS:
            event=writes[clock]
            assert event["weak_processed"]==weak
            valid,moves,tries,masked,moved=event["lattice_work"]
            if valid:
                assert valid<=3*PARTICLES and moves==ROUNDS*2*7*PARTICLES
                assert moves<=tries<=moves*(2*BOUND+1) and masked==tries*weak
                assert 0<=moved<=moves
            else:
                assert moves==tries==masked==moved==0
            requested = (arm!=REFERENCE) if selected is None else selected[clock]
            assert event["used_lattice"]==bool(valid and requested)
            work+=event["lattice_work"]
            used+=int(event["used_lattice"])
            stalls+=int(not valid)
        if step==PERIOD-1:
            key=scope(world["panel"][era][0])
            keys.append(key)
            last=era*PERIOD+REFITS[-1]
            points=np.asarray(reads[key])
            assert points.shape==(WIDTH,7)
            expected=stamp(points.tolist())
            assert expected==end["published_hashes"][key]==writes[last]["prediction_sha"]==commits[clock]["published_sha"]
            mass=MASS.copy()
            rate=float(prior[era]@LEVELS)
            for t in range(last+1,clock+1):
                card=world["tasks"][t-DELAY]
                if card["date"]==era:
                    mass=posterior_for(card,points,rows[t-DELAY][1],rows[t][3],mass,rate,1.)[0]
            np.testing.assert_allclose(mass,end["published_mass"][key],atol=2e-12,rtol=0.)
            value=assess(world["panel"][era],points,mass,truth)
            assert value==row[6]==end["released"][str(era)]
            check=witness(draw,seed,era,world["tasks"][era*PERIOD])
            probes.append(assess(check,points,mass,truth))
            erased.append(assess(check,np.asarray(ZERO),mass,truth))
            published.append(value)
    assert keys==end["slots"] and record["closed"]==published
    return {"probes":probes,"erased":erased,"keys":keys,"used":used,"fallbacks":stalls,"work":work.tolist(),
            "writes":len(writes),"weight_updates":end["weight_updates"]}


def one(root,cfg,draw,metadata,replay):
    seed=metadata["seed"]
    p=root/f"run-{seed}.json.gz"
    assert sha(p)==metadata["file"]
    data=load_gzip(p)
    world,truth,errors=binding(draw,seed)
    assert set(data)==set(ARMS)
    result={}
    for arm,record in data.items():
        if replay:
            assert closed_history(cfg,draw,seed,arm)==record
        tally_data,terms=tally(record["rows"],world,truth,errors)
        assert terms==record["milestones"]
        late=sum(row[1]==row[2] and card["date"]==row[0]//PERIOD and row[0]%PERIOD>=CLOCK[1]
                 for row,card in zip(record["rows"],world["tasks"],strict=True))
        result[arm]={"tally":tally_data,"milestone":terms,"late":late}
        if arm not in CONTROLS:
            result[arm]|=check_archive(arm,record,draw,seed,world,truth)
    print("Independently graded lattice decisions and private banks",seed,flush=True)
    return {"seed":seed,"error_count":len(errors),"cohort":"paired-lattice-held","arms":result}


def report(root,cfg,rows,out,arms=ARMS,primary=PRIMARY,reference=REFERENCE):
    index=samples_by_history(rows,cfg["bootstrap"])
    data={arm:[r["arms"][arm] for r in rows] for arm in arms}
    totals={key:np.asarray([r["tally"]["first"] for r in hist]) for key,hist in data.items()}
    fees={key:np.asarray([sum(r["milestone"][e][1] if r["milestone"][e] else CAP for e in SHIFTS)
                          for r in hist]) for key,hist in data.items()}
    controls=tuple(a for a in arms if a!=primary)
    best=max(controls,key=lambda a:int(totals[a].sum()))
    fee_ref=min(controls,key=lambda a:int(fees[a].sum()))
    n=len(rows)*STEPS

    def effect(values,denom):
        return ci(100.*values[index].sum(axis=1)/denom,100.*values.sum()/denom)

    result={}
    for arm,hist in data.items():
        cell={"first":[int(totals[arm].sum()),n],"strongest":effect(totals[arm]-totals[best],n),
              "reference":effect(totals[arm]-totals[reference],n),
              "late":sum(r["late"] for r in hist),"old":[sum(r["tally"][f"old_{x}"] for r in hist)
                                                         for x in ("correct","tasks")],
              "censored_fees":int(fees[arm].sum()),"paid":sum(r["tally"]["paid"] for r in hist),
              "strongest_fees":feedback(hist,data[best],index,SHIFTS),
              "reference_fees":feedback(hist,data[reference],index,SHIFTS),
              "minimum_fees":feedback(hist,data[fee_ref],index,SHIFTS)}
        if arm not in CONTROLS:
            panel=np.asarray([r["probes"] for r in hist])
            base=np.asarray([r["probes"] for r in data[reference]])
            erase=np.asarray([r["erased"] for r in hist])
            d=(panel-base)[:,:-1]
            i,j=map(int,np.unravel_index(d.argmin(),d.shape))
            cell|={"old_witness":[int(panel[:,:-1].sum()),d.size*AUDIT_SIZE],
                   "old_effect":effect(d.sum(axis=1),d.size*AUDIT_SIZE),
                   "worst":{"seed":rows[i]["seed"],"contract":hist[i]["keys"][j],
                            "scores":[int(panel[i,j]),int(base[i,j])]},
                   "erasure":effect((panel-erase).sum(axis=1),panel.size*AUDIT_SIZE),
                   "recoveries":len(hist),"work":np.asarray([r["work"] for r in hist]).sum(axis=0).tolist(),
                   **{k:sum(r[k] for r in hist) for k in ("used","writes","fallbacks","weight_updates")}}
        result[arm]=cell
        print(arm,cell["first"],cell["late"],cell["censored_fees"],cell["old"],cell.get("old_witness"),flush=True)
    most=np.maximum.reduce([totals[a][index].sum(axis=1) for a in controls])
    least=np.minimum.reduce([fees[a][index].sum(axis=1) for a in controls])
    first=100.*(totals[primary][index].sum(axis=1)-most)/n
    saving=100.*(1.-fees[primary][index].sum(axis=1)/least)
    durable(out,{"input":sha(root/"input.json"),"best":best,"fee_reference":fee_ref,"arms":result,"histories":rows,
                 "first_joint":ci(first,100.*(totals[primary].sum()-totals[best].sum())/n),
                 "saving_joint":ci(saving,100.*(1.-fees[primary].sum()/fees[fee_ref].sum()))})


def run(root,library,out,workers):
    cfg,draw=inputs(root,library)
    records=read(root/"capture.json")["history"]
    assert [r["seed"] for r in records]==draw["seeds"]
    n=len(records)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(one,[root]*n,[cfg]*n,[draw]*n,records,[library is not None]*n))
    report(root,cfg,rows,out)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--library",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    run(a.root,a.library,a.out,a.jobs)
