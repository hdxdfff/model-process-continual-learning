"""Validate lineage, lawful late receipt arithmetic, and held development outcomes."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import choices, score_set
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, independent_answer, stamp
from scripts.autonomy_composed_receipt_model import LEVELS, WEIGHT
from scripts.autonomy_composed_refresh_schedule import FIXED, MASS, WIDTH
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_hidden_rank_bank import STEPS, binding
from scripts.run_autonomy_versioned_receipt_learning import (
    ARMS, LATE, LATE_TEMPER, LEARNED, NUMERIC, PRIMARY, REUSE, REUSE_LEVEL, evaluate, inputs,
)
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_composed_scoped_ordinal import feedback
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS, tally
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


def assess(panels, learned, mass, truth):
    examples = [example(card) for card in panels]
    data = [np.stack([r[i] for r in examples]) for i in (3, 5, 4)]
    observed = score_set(learned, mass, *data)
    return sum(int(p == independent_answer(card, truth)) for p, card in zip(observed, panels, strict=True))


def posterior_for(doc, support, observed_answer, observed_result, mass, error, power):
    row = example(doc)
    scores = row[3] @ support.T - row[-1][:, None]
    agrees = row[4][scores.argmax(axis=0)] == observed_answer
    probability = float(error + (1.-2.*error) * sum(w for w, a in zip(mass, agrees, strict=True) if a))
    values = np.asarray([w * ((1. - error if a == observed_result else error) ** power)
                         for a, w in zip(agrees, mass, strict=True)])
    return values / sum(values), agrees.any() and not agrees.all(), probability


def parameter_check(record, arm, world, truth):
    state = record["terminal"]
    archive = state["simulated_output"]
    log = record["rows"]
    events = record["events"]
    snapshots = [scope(p[0]) for p in world["panel"]]
    support = {k: np.asarray(v) for k,v in archive.items()}
    targets = {key: state["released"][str(era)] for era,key in enumerate(snapshots)}
    assert set(snapshots) == set(state["published_mass"]) == set(support)
    assert state["slots"] == snapshots and not state["readout"] and len(record["mid"])==64
    assert all(v.shape == (WIDTH, 7) for v in support.values())
    assert all(state["published_hashes"][k] == stamp(archive[k]) for k in snapshots)
    plans = [t for t, _, _, _ in record["actions"]]
    assert plans == [i for i in range(STEPS) if i % PERIOD in CLOCK]
    for (t, baseline, choice, advice) in record["actions"]:
        assert choice == log[t][4] and 0 <= baseline < len(world["offer"][str(t)])
        if arm not in LEARNED:
            assert choice == baseline and advice is None
    assert [p["clock"] for p in events if "write" in p] == [t for t in range(STEPS) if t % PERIOD in (*CLOCK, *FIXED)]
    late = {e["clock"]: e for e in events if "older" in e}
    reopens = {e["clock"]: e for e in events if "reopen" in e}
    assert len(late) == sum("older" in e for e in events)
    assert len(reopens) == sum("reopen" in e for e in events)
    assert arm in LATE or not late
    assert arm in REUSE or not reopens
    noise = [list(WEIGHT), *state["agent"]["receipt_model"]["trace"]]
    masses = {}
    expected_late = {}
    expected_reopen = {}
    measurements = []
    for clock, doc in enumerate(world["tasks"]):
        era, offset = divmod(clock, PERIOD)
        arrive = log[clock][3]
        current_error = float(np.asarray(noise[era]) @ LEVELS)
        if arrive is not None:
            source = clock - DELAY
            card = world["tasks"][source]
            if 0 <= card["date"] < era and arm in LATE:
                key = scope(card)
                answer = log[source][1]
                shaped, useful, proof = posterior_for(card, support[key], answer, arrive, masses[key],
                                                       current_error, LATE_TEMPER)
                if useful:
                    masses[key] = shaped
                e = late[clock]
                assert e["older"]==key and e["sample"]==source and e["answer"]==answer
                assert e["received"]==arrive and e["updated"]==useful
                assert abs(e["probability"]-proof) <= 8e-11 and abs(e["error"]-current_error)<=1e-13
                expected_late[clock] = e
                measurements.append((proof, arrive, card["date"] == source // PERIOD, useful))
        if offset == 0 and clock in reopens:
            current = scope(doc)
            key = current.rsplit(":", 1)[0] + ":"
            options = [name for name in masses if name.startswith(key)]
            last = max(options, key=lambda name: int(name.rsplit(":", 1)[1]))
            e = reopens[clock]
            assert e["reopen"]==last and e["position"]==current
            mean = (1. - REUSE_LEVEL) * np.asarray(e["old_mean"]) + REUSE_LEVEL * .88 * (masses[last] @ support[last])
            np.testing.assert_allclose(e["new_mean"], mean, atol=6e-9, rtol=0.)
            expected_reopen[clock] = e
        if doc["date"]>=0 and doc["date"]<era:
            key = scope(doc)
            sample = example(doc)
            expected = int(score_set(support[key], masses[key], sample[3], sample[-1], sample[4]))
            assert expected == log[clock][1]
        if offset == PERIOD - 1:
            key = snapshots[era]
            last_write = era * PERIOD + FIXED[-1]
            published = np.asarray(MASS, dtype=float).copy()
            for t in range(last_write + 1, clock + 1):
                card = world["tasks"][t - DELAY]
                if card["date"] == era:
                    published, _, _ = posterior_for(card, support[key], log[t-DELAY][1], log[t][3],
                                                     published, current_error, 1.)
            assert assess(world["panel"][era], support[key], published, truth) == targets[key]
            masses[key] = published
    assert expected_late==late and expected_reopen==reopens
    recovered = []
    for era, key in enumerate(snapshots):
        np.testing.assert_allclose(masses[key], state["published_mass"][key], atol=2e-12, rtol=0.)
        recovered.append(assess(world["panel"][era], support[key], masses[key], truth))
    assert recovered == record["old_final"]
    counts = [len(late), sum(e["updated"] for e in late.values()), len(reopens)]
    assert counts == state["late_counts"]
    old = [targets[k] for k in snapshots]
    return {"late":counts, "old_initial":old, "old_final":recovered, "keys":snapshots,
            "late_brier_sum":round(sum((p-b)**2 for p,b,_,_ in measurements),9),
            "late_origin": [sum(z==u for _,_,z,_ in measurements) for u in (True, False)],
            "changes": [sum(t%PERIOD==offset and choice!=baseline for t,baseline,choice,_ in record["actions"])
                        for offset in CLOCK], "fast_updates":state["weight_updates"]}


def verify_one(root, cfg, draw, captured, replay):
    seed = captured["seed"]
    record = root / f"run-{seed}.json.gz"
    assert sha(record) == captured["file"]
    data = load_gzip(record)
    assert set(data) == set(cfg["arms"])
    world, truth, faults = binding(draw, seed)
    metrics = {}
    for arm, log in data.items():
        if replay:
            assert evaluate(cfg, draw, seed, arm) == log
        counts, targets = tally(log["rows"],world,truth,faults)
        assert targets == log["milestones"]
        assert sum(r[4] is not None for r in log["rows"]) == 2 * EPOCHS
        subsets = np.zeros((4,2), dtype=int)
        for row, doc in zip(log["rows"],world["tasks"],strict=True):
            epoch, clock = divmod(row[0],PERIOD)
            old = 0 <= doc["date"] < epoch
            recurrence = clock < CLOCK[0] and truth["repeat"][epoch]
            for index, show in enumerate((old, recurrence, recurrence and truth["revised"][epoch],
                                          recurrence and not truth["revised"][epoch])):
                if show:
                    subsets[index] += [int(row[1] == row[2]),1]
        cell = {"tally":counts,"milestone":targets,"subsets":subsets.tolist()}
        if arm in ARMS:
            cell["state"] = parameter_check(log,arm,world,truth)
        metrics[arm] = cell
    print("Verified lineage and late receipts",seed,flush=True)
    return {"seed":seed,"cohort":cfg["name"],"error_count":len(faults),"arms":metrics}


def cost(row):
    return sum(row["milestone"][e][1] if row["milestone"][e] is not None else PERIOD+len(CLOCK) for e in SHIFTS)


def assess_all(root,output,replay,jobs):
    cfg,draw = inputs(root)
    trace = read(root/"capture.json")["history"]
    assert [x["seed"] for x in trace]==draw["seeds"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        n = len(trace)
        rows = list(pool.map(verify_one,[root]*n,[cfg]*n,[draw]*n,trace,[replay]*n))
    indices = samples_by_history(rows,cfg["bootstrap"])
    grids = {a:[r["arms"][a] for r in rows] for a in cfg["arms"]}
    totals = {a:np.asarray([r["tally"]["first"] for r in cell]) for a,cell in grids.items()}
    charges = {a:np.asarray([cost(r) for r in cell]) for a,cell in grids.items()}
    methods = [a for a in cfg["arms"] if a != PRIMARY]
    strongest = max(methods,key=lambda a:int(totals[a].sum()))
    cheapest = min(methods,key=lambda a:int(charges[a].sum()))
    denominator = STEPS*n

    def compare(a,b):
        q = totals[a]-totals[b]
        return {"first":ci(100*q[indices].sum(axis=1)/denominator,100*q.sum()/denominator),
                "feedback":feedback(grids[a],grids[b],indices,SHIFTS)}

    paired = {feature:compare(a,b) for feature,a,b in (
        ("learned",ARMS[1],ARMS[0]),("late",ARMS[2],ARMS[0]),("reuse",ARMS[3],ARMS[2]),
        ("combined",PRIMARY,ARMS[0]),("combined_to_numeric",PRIMARY,NUMERIC))}
    summaries = {}
    for arm in cfg["arms"]:
        boot_first = totals[arm][indices].sum(axis=1)
        boot_fee = charges[arm][indices].sum(axis=1)
        best_in_sample = np.maximum.reduce([totals[a][indices].sum(axis=1) for a in methods])
        least_in_sample = np.minimum.reduce([charges[a][indices].sum(axis=1) for a in methods])
        paired_first = ci(100*(boot_first-best_in_sample)/denominator,
                          100*(totals[arm].sum()-totals[strongest].sum())/denominator)
        paired_price = ci(100*(1.-boot_fee/least_in_sample),
                          100*(1.-charges[arm].sum()/charges[cheapest].sum()))
        section = {"first":[int(totals[arm].sum()),denominator],
                   "against_best":compare(arm,strongest),"strongest_bootstrap":paired_first,
                   "censored_feedback":[int(charges[arm].sum()),int(charges[cheapest].sum())],
                   "cheapest_bootstrap":paired_price, "against_cheapest":compare(arm,cheapest)["feedback"],
                   "subsets":np.asarray([a["subsets"] for a in grids[arm]]).sum(axis=0).tolist()}
        if arm in ARMS:
            states = [a["state"] for a in grids[arm]]
            start = np.asarray([s["old_initial"][:-1] for s in states])
            final = np.asarray([s["old_final"][:-1] for s in states])
            delta = final-start
            idx = np.array(np.unravel_index(int(delta.argmin()),delta.shape))
            h,e = map(int,idx)
            old = 24 * delta.size
            late = np.asarray([s["late"] for s in states]).sum(axis=0)
            section |= {"old":{"initial":int(start.sum()),"final":int(final.sum()),"total":old,
                               "difference":ci(100*delta[indices].sum(axis=(1,2))/old,100*delta.sum()/old),
                               "worst":{"scope":states[h]["keys"][e],"seed":rows[h]["seed"],
                                        "scores":[int(start[h,e]),int(final[h,e])]}},
                        "late":late.tolist(),
                        "late_origin":np.asarray([s["late_origin"] for s in states]).sum(axis=0).tolist(),
                        "late_brier":None if not late[0] else round(float(sum(s["late_brier_sum"] for s in states)/late[0]),9),
                        "changes":np.asarray([s["changes"] for s in states]).sum(axis=0).tolist(),
                        "fast_updates":sum(s["fast_updates"] for s in states)}
        summaries[arm] = section
    result = {"input":sha(root/"input.json"),"strongest_first":strongest,"best_cost":cheapest,
              "methods":summaries,"interventions":paired,"histories":rows,
              "aggregate_worker_time":round(sum(e["seconds"] for e in trace),6)}
    durable(output,result)
    for arm,s in summaries.items():
        print(arm,s["first"],s["against_best"]["first"],s["against_cheapest"],s.get("old"),s.get("late"),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=lambda v:Path(v).resolve())
    p.add_argument("--out",type=lambda v:Path(v).resolve(),required=True)
    p.add_argument("--replay",action="store_true")
    p.add_argument("--jobs",default=4,type=int)
    a=p.parse_args()
    assess_all(a.root,a.out,a.replay,a.jobs)
