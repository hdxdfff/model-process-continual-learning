"""Recompute directional choices, receipt credit and complete-history policy scores."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import comb, exp, log
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_candidate_line_integral import SIZE, public_probes
from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, TARGET, canonical, independent_answer
from scripts.autonomy_direction_credit import ANCHOR, DECAY, LANES, MIX_BANK, PROOF_MARGIN
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE, witness
from scripts.run_autonomy_direction_credit import (
    EQUAL, FITTED, FULL, GATES, NEW, PRIMARY, PROOF, RANDOM, RESET, RULE, SINGLE, STEPS, STRONGEST,
    CONTEXTS, SPREAD, WRITE, arguments, artifact, inputs, trace,
)
from scripts.run_autonomy_first_proof_probe import WRITE as PREVIOUS_WRITE
from scripts.run_autonomy_opening_reissue_prior import CAP, PARENT, binding
from scripts.verify_autonomy_early_contest import grades
from scripts.verify_autonomy_first_proof_probe import check_arm
from scripts.verify_autonomy_hidden_rank_bank import SHIFTS, tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_prepulse_direction import check_direction
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import grade_bank
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


def by_time(entries):
    entries = list(entries)
    indexed = {e["clock"]: e for e in entries}
    assert len(indexed) == len(entries)
    return indexed


def preferences(mode, clock, purpose, seed, credit):
    if mode == SINGLE:
        return [1.]
    if mode == EQUAL:
        return [1. / LANES] * LANES
    if mode == RULE:
        return [.5, .25, .25]
    if mode == RANDOM:
        draw = Random(f"direction-credit-v1:{seed}:{clock}:{purpose}").randrange(LANES)
        return [float(i == draw) for i in range(LANES)]
    points = credit[1] if mode == RESET else credit[0]
    formula = [exp(a - max(points)) for a in points]
    return [round(ANCHOR / LANES + (1.-ANCHOR) * q / sum(formula), 12) for q in formula]


def update(old, chances, bit):
    signs = [None if q is None else log(max(1.e-6, q if bit else 1.-q)) for q in chances]
    seen = [x for x in signs if x is not None]
    if len(seen) < 2:
        return old[:]
    mean = sum(seen) / len(seen)
    return [round(max(-4., min(4., DECAY * x + (0. if s is None else s-mean))), 12)
            for x, s in zip(old, signs, strict=True)]


def mixture(event, mode, t, purpose, seed, credit, queries, offers):
    lanes = event["lanes"]
    expected = preferences(mode, t, purpose, seed, credit)
    assert len(lanes) == len(expected)
    np.testing.assert_allclose(event["preference"], expected, atol=1.e-12, rtol=0.)
    survived = []
    total = np.zeros(3, dtype=np.int64)
    for i, lane in enumerate(lanes):
        accepted, pieces, rejected = lane["work"]
        assert 0 <= accepted <= accepted + rejected <= SIZE // len(lanes) and pieces >= accepted
        assert lane["bytes"] > 0
        total += lane["work"]
        if lane["law"] is None:
            assert accepted == 0 and lane["joint"] is None
            continue
        assert accepted > 0
        raw = np.asarray(lane["law"])
        assert raw.shape == (queries, 6) and raw.min() >= 0.
        np.testing.assert_allclose(raw.sum(axis=1), 1., atol=5.e-12, rtol=0.)
        if offers:
            pairs = np.asarray(lane["joint"])
            assert pairs.shape == (offers, queries, 6, 6) and pairs.min() >= 0.
            np.testing.assert_allclose(pairs.sum(axis=2), np.broadcast_to(raw, (offers, queries, 6)), atol=7.e-12, rtol=0.)
        else:
            assert lane["joint"] == []
        survived.append(i)
    key = "mixture" if purpose == "write" else "mass"
    blend = np.zeros(len(lanes))
    for i in survived:
        z = sum(expected[j] for j in survived)
        blend[i] = expected[i]/z if z else 1./len(survived)
    np.testing.assert_allclose(blend, event[key], atol=1.e-12, rtol=0.)
    if not survived:
        return None, None, total
    law = sum(blend[i]*np.asarray(lanes[i]["law"]) for i in survived).round(12)
    joint = sum(blend[i]*np.asarray(lanes[i]["joint"]) for i in survived).round(12)
    return law, joint, total


def estimate_menu(joint):
    weights = joint[:, 0].sum(axis=-1)
    values = joint.max(axis=-1)
    now = values[:, 0].sum(axis=-1)
    future = values[:, 1:].mean(axis=1)
    chances = np.divide(future, weights, out=np.zeros_like(future), where=weights>0.).clip(0., 1.)
    finish = sum(comb(24,k)*chances**k*(1.-chances)**(24-k) for k in range(TARGET,25))
    return ((weights*finish).sum(axis=-1) + .35*future.sum(axis=-1) + .2*now).round(10)


def check_write(event, law, row, mode):
    points, base, alt = (np.asarray(event[key]) for key in ("support", "former", "candidate"))
    assert points.shape == (24, 7) and base.shape == alt.shape == (24,)
    assert min(base) > 0. and min(alt) > 0. and abs(float(alt.sum())-1.) < 5.e-12
    better = False
    if law is None:
        assert event["error"] == [] and event["former"] == event["candidate"]
    else:
        fields, ties, codes = public_probes()
        for p, mass in enumerate((base, alt)):
            probs = []
            for q, field in enumerate(fields):
                chosen = (field @ points.T - ties[q][:, None]).argmax(axis=0)
                probs.append(np.bincount(codes[q, chosen], weights=mass, minlength=6))
            squared = (np.asarray(probs) - law[1:]) ** 2
            expected = [float(a.sum()) for a in np.array_split(squared, 2)]
            np.testing.assert_allclose(expected, event["error"][p], atol=2.e-12, rtol=0.)
        better = all(b < a - 1.e-10 for a,b in zip(*event["error"], strict=True))
    used = mode in (WRITE, FULL) and better
    assert type(event["used"]) is bool and event["used"] == used
    assert event["mass"] == event["candidate" if used else "former"] and row[0] == event["clock"]
    return int(used)


def verify_actions(rows, tape, world, policy, seed, initial=None, collect=False):
    if initial is None:
        initial = ([0.]*LANES, [0.]*LANES, {})
    carry, local, queue = initial
    queue = dict(queue)
    votes, proofs, settled, writes = map(by_time, tape)
    anchors = {}
    choices = np.zeros(6, dtype=np.int64)
    work = np.zeros(3, dtype=np.int64)
    loss = np.zeros((4, 2))
    hits = np.zeros((3, 3), dtype=np.int64)
    for row in rows:
        t = row[0]
        era, clock = divmod(t, PERIOD)
        if clock == 0:
            known = world["tasks"][t]["selectors"] in [world["tasks"][n*PERIOD]["selectors"] for n in range(era)]
            group = 2*int(known) + int(max(carry)-min(carry) >= SPREAD)
            if collect:
                anchors[t] = (group,(carry[:], local[:], queue.copy()))
            mode = policy if isinstance(policy,str) else policy[group]
            local = [0.]*LANES
        source = t - DELAY
        prior = queue.pop(source, None)
        assert (prior is not None) == (t in settled)
        if prior is not None:
            submitted, chance, pooled = prior
            bit = row[3]
            before = [carry, local]
            carry = update(carry, chance, bit)
            if source//PERIOD == era:
                local = update(local, chance, bit)
            entry = settled.pop(t)
            assert (entry["source"], entry["answer"], entry["bit"]) == (source, submitted, bit)
            np.testing.assert_allclose(entry["before"], before, atol=3.e-12, rtol=0.)
            np.testing.assert_allclose(entry["after"], [carry, local], atol=3.e-12, rtol=0.)
            assert entry["probability"] == chance
            for i, p in enumerate([*chance, pooled]):
                if p is not None:
                    loss[i] += [(int(bit)-p)**2, 1]
            choices[4] += 1
            choices[5] += int(source//PERIOD != era)
        credit = [carry, local]
        if clock in CLOCK:
            p = proofs.pop(t)
            assert p["mode"] == mode
            np.testing.assert_allclose(p["credit"], credit, atol=3.e-12, rtol=0.)
            law, joint, statement = mixture(p, mode, t, "proof", seed, credit, 9, 4)
            work += statement
            pick = p["base"]
            if law is not None:
                expected = estimate_menu(joint)
                np.testing.assert_allclose(p["scores"], expected, atol=1.e-10, rtol=0.)
                best = int(expected.argmax())
                if mode in (PROOF, FULL) and expected[best] - expected[pick] > PROOF_MARGIN:
                    pick = best
            else:
                assert not p["scores"]
            assert p["proposal"] == pick == row[4]
            choices[int(clock == CLOCK[1])] += int(pick != p["base"])
        if clock == 17:
            cell = writes.pop(t)
            assert cell["mode"] == mode
            np.testing.assert_allclose(cell["credit"], credit, atol=3.e-12, rtol=0.)
            law, _, statement = mixture(cell, mode, t, "write", seed, credit, 9, 0)
            work += statement
            choices[3] += check_write(cell, law, row, mode)
        if world["tasks"][t]["date"] != era:
            assert t not in votes
            continue
        v = votes.pop(t)
        assert v["mode"] == mode
        np.testing.assert_allclose(v["credit"], credit, atol=3.e-12, rtol=0.)
        law, _, statement = mixture(v, mode, t, "reply", seed, credit, 1, 0)
        work += statement
        ans = v["base"] if law is None else int(np.round(MIX_BANK*np.asarray(v["head"])+(1.-MIX_BANK)*law[0],11).argmax())
        assert ans == row[1] == v["label"] and 0. < v["risk"] < .5
        if len(v["lanes"]) == LANES:
            def score(proba):
                return round(v["risk"] + (1.-2.*v["risk"]) * proba, 12)
            likelihood = [None if q["law"] is None else score(q["law"][0][ans]) for q in v["lanes"]]
            queue[t] = [ans, likelihood, None if law is None else score(law[0][ans])]
        choices[2] += int(ans != v["base"])
        phase = int(clock >= CLOCK[0]) + int(clock >= CLOCK[1])
        hits[phase] += [int(ans==row[2]), int(v["base"]==row[2]), 1]
    assert not any((votes, proofs, settled, writes)) and len(queue) <= DELAY
    state = {"credit": carry, "local": local, "axis_live": mode, "axis_queue": {str(t):q[:2] for t,q in queue.items()}}
    result = {"actions": choices.tolist(), "work": work.tolist(), "loss": loss.round(10).tolist(), "same_state": hits.tolist()}
    return result, state, anchors


def world_path(case, stock, world, truth, bad, era, probe):
    start = era*PERIOD
    rows = case["rows"]
    assert [r[0] for r in rows] == list(range(start,start+PERIOD))
    fees, mark = 0, None
    for row in rows:
        t = row[0]
        assert row[2] == independent_answer(world["tasks"][t],truth)
        before = t-DELAY
        receipt = None
        if before >= 0:
            sent = stock[before] if before<start else rows[before-start]
            receipt = (sent[1]==sent[2]) ^ (before in bad)
        assert receipt is row[3]
        payable = t%PERIOD in CLOCK
        fees += int(receipt is not None) + int(payable)
        if payable:
            assert row[4] in range(4) and row[5] == independent_answer(world["offer"][str(t)][row[4]],truth)
        else:
            assert row[4] is row[5] is None
        if mark is None and row[6] >= TARGET:
            mark = [t,fees]
    assert case["mark"] == mark and fees == CAP - (DELAY if era == 0 else 0)
    points, mass = map(np.asarray, case["head"])
    assert assess(world["panel"][era],points,mass,truth) == rows[-1][6]
    use = CAP if mark is None else mark[1]
    correct = sum(q[1]==q[2] for q in rows)
    retained = assess(probe,points,mass,truth)
    assert case["score"] == [correct,use,retained]
    return [correct, use*int(era in SHIFTS), use, retained, sum(q[1]==q[2] for q in rows[CLOCK[1]:])]


def grade_bank_and_policy(raw, cfg, draw, seed, arm, world, truth, bad, development=False):
    hits, marks = tally(raw["rows"],world,truth,bad)
    assert marks == raw["milestones"] and hits["paid"] == EPOCHS * len(CLOCK)
    store = {}
    grade_bank(raw,world,PARENT,store,(0,STEPS))
    base = assess_bank(raw,store,draw,seed,world,truth)
    assert base["writes"] == EPOCHS*4
    policy = cfg["axis_credit_fit"]["policy"] if arm == PRIMARY else arm
    action, state, anchors = verify_actions(
        raw["rows"],(raw["axis_votes"],raw["axis_proofs"],raw["axis_settled"],raw["line_writes"]),
        world,policy,seed,collect=development,
    )
    for key in ("credit","local"):
        np.testing.assert_allclose(raw["terminal"][key],state[key],atol=3.e-12,rtol=0.)
    assert all(raw["terminal"][k] == state[k] for k in ("axis_queue","axis_live"))
    by_write = by_time(x for x in raw["events"] if "write" in x)
    for w in raw["line_writes"]:
        event = by_write[w["clock"]]
        assert event["start_mass"] == w["mass"] and event["support"] == w["support"]
        if w["used"] or "initial_mass" in event:
            assert event["initial_mass"] == w["mass"]
    changes = np.zeros((CONTEXTS,len(GATES),5),dtype=np.int64)
    context_counts = np.zeros(CONTEXTS,dtype=np.int64)
    assert len(raw["matched"]) == (EPOCHS if development else 0)
    for era, item in enumerate(raw["matched"]):
        t=era*PERIOD
        assert item["clock"] == t and len(item["prefix"]) == 64 and set(item["branches"]) == set(GATES)
        original = item["branches"][EQUAL]
        assert original["rows"] == raw["rows"][t:t+PERIOD]
        probe = witness(draw,seed,era,world["tasks"][t])
        values = []
        context, before = anchors[t]
        context_counts[context] += 1
        for variant in GATES:
            path = item["branches"][variant]
            _, final, _ = verify_actions(path["rows"],(path["votes"],path["proofs"],path["settled"],[path["write"]]),
                                         world,variant,seed,initial=before)
            np.testing.assert_allclose(path["credit"],[final["credit"],final["local"]],atol=3.e-12,rtol=0.)
            values.append(world_path(path,raw["rows"],world,truth,bad,era,probe))
        changes[context] += np.asarray(values) - np.asarray(values[0])
    return base | {"tally":hits, "milestone":marks, "axes":action, "changes":changes.tolist(),
                   "contexts":context_counts.tolist(),
                   "late":sum(row[1]==row[2] for row in raw["rows"] if row[0]%PERIOD>=CLOCK[1])}


def grade_old(raw,cfg,draw,seed,arm,world,truth,bad):
    if arm not in (PREVIOUS_WRITE,"prepulse-learned"):
        return grades(raw,cfg,world,truth,bad,draw,seed,arm)
    bank = {}
    grade_bank(raw,world,PARENT,bank,(0,STEPS))
    got = assess_bank(raw,bank,draw,seed,world,truth)
    hits, marks = tally(raw["rows"],world,truth,bad)
    assert got["writes"] == EPOCHS*4 and marks == raw["milestones"]
    diagnostic = check_direction(raw,world,cfg,arm) if arm=="prepulse-learned" else check_arm(raw,world,draw,seed,truth,bad,arm,cfg)
    return got | {"tally":hits,"milestone":marks,"diagnostic":diagnostic,
                  "late":sum(row[1]==row[2] for row in raw["rows"] if row[0]%PERIOD>=CLOCK[1])}


def learn(records):
    scores = np.asarray([r["arms"][EQUAL]["changes"] for r in records])
    cohorts = np.arange(len(scores))//3
    ctx = np.arange(CONTEXTS)
    grid = np.asarray(list(product(range(len(FITTED)),repeat=CONTEXTS)))
    counts = np.asarray([r["arms"][EQUAL]["contexts"] for r in records])

    def choose(train):
        data = scores[train].sum(axis=0)
        table = data[ctx,grid].sum(axis=1)
        valid = np.flatnonzero((table[:,1]<=0) & (table[:,2]<=0)
                               & (table[:,3]>=-.03*len(train)*EPOCHS*AUDIT_SIZE))
        allowed = [i for i in valid if not np.any((counts[train].sum(axis=0)==0) & (grid[i]!=0))]
        best = max(allowed,key=lambda i:(table[i,0],-table[i,1],-table[i,2],table[i,3],
                                         -np.count_nonzero(grid[i]),-i))
        return grid[best],table[best].tolist()

    full,training=choose(np.arange(len(scores)))
    folds=[]
    for segment in sorted(set(cohorts)):
        audit=np.flatnonzero(cohorts==segment)
        selected,_=choose(np.flatnonzero(cohorts!=segment))
        folds.append({"policy":[FITTED[i] for i in selected],
                      "difference":scores[audit].sum(axis=0)[ctx,selected].sum(axis=0).tolist()})
    return {"policy":[FITTED[i] for i in full],"training":training,"grid":list(GATES),
            "scores":scores.sum(axis=0).tolist(),"contexts":counts.sum(axis=0).tolist(),"folds":folds}


def grade(root, cfg, draw, method, item, replay):
    seed=item["seed"]
    file=artifact(root,seed)
    assert item["file"]==sha(file)
    data=load_gzip(file)
    assert set(data)==set(method["arms"])
    world,truth,bad=binding(draw,seed)
    res={}
    dev=method["stage"]=="development"
    for arm, raw in data.items():
        if replay:
            assert canonical(trace(cfg,draw,seed,arm,dev))==canonical(raw),arm
        res[arm]=grade_bank_and_policy(raw,cfg,draw,seed,arm,world,truth,bad,dev) if arm in NEW else grade_old(
            raw,cfg,draw,seed,arm,world,truth,bad)
    print("Verified directional credit",method["stage"],seed,flush=True)
    return {"seed":seed,"error_count":len(bad),"cohort":method["stage"],"arms":res}


def gate(program, records):
    cells = program["arms"]
    alt, top = cells[PRIMARY], cells[program["best"]]
    comparison = program["first_joint"]
    q=alt["strongest_fees"]
    passes=(comparison["effect_pp"] >= 1. and comparison["interval_95_pp"][0] > 0.
            and q["common"] > 0 and q["feedback"][0] <= q["feedback"][1]
            and alt["censored_fees"] <= top["censored_fees"] and alt["erasure"]["effect_pp"] > 0.
            and alt["old_effect"]["effect_pp"] >= -3.)
    arms={}
    for arm in NEW:
        states=[r["arms"][arm]["axes"] for r in records]
        arms[arm]={key:np.asarray([x[key] for x in states]).sum(axis=0).round(8).tolist() for key in states[0]}
    families=defaultdict(lambda:[0,0,0])
    for r in records:
        b,a=(r["arms"][key] for key in (STRONGEST,PRIMARY))
        for key,x,y in zip(b["keys"][:-1],b["probes"][:-1],a["probes"][:-1],strict=True):
            counts=families[key.rsplit(":",1)[0]]
            counts[0]+=x
            counts[1]+=y
            counts[2]+=AUDIT_SIZE
    return {"input":program["input"],"cuda_entry":bool(passes),"policy":arms,"families":dict(families)}


def audit(args):
    method,draw,cfg=inputs(args)
    root=args.root
    captured=read(root/"capture.json")
    tag=sha(root/"input.json")
    tools=captured["histories"]
    assert captured["input"]==tag and [s["seed"] for s in tools]==draw["seeds"]
    n=len(tools)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records=list(pool.map(grade,[root]*n,[cfg]*n,[draw]*n,[method]*n,tools,[not args.recorded_only]*n))
    args.out.mkdir(parents=True,exist_ok=True)
    if method["stage"]=="development":
        fit=learn(records)
        durable(args.out/"development.json",{"input":tag,"fit":fit,"histories":records})
        durable(args.out/"fit.json",fit)
        durable(args.out/"verified-fit.json",{"input":tag,"capture":sha(root/"capture.json"),"fit":sha(args.out/"fit.json")})
    else:
        out=args.out/"program.json"
        report(root,method,records,out,arms=method["arms"],primary=PRIMARY,reference=STRONGEST)
        durable(args.out/"mechanism.json",gate(read(out),records))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--recorded-only",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=4)
    audit(parser.parse_args())
