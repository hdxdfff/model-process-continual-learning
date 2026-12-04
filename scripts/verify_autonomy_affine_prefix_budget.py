"""Independently rescore causal receipt prefixes, memory, and cost to qualification."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.autonomy_affine_receipt_graph import FORMS, LABELS
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_complementary_fields import full_mixed, qualification
from scripts.verify_autonomy_affine_panel_policy import panel
from scripts.verify_autonomy_affine_proof_with_side_receipt import start
from scripts.verify_autonomy_affine_temporal_studies import compute, public_input, recompute, update
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import apply_notice, condition, old_response, response

COST_TARGET = 18
ALPHABET = 5
STANDARD = tuple((a,(a+2*b)%5) for a,b in ATOMS)
NEW_WINDOWS = (0,7)


def check_book(book, profile, maximum, prior, role, method, phase, adjusted=None):
    assert len(book) == len(ATOMS)
    assert all(1 <= len(word) <= min(maximum,3) and all(0 <= digit < ALPHABET for digit in word)
               for word in book)
    if len(set(book)) != len(ATOMS):
        assert maximum == 1 and profile == [1,0,0]
        assert Counter(book) == {(0,):1,(1,):19}
        weight = np.bincount(STATES[:,role],weights=prior,minlength=20) if adjusted is None else adjusted
        assert book.index((0,)) == weight.argmax()
        return
    assert [sum(len(w)==i for w in book) for i in range(1,4)] == profile
    for a,b in combinations(book,2):
        assert a != b[:len(a)] and b != a[:len(b)]
    if phase < 3 or method.startswith(("fixed-", "random-", "reserve-")):
        assert book == STANDARD
        return
    posterior = np.bincount(STATES[:,role],weights=prior,minlength=20)
    if method.startswith("anchor"):
        atom = posterior.argmax()
        assert book == tuple((0,) if i==atom else word for i,word in enumerate(STANDARD))
        return
    if adjusted is not None:
        posterior = adjusted
    order = sorted(range(20),key=lambda i:(-posterior[i],i))
    mass = np.r_[0.,np.cumsum(posterior[order])]
    choices = [(a,b,20-a-b) for a in range(21) for b in range(21-a)
               if 25*a+5*b+(20-a-b)<=125 and (maximum>=3 or a+b==20)]
    assert profile == list(min(choices,key=lambda p:(round(3-mass[p[0]]-mass[p[0]+p[1]]
                                                           +.25*(1-mass[p[0]+p[1]]),12),-p[0])))
    by_code = sorted(range(20), key=lambda k: (len(book[k]), book[k]))
    # Factor normalizations may permute exactly tied atoms independently.
    assert all(posterior[i]+1e-12>=posterior[j] for i,j in zip(by_code,by_code[1:])), (
        method,phase,posterior[by_code])
    ordered = [book[i] for i in by_code]
    covered = 0
    for word in ordered:
        width = ALPHABET**(3-len(word))
        value = sum(symbol*ALPHABET**(len(word)-i-1) for i,symbol in enumerate(word))
        assert value*width == covered
        covered += width


def store_proof(cache,archive,phase,ports,role,atom,lost):
    identity = ports[role]
    if identity not in cache and len(cache)==8:
        assert lost==min((k for k in cache if k not in (0,4,8)),
                         key=lambda k:(k in ports,cache[k][1],k))
    else:
        assert lost is None
    update(cache,phase,identity,atom,lost)
    archive.extend((len(FORMS),role,ATOMS.index(atom)))


def verification(seed, scenes, trace, method, rates, samples=None, recalibrate=None, request=None,
                 belief_factory=None, *, archive_horizon=7, packed_size=None, choice=None, edge_schedule=None, purchase_factory=None,
                 prior_adjuster=None, book_check=None, terminal_check=None, before_cycle=None, inspect_answer=None,
                 exchange_check=None,joint_check=None,receipt_windows=NEW_WINDOWS, phase_caps=None):
    project = panel
    if choice is None:
        choice = response
    else:
        def project(p, forms):
            return [choice(p, form, x) for form in forms for x in range(5)]
    packets = []
    cache = {}
    pending = {}
    scores = Counter()
    target = None
    peak = 0
    cap = trace["cap"]
    if phase_caps is not None:
        assert len(phase_caps)==len(scenes) and phase_caps[-1]==cap
    for phase,(world,row) in enumerate(zip(scenes,trace["cycles"],strict=True)):
        if phase_caps is not None:
            cap = phase_caps[phase]
            assert scores["paid"]<=cap<=32
        ports = world["slots"]
        packets = [old for old in packets if phase-old[0]<=archive_horizon]
        if before_cycle is not None:
            packets, cache = before_cycle(phase, packets, cache, pending)
        if phase == 10:
            size = sum(1+len(old) for old in packets) if packed_size is None else packed_size(packets)
            assert size == trace["archive_bytes"]
        archive = bytearray((phase,*ports))
        edge = edge_schedule(packets,phase,ports) if edge_schedule is not None else None
        p = start(packets,phase,ports,cache,rates,edge_stay=edge)
        if prior_adjuster is not None:
            p = prior_adjuster(p,packets,phase,ports,cache)
        belief = None if belief_factory is None else belief_factory(p,phase,ports,cache)
        if belief is not None:
            p = belief.posterior()
        purchase = purchase_factory(packets,phase,ports,cache) if purchase_factory is not None else None
        assert project(p,DEV) == row["start_panel"]
        proof = None
        certified = set()
        local = Counter()
        for tick,(task,event) in enumerate(zip(world["tasks"],row["ticks"],strict=True)):
            clock = 25*phase+tick
            visible = pending.pop(clock,None)
            received = [] if visible is None else [visible]
            assert event["arrivals"] == received
            for step,old,form,x,value in received:
                if step==phase and not old:
                    archive.extend((LABELS[form],x,value))
            if belief is None:
                apply_notice(p,phase,received)
            else:
                p = belief.arrivals(received)
            buy = purchase.arrivals(received) if purchase is not None else p
            form,x = public_input(task,world["aliases"])
            truth = compute(form,x,world["legacy"] if task["old"] else world["current"])
            old_store = {k:tuple(v) for k,(v,_) in cache.items()}
            guess = old_response(old_store,form,x) if task["old"] else choice(p,form,x)
            assert truth == task["gold"] and guess == event["answer"],(seed,method,phase,tick)
            if inspect_answer is not None and not task["old"]:
                inspect_answer(phase, tick, form, x, truth, guess, belief)
            hit = int(guess == truth)
            local.update(first=hit,old=hit*int(task["old"]),bad=int(task["bad"]),released=len(received))
            if task["notice"] is not None:
                requested = request is None or request(buy,phase,tick,task["old"],form,x)
                if request is not None:
                    assert requested == event["request"]
                    local["requests"] += int(requested)
                if requested:
                    pending[clock+5] = [phase,task["old"],form,x,task["notice"]]
            else:
                assert "request" not in event
            if "offer" in event:
                assert proof is None and tick in receipt_windows
                role,profile,book = event["offer"]
                assert 0<=role<3
                book = tuple(map(tuple,book))
                maximum = cap-scores["paid"]-local["paid"]
                prior = np.bincount(STATES[:,role],weights=buy,minlength=20)
                remembered = cache.get(ports[role])
                adjusted = recalibrate(prior, remembered, phase) if recalibrate is not None and phase>=3 else None
                if book_check is None:
                    check_book(book,profile,maximum,buy,role,method,phase,adjusted)
                else:
                    book_check(book,profile,maximum,buy,role,method,phase,adjusted,p,tick)
                if samples is not None and phase>=3:
                    observation = {"phase":phase,"posterior":prior.round(12).tolist(),"memory":remembered}
                else:
                    observation = None
                proof = role,book,()
                local["offers"] += 1
            if proof is None:
                assert not {"receipt", "write", "side", "exchange", "entailed", "joint_write"}.intersection(event)
                continue
            assert "receipt" in event
            role,book,prefix = proof
            atom = tuple(world["current"][role])
            target_word = book[ATOMS.index(atom)]
            assert tuple(target_word[:len(prefix)]) == prefix
            if "exchange" in event:
                assert exchange_check is not None and belief is not None and purchase is None
                assert not {"write","side","joint_write"}.intersection(event)
                allowed, findings = exchange_check(world,phase,tick,role,book,prefix,event,belief,certified)
                p = belief.restrict(allowed)
                assert [w[:2] for w in event["entailed"]] == [[axis,list(value)] for axis,value in findings]
                for (axis,value), (_, _, lost) in zip(findings,event["entailed"],strict=True):
                    store_proof(cache,archive,phase,ports,axis,value,lost)
                    certified.add(axis)
                local.update(paid=1,primitives=2,exchanges=1,entailed=len(findings),
                             completed=int(bool(findings)),partial=int(not findings))
                assert scores["paid"]+local["paid"] <= cap
                proof = None
                continue
            assert "entailed" not in event
            actual = target_word[len(prefix)]
            assert actual == event["receipt"]
            now = prefix + (actual,)
            possible = [i for i,word in enumerate(book) if word[:len(now)]==now]
            allowed=np.isin(STATES[:,role],possible)
            if "side" in event:
                assert terminal_check is not None and len(possible) == 1
                allowed = terminal_check(world, role, book, prefix, event["side"], possible[0])
                local["side_receipts"] += 1
            if belief is None:
                condition(p,allowed,0.)
            else:
                p=belief.restrict(allowed)
            if purchase is not None:
                purchase.restrict(allowed)
            local.update(paid=1,primitives=2)
            assert scores["paid"]+local["paid"] <= cap
            if len(possible)==1:
                written,value,lost = event["write"]
                assert written==role and tuple(value)==atom and ATOMS[possible[0]]==atom
                store_proof(cache,archive,phase,ports,role,atom,lost)
                certified.add(role)
                local.update(completed=1,short=int(len(now)==1),long=int(len(now)==3))
                if observation is not None:
                    samples.append(observation | {"proved":possible[0],"length":len(now)})
                proof = None
            elif len(now)==len(target_word):
                assert len(now)==1 and "write" not in event and len(possible)==19
                local["partial"] += 1
                proof = None
            else:
                assert "write" not in event
                proof = role,book,now
            writes = event.get("joint_write", [])
            if joint_check is None:
                assert not writes
            else:
                expected = joint_check(belief, role, ports, cache, certified)
                for (axis, value), (written, logged, lost) in zip(expected, writes, strict=True):
                    assert written == axis and tuple(logged) == value == tuple(world["current"][axis])
                    store_proof(cache, archive, phase, ports, axis, value, lost)
                    certified.add(axis)
            if writes:
                local.update(joint_writes=len(writes), joint_evictions=sum(w[2] is not None for w in writes))
        assert proof is None
        chosen = project(p,DEV)
        score = qualification(seed,phase,world,chosen)
        assert chosen == row["end_panel"] and score == row["qualification"]
        assert row["stored"] == [[k,*cache[k]] for k in sorted(cache)]
        if packed_size is None:
            size = len(archive)+sum(map(len,packets))
        else:
            size = packed_size(packets + ([bytes(archive)] if len(archive)>4 else []))
        peak = max(peak, size)
        if len(archive)>4:
            packets.append(bytes(archive))
        local.update(qualified=int(score>=18),panel_correct=score)
        for key,value in local.items():
            assert row["counts"].get(key,0)==value,(seed,method,phase,key)
        previous = scores["qualified"]
        scores.update(local)
        if previous < COST_TARGET <= scores["qualified"]:
            assert target is None
            target = [phase,scores["paid"],scores["released"]]
    assert list(pending.values())==trace["queued"]
    assert peak==trace["peak_archive"] and target==trace["attainment"]
    assert scores["paid"]*2==scores["primitives"]
    if method.startswith(("fixed-","random-","reserve-")):
        assert scores["paid"]==cap
    assert all(trace["scores"].get(k,0)==v for k,v in scores.items())
    return scores,target


def packet(job):
    seed, result, rates = job
    scenes = fixture_forms(seed,DEV)
    reports = {}
    for method, trace in result.items():
        if method=="graph":
            recompute(seed,scenes,trace)
            keys = ("first","qualified","old","paid","primitives")
            summary = Counter({k:trace["scores"][k] for k in keys})
            target = None
        elif method in ("scalar-durable","relation-durable"):
            summary = full_mixed(seed,scenes,trace,rates,method=="relation-durable")
            target = None
        else:
            summary,target = verification(seed,scenes,trace,method,rates)
        summary["attained"] = int(summary["qualified"]>=COST_TARGET)
        if target is not None:
            phase,paid,released = target
            summary.update(milestone_phase=phase+1,milestone_paid=paid,milestone_released=released)
        reports[method] = {"score":summary,"target":target}
    return reports


def reductions(rows, newer, older):
    common = []
    mismatches = Counter()
    for row in rows:
        a = row[newer]["target"]
        b = row[older]["target"] if isinstance(older,str) else min(
            (row[k]["target"] for k in older if row[k]["target"] is not None),
            key=lambda target:target[1],default=None)
        if a is None or b is None:
            if a is not None:
                mismatches["treatment_only"]+=1
            elif b is not None:
                mismatches["control_only"]+=1
            else:
                mismatches["neither"]+=1
        else:
            common.append((a,b))
    paid = [sum(pair[i][1] for pair in common) for i in range(2)]
    total = [sum(sum(pair[i][1:]) for pair in common) for i in range(2)]
    return {"both":len(common),"treatment_only":mismatches["treatment_only"],
            "control_only":mismatches["control_only"],"neither":mismatches["neither"],
            "treatment_at_target":paid[0],"control_at_target":paid[1],
            "paid_reduction":1-paid[0]/paid[1] if paid[1] else None,
            "total_reduction":1-total[0]/total[1] if total[1] else None}


def verify_contrast(rows, options, known):
    first = np.array([[row[key]["score"]["first"] for key in options] for row in rows])
    n = len(first)
    total = first.sum(axis=0)
    chooser = np.random.default_rng(981268).integers(n,size=(30000,n))
    boot = first[chooser].sum(axis=1)
    delta = (boot[:,0]-boot[:,1:].max(axis=1))*.2/n
    ci = np.percentile(delta,[2.5,97.5]).tolist()
    assert abs((total[0]-max(total[1:]))*.2/n-known["delta_pp"])<1e-11
    assert np.allclose(ci,known["ci95_pp"],atol=1e-11,rtol=0.)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("results","calibration","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    raw,cal = read(args.results),read(args.calibration)
    assert raw["calibration"] == digest(args.calibration)
    rates = cal["forecasts"]["calibrated-split"]
    assert len(set(raw["seeds"]))==len(raw["runs"])==24
    jobs = [(seed,runs,rates) for seed,runs in zip(raw["seeds"],raw["runs"],strict=True)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(packet,jobs))
    totals = {}
    for row in rows:
        for key,report in row.items():
            totals.setdefault(key,Counter()).update(report["score"])
    for key,val in totals.items():
        assert all(raw["totals"][key].get(field,0)==actual for field,actual in val.items())
    compare = ("prefix-flex-26","fixed-26","random-26","reserve-26")
    verify_contrast(rows,compare,raw["contrast"])
    envelope = reductions(rows,"prefix-flex-26",("reserve-32","prefix-flex-32"))
    assert all(raw["feedback"][key]==envelope[key] for key in ("both","treatment_only","control_only",
                                                             "treatment_at_target","control_at_target"))
    assert abs(raw["feedback"]["reduction"]-envelope["paid_reduction"])<1e-12
    summaries = {name:reductions(rows,name,"reserve-32") for name in ("reserve-26","anchor-32","prefix-32",
                                                                     "prefix-flex-26","prefix-flex-25")}
    save_json(args.output,{"results_sha":digest(args.results),"totals":totals,"envelope":envelope,
                           "compared_to_reserve_32":summaries,"histories":[
                               {name:data["target"] for name,data in row.items()} for row in rows]})
    print("Verified",len(rows),"closed histories and qualification cost",flush=True)
    print(summaries,flush=True)
    print(envelope,flush=True)


if __name__ == "__main__":
    main()
