"""Verify intervention ledgers and prospective control without GPU inference."""

from argparse import ArgumentParser
from collections import Counter
from math import fsum, log
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, DELAY, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_rank import TARGET, independent_answer, make_world
from scripts.run_autonomy_composed_full_frontier import CHOICES, REFERENCE
from scripts.run_autonomy_composed_multisuffix import (
    HEADS, TAILS, TRAIN_HEADS, TRAIN_TAILS, load_gzip, sample_span, validate_commitment,
)
from scripts.run_autonomy_composed_rank import store
from scripts.train_autonomy_composed_full_policy import ENTROPY, FIRST, FIXED, MISS, RANDOM, SECOND
from scripts.train_autonomy_composed_multisuffix import (
    ARMS, CONTROLS, LEARNED, MEAN, SINGLE, compact, fit_models, model_name,
)
from scripts.verify_autonomy_composed_feedback import causal_rows, cost_effect, samples_by_history
from scripts.verify_autonomy_composed_policy_and_suffix import scalar_pick
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


def default(features):
    assert len(features) == len(CHOICES) + 1
    return min(CHOICES, key=lambda i: features[i+1][-2])


def world_at(seed, nonce, errors):
    world, truth = make_world(seed, nonce, errors)
    main = [independent_answer(card, truth) for card in world["tasks"]]
    certs = {clock: [independent_answer(card, truth) for card in cards]
             for clock, cards in world["offer"].items()}
    return world, truth, main, certs, set(truth["flipped"])


def rescore_segment(rows, panels, start, stop, official, certs, faults, prefix, previous, action):
    assert len(rows) == len(panels) == stop-start and len(prefix) == start
    received = 0
    answers = prefix.copy()
    result = previous
    era = start // PERIOD
    for t, row, panel in zip(range(start, stop), rows, panels, strict=True):
        clock, guess, gold, reply, option, proof = row
        assert clock == t and gold == official[t]
        assert reply == (None if t < DELAY else (
            (answers[t-DELAY] == official[t-DELAY]) ^ ((t-DELAY) in faults)
        ))
        if t == start:
            assert option == action and proof == certs[str(t)][action]
        else:
            assert t % PERIOD not in CLOCK and option is None and proof is None
        assert type(panel) is int and 0 <= panel <= 24
        if result is None and panel >= TARGET:
            cost = int(t % PERIOD >= CLOCK[0]) + int(t % PERIOD >= CLOCK[1])
            cost += max(0, t - max(era*PERIOD, DELAY) + 1)
            result = [t, cost]
        received += int(reply is not None)
        answers.append(guess)
    return result, answers, received


def audit_case(case, baseline, seed, draw, world, truth, official, certs, faults):
    begin = case["clock"]
    era = begin // PERIOD
    second = era*PERIOD + CLOCK[1]
    stop = (era+1)*PERIOD
    known = [row[1] for row in baseline["records"][:begin]]
    hold = baseline["attainment"][era]
    original = hold if hold is not None and hold[0] < begin else None
    assert begin % PERIOD == CLOCK[0] and case["first_rule"] == default(case["first_features"])
    assert len(case["first_state"]) == 64
    assert [h["head"] for h in case["heads"]] == list(range(HEADS))
    counts = Counter()
    for head in case["heads"]:
        j = head["head"]
        prefix = sample_span(world["tasks"], seed, era, draw["heads"], "prefix", j, -1,
                             begin+1, second+1)
        first_labels = official.copy()
        first_labels[begin+1:second+1] = [independent_answer(q, truth) for q in prefix[begin+1:second+1]]
        futures = []
        for k in range(TAILS):
            tasks = sample_span(prefix, seed, era, draw["tails"], "suffix", j, k, second+1, stop)
            gold = first_labels.copy()
            gold[second+1:stop] = [independent_answer(q, truth) for q in tasks[second+1:stop]]
            futures.append(gold)
        assert [r["first_choice"] for r in head["routes"]] == list(CHOICES)
        for route in head["routes"]:
            attained, evidence, received = rescore_segment(
                route["records"], route["panels"], begin, second,
                first_labels, certs, faults, known, original, route["first_choice"],
            )
            assert route["second_rule"] == default(route["second_features"]) and len(route["second_state"]) == 64
            counts.update(prefix_states=1, prefix_records=second-begin, prefix_ordinary=received)
            assert [r["tail"] for r in route["suffix"]] == list(range(TAILS))
            for tail, gold in zip(route["suffix"], futures, strict=True):
                assert [r["choice"] for r in tail["branches"]] == list(CHOICES)
                for branch in tail["branches"]:
                    outcome, _, receipts = rescore_segment(
                        branch["records"], branch["panels"], second, stop,
                        gold, certs, faults, evidence, attained, branch["choice"],
                    )
                    assert outcome == branch["attainment"], (seed, begin, j, tail["tail"], branch["choice"])
                    counts.update(second_paths=1, suffix_records=stop-second, suffix_ordinary=receipts)
    return counts


def retrospective(cases):
    """Measure transfer of offline winners without treating them as a policy."""
    head_slots = range(TRAIN_HEADS)
    sample_slots = range(TRAIN_TAILS)
    held = range(TRAIN_TAILS, TAILS)
    result = Counter()
    for _, base_first, heads, _ in cases:
        for routes in heads:
            for _, default_action, _, paths in routes:
                by_tail = list(zip(*paths, strict=True))

                def key(action, slots):
                    selected = [by_tail[action][s] for s in slots]
                    return (sum(n for n, _ in selected),
                            -sum(MISS if fee is None else fee for _, fee in selected), -action)

                best_single = max(CHOICES, key=lambda a: key(a, (0,)))
                best_mean = max(CHOICES, key=lambda a: key(a, sample_slots))
                future = [key(a, held)[0] for a in CHOICES]
                base = future[default_action]
                result.update(second_observations=len(held), second_reference=base,
                              second_single=future[best_single], second_mean=future[best_mean],
                              second_upper=max(future), second_changed=int(best_single != best_mean))

        def head_key(action, slots):
            scores = []
            for head, tail in slots:
                _, default_action, prefix, paths = heads[head][action]
                n, fee = paths[tail][default_action]
                scores.append((prefix+n, fee))
            return (sum(n for n, _ in scores),
                    -sum(MISS if fee is None else fee for _, fee in scores), -action)

        fit_slots = [(h, t) for h in head_slots for t in sample_slots]
        test_slots = [(TRAIN_HEADS, t) for t in held]
        one = max(CHOICES, key=lambda a: head_key(a, ((0, 0),)))
        average = max(CHOICES, key=lambda a: head_key(a, fit_slots))
        test = [head_key(a, test_slots)[0] for a in CHOICES]
        result.update(first_observations=len(held), first_reference=test[base_first],
                      first_single=test[one], first_mean=test[average],
                      first_upper=max(test), first_changed=int(one != average))
    return dict(result)


def transfer_summary(rows, bootstrap):
    index = samples_by_history(rows, bootstrap)
    totals = Counter()
    for r in rows:
        totals.update(r["transfer"])
    output = {}
    for stage, span in (("first", PERIOD-CLOCK[0]), ("second", PERIOD-CLOCK[1])):
        n = totals[stage+"_observations"]
        denom = n * span
        ref = totals[stage+"_reference"]
        single = totals[stage+"_single"]
        mean = totals[stage+"_mean"]
        d = np.array([r["transfer"][stage+"_mean"]-r["transfer"][stage+"_single"] for r in rows])
        output[stage] = {
            "denominator": denom, "observations": n, "reference": ref,
            "single_winner": single, "mean_winner": mean, "held_upper": totals[stage+"_upper"],
            "winners_changed": totals[stage+"_changed"],
            "expected_gain_mean_over_single": ci(100*d[index].sum(axis=1)/denom, 100*(mean-single)/denom),
        }
    return output


def audit_development(study):
    cfg = validate_commitment(study)
    draw = read(study/"draw.json")
    rows = {}
    counts = Counter()
    effects = []
    for seed in cfg["seeds"]:
        key = f"dev-{seed}.json.gz"
        h = load_gzip(study/key)
        entry = cfg["assignment"][str(seed)]
        assert h["seed"] == seed and h["error_count"] == entry["errors"]
        assert h["cohort"] == f"training-{entry['group']}" and h["layout"] == list(range(2, EPOCHS, 2))
        world, truth, gold, tickets, faults = world_at(seed, draw["world"], h["error_count"])
        causal_rows(h["rule"], gold, faults, tickets)
        assert [case["clock"] for case in h["cases"]] == [e*PERIOD+CLOCK[0] for e in range(EPOCHS)]
        for case in h["cases"]:
            counts.update(audit_case(case, h["rule"], seed, draw, world, truth, gold, tickets, faults))
        rows[key] = sha(study/key)
        effects.append({
            "seed": seed, "cohort": h["cohort"], "error_count": h["error_count"],
            "transfer": retrospective(compact(h)),
        })
    assert counts["prefix_states"] == len(effects)*EPOCHS*HEADS*len(CHOICES)
    assert counts["second_paths"] == counts["prefix_states"]*TAILS*len(CHOICES)
    return {
        "commitment": sha(study/"input.json"), "rows": rows,
        "histories": len(effects), "paired_states": len(effects)*EPOCHS,
        "lab_ledger": dict(counts), "transfer": transfer_summary(effects, cfg["bootstrap"]),
        "per_history": effects,
    }


def audit_live(h, cfg, models, nonce):
    seed = h["seed"]
    error = cfg["faults"][str(seed)]
    _, _, gold, tickets, faults = world_at(seed, nonce, error)
    assert h["error_count"] == error and h["cohort"] == cfg["cohort"] and set(h["arms"]) == set(ARMS)
    assert h["layout"] == list(range(2, EPOCHS, 2))
    for arm, r in h["arms"].items():
        assert len(r["restart"]) == 64 and len(r["final"]) == len(r["erased"]) == len(r["uncompressed"]) == EPOCHS
        assert len(r["exact_forecasts"]) == len(r["passage"]) == EPOCHS*len(CLOCK)
        causal_rows(r, gold, faults, tickets)
        tracked = () if arm in CONTROLS else ("first",) if arm == FIRST else (
            ("second",) if arm == SECOND else ("first", "second")
        )
        observed = Counter()
        clock_order = [e*PERIOD+j for e in range(EPOCHS) for j in CLOCK]
        for t, row, probe in zip(clock_order, r["passage"], r["exact_forecasts"], strict=True):
            clock, base, features, _ = row
            assert clock == probe[0] == t and base == default(features)
            expected = base
            stage = "first" if t % PERIOD == CLOCK[0] else "second"
            if arm == FIXED:
                expected = (t//2) % len(CHOICES)
            elif arm == RANDOM:
                expected = Random(f"full-budget-first-second:{seed}:{t}").randrange(len(CHOICES))
            elif arm == ENTROPY:
                entropy = [round(-fsum(v*log(max(v, 1.e-40)) for v in row), 10) for row in probe[3]]
                expected = entropy.index(max(entropy))
            elif stage in tracked:
                expected = scalar_pick(features, base, models[model_name(arm)]["recipe"][stage])
                observed[stage+"_tested"] += 1
                observed[stage+"_changed"] += int(expected != base)
            assert expected == r["records"][t][4], (seed, arm, t, expected, r["records"][t][4])
        for stage in ("first", "second"):
            for term in ("tested", "changed"):
                name = stage+"_"+term
                assert observed[name] == r["cost"].get(name, 0)


def summarize_closed(rows, models, bootstrap):
    index = samples_by_history(rows, bootstrap)
    hits = {arm: np.array([h["arms"][arm]["scores"]["first"] for h in rows]) for arm in ARMS}
    best = max(CONTROLS, key=lambda a: hits[a].sum())
    best_draw = np.maximum.reduce([hits[a][index].sum(axis=1) for a in CONTROLS])
    denom = len(rows)*STEPS
    result = {}
    for arm in ARMS:
        records = [h["arms"][arm] for h in rows]
        reference = [h | {"arms": {REFERENCE: h["arms"][best], "candidate": h["arms"][arm]}} for h in rows]
        layout = cost_effect(reference, "candidate", False, True, index)
        all_fees = cost_effect(reference, "candidate", False, False, index)
        delta = 100*(hits[arm].sum()-hits[best].sum())/denom
        effects = ci(100*(hits[arm][index].sum(axis=1)-best_draw)/denom, delta)
        now = sum(sum(r["final"]) for r in records)
        erased = sum(sum(r["erased"]) for r in records)
        old_uncompressed = sum(sum(r["uncompressed"][:-1]) for r in records)
        old_final = sum(sum(r["final"][:-1]) for r in records)
        worst = min((b-a, h["seed"], e)
                    for h, r in zip(rows, records, strict=True)
                    for e, (a, b) in enumerate(zip(r["uncompressed"][:-1], r["final"][:-1], strict=True), 1))
        effects_by_family = {}
        for family in ("dsl", "repeat", "novel", "old-1-4", "old-5-12"):
            n = sum(r["scores"].get(family+":n", 0) for r in records)
            current = sum(r["scores"].get(family+":ok", 0) for r in records)
            control = sum(h["arms"][best]["scores"].get(family+":ok", 0) for h in rows)
            assert n == sum(h["arms"][best]["scores"].get(family+":n", 0) for h in rows)
            effects_by_family[family] = {
                "counts": [current, control, n], "difference_pp": round(100*(current-control)/n, 8) if n else None,
            }
        extra = 0
        if arm in LEARNED:
            policy = models[model_name(arm)]["recipe"]
            extra = 8*sum(1+len(policy[s]["model"]["coef"])+len(policy[s]["model"]["scale"])
                          for s in ("first", "second") if not (
                              (arm == FIRST and s == "second") or (arm == SECOND and s == "first")
                          ))
        peak = max(r["physical_peak"] for r in records)+extra
        assert peak <= 128*1024
        physical = (arm in LEARNED and delta > 0. and layout["feedback"][0] < layout["feedback"][1]
                    and all_fees["attained"][0] >= all_fees["attained"][1])
        result[arm] = {
            "first": [int(hits[arm].sum()), denom], "effect": effects,
            "layout_feedback": layout, "all_feedback": all_fees,
            "switches": [sum(r["cost"].get(s+"_changed", 0) for r in records) for s in ("first", "second")],
            "purchased": sum(r["cost"]["paid"] for r in records),
            "ordinary": sum(r["cost"]["ordinary"] for r in records),
            "all_evidence_transitions": sum(r["cost"].get("gradient_rows", 0) for r in records),
            "chord_proposals": sum(r["cost"].get("chord_proposals", 0) for r in records),
            "no_retrieval_pp": round(100*(now-erased)/(len(rows)*EPOCHS*24), 8),
            "old_mean_pp": round(100*(old_final-old_uncompressed)/(len(rows)*(EPOCHS-1)*24), 8),
            "worst_old_phase": [worst[1], worst[2], round(100*worst[0]/24, 8)],
            "families": effects_by_family,
            "private_peak": peak, "loaded_controller_bytes": extra,
            "physical_development_entry": bool(physical),
        }
    paired = hits[MEAN]-hits[SINGLE]
    return {
        "histories": len(rows), "comparator": best, "arms": result,
        "mean_minus_single": ci(100*paired[index].sum(axis=1)/denom, 100*paired.sum()/denom),
    }


def audit_closed(study, training, audit, retrain):
    cfg = validate_commitment(study)
    dev = validate_commitment(training)
    assert sha(training/"input.json") == cfg["development"] and sha(audit) == cfg["training_audit"]
    assert set(cfg["seeds"]).isdisjoint(dev["seeds"])
    model = read(study/"models.json")
    assert sha(study/"models.json") == cfg["locked_models"]
    if retrain:
        assert fit_models(training, dev) == model
        print("Both trained policies and all nested development folds reproduced.", flush=True)
    nonce = read(study/"draw.json")["nonce"]
    rows = []
    sealed = {}
    for seed in cfg["seeds"]:
        path = study/f"closed-{seed}.json.gz"
        h = load_gzip(path)
        assert h["seed"] == seed
        audit_live(h, cfg, model, nonce)
        rows.append(h)
        sealed[path.name] = sha(path)
    return {"commitment": sha(study/"input.json"), "rows": sealed, **summarize_closed(
        rows, model, cfg["bootstrap"],
    )}


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("development", "closed"))
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--training", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--retrain", action="store_true")
    a = p.parse_args()
    if a.mode == "development":
        result = audit_development(a.study)
        print("Paired ledger", result["lab_ledger"], flush=True)
        print("Action transfer", result["transfer"], flush=True)
    else:
        if a.training is None or a.audit is None:
            p.error("closed requires --training and --audit")
        result = audit_closed(a.study, a.training, a.audit, a.retrain)
        for arm, row in result["arms"].items():
            print(arm, {k: row[k] for k in ("first", "effect", "layout_feedback", "switches",
                                            "physical_development_entry")}, flush=True)
        print("Mean minus single", result["mean_minus_single"], flush=True)
    store(a.out, result)
