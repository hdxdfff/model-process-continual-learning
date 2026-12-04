"""Independently reconstruct five-symbol receipt traces and fixed-budget scores."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import permutations
from pathlib import Path

import numpy as np

from scripts.autonomy_affine_receipt_graph import FORMS, LABELS
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, STATES
from scripts.run_autonomy_protected_affine_control import fixture_forms
from scripts.study_autonomy_affine_temporal_messages import combine
from scripts.study_autonomy_affine_temporal_survival import survival
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_complementary_fields import factor, full_mixed, qualification
from scripts.verify_autonomy_affine_lookahead_studies import compare
from scripts.verify_autonomy_affine_panel_policy import panel
from scripts.verify_autonomy_affine_temporal_studies import compute, public_input, recompute, update
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_protected_affine_control import apply_notice, condition, old_response, response

FIRST_ACTION = frozenset((0, 7, 14))
VALUES = np.asarray(ATOMS)[STATES]
MAIN = "side-adaptive-carry"
SIDE = len(FORMS) + 15
CARRY = {
    "side-fixed-carry", MAIN, "side-adaptive-qualify", "side-scalar-carry",
    "side-composition-carry", "side-composition-qualify",
}
ORDERS = tuple(permutations(range(3), 2))


def probe(query):
    if query < 15:
        role, x = divmod(query, 5)
        return (role,), x
    order, x = divmod(query - 15, 5)
    return ORDERS[order], x


def evidence(world, roles, coordinate):
    for role in roles:
        coordinate = (world[..., role, 0] * coordinate + world[..., role, 1]) % 5
    return coordinate


def alternatives(p, role, world, compositional):
    branches = {}
    for query in range(45 if compositional else 15):
        roles, x = probe(query)
        if role in roles or (len(roles) == 1 and x not in (0, 1, 3)):
            continue
        visible = evidence(world, roles, x)
        branch = p.copy()
        condition(branch, evidence(VALUES, roles, x) == visible, 0.)
        branches[query] = branch
    return branches


def seal_shadow(counts, scores, actual):
    assert counts["observed_first"] == scores[actual]
    counts["oracle_first"] = max(scores.values())
    counts["oracle_single"] = max(hit for query, hit in scores.items() if query < 15)
    return counts


def start(history, phase, active, memories, rates, *, edge_stay=None):
    factors = []
    present = set()
    for row in history:
        core = bytearray(row[:4])
        retained = []
        for offset in range(4, len(row), 3):
            field, key, label = row[offset:offset + 3]
            if field == SIDE:
                retained.append((key, label))
            else:
                core.extend((field, key, label))
        prior = factor(core).ravel().copy()
        for key, reply in retained:
            roles, x = probe(key)
            prior[evidence(VALUES, roles, x) != reply] = 0.
        prior /= prior.mean()
        stamp, ports = row[0], tuple(row[1:4])
        present.update((stamp, port) for port in ports)
        factors.append((stamp, ports, prior.reshape(20, 20, 20)))
    for port, (atom, stamp) in memories.items():
        if (stamp, port) not in present:
            mass = np.full(20, .005)
            mass[ATOMS.index(tuple(atom))] += .90
            factors.append((stamp, (port,), mass))
    rate = edge_stay if edge_stay is not None else partial(survival, before=rates[0], after=rates[1])
    factors.sort(key=lambda f: (f[0], f[1]))
    return combine(factors, active, phase, 6, True, edge_stay=rate)[0]


def initial(role, choice, reading, world):
    assert 0 <= role < 3 and -1 <= choice < len(ATOMS)
    gain, bias = world[role]
    hidden = choice >= 0 and (gain, bias) == ATOMS[choice]
    assert reading == (0 if hidden else gain)
    indices = STATES[:, role]
    values = VALUES[:, role, 0].copy()
    if choice >= 0:
        values[indices == choice] = 0
    return values == reading


def final(role, choice, reading, query, symbol, world, permits_composition):
    if reading:
        assert query == -1
        gain, bias = world[role]
        assert symbol == (gain + 2 * bias) % 5
        values = (VALUES[:, role, 0] + 2 * VALUES[:, role, 1]) % 5
        atom = (reading, (3 * (symbol - reading)) % 5)
    else:
        assert 0 <= query < (45 if permits_composition else 15)
        roles, x = probe(query)
        assert role not in roles and (len(roles) == 2 or x in (0, 1, 3))
        assert symbol == evidence(np.asarray(world), roles, x) and choice >= 0
        values = evidence(VALUES, roles, x)
        atom = ATOMS[choice]
    assert atom == world[role]
    restriction = values == symbol
    return atom, restriction


def whole(seed, scenes, record, method, rates):
    current = {}
    deferred = {}
    history = []
    totals = Counter()
    peak = 0
    side_effects = []
    permits_composition = method.startswith("side-composition-")
    for phase, (scene, log) in enumerate(zip(scenes, record["cycles"], strict=True)):
        truth = tuple(map(tuple, scene["current"]))
        active = scene["slots"]
        history = [row for row in history if phase - row[0] <= 7]
        if phase == 10:
            assert record["archive_bytes"] == sum(len(row) + 1 for row in history)
        p = start(history, phase, active, current, rates)
        assert panel(p, DEV) == log["start_panel"]
        packet = bytearray((phase, *active))
        shadow = None
        shadow_counts = None
        pending = None
        totals_phase = Counter()
        for tick, (task, event) in enumerate(zip(scene["tasks"], log["ticks"], strict=True)):
            time = 25 * phase + tick
            arrivals = [deferred.pop(time)] if time in deferred else []
            assert event["arrivals"] == arrivals
            for stamp, legacy, form, x, value in arrivals:
                if stamp == phase and not legacy:
                    packet.extend((LABELS[form], x, value))
            apply_notice(p, phase, arrivals)
            if shadow is not None:
                apply_notice(shadow, phase, arrivals)
                for choice_p in choices.values():
                    apply_notice(choice_p, phase, arrivals)
            form, x = public_input(task, scene["aliases"])
            target = compute(form, x, scene["legacy"] if task["old"] else truth)
            bank = {k: tuple(v) for k, (v, _) in current.items()}
            answer = old_response(bank, form, x) if task["old"] else response(p, form, x)
            assert target == task["gold"] and answer == event["answer"], (seed, method, phase, tick)
            hit = int(target == answer)
            if shadow is not None and not task["old"]:
                shadow_counts["tasks"] += 1
                shadow_counts["matched_first"] += int(response(shadow, form, x) == target)
                shadow_counts["observed_first"] += hit
                for key, choice_p in choices.items():
                    scores[key] += int(response(choice_p, form, x) == target)
            totals_phase.update(first=hit, old=hit * int(task["old"]), released=len(arrivals),
                                bad=int(task["bad"]))
            if task["notice"] is not None:
                deferred[time + 5] = [phase, task["old"], form, x, task["notice"]]
            if "offer" in event:
                assert pending is None and tick in FIRST_ACTION
                assert "proof" not in event and "write" not in event
                if shadow is not None:
                    side_effects.append(seal_shadow(shadow_counts, scores, actual_query))
                shadow = None
                role, choice, reading = event["offer"]
                stencil = initial(role, choice, reading, truth)
                condition(p, stencil, 0.)
                pending = role, choice, reading, stencil
                totals_phase.update(paid=1, primitives=2, enriched=int(choice >= 0))
                continue
            if pending is None:
                assert "proof" not in event and "write" not in event
                continue
            role, choice, reading, stencil = pending
            exact_role, query, symbol = event["proof"]
            assert role == exact_role
            atom, restriction = final(role, choice, reading, query, symbol, truth, permits_composition)
            assert set(STATES[stencil & restriction, role]) == {ATOMS.index(atom)}
            has_side = query >= 0
            if has_side:
                assert shadow is None
                shadow = p.copy()
                shadow_counts = Counter(phase=phase, receipt_tick=tick, composition=int(query >= 15))
                choices = alternatives(shadow, role, np.asarray(truth), permits_composition)
                scores = dict.fromkeys(choices, 0)
                actual_query = query
            condition(p, restriction, 0.)
            writer, payload, lost = event["write"]
            assert writer == role and tuple(payload) == atom
            if active[role] not in current and len(current) == 8:
                expected = min((key for key in current if key not in (0, 4, 8)),
                               key=lambda key: (key in active, current[key][1], key))
            else:
                expected = None
            assert lost == expected
            update(current, phase, active[role], atom, lost)
            packet.extend((len(FORMS), role, ATOMS.index(atom)))
            carry = has_side and method in CARRY
            if carry:
                packet.extend((SIDE, query, symbol))
            totals_phase.update(paid=1, primitives=2, certificates=1, completed=1,
                                side=int(has_side), carried=int(carry))
            pending = None
        assert pending is None
        if shadow is not None:
            shadow_counts["matched_panel"] = qualification(seed, phase, scene, panel(shadow, DEV))
            shadow_counts["observed_panel"] = log["qualification"]
            side_effects.append(seal_shadow(shadow_counts, scores, actual_query))
        forecast = panel(p, DEV)
        assert forecast == log["end_panel"]
        scored = qualification(seed, phase, scene, forecast)
        assert scored == log["qualification"]
        assert log["stored"] == [[k, *current[k]] for k in sorted(current)]
        assert len(current) <= 8
        totals_phase.update(qualified=int(scored >= 18), panel_correct=scored)
        assert all(log["counts"].get(k, 0) == count for k, count in totals_phase.items())
        peak = max(peak, len(packet) + sum(map(len, history)))
        if len(packet) > 4:
            history.append(bytes(packet))
        totals.update(totals_phase)
    assert peak == record["peak_archive"]
    assert list(deferred.values()) == record["queued"]
    assert tuple(totals[k] for k in ("paid", "primitives", "certificates", "completed")) == (32, 64, 16, 16)
    assert all(record["scores"].get(key, 0) == val for key, val in totals.items())
    return totals, side_effects


def audit(job):
    seed, records, rates = job
    scenes = fixture_forms(seed, DEV)
    recompute(seed, scenes, records["graph"])
    totals = {}
    side = {}
    for method, record in records.items():
        if method == "graph":
            tally = Counter({key: record["scores"][key] for key in ("first", "old", "paid", "primitives", "qualified")})
        elif method in ("scalar-durable", "relation-durable"):
            tally = full_mixed(seed, scenes, record, rates, method == "relation-durable")
        else:
            tally, side[method] = whole(seed, scenes, record, method, rates)
        tally["attained"] = int(tally["qualified"] >= 18)
        totals[method] = tally
    return totals, side


def main(primary=MAIN):
    parser = ArgumentParser(description=__doc__)
    for name in ("results", "calibration", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--composition", action="store_true")
    args = parser.parse_args()
    source, cal = read(args.results), read(args.calibration)
    assert source["calibration"] == digest(args.calibration)
    assert len(set(source["seeds"])) == len(source["runs"]) == 24
    rates = cal["forecasts"]["calibrated-split"]
    jobs = zip(source["seeds"], source["runs"], [rates] * len(source["runs"]), strict=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checked = list(pool.map(audit, jobs))
    totals = {}
    effects = {}
    for counters, side in checked:
        for method, counter in counters.items():
            totals.setdefault(method, Counter()).update(counter)
        for method, events in side.items():
            out = effects.setdefault(method, Counter())
            out["events"] += len(events)
            for record in events:
                for key in ("tasks", "matched_first", "observed_first", "matched_panel", "observed_panel", "composition",
                            "oracle_first", "oracle_single"):
                    out[key] += record[key]
    for method, row in totals.items():
        assert all(source["totals"][method].get(k, 0) == count for k, count in row.items())
    method = "side-composition-carry" if args.composition else primary
    compare(source, method, source["contrast"])
    save_json(args.output, {"sha256": digest(args.results), "totals": totals, "same_state": effects,
                             "histories": [{"seed": s, "side": d[1]}
                                           for s, d in zip(source["seeds"], checked, strict=True)]})
    print("Verified independent receipt trace", len(checked), "histories", flush=True)
    print(effects, flush=True)


if __name__ == "__main__":
    main()
