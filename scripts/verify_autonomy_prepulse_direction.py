"""Independently check the arrived ledger, modeled rank votes and paired outcomes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, DIM, EPOCHS, PERIOD, RANK, SIDES, canonical
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_early_contest import TARGETED
from scripts.autonomy_prepulse_direction import ENTRY_BYTES, ERROR, ITERATIONS, MIN_HISTORY, MODEL_SIZE, MODES, RESTARTS
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_consolidation_timing import AUDIT_SIZE
from scripts.run_autonomy_prepulse_direction import (
    ARMS, FIXED, FIXED_MIX, GRID, LAST_INTERVENTION, MID, POSITIVE_CUTOFF, PRIMARY, SHADOW, STEPS, USED,
    arguments, artifact, binding, earlier_trace, inputs, simulate,
)
from scripts.run_autonomy_opening_reissue_prior import PARENT
from scripts.verify_autonomy_early_contest import grades as frozen_grade
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_receipt_temperature import assess_bank
from scripts.verify_autonomy_second_proof_readout import grade_bank
from scripts.verify_autonomy_verified_value_replay import read, sha


def transfer_weights(reference, transfer, mix, base):
    if transfer is None or mix == 0.:
        return base
    probs = [a * (1. - mix) + b * mix for a, b in zip(reference, transfer, strict=True)]
    index = max(range(6), key=lambda j: (round(probs[j], 10), -j))
    return index if round(probs[index] - probs[base], 10) > POSITIVE_CUTOFF else base


def public_key(card):
    return ord(card["selectors"][0]) - ord("A"), ord(card["selectors"][1]) - ord("K")


def expected_graph(edges, target):
    i, j = target
    if not (any(a == i for a, _ in edges) and any(b == j for _, b in edges)):
        return False, False
    x, y = {i}, set()
    for _ in range(2 * SIDES):
        y.update(b for a, b in edges if a in x)
        x.update(a for a, b in edges if b in y)
    return True, j in y


def packed(card, answer, bit):
    table = card["table"]
    rows = [n for key, row in zip(table["ids"], table["rows"], strict=True) for n in (int(key), *row)]
    return bytes([card["date"], answer, bit, len(table["ids"]), *rows])


def judge_centers(draw, seed, world, truth):
    """Scoring-only pre-pulse directions, rebuilt with the independent rank rule."""
    h = Random(f"compose-rank-hidden-v1:{seed}:{draw['nonce']}")
    left, right, latent = ([[h.choice((-2, -1, 1, 2)) for _ in range(size)]
                            for _ in range(count)] for count, size in
                           ((SIDES, RANK), (SIDES, RANK), (RANK, DIM)))
    memory, out = {}, []
    for era in range(EPOCHS):
        i, j = public_key(world["tasks"][era * PERIOD])
        w = list(memory.get((i, j), [sum(left[i][c] * right[j][c] * latent[c][d] for c in range(RANK))
                                      for d in range(DIM)]))
        out.append(w.copy())
        if h.random() < .5:
            w[h.randrange(DIM)] += h.choice((-6, 6))
        if not any(w):
            w[0] = 1
        assert w == truth["weights"][era]
        memory[i, j] = w
    return np.asarray(out)


def laws(centers, arrivals, card):
    cloud = []
    for center in centers:
        cloud.append(center)
        for coordinate in range(DIM):
            for amount in (-6., 6.):
                edge = center.copy()
                edge[coordinate] += amount
                cloud.append(edge)
    heads = np.asarray(cloud)
    per_mode = [1. / 2.] + [1. / (4 * DIM)] * (2 * DIM)
    weights = np.tile(np.asarray(per_mode) / len(centers), len(centers))

    def answers(q):
        table = q["table"]
        fields = np.asarray([(10*a, 10*b, 10*c, 10*d, a*b, b*c, (2*d-9)**2)
                             for a, b, c, d, _ in table["rows"]])
        score = (heads @ fields.T) * 10. - np.asarray(table["ids"], dtype=float)
        code = [row[-1] for row in table["rows"]]
        return np.asarray(code)[np.round(score / 900., 11).argmax(axis=1)]

    for item, label, reported in arrivals:
        same = answers(item) == label
        weights *= same if reported == 2 else np.where(same == bool(reported), 1. - ERROR, ERROR)
    total = float(weights.sum())
    if total == 0.:
        return None
    return [float(weights[answers(card) == x].sum()) / total for x in range(6)]


def check_direction(raw, world, cfg, arm):
    states = {r["clock"]: r for r in raw["direction_fit"]}
    votes = {r["clock"]: r for r in raw["direction_votes"]}
    assert len(states) == len(raw["direction_fit"]) and len(votes) == len(raw["direction_votes"])
    wanted = MODES if arm == SHADOW else (USED[arm],)
    rows, replay, existing = raw["rows"], bytearray(), []
    by_era = defaultdict(list)
    fit_set, vote_set = set(), set()
    action_counts = np.zeros((2, 5), dtype=int)
    work = 0
    maximum = 0
    for t, row in enumerate(rows):
        e, tick = divmod(t, PERIOD)
        card = world["tasks"][t]
        if t >= DELAY:
            prior = world["tasks"][t - DELAY]
            if prior["date"] >= 0:
                assert type(row[3]) is bool
                emitted = rows[t - DELAY][1], int(row[3])
                replay.extend(packed(prior, *emitted))
                by_era[prior["date"]].append((prior, *emitted))
        if tick == 0:
            layout = public_key(card)
            support, connected = expected_graph(existing, layout)
            allowed = support and layout not in existing and e >= MIN_HISTORY
            selected = None
            if allowed:
                fit_set.add(t)
                selected = states[t]
                assert selected["key"] == list(layout) and selected["connected"] is connected
                assert selected["ledger"] == sha256(replay).hexdigest() and selected["count"] * ENTRY_BYTES == len(replay)
                assert set(selected["trials"]) == set(wanted)
                for model in selected["trials"].values():
                    shape = (RESTARTS * (1 if connected else 2**RANK), DIM)
                    c = np.asarray(model["center"], dtype=float)
                    assert c.shape == shape and np.isfinite(c).all()
                    assert len(model["loss"]) == RESTARTS and min(model["loss"]) >= 0.
                budget = len(wanted) * (ITERATIONS + 1) * RESTARTS
                assert selected["gradient_calls"] == budget
                work += budget * selected["count"]
            existing.append(layout)
        if tick in CLOCK:
            offer = world["offer"][str(t)][row[4]]
            replay.extend(packed(offer, row[5], 2))
            by_era[e].append((offer, row[5], 2))
        if t in votes:
            assert selected and tick < LAST_INTERVENTION and card["date"] == e
            current = votes[t]
            vote_set.add(t)
            assert set(current["transfer"]) == set(wanted) and current["arrived"] == len(by_era[e])
            assert abs(sum(current["law"]) - 1.) < 8.e-10 and min(current["law"]) >= 0.
            eligible = available = 0
            for k in wanted:
                evaluated = laws(selected["trials"][k]["center"], by_era[e], card)
                logged = current["transfer"][k]
                if evaluated is None:
                    assert logged is None
                else:
                    np.testing.assert_allclose(evaluated, logged, atol=1.e-9, rtol=0.)
                    available += 1
                mix = 0. if arm == SHADOW else (FIXED_MIX if arm == FIXED else cfg["direction_fit"]["mix"][k])[int(tick >= CLOCK[0])]
                response = transfer_weights(current["law"], logged, mix, current["reference"])
                assert current["answer"] == response
                eligible += int(mix > 0. and logged is not None)
            assert row[1] == current["answer"]
            action_counts[int(tick >= CLOCK[0])] += [1, available, eligible,
                                                     int(row[1] != current["reference"]),
                                                     int(row[1] == row[2]) - int(current["reference"] == row[2])]
        elif selected is not None and tick < LAST_INTERVENTION and card["date"] == e:
            raise AssertionError(f"Missing in-scope forecast at {t}")
        inflight = sum(world["tasks"][j]["date"] >= 0 for j in range(max(0, t - DELAY + 1), t + 1))
        mode_bytes = (len(wanted) * RESTARTS * MODEL_SIZE * 8) if fit_set else 0
        center_bytes = 0 if selected is None or tick == PERIOD - 1 else sum(
            len(q["center"]) * DIM * 8 for q in selected["trials"].values())
        maximum = max(maximum, len(replay) + 2 * len(existing) + ENTRY_BYTES * inflight + mode_bytes + center_bytes)
    assert fit_set == set(states) and vote_set == set(votes)
    end = raw["terminal"]
    assert end["direction_ledger"] == replay.hex() and end["direction_work"] == work
    assert end["direction_keys"] == [list(edge) for edge in existing]
    assert end["direction_max"] == maximum
    assert 0 < maximum < 32_768
    assert end["direction_queue"] == {str(t + DELAY): packed(world["tasks"][t], rows[t][1], 0).hex()
                                      for t in range(STEPS - DELAY, STEPS) if world["tasks"][t]["date"] >= 0}
    return {"fit_states": len(states), "vote": action_counts.tolist(), "history_gradient_items": work,
            "private_added": maximum, "manual_interventions": 0}


def development_features(raw, centers):
    data = np.zeros((2, len(MODES), len(GRID), 4), dtype=int)
    calibration = np.zeros((2, len(MODES), 4))
    angles = np.zeros((2, len(MODES), 4))
    for state in raw["direction_fit"]:
        k = int(state["connected"])
        theta = centers[state["clock"] // PERIOD]
        if not theta.any():
            continue
        real = theta / np.linalg.norm(theta)
        origin = np.asarray(state["origin"], dtype=float)
        ref = float(origin @ real / max(np.linalg.norm(origin), 1.e-15))
        for i, name in enumerate(MODES):
            coordinates = np.asarray(state["trials"][name]["center"])
            dot = coordinates @ real / np.linalg.norm(coordinates, axis=1).clip(min=1.e-15)
            average = coordinates.mean(axis=0)
            norm = float(np.linalg.norm(average))
            angle = float(average @ real / norm) if norm > 1.e-8 else 0.
            angles[k, i] += [1, ref, angle, float(dot.max())]
    for row in raw["direction_votes"]:
        t = row["clock"]
        part = int(t % PERIOD >= CLOCK[0])
        actual = raw["rows"][t][2]
        one = np.eye(6)[actual]
        for i, name in enumerate(MODES):
            transfer = row["transfer"][name]
            baseline = np.asarray(row["law"])
            candidate = baseline if transfer is None else np.asarray(transfer)
            calibration[part, i] += [1, int(transfer is not None),
                                      float(np.square(baseline - one).sum()),
                                      float(np.square(candidate - one).sum())]
            for j, m in enumerate(GRID):
                p = transfer_weights(baseline, transfer, m, row["reference"])
                data[part, i, j] += [int(p == actual), int(p != row["reference"]),
                                    1, int(transfer is not None)]
    return {"grid": data.tolist(), "calibration": calibration.round(8).tolist(), "angles": angles.round(8).tolist()}


def selected_fit(sources):
    def summary(records):
        return np.asarray([h["grid"] for h in records]).sum(axis=0)

    def choose(matrix):
        return {name: [max(range(len(GRID)), key=lambda j: (matrix[p, i, j, 0], -matrix[p, i, j, 1], -j))
                       for p in range(2)] for i, name in enumerate(MODES)}

    selected = choose(summary(sources))
    fold_results = []
    for fold in range(4):
        held = [h for j, h in enumerate(sources) if j // 3 == fold]
        train = [h for j, h in enumerate(sources) if j // 3 != fold]
        options = choose(summary(train))
        scores = summary(held)
        fold_results.append({name: {"choice": [GRID[j] for j in options[name]],
                                    "held": [scores[p, i, j].tolist() for p, j in enumerate(options[name])],
                                    "reference": scores[:, i, 0, :].tolist()} for i, name in enumerate(MODES)})
    return {"mix": {name: [GRID[j] for j in val] for name, val in selected.items()},
            "grid": summary(sources).tolist(), "folds": fold_results,
            "calibration": np.asarray([h["calibration"] for h in sources]).sum(axis=0).round(6).tolist(),
            "angles": np.asarray([h["angles"] for h in sources]).sum(axis=0).round(6).tolist()}


def assess_one(root, cfg, draw, stage, run, replay):
    seed = run["seed"]
    world, truth, faults = binding(draw, seed)
    pair = {}
    for arm, fingerprint in run["archives"].items():
        path = artifact(root, seed, arm)
        assert sha(path) == fingerprint
        raw = load_gzip(path)
        if replay:
            launched = (simulate if arm in (*ARMS, SHADOW) else earlier_trace)(cfg, draw, seed, arm)
            assert canonical(launched) == canonical(raw), arm
        if arm not in (*ARMS, SHADOW):
            pair[arm] = frozen_grade(raw, cfg, world, truth, faults, draw, seed, arm)
            continue
        diag = check_direction(raw, world, cfg, arm)
        rt, marks = tally(raw["rows"], world, truth, faults)
        assert marks == raw["milestones"]
        bank = {}
        grade_bank(raw, world, PARENT, bank, (0, STEPS))
        state = assess_bank(raw, bank, draw, seed, world, truth)
        assert state["writes"] == 80 and rt["paid"] == 40
        auxiliary = (development_features(raw, judge_centers(draw, seed, world, truth))
                     if stage == "development" else None)
        pair[arm] = state | {"tally": rt, "milestone": marks, "direction": diag,
                             "late": sum(r[1] == r[2] for r in raw["rows"] if r[0] % PERIOD >= CLOCK[1]),
                             "development": auxiliary}
    print("Verified prepulse", stage, seed, flush=True)
    return {"seed": seed, "error_count": len(faults), "arms": pair}


def detail(scores, method, total):
    again = defaultdict(lambda: [0, 0, 0])
    policies = defaultdict(Counter)
    for h in scores:
        before, after = (h["arms"][k] for k in (TARGETED, PRIMARY))
        for group, x, y in zip(before["keys"][:-1], before["probes"][:-1], after["probes"][:-1], strict=True):
            cell = again[group.rsplit(":", 1)[0]]
            cell[0] += x
            cell[1] += y
            cell[2] += AUDIT_SIZE
        for k in ARMS:
            cell = h["arms"][k]["direction"]
            policy = policies[k]
            policy["fit_states"] += cell["fit_states"]
            policy["changed"] += sum(x[3] for x in cell["vote"])
            policy["immediate_change"] += sum(x[4] for x in cell["vote"])
            policy["history_gradient_items"] += cell["history_gradient_items"]
            policy["peak_additional_serialized_bytes"] = max(policy["peak_additional_serialized_bytes"], cell["private_added"])
    best = total["arms"][total["best"]]
    main = total["arms"][PRIMARY]
    saving = main["strongest_fees"]
    first = total["first_joint"]
    gate = (first["effect_pp"] >= 1. and first["interval_95_pp"][0] > 0.
            and saving["common"] > 0 and saving["feedback"][0] <= saving["feedback"][1]
            and main["censored_fees"] <= best["censored_fees"]
            and main["erasure"]["effect_pp"] > 0 and main["old_effect"]["effect_pp"] >= -3.)
    return {"input": total["input"], "cuda_entry": gate, "policies": dict(policies), "families": dict(again)}


def write_exact(target, payload):
    if target.exists():
        assert read(target) == payload, target
    else:
        durable(target, payload)


def audit(args):
    method, draw, cfg = inputs(args)
    root, stage = args.root, method["stage"]
    cap = read(root / "capture.json")
    tag = sha(root / "input.json")
    assert cap["input"] == tag and [row["seed"] for row in cap["histories"]] == draw["seeds"]
    histories = cap["histories"]
    for row in histories:
        assert set(row["archives"]) == set(method["arms"])
    n = len(histories)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        scores = list(pool.map(assess_one, [root]*n, [cfg]*n, [draw]*n, [stage]*n, histories,
                               [not args.recorded_only]*n))
    if stage == "development":
        fit = selected_fit([h["arms"][SHADOW]["development"] for h in scores])
        args.out.mkdir(parents=True, exist_ok=True)
        write_exact(args.out / "development.json", {"input": tag, "fit": fit, "histories": scores})
        write_exact(args.out / "fit.json", fit)
        write_exact(args.out / "verified-fit.json", {"input": tag, "capture": sha(root / "capture.json"),
                                                      "fit": sha(args.out / "fit.json")})
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        out = args.out / "program.json"
        report(root, method, scores, out, arms=method["arms"], primary=PRIMARY, reference=TARGETED)
        total = read(out)
        write_exact(args.out / "mechanism.json", detail(scores, method, total))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recorded-only", action="store_true")
    audit(p.parse_args())
