"""Independently check receipt likelihoods, selected states, and closed-book retention."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_joint_prior import STEPS as FIT_STEPS, WIDTH as STRUCTURES
from scripts.autonomy_composed_joint_prior import pack_history, summary_source
from scripts.autonomy_composed_posterior import BASE_WIDTH, prior_observations
from scripts.autonomy_composed_rank import CAP, CLOCK, DELAY, DIM, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_composed_receipt_model import LEVELS, WEIGHT
from scripts.autonomy_composed_refresh_schedule import FIXED, MASS, WIDTH
from scripts.autonomy_composed_sign_transfer import STARTS
from scripts.autonomy_covariance_calibration import (
    ADAPTIVE, BASELINE, DECAY, DIRECTIONS_PER_SHAPE, FLOOR, MARGIN,
    ORIGINAL, PRIMARY, SHAPES, replay_scores,
)
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_covariance_calibration import ARMS, CONTROLS, evaluate, inputs
from scripts.run_autonomy_hidden_rank_bank import STEPS, ZERO, binding
from scripts.verify_autonomy_hidden_rank_bank import tally
from scripts.verify_autonomy_lattice_refit import report
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess, posterior_for


def score_in_probability_space(seed, era, shapes, prior, samples):
    """Use a table over both direction and error rate, with a different update formula."""
    rng = np.random.default_rng([seed, era, 25816935])
    components = [np.eye(DIM) * BASE_WIDTH ** 2, *shapes]
    normals = rng.normal(size=(len(components), DIRECTIONS_PER_SHAPE, DIM))
    raw = np.concatenate([x @ np.linalg.cholesky(s).T
                          for x, s in zip(normals, components, strict=True)])
    direction = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    fields = direction * (BASE_WIDTH * np.sqrt(DIM))
    density = []
    for shape in components:
        values, axes = np.linalg.eigh(shape)
        distance = np.sum((direction @ axes) ** 2 / values, axis=1)
        density.append(distance ** (-DIM / 2.) / np.sqrt(np.prod(values)))
    density = np.asarray(density)
    ratios = density[1:] / density.mean(axis=0)
    weights = ratios / ratios.sum(axis=1, keepdims=True)
    states = weights[:, :, None] * prior
    answered = []
    for row, mask, exact in samples:
        winner = (row[3] @ fields.T - row[-1][:, None]).argmax(axis=0)
        permitted = mask[winner][:, None]
        if exact:
            event = FLOOR / 6. + (1. - FLOOR) * permitted
        else:
            event = np.where(permitted, 1. - LEVELS, LEVELS)
        states *= event
        probability = states.sum(axis=(1, 2))
        states /= probability[:, None, None]
        answered.append(np.log(probability))
    return np.asarray(answered)


def verify_kernel(out):
    fields, ties, codes = prior_observations(7, "covariance-kernel-independent")
    checks = [
        ((0, 0, 0, x, c, t), np.eye(6, dtype=bool)[(i + 2) % 6] if i in (0, 4) else (c >= i % 6),
         i in (0, 4))
        for i, (x, t, c) in enumerate(zip(fields, ties, codes, strict=True))
    ]
    rotation = np.roll(np.eye(DIM), 2, axis=0)
    a = np.diag(np.arange(1., DIM + 1)) * 9.
    shapes = np.stack((np.eye(DIM) * BASE_WIDTH ** 2, a, rotation @ a @ rotation.T, a * 2.))
    _, steps, counts = replay_scores(524830, 3, shapes, WEIGHT, checks)
    a = score_in_probability_space(524830, 3, shapes, WEIGHT, checks)
    b = np.asarray([v for _, v in steps])
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(a[:, 1], a[:, 3], atol=1e-12, rtol=0.)
    assert np.isfinite(a).all() and np.all(a < 1e-12)
    durable(out, {"cases": len(checks), "directions": counts[0],
                  "scale_equivalent_columns": [1, 3], "log_probability": np.round(a, 8).tolist()})


def ordinal_choice(arm, fresh, trust):
    if not fresh or arm == ORIGINAL:
        return ORIGINAL
    if arm not in ADAPTIVE:
        return arm
    scores = trust[ADAPTIVE.index(arm)]
    best = max(range(len(scores)), key=scores.__getitem__)
    return SHAPES[best] if scores[best] > MARGIN else BASELINE


def check_completed_window(key, era, opening, closed, data, stamp_record, trust, replay):
    shapes = np.asarray(opening["candidates"])
    prior = np.asarray(opening["likelihood"])
    assert closed["clock"] == era and closed["shape"] == stamp(shapes.tolist())
    assert closed["law"] == prior.tolist() and closed["before"] == trust.tolist()
    assert shapes.shape == (len(SHAPES), DIM, DIM)
    np.testing.assert_allclose(shapes, shapes.transpose(0, 2, 1), rtol=0., atol=1e-11)
    np.testing.assert_allclose(np.trace(shapes, axis1=1, axis2=2), np.trace(shapes[0]), rtol=0., atol=1e-7)
    values = np.linalg.eigvalsh(shapes)
    assert values.min() > 0.
    np.testing.assert_allclose(values[0], values[1], rtol=0., atol=3e-8)
    np.testing.assert_allclose(values[2], values[3], rtol=0., atol=3e-8)
    exact = np.asarray([flag for _, _, flag in data])
    assert exact.sum() == 2 and [flag for flag, _ in closed["steps"]] == exact.tolist()
    steps = np.asarray([score for _, score in closed["steps"]])
    assert steps.shape == (len(data), len(SHAPES)) and np.isfinite(steps).all() and np.all(steps <= 1e-10)
    assert closed["evidence"] == stamp_record
    points = (len(SHAPES) + 1) * DIRECTIONS_PER_SHAPE
    assert closed["work"] == [points, 2, len(data) - 2, points * len(data)]
    if replay:
        actual = score_in_probability_space(key, era, shapes, prior, data)
        np.testing.assert_allclose(actual, steps, rtol=0., atol=1e-10)
    expected = np.stack((steps[exact].mean(axis=0), steps.mean(axis=0)))
    score = np.asarray(closed["scores"])
    np.testing.assert_allclose(expected, score, rtol=0., atol=1.1e-10)
    update = np.round(DECAY * trust + np.clip(score - score[:, :1], -.5, .5), 10)
    assert update.tolist() == closed["after"]
    return update


def audit_archive(arm, record, draw, seed, world, truth, replay, *, separate_live_panel=False, expected_writes=None):
    end = record["terminal"]
    assert len(record["mid"]) == 64 and not end["readout"] and end["prior_arm"] == arm
    saved = end["covariance"]
    assert saved["calibration_peak"] <= CAP and len(saved["commits"]) == EPOCHS
    rows = record["rows"]
    writes = {x["clock"]: x for x in record["events"] if "write" in x}
    commits = {x["clock"]: x for x in record["events"] if "published_sha" in x}
    openings = {x["clock"]: x for x in record["events"] if "prior_choice" in x}
    calibration = {x["clock"]: x["calibration"] for x in record["events"] if "calibration" in x}
    schedule = {t for t in range(STEPS) if t % PERIOD in (*CLOCK, *FIXED)}
    assert set(writes) == (schedule if expected_writes is None else expected_writes)
    assert set(commits) == set(range(PERIOD - 1, STEPS, PERIOD)) and set(openings) == set(range(0, STEPS, PERIOD))
    assert record["actions"] == [[r[0], r[4], r[4], None] for r in rows if r[4] is not None]
    rates = np.asarray([WEIGHT.tolist(), *end["agent"]["receipt_model"]["trace"]])
    eligible = set()
    history, seen = {}, set()
    learned = np.zeros((len(ADAPTIVE), len(SHAPES)))
    used, regular = 0, 0
    work = np.zeros(4, dtype=np.int64)
    probes, erased, panels, keys = [], [], [], []
    for t, row in enumerate(rows):
        era, offset = divmod(t, PERIOD)
        if offset == 0:
            samples = []
            selectors = world["panel"][era][0]["selectors"]
            fresh = tuple(selectors) not in seen
            seen.add(tuple(selectors))
            opening = openings[t]
            assert opening["fresh"] == fresh
            assert opening["trust"] == learned.tolist() and opening["likelihood"] == rates[era].tolist()
            selected = ordinal_choice(arm, fresh, learned)
            assert selected == opening["prior_choice"]
            exists = fresh and era >= STARTS[0]
            assert exists == (opening["candidates"] is not None)
            if exists:
                eligible.add((era + 1) * PERIOD - 1)
                used += int(selected not in (ORIGINAL, BASELINE))
        if t >= DELAY:
            source = t - DELAY
            card = world["tasks"][source]
            if card["date"] == era:
                item = example(card)
                mask = (item[4] == rows[source][1]) == row[3]
                if mask.any() and not mask.all():
                    samples.append((item, mask, False))
        if offset in CLOCK:
            card = world["offer"][str(t)][row[4]]
            assert writes[t]["card"] == stamp(card) and writes[t]["verdict"] == row[5]
            item = example(card)
            samples.append((item, item[4] == row[5], True))
        if offset != PERIOD - 1:
            continue
        history[era] = summary_source(selectors, samples)
        legal_digest = stamp(pack_history({era: history[era]}))
        cycle, proof, rows_fitted, size = saved["commits"][era]
        assert cycle == era and proof == legal_digest and size <= saved["calibration_peak"]
        expected = STRUCTURES * FIT_STEPS * sum(len(x[1]) for x in history.values()) if era + 1 in STARTS else 0
        assert expected == rows_fitted
        regular += expected
        if t in eligible:
            learned = check_completed_window(seed, era, opening, calibration[t], samples, legal_digest, learned, replay)
            work += calibration[t]["work"]
        key = scope(world["panel"][era][0])
        keys.append(key)
        points = np.asarray(end["simulated_output"][key])
        last = era * PERIOD + FIXED[-1]
        assert points.shape == (WIDTH, DIM)
        h = stamp(points.tolist())
        assert h == writes[last]["prediction_sha"] == commits[t]["published_sha"] == end["published_hashes"][key]
        mass = np.asarray(writes[last].get("initial_mass", MASS)).copy()
        for j in range(last + 1, t + 1):
            source = j - DELAY
            card = world["tasks"][source]
            if card["date"] == era:
                mass = posterior_for(card, points, rows[source][1], rows[j][3], mass, float(rates[era] @ LEVELS), 1.)[0]
        np.testing.assert_allclose(mass, end["published_mass"][key], atol=2e-12, rtol=0.)
        value = assess(world["panel"][era], points, mass, truth)
        assert value == end["released"][str(era)]
        assert separate_live_panel or value == row[6]
        panels.append(value)
        check = witness(draw, seed, era, world["tasks"][era * PERIOD])
        probes.append(assess(check, points, mass, truth))
        erased.append(assess(check, np.asarray(ZERO), mass, truth))
    assert keys == end["slots"] and panels == record["closed"] and set(calibration) == eligible
    assert saved["fit_rows"] == regular and saved["history"] == pack_history(history)
    assert saved["trust"] == learned.tolist()
    return {"probes": probes, "erased": erased, "keys": keys, "used": used, "fallbacks": 0,
            "work": [regular, *work.tolist()], "writes": len(writes),
            "weight_updates": end["weight_updates"], "bytes": saved["calibration_peak"]}


def one(root, cfg, draw, meta, replay):
    seed = meta["seed"]
    p = root / f"run-{seed}.json.gz"
    assert sha(p) == meta["file"]
    data = load_gzip(p)
    world, truth, faults = binding(draw, seed)
    assert set(data) == set(ARMS)
    arm_data = {}
    for arm, record in data.items():
        if replay:
            assert evaluate(cfg, draw, seed, arm) == record
        numbers, target = tally(record["rows"], world, truth, faults)
        assert target == record["milestones"]
        late = sum(r[1] == r[2] and card["date"] == r[0] // PERIOD and r[0] % PERIOD >= CLOCK[1]
                   for r, card in zip(record["rows"], world["tasks"], strict=True))
        arm_data[arm] = {"tally": numbers, "milestone": target, "late": late}
        if arm not in CONTROLS:
            arm_data[arm] |= audit_archive(arm, record, draw, seed, world, truth, replay)
    print("Verified precommitted covariance, held scores, and legal feedback", seed, flush=True)
    return {"seed": seed, "error_count": len(faults), "cohort": "held-covariance-calibration", "arms": arm_data}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    verify_kernel(a.kernel)
    cfg, draw = inputs(a.root)
    capture = read(a.root / "capture.json")["history"]
    assert [x["seed"] for x in capture] == draw["seeds"]
    n = len(capture)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        verified = list(pool.map(one, [a.root] * n, [cfg] * n, [draw] * n, capture, [a.replay] * n))
    report(a.root, cfg, verified, a.out, arms=ARMS, primary=PRIMARY, reference=BASELINE)
