"""Lock actual task submissions in one branch and let them vary in another."""

from argparse import ArgumentParser
from pathlib import Path
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, DELAY, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import ALPHA_DENOMINATOR, PART
from scripts.autonomy_composed_feedback import ANCHORED, MODELS, REFERENCE, ReceiptLearner, next_receipt_probability
from scripts.autonomy_composed_passage import PassageLearner, PassageStream
from scripts.autonomy_composed_rank import TARGET, example, make_world, stamp
from scripts.run_autonomy_composed_posterior_qwen import calls, committed
from scripts.run_autonomy_composed_preview import FILES as BASE_FILES
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


ARCHIVES = ("passage", "coupled", "preview")
FILES = (*BASE_FILES, "scripts/autonomy_composed_feedback.py",
         "scripts/run_autonomy_composed_feedback.py", "docs/autonomy-composed-feedback.md")
INTERVALS = ((2, 4), (4, 8), (8, 12), (12, 25))


def make_stream(seed, name, world, hidden, method, raw):
    engine = PassageStream(seed, REFERENCE, world, hidden, method, raw)
    if name != REFERENCE:
        engine.actor = ReceiptLearner(seed, method, name)
    return engine


def controls_at_start(reference, time, already):
    if time >= DELAY and reference.samples[time - DELAY] is None:
        assert reference.recorded_receipt is not None
        already[int(reference.recorded_receipt)] += 1


def origin_trace(seed, world, hidden, method, raw):
    engine = make_stream(seed, REFERENCE, world, hidden, method, raw)
    starts = {}
    panel_trace = []
    coefficients = []
    controls = [0, 0]
    for time in range(STEPS):
        engine.begin()
        controls_at_start(engine, time, controls)
        era, tick = divmod(time, PERIOD)
        if tick == CLOCK[0]:
            starts[era] = (engine.actor.save(), engine.cost, controls.copy(), engine.milestones[era])
        coefficients.append(engine.active())
        _, panel, _ = engine.move()
        panel_trace.append(panel)
    result = engine.finish()
    return engine, result, starts, panel_trace, coefficients


def paired_period(reference, seed, method, model, era, state, panel_trace, coefficients):
    runtime, initial_cost, controls, reached = state
    actor = PassageLearner(seed, REFERENCE, method) if model == REFERENCE else ReceiptLearner(seed, method, model)
    actor.restore(runtime)
    if model == ANCHORED:
        actor.public_controls = controls.copy()
    _, fields, tie, codes, scores = reference.panels[era]
    codes = codes.argmax(axis=-1)
    start = era * PERIOD + CLOCK[0]
    stop = (era + 1) * PERIOD
    record = []
    fee = initial_cost
    for time in range(start, stop):
        _, sent, gold, bit, option, ticket = reference.records[time]
        forecast = None
        if time > start and bit is not None:
            forecast = next_receipt_probability(actor, time - DELAY, model)
            actor.observe(time - DELAY, bit)
            fee += 1
        if option is not None:
            assert option >= 0
            actor.certify_raw(example(reference.world["offer"][str(time)][option]), ticket)
            fee += 1
        bias = np.round(tie - coefficients[time] / ALPHA_DENOMINATOR * reference.panel_directions[era], 10)
        panel = int((actor.result(era, fields, bias, codes) == scores).sum())
        if reached is None and panel >= TARGET:
            reached = [time, fee]
        item = reference.samples[time]
        predicted = actor.predict(item) if item is not None else sent
        record.append([time, predicted, gold, panel, fee, None if forecast is None else round(forecast, 10),
                       bit, option, ticket])
        if model == REFERENCE:
            assert predicted == sent and panel == panel_trace[time], (seed, time)
        actor.store(time, item, sent)
    return {"rows": record, "attainment": reached, "cost": dict(actor.stats),
            "endpoint": stamp(actor.save())}


def closed_control(seed, world, hidden, method, raw, model, schedule):
    engine = make_stream(seed, model, world, hidden, method, raw)
    records = []
    mid = None
    for time in range(STEPS):
        engine.begin()
        engine.move(schedule.get(time))
        if time + 1 == PART:
            checkpoint = engine.snapshot()
            mid = stamp(checkpoint)
            records = engine.records.copy()
            engine = make_stream(seed, model, world, hidden, method, raw)
            engine.restore(checkpoint)
            assert engine.snapshot() == checkpoint
    result = engine.finish()
    result["records"] = records + result["records"]
    result["resume"] = mid
    return result


def archive_history(root, cohort, seed, world, truth, method, raw):
    begin = monotonic()
    engine, reference, starts, panels, coefficients = origin_trace(seed, world, truth, method, raw)
    original = []
    for part in ("first", "last"):
        original.extend(read(root / f"{seed}-{part}.json")["arms"][REFERENCE]["records"])
    assert reference["records"] == original, (cohort, seed, len(original), len(reference["records"]))
    schedule = {t: option for t, _, _, _, option, _ in original if option is not None}
    assert len(schedule) == 2 * EPOCHS and all(option >= 0 for option in schedule.values())
    pairs = []
    for era in range(EPOCHS):
        state = starts[era]
        windows = {model: paired_period(engine, seed, method, model, era, state, panels, coefficients)
                   for model in MODELS}
        assert windows[REFERENCE]["attainment"] == reference["attainment"][era]
        pairs.append({"era": era, "initial": stamp(state[0]), "controls": state[2], "branches": windows})
    print("Matched causal branches", cohort, seed, round(monotonic() - begin, 2), flush=True)
    arms = {REFERENCE: reference}
    for model in MODELS[1:]:
        start = monotonic()
        arms[model] = closed_control(seed, world, truth, method, raw, model, schedule)
        assert [(t, opt, cert) for t, _, _, _, opt, cert in arms[model]["records"] if opt is not None] == [
            (t, opt, cert) for t, _, _, _, opt, cert in original if opt is not None]
        print("Own first answers at matched certificates", cohort, seed, model,
              arms[model]["scores"]["first"], round(monotonic() - start, 2), flush=True)
    return {"cohort": cohort, "seed": seed, "arms": arms, "pairs": pairs,
            "repeated": [i for i, status in enumerate(truth["repeat"]) if status],
            "layout": [i for i in range(EPOCHS) if i % 2 == 0 and i > 0]}


def prepare(root, archives):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    root.mkdir()
    configuration = {"protocol": "legal-receipt-likelihood-v1",
                     "source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                     "files": {f: sha(Path(f)) for f in FILES}, "modes": list(MODELS),
                     "archives": {tag: {f: sha(folder / f) for f in ("input.json", "main-audit.json")}
                                  for tag, folder in zip(ARCHIVES, archives, strict=True)},
                     "bootstrap": 56271391, "intervals": INTERVALS}
    store(root / "design.json", configuration)
    print("Frozen legal receipt comparisons", sha(root / "design.json"), flush=True)


def evaluate(root, archives, cohort=None):
    definition = read(root / "design.json")
    for path, digest in definition["files"].items():
        assert sha(Path(path)) == digest
    for label, folder in zip(ARCHIVES, archives, strict=True):
        if cohort is not None and label != cohort:
            continue
        for f, digest in definition["archives"][label].items():
            assert sha(folder / f) == digest
        method, secret = committed(folder)
        for seed in method["seeds"]:
            out = root / f"{label}-{seed}.json"
            if out.is_file():
                known = read(out)
                assert (known["seed"], known["cohort"]) == (seed, label)
                continue
            world, truth = make_world(seed, secret, method["errors"][str(seed)])
            raw = calls(folder, seed, PART) | calls(folder, seed, STEPS)
            result = archive_history(folder, label, seed, world, truth, method, raw)
            store(out, result | {"error_count": method["errors"][str(seed)]})


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "develop"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--cohort", choices=ARCHIVES)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.archive)
    else:
        evaluate(args.root, args.archive, args.cohort)
