"""Common-state and closed-loop screens for direct lawful structural learning."""

from argparse import ArgumentParser
from pathlib import Path
from random import SystemRandom
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_acquisition import CLOCK, DELAY, EPOCHS, PERIOD, STEPS
from scripts.autonomy_composed_calibrated import ALPHA_DENOMINATOR, PART
from scripts.autonomy_composed_joint_prior import (
    ARMS, CONDITIONS, LOCATION, PERMUTED, REFERENCE, JointStream, apply_prior, fit, pack_history, summary_source,
)
from scripts.autonomy_composed_passage import PassageLearner
from scripts.autonomy_composed_rank import TARGET, example, make_world, stamp
from scripts.run_autonomy_composed_feedback import ARCHIVES, FILES as BASE_FILES
from scripts.run_autonomy_composed_posterior_qwen import calls, committed, layout
from scripts.run_autonomy_composed_rank import store
from scripts.verify_autonomy_verified_value_replay import read, sha


FILES = (*BASE_FILES, "scripts/autonomy_composed_joint_prior.py", "scripts/run_autonomy_composed_joint_prior.py",
         "docs/autonomy-composed-joint-prior.md")
WINDOW = CLOCK[1]
N_PROGRAM = 12
SEEDS = (4_276_000_000, 4_277_000_000)


def reference_trace(seed, world, truth, method, raw):
    engine = JointStream(seed, REFERENCE, world, truth, method, raw)
    origins = []
    evidence = {}
    coefficients = []
    panels = []
    for time in range(STEPS):
        engine.begin()
        era, step = divmod(time, PERIOD)
        if step == 0:
            origins.append((engine.actor.save(), evidence.copy(), engine.cost))
        coefficients.append(engine.active())
        _, panel, _ = engine.move()
        panels.append(panel)
        if step == PERIOD - 1:
            evidence[era] = summary_source(engine.actor.scope, engine.actor.samples)
    return engine, origins, coefficients, panels, engine.finish()


def paired_window(engine, start, method, name, origin, models, coefficients, panels):
    snapshot, history, fee = origin
    actor = PassageLearner(engine.seed, REFERENCE, method)
    actor.restore(snapshot)
    note = None
    if name != REFERENCE:
        note = apply_prior(actor, models.get(name), name)
    assert start % PERIOD == 0
    era = start // PERIOD
    _, x, tie, codes, gold = engine.panels[era]
    codes = codes.argmax(axis=-1)
    window, attained = [], None
    for time in range(start, start + WINDOW):
        _, sent, correct, receipt, option, ticket = engine.records[time]
        if time > start and receipt is not None:
            actor.observe(time - DELAY, receipt)
            fee += 1
        if option is not None:
            assert option >= 0
            actor.certify_raw(example(engine.world["offer"][str(time)][option]), ticket)
            fee += 1
        bias = np.round(tie - coefficients[time] / ALPHA_DENOMINATOR * engine.panel_directions[era], 10)
        panel = int((actor.result(era, x, bias, codes) == gold).sum())
        shown = engine.samples[time]
        decision = actor.predict(shown) if shown is not None else sent
        if attained is None and panel >= TARGET:
            attained = [time, fee]
        if name == REFERENCE:
            assert decision == sent and panel == panels[time], (engine.seed, time)
        window.append([time, decision, correct, receipt, option, ticket, panel, fee])
        actor.store(time, shown, sent)
    return {"rows": window, "attained": attained, "opening": note, "final": stamp(actor.save())}


def paired_openings(engine, origins, method, coefficients, panels):
    output = []
    for era, origin in enumerate(origins):
        state, history, _ = origin
        applicable = state["alternative_enabled"] and bool(state["open_log"][-1][2])
        models = {}
        if applicable:
            data = fit(history, engine.seed)
            models = dict.fromkeys(ARMS[1:], data)
            models[PERMUTED] = fit(history, engine.seed, permute=True)
        rows = {name: paired_window(engine, era * PERIOD, method, name, origin, models, coefficients, panels)
                for name in (CONDITIONS if applicable else (REFERENCE,))}
        output.append({"phase": era, "eligible": applicable, "case": stamp(state),
                       "published": stamp(pack_history(history)), "arms": rows})
    return output


def run_closed(seed, name, world, truth, method, raw, schedule):
    engine = JointStream(seed, name, world, truth, method, raw)
    previous = []
    for t in range(STEPS):
        engine.begin()
        engine.move(schedule.get(t))
        if t + 1 == PART:
            held = engine.snapshot()
            previous = engine.records.copy()
            engine = JointStream(seed, name, world, truth, method, raw)
            engine.restore(held)
            assert engine.snapshot() == held
    row = engine.finish()
    row["records"] = previous + row["records"]
    row["restart"] = stamp(held)
    return row


def history(seed, world, truth, method, raw, source=None):
    engine, origins, coefficients, panels, standard = reference_trace(seed, world, truth, method, raw)
    if source is not None:
        original = []
        for part in ("first", "last"):
            original.extend(read(source / f"{seed}-{part}.json")["arms"][REFERENCE]["records"])
        assert standard["records"] == original
    cases = paired_openings(engine, origins, method, coefficients, panels)
    schedule = {t: action for t, _, _, _, action, _ in standard["records"] if action is not None}
    closed = {REFERENCE: standard}
    for spec in ARMS[1:]:
        closed[spec] = run_closed(seed, spec, world, truth, method, raw, schedule)
    return {"seed": seed, "forks": cases, "arms": closed,
            "layout": [i for i in range(EPOCHS) if i > 0 and i % 2 == 0],
            "repeated": [i for i, again in enumerate(truth["repeat"]) if again]}


def prepare(root, archives):
    assert not check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip()
    parents = {label: {f: sha(path / f) for f in ("input.json", "main-audit.json")}
               for label, path in zip(ARCHIVES, archives, strict=True)}
    k = committed(archives[-1])[0]
    method = {key: k[key] for key in ("price", "fit", "rate", "margin")}
    root.mkdir()
    seeds = SystemRandom().sample(range(*SEEDS), N_PROGRAM)
    definition = {"source": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  "protocol": "direct-evidence-factor-transfer-v1",
                  "files": {f: sha(Path(f)) for f in FILES}, "sources": parents, "method": method,
                  "program_seeds": seeds, "faults": {str(s): 16 * (i % 3) for i, s in enumerate(seeds)},
                  "cluster_bootstrap": 653811, "measured_model_calls": 0}
    store(root / "design.json", definition)
    store(root / "draw.json", {"nonce": token_hex(20)})
    (root / "draw.json").chmod(0o600)
    store(root / "input.json", {f: sha(root / f) for f in ("design.json", "draw.json")})
    print("Sealed shared evidence and new draws", sha(root / "input.json"), flush=True)


def execute(root, cohort, archives, shard):
    for f, digest in read(root / "input.json").items():
        assert sha(root / f) == digest
    d = read(root / "design.json")
    for f, digest in d["files"].items():
        assert sha(Path(f)) == digest
    if cohort == "program":
        seeds = d["program_seeds"]
        errors = d["faults"]
        method, nonce, source = d["method"], read(root / "draw.json")["nonce"], None
    else:
        source = archives[ARCHIVES.index(cohort)]
        for f, digest in d["sources"][cohort].items():
            assert sha(source / f) == digest
        method, nonce = committed(source)
        seeds, errors = method["seeds"], method["errors"]
    for i, seed in enumerate(seeds):
        if shard is not None and i % 3 != shard:
            continue
        begin = monotonic()
        world, truth = make_world(seed, nonce, errors[str(seed)])
        raw = (calls(source, seed, PART) | calls(source, seed, STEPS) if source is not None else
               {name: {"logits": [0.] * 6} for name in layout(world, 0, STEPS)})
        row = history(seed, world, truth, method, raw, source)
        store(root / f"{cohort}-{seed}.json", row | {"cohort": cohort, "error_count": errors[str(seed)]})
        incomes = [row["arms"][a]["scores"]["first"] for a in ARMS]
        n = sum(c["eligible"] for c in row["forks"])
        print(cohort, seed, "eligible", n, "closed first", incomes, "seconds", round(monotonic()-begin, 2), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("prepare", "execute"))
    p.add_argument("root", type=Path)
    p.add_argument("--archive", action="append", type=Path, required=True)
    p.add_argument("--cohort", choices=(*ARCHIVES, "program"))
    p.add_argument("--shard", type=int, choices=range(3))
    args = p.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.archive)
    else:
        execute(args.root, args.cohort, args.archive, args.shard)
