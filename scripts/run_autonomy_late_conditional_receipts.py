"""Freeze and run matched late-submission interventions on complete histories."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from secrets import token_hex
from subprocess import check_output
from time import monotonic

import numpy as np

from scripts.autonomy_composed_rank import CLOCK, DELAY, EPOCHS, PERIOD, example, stamp
from scripts.autonomy_disagreement_calibration import RAW
from scripts.autonomy_dual_project_isolated import durable
from scripts.autonomy_late_conditional_receipts import CURRENT, PRIMARY, REFERENCE, fit, group, packet_form, pick, ranking
from scripts.autonomy_receipt_support_pressure import run_pressure
from scripts.run_autonomy_certified_support import (
    FILES as ANCESTORS, GEOMETRY, OLDER, arguments as support_arguments,
    inputs as support_inputs, physical_part as support_hardware, program_trace as support_trace,
)
from scripts.run_autonomy_composed_multisuffix import draw_history_keys, load_gzip, save_gzip
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_late_numeric_long import physical_state, readback
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_opening_reissue_prior import CAP, CONTROLS, MID, REF, STEPS, TAPES as PRIOR_TAPES
from scripts.run_autonomy_opening_reissue_prior import Driver as OpeningDriver, binding, closed, scope
from scripts.run_autonomy_physical_projection_init import device
from scripts.verify_autonomy_verified_value_replay import read, sha
from scripts.verify_autonomy_versioned_receipt_learning import assess


NAME = "late-answers-and-conditional-receipts-v1"
COMPARATORS = (*OLDER, "support-coordinates", "support-adaptive", *GEOMETRY)
PROGRAM = (*CURRENT, *COMPARATORS, *CONTROLS)
RANGES = {"development": (4_060_000_000, 4_061_000_000), "program": (4_061_000_000, 4_062_000_000),
          "cuda": (4_062_000_000, 4_063_000_000)}
COUNTS = {"development": 36, "program": 24, "cuda": 6}
BOOTSTRAP = 915676901
LIMIT = 2
TAPES = (*PRIOR_TAPES, "answer_values")
FILES = (
    "docs/autonomy-late-conditional-receipts.md", "scripts/autonomy_late_conditional_receipts.py",
    "scripts/run_autonomy_late_conditional_receipts.py", "scripts/verify_autonomy_late_conditional_receipts.py",
    *ANCESTORS,
)


def eligible(clock, card):
    era, offset = divmod(clock, PERIOD)
    return offset >= CLOCK[1] and card["date"] == era


class Driver(OpeningDriver):
    def __init__(self, seed, arm, world, truth, faults, cfg, invoke=None):
        super().__init__(seed, REF, world, truth, faults, cfg, invoke)
        self.late_arm = arm
        self.answer_values = []
        self.branch_clock = self.force_label = None

    def prediction(self, card, closed=False):
        initial, route = super().prediction(card, closed)
        clock = self.clock
        if closed or not eligible(clock, card) or (self.branch_clock is not None and clock != self.branch_clock):
            return initial, route
        opinion = self.opinions[-1]
        assert opinion["clock"] == clock and opinion["submitted"] == initial
        rec = packet_form(example(card), opinion, initial, self.learner,
                          (self.coefficients[self.active], self.active_mass))
        choice, score = pick(self.late_arm, rec, opinion, self.seed, self.recipe.get("late_fit"))
        if self.force_label is not None:
            expected, choice = self.force_label
            assert expected == clock and choice in rec["legal"]
            self.force_label = None
        self.answer_values.append(rec | {"chosen": choice, "scores": score})
        if choice != initial:
            opinion["submitted"] = choice
            route = "mixed-active"
        return choice, route

    def checkpoint(self):
        assert self.force_label is None
        return super().checkpoint() | {"late_arm": self.late_arm}

    def restore(self, state):
        assert state["late_arm"] == self.late_arm
        super().restore(state)


def make(cfg, draw, seed, arm, call=None):
    return Driver(seed, arm, *binding(draw, seed), cfg, call)


def clone(actor):
    memo = {id(s): s for s in (actor.world, actor.truth, actor.faults, actor.recipe, actor.grading)}
    for name in set(TAPES) | {"openings", "choices", "transport", "rpcs"}:
        if hasattr(actor, name):
            contents = getattr(actor, name)
            memo[id(contents)] = contents[-1:] if name == "first_writes" else []
    return deepcopy(actor, memo)


def selected(records, seed):
    cohorts = {}
    for record in records:
        if len(record["legal"]) > 1:
            cohorts.setdefault(group(record), []).append(record)
    return sorted(r["clock"] for rows in cohorts.values()
                  for r in sorted(rows, key=lambda x: ranking(seed, x["clock"]))[:LIMIT])


def values(rows, mark, head, probe, truth):
    correctly = [int(row[1] == row[2]) for row in rows]
    return [correctly[0], sum(correctly[1:DELAY]), sum(correctly[DELAY:]),
            CAP if mark is None else mark[1], assess(probe, *map(np.asarray, head), truth)]


def suffix(origin, record, draw, seed):
    t = record["clock"]
    era = t // PERIOD
    end = (era + 1)*PERIOD
    card = origin.world["tasks"][era*PERIOD]
    key, probe = scope(card), witness(draw, seed, era, card)
    alternatives = {}
    for choice in record["legal"]:
        if choice == record["base"]:
            continue
        actor = clone(origin)
        actor.force_label = t, choice
        actor.branch_clock = t
        for clock in range(t, end):
            actor.step(clock)
        displayed, = actor.answer_values
        assert displayed == record | {"chosen": choice}
        assert actor.force_label is None and actor.rows[0][1] == choice
        then = actor.milestones[era]
        head = [actor.fake_factors[key], actor.published_mass[key]]
        alternatives[str(choice)] = {"rows": actor.rows, "mark": then, "head": head,
                                     "value": values(actor.rows, then, head, probe, actor.truth)}
    return {"record": record, "alternatives": alternatives}


def simulate(cfg, draw, seed, arm, developing=False):
    def factory():
        return make(cfg, draw, seed, arm)

    actor, matches, reservoir = factory(), [], {}
    for t in range(STEPS):
        if t == MID:
            front = actor
            actor, digest = switch_session(actor, factory)
        look = developing and eligible(t, actor.world["tasks"][t])
        previous = clone(actor) if look else None
        actor.step(t)
        if look:
            record = actor.answer_values[-1]
            assert record["clock"] == t and record["chosen"] == record["base"]
            if len(record["legal"]) > 1:
                bucket = reservoir.setdefault(group(record), {})
                bucket[t] = previous, record
                if len(bucket)>LIMIT:
                    del bucket[max(bucket, key=lambda c: ranking(seed, c))]
        if t % PERIOD == PERIOD-1 and reservoir:
            retained = {t: pair for b in reservoir.values() for t, pair in b.items()}
            for t in sorted(retained):
                origin, record = retained[t]
                matches.append(suffix(origin, record, draw, seed))
            reservoir.clear()
    tape = {k: getattr(front,k) + getattr(actor,k) for k in TAPES}
    for anchor in matches:
        t = anchor["record"]["clock"]
        era = t // PERIOD
        card = actor.world["tasks"][era*PERIOD]
        key = scope(card)
        probe = witness(draw, seed, era, card)
        head = [actor.fake_factors[key], actor.published_mass[key]]
        immediate = tape["rows"][t:(era+1)*PERIOD]
        baseline = values(immediate, actor.milestones[era], head, probe, actor.truth)
        anchor["values"] = {str(anchor["record"]["base"]): baseline} | {
            c: b["value"] for c, b in anchor["alternatives"].items()
        }
    return tape | {"mid": digest, "terminal": actor.checkpoint(), "milestones": actor.milestones,
                   "closed": [actor.panel(e, closed=True) for e in range(EPOCHS)], "anchors": matches}


def reference_config(args):
    proof, _, cfg = support_inputs(args.support_study, args)
    rating = read(args.support_study / "audit.json")
    tag = sha(args.support_study / "input.json")
    assert proof["stage"] == "program" and rating["input"] == tag and rating["best"] == RAW
    keys = ("geometry", "geometry_score", "base", "library", "line_library", "support_library")
    return {k: proof[k] for k in keys} | {"previous_support": tag, "previous_score": sha(args.support_study / "audit.json")}, cfg


def physical_arms(audit):
    allowed = [a for a in PROGRAM if a not in (*CONTROLS, PRIMARY, REFERENCE, RAW)]
    evidence = audit["arms"]
    ranked = sorted(allowed, key=lambda a: (-evidence[a]["first"][0], PROGRAM.index(a)))
    return (PRIMARY, REFERENCE, RAW, *ranked[:3])


def specification(stage, arms=()):
    if stage == "development":
        tested = (REFERENCE,)
    elif stage == "program":
        tested = PROGRAM
    else:
        tested = (*arms,*CONTROLS)
    return {"name": NAME, "stage": stage, "count": COUNTS[stage], "range": list(RANGES[stage]), "tasks": STEPS,
            "periods": EPOCHS, "mid": MID, "bootstrap": BOOTSTRAP, "arms": list(tested), "physical_arms": list(arms),
            "manual_per_task": 0}


def inputs(root, args):
    method, draw = (read(root / k) for k in ("method.json", "draw.json"))
    stage = method["stage"]
    names = ("method.json", "draw.json") if stage == "development" else ("method.json", "draw.json", "fit.json")
    assert read(root / "input.json") == {k: sha(root / k) for k in names}
    keys, cfg = reference_config(args)
    physical = ()
    if stage == "cuda":
        gate = read(args.held / "mechanism.json")
        assert gate["cuda_entry"] and gate["input"] == sha(args.held / "input.json")
        assert method["entry"] == [gate["input"], sha(args.held / "mechanism.json"), sha(args.held / "audit.json")]
        physical = physical_arms(read(args.held / "audit.json"))
    assert all(method[k] == v for k,v in (specification(stage,physical) | keys).items())
    assert method["files"] == {p: sha(Path(p)) for p in FILES}
    seeds = draw["seeds"]
    assert len(seeds) == len(set(seeds)) == COUNTS[stage] and all(x in range(*RANGES[stage]) for x in seeds)
    assert len(draw["nonce"]) == 48 and draw["errors"] == {str(x): 16*(i%3) for i,x in enumerate(seeds)}
    if stage != "development":
        cfg["late_fit"] = read(root / "fit.json")
    return method, draw, cfg


def records(root, draw, stage):
    history = read(root / "capture.json")
    assert history["input"] == sha(root / "input.json")
    assert [q["seed"] for q in history["history"]] == draw["seeds"]
    for row in history["history"]:
        seed = row["seed"]
        path = root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
        assert sha(path) == row["file"]
        yield seed,load_gzip(path)


def fit_saved(root, draw):
    summaries = []
    for _, raw in records(root, draw, "development"):
        summaries.append({"anchors": [{"record": x["record"], "values": x["values"]} for x in raw["anchors"]]})
    return fit(summaries)


def prepare(args):
    root, stage = args.root, args.stage
    tags, _ = reference_config(args)
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    physical, extra = (), {}
    if stage == "cuda":
        gate = read(args.held / "mechanism.json")
        assert gate["input"] == sha(args.held / "input.json") and gate["cuda_entry"]
        extra["entry"] = [gate["input"], sha(args.held / "mechanism.json"), sha(args.held / "audit.json")]
        physical = physical_arms(read(args.held / "audit.json"))
    method = specification(stage,physical) | tags | extra | {
        "git": check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "files": {p: sha(Path(p)) for p in FILES},
    }
    names = ["method.json","draw.json"]
    if stage != "development":
        dev, _, _ = inputs(args.development,args)
        assert dev["stage"] == "development" and dev["files"] == method["files"]
        root_fit = args.development / "fit.json"
        link = {"input": sha(args.development / "input.json"), "capture": sha(args.development / "capture.json")}
        assert read(args.development / "fit-verified.json") == link | {"fit": sha(root_fit)}
        method.update({"development":link["input"],"training":link["capture"]})
        names.append("fit.json")
    root.mkdir()
    if stage != "development":
        durable(root / "fit.json",read(root_fit))
    durable(root / "method.json",method)
    seeds = draw_history_keys(RANGES[stage],COUNTS[stage])
    durable(root / "draw.json",{"seeds":seeds,"nonce":token_hex(24),"errors":{str(x): 16*(i%3) for i,x in enumerate(seeds)}})
    (root / "draw.json").chmod(0o600)
    durable(root / "input.json",{p:sha(root / p) for p in names})
    print("Frozen late-receipt cohort",stage,sha(root / "input.json"),flush=True)


def trace(cfg, draw, seed, arm):
    return simulate(cfg,draw,seed,arm) if arm in CURRENT else support_trace(cfg,draw,seed,arm)


def program(root, cfg, draw, seed, stage):
    started = monotonic()
    bill={}
    if stage == "development":
        output = simulate(cfg,draw,seed,REFERENCE,True)
    else:
        output={}
        for arm in (PROGRAM if stage == "program" else CONTROLS):
            begin=monotonic()
            output[arm]=trace(cfg,draw,seed,arm)
            bill[arm]=round(monotonic()-begin,6)
    path=root / f'{"branch" if stage == "development" else "run"}-{seed}.json.gz'
    save_gzip(path,output)
    print("Captured late-receipt history",stage,seed,flush=True)
    return {"seed":seed,"file":sha(path),"seconds":round(monotonic()-started,6),"arms":bill}


def physical_part(cfg, draw, seed, arm, part, call, before=None):
    if arm not in CURRENT:
        return support_hardware(cfg,draw,seed,arm,part,call,before)
    actor=make(cfg,draw,seed,arm,call)
    if part:
        actor.restore(before["state"])
        assert actor.checkpoint() == before["state"]
        assert actor.call("restore", name=f"{seed}-{arm}-{MID}") == actor.slots
        assert actor.call("audit") == before["audit"]
    else:
        assert before is None and actor.call("reset") is True
    for t in range(part*MID,(part+1)*MID):
        actor.step(t)
    state, status=physical_state(actor)
    weights=actor.call("save",name=f"{seed}-{arm}-{(part+1)*MID}")
    return {"seed":seed,"arm":arm,"part":part,"state":state,"audit":status,"rpcs":actor.rpcs,"weights":weights} | {
        k:getattr(actor,k) for k in TAPES
    }


def capture_device(args, method, draw, cfg):
    root, files, workers = args.root, {}, []
    (root / "weights").mkdir()

    def save(name, value):
        path = root / name
        save_gzip(path,value)
        files[name]=sha(path)

    for part in (0,1):
        with device(args,part,method) as (worker,call):
            workers.append(worker)
            for seed in draw["seeds"]:
                for arm in method["physical_arms"]:
                    key=f"{seed}-{arm}"
                    front=load_gzip(root / f"{key}-0.json.gz") if part else None
                    save(f"{key}-{part}.json.gz",physical_part(cfg,draw,seed,arm,part,call,front))
                    print("Captured actual late-receipt history",part,seed,arm,flush=True)
    with device(args,2,method) as (worker,call):
        workers.append(worker)
        for seed in draw["seeds"]:
            for arm in method["physical_arms"]:
                key=f"{seed}-{arm}"
                tail=load_gzip(root / f"{key}-1.json.gz")
                save(f"{key}-readback.json.gz",readback(call,draw,seed,arm,tail))
                if arm == PRIMARY or arm == method.get("pressure_arm"):
                    save(f"{seed}-pressure.json.gz",run_pressure(draw,seed,arm,tail,call))
    return files,workers


def capture(args):
    started=monotonic()
    method,draw,cfg=inputs(args.root,args)
    assert method["stage"] == args.stage and not (args.root / "capture.json").exists()
    tensors, workers={},[]
    if args.stage == "cuda":
        assert all(sha(args.source / f)==h for f,h in method["files"].items())
        tensors,workers=capture_device(args,method,draw,cfg)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        waiting=[pool.submit(program,args.root,cfg,draw,seed,args.stage) for seed in draw["seeds"]]
        rows=[slot.result() for slot in waiting]
    durable(args.root / "capture.json",{"input":sha(args.root / "input.json"),"history":rows,"physical":tensors,
                                         "workers":workers,"seconds":round(monotonic()-started,6)})


def arguments(parser):
    support_arguments(parser)
    parser.add_argument("--support-study",type=Path)


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","capture"))
    arguments(p)
    p.add_argument("stage",choices=RANGES)
    for name in ("source","model","launcher"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--site",action="append",default=[])
    args=p.parse_args()
    (prepare if args.command == "prepare" else capture)(args)
