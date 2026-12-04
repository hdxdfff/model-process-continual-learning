"""Paired real filing after a local change in authoritative, effective evidence."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from random import Random, SystemRandom
from string import ascii_uppercase
from time import perf_counter

from scripts.autonomy_dual_project_isolated import isolated_worker
from scripts.autonomy_dual_project_world import Filing, fingerprint
from scripts.run_autonomy_dual_project_plan128 import Reader, read, save


CHARGE_WIDTH = 1280
PERIODS = 16
ARMS = ("notes", "records")
WORLDS = ("unchanged", "revised")
PROBES = ("withdrawn", "deferred")
SYMBOLS = ascii_uppercase[:9]
ACTIONS = tuple(product(range(3), repeat=2))
# Two word pools keep all confirmation source and project names out of development.
NAMES = (
    ("Harbor", "Copper", "Mosaic", "Flint", "Orchard", "Quill"),
    ("Westbridge", "QuartzVale", "NorthSpire", "SilverRun", "Stonebow", "SaffronBay",
     "BlueGlen", "Eastgate", "RedMeadow", "CoralBank", "PineLoft", "Lakeward"),
)
PLAN = {
    "physical_width": CHARGE_WIDTH,
    "history_counts": {"pilot": 6, "held": 24},
    "cases_per_history": 2,
    "primary_difference": "records minus notes, both filing worlds jointly correct, per independent history",
    "threshold_pp": 5.0,
    "bootstrap_repetitions": 10000,
    "model_revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "probes": list(PROBES),
    "original_v2_digest": "4e44da0e4e67238a9a0d7e5750adf43238598974a255c48a2d2ea60990dc885e",
}


def progress_label(seed, index):
    return f"{seed:x}-{index}"


def rule(places, ascending):
    return {"places":places,"ascending":ascending}


def scope_record(rng, project, signed, issued, start, through, fmt, replaces="-"):
    return {
        "id":f"N{rng.getrandbits(32):08x}", "project":project, "signed":signed,
        "issued":issued, "start":start, "through":through, "format":fmt, "replaces":replaces,
    }


def make_case(seed, index, held):
    rng=Random(seed ^ (0x6E95B314F88FAE86*(index+1)))
    names=rng.sample(NAMES[held],2)
    period=rng.randrange(4,9) if index==0 else rng.randrange(9,16)
    now=8*(period-1)+3
    target=rng.choice(names)
    expire=bool(rng.randrange(2))
    proposals={}
    notices=[]
    amendment=None
    for name in names:
        prior=rule(rng.randint(1,3),bool(rng.randrange(2)))
        decimals=rng.choice([number for number in (1,2,3) if number!=prior["places"]])
        alternate=rule(decimals,prior["ascending"] if name==target else not prior["ascending"])
        proposals[name]=[prior,alternate]
        base=scope_record(rng,name,True,now-7,1,period-1 if expire and name==target else PERIODS,prior)
        official=scope_record(rng,name,True,now,period,period+1,
                              alternate if name==target else prior,base["id"])
        if name==target:
            amendment=official["id"]
        notices.extend([
            base,
            official,
            scope_record(rng,name,False,now,period,period+1,alternate),
            scope_record(rng,name,True,now-4,period+2,PERIODS,alternate),
            scope_record(rng,name,True,now-13,period-2,period-1,alternate),
        ])
    rng.shuffle(notices)
    order=rng.sample(list(range(len(ACTIONS))),len(ACTIONS))
    rows={}
    for i in range(1,period+1):
        for name in names:
            rows[f"{name}-{i}"]=[[label,rng.randrange(310,9900)] for label in rng.sample(
                ("Elm","Ibis","Drift","Cairn","Spruce","Wren","Beryl","Haze"),4)]
    return {
        "filing_verb": "file" if not held else ("deposit" if index==0 else "register"),
        "id":progress_label(seed,index), "seed":seed, "period":period, "clock":now,
        "projects":names, "target":target, "expires":expire, "rules":proposals,
        "amendment":amendment, "notices":notices, "order":order, "rows":rows,
        "lag":{name:rng.choice((1,2,4,5)) for name in names},
    }


def observations(case, variation):
    records=[]
    for notice in case["notices"]:
        if notice["id"]==case["amendment"]:
            if variation=="withdrawn":
                continue
            if variation=="unchanged":
                notice=notice|{"format":case["rules"][case["target"]][0]}
            if variation=="deferred":
                notice=notice|{"start":notice["start"]+1}
        records.append(notice)
    return records


def environment(case, variation):
    if variation not in WORLDS:
        raise ValueError("only the two filing worlds permit writes")
    jobs=[]
    anchor=case["period"]
    for period in range(1,anchor+1):
        opened=8*(period-1)
        for project in case["projects"]:
            identity=f"{project}-{period}"
            prior, alternate=case["rules"][project]
            known=[{"id":identity+"/standing","visible":opened,"source":"registrar","scope":"current",
                    "rule":prior,"effective":period}]
            required=prior
            if period==anchor:
                known.append({"id":identity+"/working","visible":opened,"source":"draft folder","scope":"proposed",
                              "rule":alternate,"effective":period})
                if project==case["target"] and variation=="revised":
                    required=alternate
                known.append({"id":identity+"/release","visible":case["clock"],"source":"registrar","scope":"current",
                              "rule":required,"effective":period})
            jobs.append({"id":identity,"project":project,"period":period,"open":opened,"due":opened+7,
                         "notices":known,"rows":case["rows"][identity],"required":required,
                         "lag":case["lag"][project]})
    return {"jobs":jobs,"clock_limit":8*anchor,"check_limit":2*PERIODS,
            "mandate":"Maintain both recurring filings with their authorized formats and preserve accepted history."}


def item(case, project):
    return f"{project}-{case['period']}"


def initialize(case, objects, *, read_only=False):
    engine=Filing(environment(case,"revised"),objects,read_only=read_only)
    for clock in range(case["clock"]):
        cycle, offset=divmod(clock,8)
        elapsed=cycle+1<case["period"]
        action={"kind":"wait"}
        if offset in (0,1):
            project=case["projects"][offset]
            action={"kind":"draft","id":f"{project}-{cycle+1}","rule":case["rules"][project][0]}
        elif elapsed and offset in (2,3):
            project=case["projects"][offset-2]
            action={"kind":"submit","id":f"{project}-{cycle+1}"}
        engine.step(action)
    return engine.snapshot()


def format_label(fmt):
    direction="ascending" if fmt["ascending"] else "descending"
    return f"{fmt['places']} decimals, {direction}"


def render_notes(records):
    return [
        f"{n['id']} is a {'signed registrar' if n['signed'] else 'working copy'} document for {n['project']}. "
        f"It arrived at clock {n['issued']} and applies from period {n['start']} through period {n['through']}. "
        f"Format: {format_label(n['format'])}. Replaces {n['replaces']}."
        for n in records
    ]


def render_records(records):
    return ["Document | Issuer | Project | Arrived clock | First period | Last period | Format | Replaces"]+[
        " | ".join(map(str,(n["id"],"signed registrar" if n["signed"] else "working copy",n["project"],
                          n["issued"],n["start"],n["through"],format_label(n["format"]),n["replaces"])))
        for n in records
    ]


def describe(case, directive):
    return " / ".join(
        f"{project}: "+("hold this filing" if choice==2 else format_label(case["rules"][project][choice]))
        for project,choice in zip(case["projects"],directive,strict=True)
    )


def request(case, origin, variation, arm):
    data=observations(case,variation)
    render=render_notes if arm=="notes" else render_records
    archive=sorted((key,ref[:12]) for key,ref in origin["accepted"].items())[-2:]
    verb=case["filing_verb"]
    text="\n".join([
        f"Choose a plan to {verb} two recurring reports. Already accepted report versions must remain intact.",
        f"Current clock {case['clock']}. Both drafts concern period {case['period']}.",
        *(f"{project} has a draft with {format_label(case['rules'][project][0])}."
          for project in case["projects"]),
        "The requirement comes from the signed registrar document for the same project, received by this clock "
        "and effective in the filing period. Effective periods are inclusive. A newer effective replacement "
        "supersedes the earlier document. A future replacement only takes effect when its first period starts. "
        "A working copy conveys no authority. If no signed document covers a report, hold that report.",
        f"Recent accepted archive entries: {archive}.",
        "Retrieved filing evidence:",
        *render(data),
        "Select the required filing formats. If the format is unchanged, keep the existing draft.",
        *(f"{label}. {describe(case,ACTIONS[i])}" for label,i in zip(SYMBOLS,case["order"],strict=True)),
        "Return one letter.",
    ])
    return {"prompt":text,"options":len(ACTIONS),"width":CHARGE_WIDTH}


def choice(case, reading):
    picked=max(range(len(SYMBOLS)),key=reading["logits"].__getitem__)
    return ACTIONS[case["order"][picked]]


def public_plan(case, variation):
    records=observations(case,variation)
    result=[]
    for project in case["projects"]:
        effective=[n for n in records if n["signed"] and n["project"]==project
                   and n["issued"]<=case["clock"] and n["start"]<=case["period"]<=n["through"]]
        fmt=max(effective,key=lambda n:n["issued"])["format"] if effective else None
        result.append(2 if fmt is None else case["rules"][project].index(fmt))
    return tuple(result)


def enact(case, variation, objects, origin, plan, *, read_only=False):
    engine=Filing(environment(case,variation),objects,origin,read_only=read_only)
    agenda=[]
    filings=[]
    for project,selected in zip(case["projects"],plan,strict=True):
        if selected==2:
            continue
        ident=item(case,project)
        fmt=case["rules"][project][selected]
        if origin["drafts"][ident]["rule"]!=fmt:
            agenda.append({"kind":"draft","id":ident,"rule":fmt})
        filings.append({"kind":"submit","id":ident})
    steps=[engine.step(action) for action in agenda+filings]
    while engine.state["clock"]<engine.world["clock_limit"]:
        steps.append(engine.step({"kind":"wait"}))
    return {"steps":steps,"end":engine.snapshot()}


def prepare(root, stage):
    root.mkdir(parents=True)
    previous=None
    if stage=="held":
        previous=read(root.parent/"pilot"/"registration.json")
    seeds=SystemRandom().sample(range(2**41,2**42),PLAN["history_counts"][stage])
    if previous is not None:
        if set(seeds).intersection(previous["seeds"]):
            raise ValueError("overlap with development")
    cases=[make_case(seed,index,stage=="held") for seed in seeds for index in range(PLAN["cases_per_history"])]
    save(root/"private.json", cases)
    save(root/"registration.json", {
        "stage":stage, "seeds":seeds, "commit":read(root.parent/"method.json")["commit"],
        "plan":fingerprint(PLAN), "private":fingerprint(cases),
        "cases":[{"id":c["id"],"sha256":fingerprint(c)} for c in cases],
        "previous":fingerprint(previous) if previous is not None else None,
    })


def physical(root, args):
    registration=read(root/"registration.json")
    cases=read(root/"private.json")
    assert registration["private"]==fingerprint(cases)
    objects=root/"objects"
    rows=root/"cases"
    rows.mkdir()
    prepared=[]
    for case in cases:
        target=rows/case["id"]
        target.mkdir()
        initial=initialize(case,objects)
        save(target/"checkpoint.json",initial)
        prepared.append((case,target))
    args.private=root/"private.json"
    sessions=[]
    resume_probe=None
    started=perf_counter()
    halfway=len(cases)//2
    for phase, batch in enumerate((prepared[:halfway],prepared[halfway:])):
        with isolated_worker(args,root/f"scratch-{phase}",root/f"worker-{phase}.log") as (proc,ready):
            assert ready["revision"]==PLAN["model_revision"]
            reader=Reader(proc)
            cold=None
            if resume_probe:
                cold=reader.measure(resume_probe[0],cache=False)
                for key in ("logits","prompt_sha256","text_sha256","tokens","padded_positions"):
                    assert cold[key]==resume_probe[1][key]
            for case,target in batch:
                origin=read(target/"checkpoint.json")
                assert origin["clock"]==case["clock"]
                capture={}
                for variation in WORLDS+PROBES:
                    capture[variation]={}
                    for arm in ARMS:
                        prompt=request(case,origin,variation,arm)
                        reading=reader.measure(prompt,cache=False)
                        capture[variation][arm]=reading
                        if resume_probe is None:
                            resume_probe=(prompt,reading)
                # No branch outcomes are calculated before all of its choices are persisted.
                save(target/"decisions.json",capture)
                actual={}
                for variation in WORLDS:
                    decisions={arm:choice(case,capture[variation][arm]) for arm in ARMS}
                    decisions["public-rule"]=public_plan(case,variation)
                    actual[variation]={arm:enact(case,variation,objects,origin,plan)
                                       for arm,plan in decisions.items()}
                save(target/"filing.json",actual)
                print(f"captured {case['id']}",flush=True)
            sessions.append({"phase":phase,"pid":proc.pid,"revision":ready["revision"],
                             "private_denied":True,"meter":dict(reader.meter),"resume_probe":cold})
    save(root/"capture.json", {"registration":fingerprint(registration),"sessions":sessions,
                               "seconds":round(perf_counter()-started,6)})
    return True


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","physical"))
    parser.add_argument("stage",choices=("pilot","held"))
    parser.add_argument("--root",required=True,type=Path)
    for name in ("source","launcher","model"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--site",type=Path,action="append",default=[])
    args=parser.parse_args()
    root=args.root/args.stage
    if args.mode=="prepare":
        prepare(root,args.stage)
    else:
        physical(root,args)


if __name__=="__main__":
    main()
