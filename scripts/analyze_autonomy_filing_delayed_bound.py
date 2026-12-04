"""Bound v2 delivery with its real receipt delay and a known per-period calendar."""

from argparse import ArgumentParser
from functools import cache
from hashlib import file_digest
from importlib import import_module
from itertools import product
from json import dumps, loads
from pathlib import Path
from sys import path as module_path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory


ARCHIVE = "ee1644d682ea50cbb561a90e9dd715217fe0b86bf293c000cb22aca28757046b"


def period_value(specification, horizon):
    return period_values(specification, horizon)[0]


@cache
def period_values(specification, horizon, continuation=None):
    """Maximize delivery and continuation reward before each possible paid budget.

    A missing continuation leaves checks unconstrained. Otherwise entry b of
    the continuation is the future value with b paid actions still available.
    """
    worlds = tuple(product(*(rule for rule, *_ in specification)))

    @cache
    def solve(clock, possible, drafts, checked, deliveries, budget):
        if clock == horizon:
            reward = sum(deliveries[2*i+rule]>=0 for world in possible for i,rule in enumerate(worlds[world]))
            return reward if continuation is None else reward + len(possible)*continuation[budget]

        visible = [
            i for i, (_, _, _, _, notice, _) in enumerate(specification)
            if checked & (1<<i) or (notice is not None and notice<=clock)
            or any(0<=tick<=clock for tick in deliveries[2*i:2*i+2])
        ]
        partitions = {}
        for world in possible:
            observation = tuple(worlds[world][i] for i in visible)
            partitions.setdefault(observation,[]).append(world)
        if len(partitions)>1:
            return sum(solve(clock,tuple(group),drafts,checked,deliveries,budget) for group in partitions.values())

        def proceed(drafts=drafts, checked=checked, deliveries=deliveries, budget=budget):
            return solve(clock+1,possible,drafts,checked,deliveries,budget)

        best = proceed()
        for i, (_, opening, deadline, alternate, notice, lag) in enumerate(specification):
            if not opening<=clock<=deadline:
                continue
            expected = worlds[possible[0]][i] if i in visible else None
            submitted = deliveries[2*i:2*i+2]
            if expected is not None and 0<=submitted[expected]<=clock:
                continue

            draft = drafts[i]
            if draft>=0 and submitted[draft]<0:
                index=2*i+draft
                best=max(best,proceed(deliveries=deliveries[:index]+(clock+lag,)+deliveries[index+1:]))
            if clock==deadline:
                continue
            allowed={0}
            if (alternate is not None and alternate<=clock) or expected==1:
                allowed.add(1)
            for rule in allowed-{draft}:
                best=max(best,proceed(drafts=drafts[:i]+(rule,)+drafts[i+1:]))
            paid = max(-1, budget-1)
            if budget and draft>=0 and not checked & (1<<i):
                best=max(best,proceed(checked=checked|(1<<i),budget=paid))
            if budget and any(tick>clock for tick in submitted):
                expedited=tuple(min(tick,clock+1) if tick>=0 else tick for tick in submitted)
                best=max(best,proceed(deliveries=deliveries[:2*i]+expedited+deliveries[2*i+2:],budget=paid))
        return best

    states=tuple(range(len(worlds)))
    balances = (-1,) if continuation is None else range(len(continuation))
    values = tuple(solve(0,states,(-1,-1),0,(-1,-1,-1,-1),b)/len(states) for b in balances)
    solve.cache_clear()
    return values


def period_spec(jobs,start,end,contracts,cells):
    spec=[]
    for job in jobs:
        allowed, alternate, notice = contracts(job)
        previous = next(n["rule"] for n in job["notices"] if n["scope"]=="previous")
        proposed = next((n["rule"] for n in job["notices"] if n["scope"]=="proposed"),None)
        if proposed is not None:
            assert previous != proposed and cells(job,previous) != cells(job,proposed)
        specification=(allowed,job["open"]-start,job["due"]-start,
                       None if alternate is None else alternate-start,None if notice is None else notice-start)
        spec.append((*specification,job["lag"]))
    assert len(spec)==2 and all(0<=opening<deadline<end-start for _,opening,deadline,*_ in spec)
    return tuple(spec)


def period(jobs,start,end,contracts,cells):
    spec = period_spec(jobs,start,end,contracts,cells)
    return period_value(spec,end-start),period_value(tuple((*row[:-1],1) for row in spec),end-start)


def sealed_inputs(path, scratch):
    """Load only the three pinned dependency modules and two inputs needed to replay."""
    with path.open("rb") as stream:
        assert file_digest(stream,"sha256").hexdigest()==ARCHIVE
    with TemporaryDirectory(prefix="v2-delayed-bound-",dir=scratch) as temp:
        root = Path(temp)
        scripts = root/"scripts"
        scripts.mkdir()
        entry = "analyze_autonomy_filing_information_bound"
        with open_tar(path,"r:gz") as bundle:
            def member(name):
                with bundle.extractfile(name) as blob:
                    return blob.read()
            authorities=loads(member("authority.json"))
            old=loads(member("information-bound.json"))
            for source in ("source/scripts/autonomy_dual_project_world.py",
                           "source/scripts/run_autonomy_dual_project.py",
                           f"audit-source/scripts/{entry}.py"):
                (scripts/Path(source).name).write_bytes(member(source))
        module_path.insert(0,str(root))
        try:
            frozen=import_module(f"scripts.{entry}")
            rendering=import_module("scripts.autonomy_dual_project_world")
            policy=import_module("scripts.run_autonomy_dual_project")
            assert all(Path(unit.__file__).resolve().is_relative_to(root.resolve())
                       for unit in (frozen,rendering,policy))
        finally:
            module_path.pop(0)
    return authorities,old,frozen,rendering,policy


def encode(data):
    return dumps(data,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()


def analyze(authorities,old,contracts,cells):
    records={}
    field_names=("delay_bound","instant_bound","deadline")
    for label,record in authorities.items():
        world=record["world"]
        assert len(world["jobs"])==32 and world["check_limit"]==32
        values=[]
        for i,old_period in enumerate(old["histories"][label]["periods"]):
            jobs=[job for job in world["jobs"] if job["period"]==i+1]
            delayed,immediate=period(jobs,8*i,8*(i+1),contracts,cells)
            deadline=old_period["expected_deadline"]
            assert immediate==old_period["expected_upper"]
            assert deadline<=delayed<=immediate
            values.append(dict(zip(field_names,(delayed,immediate,deadline),strict=True)))
        assert len(values)==16
        records[label]={"style":record["style"],"periods":values}
    totals={}
    for mode in ("all","regular","contended"):
        rows=[item for r in records.values() if mode=="all" or mode==r["style"] for item in r["periods"]]
        n=2*len(rows)
        amounts={name:sum(x[name] for x in rows) for name in field_names}
        result={"due":n,"periods":len(rows),"changed_periods":sum(x["delay_bound"]!=x["instant_bound"] for x in rows),
                **amounts,"delay_headroom_pp":100*(amounts["delay_bound"]-amounts["deadline"])/n}
        totals[mode]=result
    return {"archive_sha256":ARCHIVE,"checked_calendars":len(records),"totals":totals,"histories":records,
            "interpretation":{
                "mode":"Retrospective conditional expectation on the archived calendars",
                "restarts":"Grant each quarter its exact future timing and an independent fresh start",
                "check_budget":"Relax the global check/status count; all actions still take one clock",
                "receipt":"Use recorded delays and let a paid status move pending receipts to the next clock",
                "latent":"Retain both equiprobable conflict resolutions until an admissible public event",
                "comparison":"The same decision tree with one-clock receipts must match every archived upper bound",
            }}


def engine_witness(authorities, result, filing, baseline, contracts, scratch):
    """Re-solve the affected period from grouped real public views and actual drafts."""
    ((label, quarter),) = [(label, number) for label, row in result["histories"].items()
                           for number, values in enumerate(row["periods"], 1)
                           if values["delay_bound"] != values["instant_bound"]]
    template = authorities[label]["world"]
    jobs = [item for item in template["jobs"] if item["period"] == quarter]
    assert all(item["category"] == "conflict" for item in jobs)
    start, end = (quarter-1)*8, quarter*8
    scenarios = tuple(product(*(contracts(job)[0] for job in jobs)))

    def world(outcomes, delayed):
        realized = []
        for outcome, job in zip(outcomes, jobs, strict=True):
            variants = [next(n["rule"] for n in job["notices"] if n["scope"] == scope)
                        for scope in ("previous", "proposed")]
            rule = variants[outcome]
            notices = [dict(n, rule=rule) if n["scope"] == "current" else n for n in job["notices"]]
            realized.append(dict(job, required=rule, notices=notices, lag=job["lag"] if delayed else 1))
        return dict(template, jobs=realized, clock_limit=end)

    with TemporaryDirectory(prefix="v2-delayed-engine-", dir=scratch) as objects:
        def replay(delayed):
            alternatives = tuple(world(outcomes, delayed) for outcomes in scenarios)

            def engine(index, state=None):
                return filing(alternatives[index], objects, state)

            starts = []
            baseline_sum = 0
            for index in range(len(scenarios)):
                model = engine(index)
                model.state["clock"] = start
                starts.append((index, encode(model.state)))
                while model.state["clock"] < end:
                    view = model.view()
                    model.step(baseline(view, model.offered(view)))
                baseline_sum += len(model.state["accepted"])

            @cache
            def choose(states):
                by_view = {}
                engines = []
                for index, state in states:
                    instance = engine(index, loads(state))
                    engines.append(instance)
                    by_view.setdefault(encode(instance.view()), []).append((index,state))
                if engines[0].state["clock"] == end:
                    return sum(len(instance.state["accepted"]) for instance in engines)
                if len(by_view) > 1:
                    return sum(choose(tuple(by_view[key])) for key in sorted(by_view))
                options = engines[0].offered(engines[0].view())
                best = 0
                for action in options:
                    branches = []
                    for index, state in states:
                        instance = engine(index, loads(state))
                        instance.step(action)
                        branches.append((index, encode(instance.state)))
                    best = max(best, choose(tuple(branches)))
                    if best == 2 * len(states):
                        break
                return best

            accepted = choose(tuple(starts))
            metrics = {"states":choose.cache_info().currsize,"closed_tree_value":accepted/len(scenarios),
                       "actual_deadline_value":baseline_sum/len(scenarios)}
            choose.cache_clear()
            return metrics

        delayed = replay(True)
        immediate = replay(False)
    expected = result["histories"][label]["periods"][quarter-1]
    assert delayed["closed_tree_value"] == expected["delay_bound"]
    assert immediate["closed_tree_value"] == expected["instant_bound"]
    assert delayed["actual_deadline_value"] == expected["deadline"]
    return {"history":label,"period":quarter,"worlds":len(scenarios),"delayed":delayed,"instant":immediate,
            "frozen_receipts":[job["lag"] for job in jobs],"engine":"Filing.step, actual documents and public views"}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--scratch",type=Path)
    p.add_argument("--engine-output",type=Path)
    a=p.parse_args()
    authority,old,frozen,rendering,policy=sealed_inputs(a.archive,a.scratch)
    result=analyze(authority,old,frozen.local_contract,rendering.report_cells)
    if a.engine_output:
        proof=engine_witness(authority,result,rendering.Filing,policy.deadline,frozen.local_contract,a.scratch)
        with a.engine_output.open("xb") as out:
            out.write(encode(proof)+b"\n")
        print(encode(proof).decode())
    with a.output.open("xb") as out:
        out.write(encode(result)+b"\n")
    print(encode(result["totals"]).decode())


if __name__=="__main__":
    main()
