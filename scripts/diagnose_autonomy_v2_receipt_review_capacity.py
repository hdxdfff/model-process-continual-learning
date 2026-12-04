"""Replay a correct first-draft flag without supplying the correct new value."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from scripts.analyze_autonomy_v2_authored_filings import solve_public
from scripts.autonomy_dual_project_world import canonical, make_world
from scripts.autonomy_v2_authored_world import AuthoredFiling
from scripts.capture_autonomy_v2_authored_filings import CLOCKS, CHECK_BUDGET, EXPERTS, HISTORY_SIZE, best_finding
from scripts.run_autonomy_v2_authored_filings import advance, delivery_counts, independent_receipts, interval
from scripts.run_autonomy_v2_direct_duties import digest, read, save


def diagnostic(root, score, result, *, check_only=False):
    public = read(root/"public.json")
    truth = read(root/"evaluator.json")
    baseline = read(score/"summary.json")
    probabilities = {(r["history"],r.get("actor",r.get("author")),r.get("job",r.get("id"))):r
                     for r in baseline["forecasts"]}
    groups = defaultdict(list)
    for index,item in enumerate(public):
        groups[item["history"]].append((index,item))
    digits = {actor:[best_finding(row) for group in read(root/"captured"/f"draft-{actor}.json")
                     for row in group["rows"]] for actor in EXPERTS}
    if not check_only:
        result.mkdir()
        (result/"objects").mkdir()
    histories,covered = [],set()
    for history,original in zip((h for h in truth["histories"] if h["cohort"]=="sealed"),
                                baseline["histories"],strict=True):
        ident = history["history"]
        assert ident==original["history"]
        positions = groups[ident]
        world = make_world(history["seed"],periods=16,calendar=history["style"])
        world["check_limit"] = CHECK_BUDGET
        for job,(_,item) in zip(world["jobs"],positions,strict=True):
            assert job["id"]==item["job"]
            job.update(problem=item,finding=solve_public(item))
            assert truth["expected"][item["id"]]==job["finding"]
        delivery = {}
        for actor in EXPERTS:
            choices,given = {},{}
            for index,item in positions:
                job = item["job"]
                choices[job] = digits[actor][index]
                key = (ident,actor,job) if (ident,actor,job) in probabilities else (ident,actor,item["id"])
                observed = probabilities[key]
                fit = float(choices[job]==truth["expected"][item["id"]])
                assert fit==float(observed.get("correct",observed.get("pass")))
                given[job] = {"public":observed["p"]["public"],"oracle":fit}
            engine = AuthoredFiling(world,result/"objects",choices,read_only=check_only)
            path = result/f"{ident}-{actor}"
            if check_only:
                trace,checkpoint,end = advance(engine,given,"oracle",None)
                assert trace==read(path/"events.json") and end==read(path/"end.json")
                assert canonical(checkpoint)==canonical(read(path/"midpoint.json"))
            else:
                path.mkdir()
                trace,checkpoint,end = advance(engine,given,"oracle",path)
                save(path/"events.json",trace)
                save(path/"end.json",end)
            found,state = independent_receipts(world,result/"objects",trace,choices)
            assert end==state
            covered |= found
            delivery[actor] = delivery_counts(world,trace,end)
        ref = {actor:original["delivery"][f"{actor}-public"]["accepted"] for actor in EXPERTS}
        histories.append(history | {"oracle":delivery,"public":ref})
    assert covered=={p.name for p in (result/"objects").glob("*.docx")}
    def effect(hist):
        return sum(hist["oracle"][actor]["accepted"]-hist["public"][actor] for actor in EXPERTS)
    report = {"histories":histories,"clocks":len(histories)*len(EXPERTS)*CLOCKS,"documents":len(covered),
              "public_acceptance":sum(sum(h["public"].values()) for h in histories),
              "oracle_acceptance":sum(sum(x["accepted"] for x in h["oracle"].values()) for h in histories),
              "paired_gain_pp":interval(histories,effect,100/(HISTORY_SIZE*len(EXPERTS))),
              "score":digest(score/"summary.json")}
    if check_only:
        assert report==read(result/"summary.json")
    else:
        save(result/"summary.json",report)
    print(canonical({k:v for k,v in report.items() if k!="histories"}).decode(),flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for argument in ("root","score","result"):
        p.add_argument(argument,type=Path)
    p.add_argument("--replay",action="store_true")
    a = p.parse_args()
    diagnostic(a.root,a.score,a.result,check_only=a.replay)
