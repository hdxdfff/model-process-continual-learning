"""Check the sensitivity of eight-credit headroom to matched public reference policies."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from scripts.audit_autonomy_v2_global_allowance import POLICIES, STYLES, clock_blocks, expected, run
from scripts.autonomy_dual_project_world import Filing, canonical, make_world
from scripts.run_autonomy_v2_direct_duties import digest, read, save


def examine(registration, main_score, selection, scratch):
    frozen = read(selection)
    figures = read(main_score)
    reserve = max(POLICIES[3:], key=frozen["counts"]["8"].__getitem__)
    policies = (*POLICIES[:3], reserve)
    records = []
    for entry, primary in zip(read(registration)["sealed"], figures["histories"], strict=True):
        assert all(primary[k] == v for k, v in entry.items())
        world = make_world(entry["seed"], periods=16, calendar=entry["style"])
        blocks = tuple(clock_blocks(world))
        bounds = primary["by_budget"]["8"]
        with TemporaryDirectory(prefix="v2-eight-check-reference-", dir=scratch) as files:
            results = {name: expected(world, blocks, {"8": name}, files, quotas=(8,))["8"] for name in policies}
            assert results[frozen["strongest"]["8"]] == bounds["expected"]
            assert all(item["deliveries"] <= bounds["upper"] for item in results.values())
            reserved = run(Filing(dict(world, check_limit=8), files), reserve, 0, 128, check_files=True)
        records.append(entry | {"upper": bounds["upper"], "expected": results,
                                "actual": {name: row["accepted"] for name, row in bounds["actual"].items()} |
                                          {reserve: reserved["accepted"]},
                                "reserve_used": reserved["used"]})
    assert len(records)==24
    groups = [[row for row in records if row["style"] == style] for style in STYLES]
    summaries = {}
    factor = 100 / (32 * len(records))
    for policy in policies:
        rng = Random(227408)
        differences = [[row["upper"]-row["expected"][policy]["deliveries"] for row in group] for group in groups]
        replicates = sorted(factor*sum(sum(rng.choices(g,k=len(g))) for g in differences) for _ in range(20_000))
        summaries[policy] = {"expected": sum(row["expected"][policy]["deliveries"] for row in records),
                             "actual": sum(row["actual"][policy] for row in records),
                             "headroom_pp": factor*sum(sum(group) for group in differences),
                             "interval_pp": [replicates[500],replicates[19499]]}
    return {"primary_score": digest(main_score), "calibration": digest(selection), "reserve": reserve,
            "summary": summaries, "histories": records}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for arg in ("registration","primary","selection","output","scratch"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    review=examine(args.registration,args.primary,args.selection,args.scratch)
    save(args.output,review)
    print(canonical(review["summary"]).decode(),flush=True)
