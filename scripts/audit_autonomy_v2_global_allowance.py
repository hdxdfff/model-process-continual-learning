"""Compare firm 128-clock audit quotas with actual filings and a delayed-information bound."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from json import loads
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from scripts.analyze_autonomy_filing_delayed_bound import period_spec, period_values
from scripts.analyze_autonomy_filing_information_bound import local_contract
from scripts.autonomy_dual_project_plan128 import CHECK_COST, expedited, forecast, usable
from scripts.autonomy_dual_project_world import Filing, canonical, make_world, report_cells
from scripts.run_autonomy_dual_project import deadline
from scripts.run_autonomy_dual_project_action_interventions import sent_key
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.verify_autonomy_dual_project_plan128 import file_obeys


BUDGETS = (8, 16, 32)
CLOCKS = 128
STYLES = ("regular", "contended")
COUNTS = {"development": 8, "sealed": 24}
POLICIES = ("deadline", "expedited", "visible", "reserve-025", "reserve-050", "reserve-100")
RESAMPLES = 20_000


def act(board, legal, sent, policy):
    if policy == "deadline":
        return deadline(board, legal)
    available = usable(board, legal, sent)
    if policy == "expedited":
        return expedited(board, available)
    cost = CHECK_COST
    if policy.startswith("reserve-"):
        strength = int(policy.split("-")[1]) / 100
        demand = (CLOCKS - board["clock"]) / 8
        cost += strength * max(0, 1 - board["budget"] / demand)
    return available[forecast(board, available, {}, check_cost=cost)[0]]


def run(engine, policy, start, end, *, check_files):
    sent = set()
    engine.state["clock"] = start
    uses = Counter()
    while engine.state["clock"] < end:
        board = engine.view()
        action = act(board, engine.offered(board), sent, policy)
        marker = sent_key(board, action)
        if marker is not None:
            sent.add(marker)
        outcome = engine.step(action)
        uses[action["kind"]] += 1
        record = outcome["receiver"]
        if check_files and record and not record["duplicate"]:
            job = engine.jobs[record["id"]]
            file = engine.objects / (record["digest"] + ".docx")
            approved = file_obeys(file, canonical(job), canonical(job["required"]))
            assert approved == record["accepted"]
    assert engine.state["used"] <= engine.world["check_limit"]
    return {
        "accepted": len(engine.state["accepted"]),
        "used": engine.state["used"],
        "actions": dict(uses),
        "deliveries": engine.state["accepted"],
    }


def variants(jobs):
    outcomes = product(*(local_contract(job)[0] for job in jobs))
    for outcome in outcomes:
        realized = []
        for truth, job in zip(outcome, jobs, strict=True):
            names = [row for row in job["notices"] if row["scope"] == "previous"]
            names += [row for row in job["notices"] if row["scope"] == "proposed"
                      or (row["scope"] == "current" and job["category"] == "signed")]
            required = names[truth]["rule"]
            notices = [dict(row, rule=required) if row["scope"] == "current" else row for row in job["notices"]]
            realized.append(dict(job, required=required, notices=notices))
        yield realized


def clock_blocks(world):
    for index in range(16):
        jobs = world["jobs"][2*index:2*index+2]
        start = index*8
        assert all(job["period"] == index + 1 and start <= job["open"] <= job["due"] < start+8 for job in jobs)
        yield start, jobs


def full_bound(blocks):
    tail = (0,) * (max(BUDGETS) + 1)
    for start, jobs in reversed(blocks):
        spec = period_spec(jobs, start, start+8, local_contract, report_cells)
        tail = period_values(spec, 8, tail)
    assert list(tail) == sorted(tail)
    return {str(quota): tail[quota] for quota in BUDGETS}


def expected(world, blocks, strongest, objects, *, quotas=BUDGETS):
    dist = {quota: {quota: 1.} for quota in quotas}
    accepted = dict.fromkeys(quotas, 0.)
    for start, jobs in blocks:
        worlds = list(variants(jobs))
        outcomes = {}
        for available in sorted({b for counts in dist.values() for b in counts}):
            active = {strongest[str(quota)] for quota in quotas if available in dist[quota]}
            for policy in active:
                outcomes[available, policy] = [run(
                    Filing(dict(world, jobs=alternative, check_limit=available), objects),
                    policy, start, start+8, check_files=False,
                ) for alternative in worlds]
        for quota in quotas:
            next_dist = defaultdict(float)
            for available, probability in dist[quota].items():
                fraction = probability / len(worlds)
                for result in outcomes[available, strongest[str(quota)]]:
                    accepted[quota] += fraction * result["accepted"]
                    next_dist[available - result["used"]] += fraction
            assert sum(next_dist.values()) == 1.
            dist[quota] = next_dist
    return {str(quota): {"deliveries": accepted[quota], "mean_used": quota - sum(
        balance * probability for balance, probability in dist[quota].items()
    )} for quota in quotas}


def physical_witness(world, start, jobs, objects):
    """Enumerate indistinguishable worlds through the real receipt engine."""
    alternatives = tuple(variants(jobs))
    spec = period_spec(jobs, start, start+8, local_contract, report_cells)
    tail = (0., .25)
    fixed = {}
    for budget in range(len(tail)):
        templates = [dict(world, jobs=alternative, check_limit=budget) for alternative in alternatives]

        @cache
        def value(states):
            grouped = defaultdict(list)
            engines = []
            for position, state in states:
                actor = Filing(templates[position], objects, loads(state))
                engines.append(actor)
                grouped[canonical(actor.view())].append((position, state))
            if engines[0].state["clock"] == start + 8:
                return sum(len(engine.state["accepted"]) + tail[budget-engine.state["used"]] for engine in engines)
            if len(grouped) > 1:
                return sum(value(tuple(group)) for group in grouped.values())
            options = engines[0].offered(engines[0].view())
            best = 0
            for action in options:
                following = []
                for index, state in states:
                    actor = Filing(templates[index], objects, loads(state))
                    actor.step(action)
                    following.append((index, canonical(actor.state)))
                best = max(best, value(tuple(following)))
                if best == len(states) * (2 + tail[budget]):
                    break
            return best

        joining = []
        for index, template in enumerate(templates):
            actor = Filing(template, objects)
            actor.state["clock"] = start
            joining.append((index, canonical(actor.state)))
        verified = value(tuple(joining)) / len(alternatives)
        fixed[str(budget)] = {"delivery_plus_continuation": verified, "states": value.cache_info().currsize}
        value.cache_clear()
        assert verified == period_values(spec, 8, tail)[budget]
    return {"start": start, "receipts": [job["lag"] for job in jobs], "worlds": len(alternatives), "budgets": fixed}


def paired_stats(rows):
    by_style = [[row for row in rows if row["style"] == style] for style in STYLES]
    summaries = {}
    for quota in map(str, BUDGETS):
        name = rows[0]["by_budget"][quota]["comparison"]
        measurements = [row["by_budget"][quota] for row in rows]
        rng = Random(227408)
        differences = [[row["by_budget"][quota]["upper"] - row["by_budget"][quota]["expected"]["deliveries"]
                        for row in cohort] for cohort in by_style]
        pp = 100 / (32 * len(rows))
        draws = sorted(pp * sum(sum(rng.choices(items, k=len(items))) for items in differences)
                       for _ in range(RESAMPLES))
        summaries[quota] = {
            "comparison": name,
            "actual": {policy: sum(row["actual"][policy]["accepted"] for row in measurements)
                       for policy in measurements[0]["actual"]},
            "used": {policy: sum(row["actual"][policy]["used"] for row in measurements)
                     for policy in measurements[0]["actual"]},
            "at_limit": {policy: sum(row["actual"][policy]["used"] == int(quota) for row in measurements)
                         for policy in measurements[0]["actual"]},
            "upper": sum(row["upper"] for row in measurements),
            "expected_deliveries": sum(row["expected"]["deliveries"] for row in measurements),
            "headroom_pp": pp * sum(sum(group) for group in differences),
            "interval_pp": [draws[RESAMPLES//40], draws[RESAMPLES-RESAMPLES//40-1]],
            "due": 32 * len(rows),
        }
    return summaries


def calibration(draw, scratch):
    scores = {str(q): dict.fromkeys(POLICIES, 0) for q in BUDGETS}
    for entry in draw:
        world = make_world(entry["seed"], periods=16, calendar=entry["style"])
        with TemporaryDirectory(prefix="v2-allowance-dev-", dir=scratch) as objects:
            for quota in BUDGETS:
                for rule in POLICIES:
                    row = run(Filing(dict(world, check_limit=quota), objects), rule, 0, CLOCKS, check_files=True)
                    scores[str(quota)][rule] += row["accepted"]
    selection = {quota: max(POLICIES, key=scores[quota].__getitem__) for quota in scores}
    return {"counts": scores, "strongest": selection}


def audit(draw, scratch, selection, selected_path):
    records, witnessed = [], None
    strongest = selection["strongest"]
    for number, entry in enumerate(draw, 1):
        world = make_world(entry["seed"], periods=16, calendar=entry["style"])
        blocks = tuple(clock_blocks(world))
        bounds = full_bound(blocks)
        actual = {}
        with TemporaryDirectory(prefix="v2-allowance-test-", dir=scratch) as objects:
            comparator = expected(world, blocks, strongest, objects)
            for quota in BUDGETS:
                key = str(quota)
                policies = dict.fromkeys((*POLICIES[:3], strongest[key]))
                observed = {rule: run(Filing(dict(world, check_limit=quota), objects), rule, 0, CLOCKS,
                                      check_files=True) for rule in policies}
                assert comparator[key]["deliveries"] <= bounds[key] + 1.e-12
                actual[key] = {"actual": observed, "comparison": strongest[key], "upper": bounds[key],
                               "expected": comparator[key]}
            if witnessed is None and entry["style"] == "contended":
                matches = [(start, jobs) for start, jobs in blocks if all(
                    j["category"] == "conflict" and j["lag"] > 1 for j in jobs
                )]
                if matches:
                    start, jobs = matches[0]
                    witnessed = {"history": entry["id"]} | physical_witness(world, start, jobs, objects)
        records.append(entry | {"by_budget": actual})
        if number % 4 == 0:
            print("Hard allowance replayed", number, flush=True)
    assert witnessed is not None
    return {"selection_sha256": digest(selected_path), "witness": witnessed, "histories": records,
            "summary": paired_stats(records)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("registration", "selection", "output", "scratch"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    config = read(args.registration)
    seeds = set()
    for phase, count in COUNTS.items():
        subset = config[phase]
        assert Counter(row["style"] for row in subset) == dict.fromkeys(STYLES, count//2)
        for row in subset:
            assert row["seed"] not in seeds
            seeds.add(row["seed"])
    fitted = calibration(config["development"], args.scratch)
    save(args.selection, fitted)
    print("Budget-specific rule frozen", fitted["strongest"], flush=True)
    paper = audit(config["sealed"], args.scratch, fitted, args.selection)
    save(args.output, paper | {"registration_sha256": digest(args.registration)})
    print(canonical(paper["summary"]).decode(), flush=True)
