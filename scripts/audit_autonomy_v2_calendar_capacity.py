"""Prospective headroom of the unchanged dual-project 128-clock workload."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from itertools import product
from json import loads
from pathlib import Path
from random import Random
from runpy import run_path
from statistics import mean
from tempfile import TemporaryDirectory

from scripts.autonomy_dual_project_world import Filing, canonical, make_world, report_cells
from scripts.run_autonomy_dual_project import deadline


DELAYED_SOURCE = "11ba0a69bc7eac0a506600cbd9206b63644af2e8e6ec55353191c1badf058380"
EARLIER_SOURCE = "734ee357afc2da33169ba6079f9c22e359e484eb36aaeec8e8877e584f7a22d1"
STYLES = ("regular", "contended")
PER_STYLE = 128
PERIODS = 16
RESAMPLES = 20_000


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def module(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected bound source bytes: {path.name}")
    return run_path(str(path))


def run_tape(world, case_bound, contracts, replay_reference, objects):
    quarters = []
    for index in range(PERIODS):
        start, end = 8 * index, 8 * (index + 1)
        jobs = world["jobs"][2 * index:2 * index + 2]
        assert all(job["period"] == index + 1 for job in jobs)
        variants = tuple(product(*(contracts(job)[0] for job in jobs)))
        actual = tuple(int(job["required"] != job["notices"][0]["rule"]) for job in jobs)
        baseline = [replay_reference(world, jobs, start, end, truth, objects) for truth in variants]
        bound, instant = case_bound(jobs, start, end, contracts, report_cells)
        assert mean(baseline) <= bound <= instant <= len(jobs)
        quarters.append({
            "possible_rules": len(variants),
            "expected_deadline": mean(baseline),
            "observed_deadline": baseline[variants.index(actual)],
            "delayed_upper": bound,
            "instant_upper": instant,
        })
    observed = Filing(world, objects)
    for _ in range(world["clock_limit"]):
        view = observed.view()
        observed.step(deadline(view, observed.offered(view)))
    assert len(observed.state["accepted"]) == sum(q["observed_deadline"] for q in quarters)
    return {"quarters": quarters, "check_count": observed.state["used"],
            "observed_effects": sorted(observed.state["accepted"].items())}


def totals(tapes):
    quarters = [q for tape in tapes for q in tape["quarters"]]
    names = ("expected_deadline", "observed_deadline", "delayed_upper", "instant_upper")
    counts = {key: sum(q[key] for q in quarters) for key in names}
    return counts | {
        "due": 2 * len(quarters),
        "nonzero_headroom_periods": sum(q["delayed_upper"] > q["expected_deadline"] for q in quarters),
        "loss_from_actual_lag_periods": sum(q["delayed_upper"] < q["instant_upper"] for q in quarters),
        "negative_residuals": sum(q["delayed_upper"] < q["expected_deadline"] for q in quarters),
        "headroom_pp": 100 * (counts["delayed_upper"] - counts["expected_deadline"]) / (2 * len(quarters)),
    }


def paired_interval(groups):
    rng = Random(983741201)
    quantities = [
        [sum(q["delayed_upper"] - q["expected_deadline"] for q in row["quarters"]) for row in group]
        for group in groups
    ]
    due = PERIODS * 2 * sum(map(len, quantities))
    draws = sorted(
        100 * sum(sum(rng.choices(group, k=len(group))) for group in quantities) / due
        for _ in range(RESAMPLES)
    )
    return [draws[RESAMPLES // 40], draws[RESAMPLES - RESAMPLES // 40 - 1]]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("draw", type=Path)
    p.add_argument("delayed_source", type=Path)
    p.add_argument("earlier_source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--scratch", type=Path)
    args = p.parse_args()

    draw = loads(args.draw.read_bytes())
    rows = draw["histories"]
    assert Counter(row["style"] for row in rows) == dict.fromkeys(STYLES, PER_STYLE)
    assert len({row["seed"] for row in rows}) == len(rows)
    bound = module(args.delayed_source, DELAYED_SOURCE)["period"]
    earlier = module(args.earlier_source, EARLIER_SOURCE)
    tapes = []
    for number, row in enumerate(rows, 1):
        world = make_world(row["seed"], periods=PERIODS, calendar=row["style"])
        assert world["clock_limit"] == 128 and world["check_limit"] == 32
        with TemporaryDirectory(prefix="v2-prospective-filing-", dir=args.scratch) as scratch:
            results = run_tape(world, bound, earlier["local_contract"], earlier["replay_deadline"], scratch)
        tapes.append(row | results)
        if number % 16 == 0:
            print("v2 capacity complete", number, flush=True)
    groups = [[row for row in tapes if row["style"] == style] for style in STYLES]
    summaries = {
        style: totals(group) | {"interval_pp": paired_interval([group])}
        for style, group in zip(STYLES, groups, strict=True)
    }
    summaries["all"] = totals(tapes) | {"interval_pp": paired_interval(groups)}
    report = {"draw_sha256": digest(args.draw), "name": "prospective original v2 calendar headroom",
              "histories": tapes, "summary": summaries}
    with args.output.open("xb") as result:
        result.write(canonical(report) + b"\n")
    print(canonical(summaries).decode(), flush=True)


if __name__ == "__main__":
    main()
