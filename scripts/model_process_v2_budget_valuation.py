"""Fit a causal future-check value using only development calendars."""

from collections import Counter, defaultdict
from math import fsum

from scripts.analyze_autonomy_filing_delayed_bound import period_spec
from scripts.analyze_autonomy_filing_information_bound import local_contract
from scripts.audit_model_process_v2_authored_capacity import BUDGET, WIDTH, authored_values
from scripts.audit_autonomy_v2_global_allowance import clock_blocks
from scripts.autonomy_dual_project_world import make_world, report_cells


VALUED_VARIANTS = ("trained-public_tail", "trained-calibrated_tail", "trained-calibrated_peer_tail")
VALUE_COHORTS = (("development", 4), ("sealed", 16))
PERIODS = 16


def forecast_index(probabilities):
    return max(range(len(probabilities)), key=probabilities.__getitem__)


def development_samples(public, private, forecasts):
    by_history = defaultdict(list)
    for i, row in enumerate(public):
        if row["history"].startswith("development-"):
            by_history[row["history"]].append((i, row))
    batches = defaultdict(list)
    for history in private["histories"]:
        if history["cohort"] != "development":
            continue
        rows = by_history[history["history"]]
        world = make_world(history["seed"], periods=PERIODS, calendar=history["style"])
        assert len(rows) == 2 * PERIODS and all(
            row["job"] == job["id"] for (_, row), job in zip(rows, world["jobs"], strict=True)
        )
        truth = {row["id"]: private["expected"][row["id"]] for _, row in rows}
        position = {row["job"]: (i, row["id"]) for i, row in rows}
        for start, jobs in clock_blocks(world):
            contract = period_spec(jobs, start, start + WIDTH, local_contract, report_cells)
            batches["symbolic"].append((contract, (True, True)))
            indexes = [position[job["id"]] for job in jobs]
            for seed, predictions in forecasts.items():
                correct = tuple(str(forecast_index(predictions[i])) == truth[identifier]
                                for i, identifier in indexes)
                batches[str(seed)].append((contract, correct))
    assert all(len(cases) == dict(VALUE_COHORTS)["development"] * PERIODS for cases in batches.values())
    assert len(batches) == len(forecasts) + 1
    return batches


def fit_future_values(samples):
    weights = Counter(samples)
    tail = (0.0,) * (BUDGET + 1)
    retained = [tail]
    for _ in range(PERIODS - 1):
        continuations = [(authored_values(contract, correct, tail), count)
                         for (contract, correct), count in weights.items()]
        tail = tuple(round(fsum(values[b] * count for values, count in continuations) / len(samples), 12)
                     for b in range(BUDGET + 1))
        assert list(tail) == sorted(tail)
        retained.append(tail)
    return retained


def future_row(table, clock, budget):
    assert 0 <= clock < PERIODS * WIDTH and 0 <= budget <= BUDGET
    return table[PERIODS - 1 - clock // WIDTH][:budget + 1]
