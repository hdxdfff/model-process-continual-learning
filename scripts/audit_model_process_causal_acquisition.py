"""Compare a current-digit acquisition policy with equal-budget foresight bounds."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from math import ceil
from pathlib import Path
from random import Random

from scripts.audit_model_process_paid_binding_effects import diff
from scripts.audit_model_process_paid_information_capacity import (
    SCOPE, SLOTS, UNIT, WINDOW, frontiers, retrieval_value, value,
)
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import DELAY
from scripts.verify_model_process_cycle_study import read, semantics


TARGET_PP = 5


def causal_purchases(stream, digits, cap):
    """Buy the earliest novel binding, using the current digit and due receipts."""
    known = defaultdict(int)
    used = Counter()
    pending = deque()
    bought = []
    for index, (row, digit) in enumerate(zip(stream, digits, strict=True)):
        assert row["index"] == index
        while pending and pending[0][0] <= index:
            _, scope, observed = pending.popleft()
            known[scope] |= 1 << observed
        scope = row["scope"]
        phase, offset = divmod(index, SCOPE)
        first_in_window = not bought or bought[-1] // WINDOW != index // WINDOW
        eligible = scope == phase and offset % WINDOW in SLOTS and first_in_window and used[scope] < cap
        unbound = known[scope].bit_count() < 3 and (known[scope] & (1 << digit)) == 0
        if eligible and unbound:
            used[scope] += 1
            bought.append(index)
            pending.append((index + 1 + DELAY, scope, digit))
    return bought


def schedule_units(grouped, digits, purchases):
    by_scope = defaultdict(list)
    for step in purchases:
        by_scope[step // SCOPE].append(step)
    return sum(value(rows, by_scope[scope], digits) for scope, rows in grouped.items())


def shared_budget(panels):
    """Combine the per-scope clairvoyant bounds without borrowing extra authorizations."""
    frontier = [0]
    for panel in panels:
        terms = panel["at_most"]
        combined = [0] * (len(frontier) + len(terms) - 1)
        for spent, earned in enumerate(frontier):
            for additional, score in enumerate(terms):
                budget = spent + additional
                combined[budget] = max(combined[budget], earned + score)
        frontier = combined
    assert frontier == sorted(frontier)
    return frontier


def approved(root, excluded):
    registration, method, proof = [read(root / name)
                                   for name in ("registration.json", "method.json", "verification.json")]
    digest = file_hash(root / "registration.json")
    assert registration["method"] == file_hash(root / "method.json")
    assert proof["verified"] and proof["registration"] == digest
    assert not method["engineering"] and method["delay"] == DELAY
    excluded_registration = read(excluded)
    assert not ({e["seed"] for e in registration["cohorts"]} & {e["seed"] for e in excluded_registration["cohorts"]})
    assert not ({e["objects"]["public"] for e in registration["cohorts"]} &
                {e["objects"]["public"] for e in excluded_registration["cohorts"]})
    identity = {
        "registration": digest,
        "reference_verification": file_hash(root / "verification.json"),
        "excluded_formal_registration": file_hash(excluded),
        "source": file_hash(Path(__file__)),
        "design": "secondary mechanism analysis of an earlier sealed study",
        "causal_inputs": "current exact public digit and previously due bindings, one buy per five steps",
        "foresight_inputs": "all public task times and exact digits, uniform unknown symbol permutations",
        "same_cost": "actual per-history authorizations used by the registered active retrieval reference",
        "reduced_cost": "floor(4 * actual per-history authorizations / 5), a spend diagnostic",
        "report_all_caps": [0, 1, 2, 3, 4, 5],
        "score_basis": "paired expected code correctness over uniform relabeling",
        "target_difference_pp": TARGET_PP,
    }
    return registration, method, proof, identity


def analyze(root, registration, method, proof):
    mode = method["acquisition_comparison"]["retrieval_active"]
    cases = []
    for entry, logged in zip(registration["cohorts"], proof["histories"], strict=True):
        seed = entry["seed"]
        assert logged["seed"] == seed
        public = root / "cohorts" / str(seed) / "public.json"
        assert file_hash(public) == entry["objects"]["public"]
        stream = read(public)["stream"]
        assert len(stream) == SCOPE * method["scopes"]
        digits = [semantics(row["task"])[0] for row in stream]
        grouped, per_scope = frontiers(stream, digits, method["scopes"])
        pooled = shared_budget(per_scope)
        assert pooled[-1] == sum(scope["at_most"][-1] for scope in per_scope)

        run = root / "runs" / str(seed) / mode
        seal = read(run / "training-seal.json")
        assert file_hash(run / "trace.json") == seal["trace.json"]
        trace = read(run / "trace.json")
        control = logged["arms"][mode]
        spent = control["resources"]["purchases"]
        assert 0 <= spent < len(pooled) and spent == len(trace["purchased"])
        fixed_oracle, observed_expected = retrieval_value(grouped, digits, trace)
        assert observed_expected <= fixed_oracle + 1e-8
        assert fixed_oracle <= pooled[spent] / UNIT + 1e-8
        objective = observed_expected + len(stream) * TARGET_PP / 100
        goal_units = ceil(objective * UNIT - 1e-9)
        min_for_goal = next((i for i, score in enumerate(pooled) if score >= goal_units), None)
        paid = []
        for cap in range(6):
            purchases = causal_purchases(stream, digits, cap)
            earned = schedule_units(grouped, digits, purchases)
            assert earned <= sum(scope["at_most"][cap] for scope in per_scope)
            assert earned <= pooled[len(purchases)]
            paid.append({"cap_per_scope": cap, "purchases": len(purchases), "expected_correct": earned / UNIT})
        cases.append({
            "seed": seed, "tasks": len(stream),
            "active_retrieval_actual": control["scores"]["rag-stream/all"]["code"],
            "active_retrieval_relabel_expectation": observed_expected,
            "active_retrieval_purchases": spent, "fixed_observed_schedule_oracle": fixed_oracle,
            "causal_digit_oracle": paid,
            "pooled_foresight_oracle": {
                "same_cost": pooled[spent] / UNIT,
                "spend_at_most_80_percent": 4 * spent // 5,
                "at_80_percent_cost": pooled[4 * spent // 5] / UNIT,
                "original_scope_caps": pooled[-1] / UNIT,
                "minimum_purchases_for_target": min_for_goal,
            },
        })
    assert len(cases) == method["histories"]
    n = len(cases)
    rng = Random(method["bootstrap_seed"])
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(method["bootstrap_draws"])]
    observed = [row["active_retrieval_relabel_expectation"] / row["tasks"] for row in cases]
    comparisons = {
        "observed_schedule_exact_digits": diff([row["fixed_observed_schedule_oracle"] / row["tasks"] for row in cases],
                                              observed, draws),
        "causal_oracle_at_all_registered_caps": [
            diff([row["causal_digit_oracle"][cap]["expected_correct"] / row["tasks"] for row in cases],
                 observed, draws) for cap in range(6)
        ],
    }
    for name in ("same_cost", "at_80_percent_cost", "original_scope_caps"):
        comparisons[name] = diff([row["pooled_foresight_oracle"][name] / row["tasks"] for row in cases],
                                 observed, draws)
    return {"histories": cases, "comparisons": comparisons}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("register", "diagnose"))
    for name in ("reference", "excluded-registration", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    registration, method, proof, identity = approved(args.reference, args.excluded_registration)
    if args.phase == "register":
        args.output.mkdir()
        put(args.output / "method.json", identity)
    else:
        assert read(args.output / "method.json") == identity
        result = analyze(args.reference, registration, method, proof)
        put(args.output / "verification.json", result | {"method": file_hash(args.output / "method.json")})
    output = args.output / ("method.json" if args.phase == "register" else "verification.json")
    print("Causal acquisition", args.phase, file_hash(output), flush=True)


if __name__ == "__main__":
    main()
