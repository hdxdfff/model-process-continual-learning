"""Fit matched single-future and expected-future certificate policies."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
from secrets import token_hex
from time import monotonic

from scripts.autonomy_composed_acquisition import EPOCHS, PERIOD
from scripts.run_autonomy_composed_full_frontier import CHOICES, REFERENCE, evaluate, readings
from scripts.run_autonomy_composed_multisuffix import (
    CLOSED_SEEDS, FRESH, PROTOCOL, TRAIN_GROUPS, TRAIN_HEADS, TRAIN_TAILS, draw_history_keys,
    load_gzip, save_gzip, source_version, validate_commitment,
)
from scripts.run_autonomy_composed_rank import store
from scripts.train_autonomy_composed_full_policy import (
    ENTROPY, FIRST, FIXED, MISS, RANDOM, SECOND, Controller, decision, learn, select,
)
from scripts.verify_autonomy_composed_full_frontier import correct
from scripts.verify_autonomy_verified_value_replay import read, sha


SINGLE = "single-future"
MEAN = "mean-future"
CONTROLS = (REFERENCE, FIXED, RANDOM, ENTROPY)
LEARNED = (SINGLE, MEAN, FIRST, SECOND)
ARMS = (*CONTROLS, *LEARNED)
WEIGHTS = (0., .18, .45)
GATES = (0., .04, .15, .35)


def compact(h):
    """Keep only lawful decision inputs and offline labels for model fitting."""
    cases = []
    for case in h["cases"]:
        heads = []
        for head in case["heads"]:
            routes = []
            for route in head["routes"]:
                paths = [
                    [(correct(a["records"]), None if a["attainment"] is None else a["attainment"][1])
                     for a in tail["branches"]]
                    for tail in route["suffix"]
                ]
                routes.append((route["second_features"], route["second_rule"],
                               correct(route["records"]), paths))
            heads.append(routes)
        cases.append((case["first_features"], case["first_rule"], heads,
                      case["clock"] // PERIOD in h["layout"]))
    return cases


def read_groups(root, cfg):
    groups = {}
    for seed in cfg["seeds"]:
        saved = load_gzip(root / f"dev-{seed}.json.gz")
        key = cfg["assignment"][str(seed)]["group"]
        assert saved["seed"] == seed and len(saved["cases"]) == EPOCHS
        groups.setdefault(key, []).extend(compact(saved))
    return groups


def average_options(paths, slots):
    outcomes = [paths[t] for t in slots]
    counts, fee = [], []
    for items in zip(*outcomes, strict=True):
        counts.append(sum(n for n, _ in items) / len(items))
        fee.append(sum(MISS if q is None else q for _, q in items) / len(items))
    return counts, fee


def second_examples(cases, slots):
    for _, _, heads, _ in cases:
        for routes in heads[:TRAIN_HEADS]:
            for features, _, _, paths in routes:
                yield features, *average_options(paths, slots)


def first_examples(cases, second_policy, slots):
    for features, _, heads, _ in cases:
        counts = [0.] * len(CHOICES)
        fees = [0.] * len(CHOICES)
        for head in heads[:TRAIN_HEADS]:
            for i, (f, reference, prefix, paths) in enumerate(head):
                choice = select(f, reference, second_policy)
                suffix, charge = average_options(paths, slots)
                counts[i] += prefix + suffix[choice]
                fees[i] += charge[choice]
        yield features, [v / TRAIN_HEADS for v in counts], [v / TRAIN_HEADS for v in fees]


def nested_recipe(groups, included, weight, gate, second_models, slots):
    labels = []
    for group in included:
        other = tuple(k for k in included if k != group)
        proposal = decision(second_models[other], gate)
        labels.extend(first_examples(groups[group], proposal, slots))
    return {
        "first": decision(learn(labels, weight, "ridge"), gate),
        "second": decision(second_models[included], gate),
        "weight": weight,
        "gate": gate,
        "train_groups": list(included),
        "train_tails": list(slots),
    }


def holdout(cases, recipe, held_tails):
    total = Counter()
    for features, default_first, heads, new in cases:
        first = select(features, default_first, recipe["first"])
        f, default_second, prefix, paths = heads[TRAIN_HEADS][first]
        second = select(f, default_second, recipe["second"])
        _, base_second, base_prefix, reference = heads[TRAIN_HEADS][default_first]
        total.update(first_changed=int(first != default_first), second_changed=int(second != default_second),
                     evaluated_states=1)
        for tail in held_tails:
            hit, fee = paths[tail][second]
            base_hit, base_fee = reference[tail][base_second]
            total.update(correct=prefix+hit, reference_correct=base_prefix+base_hit,
                         attained=int(fee is not None), reference_attained=int(base_fee is not None))
            if fee is not None and base_fee is not None:
                total.update(common=1, feedback=fee, reference_feedback=base_fee)
                if new:
                    total.update(layout_common=1, layout_fee=fee, layout_reference_fee=base_fee)
    return dict(total)


def fit_model(groups, train_tails, held_tails):
    keys = tuple(groups)
    fitted = {}
    search = []
    for weight in WEIGHTS:
        available = [key for n in range(1, len(keys)+1) for key in combinations(keys, n)]
        fitted[weight] = {
            subset: learn(second_examples([c for k in subset for c in groups[k]], train_tails), weight, "ridge")
            for subset in available
        }
        for gate in GATES:
            test = {}
            for k in keys:
                selected = tuple(group for group in keys if group != k)
                local = nested_recipe(groups, selected, weight, gate, fitted[weight], train_tails)
                test[str(k)] = holdout(groups[k], local, held_tails)
            total = Counter()
            for result in test.values():
                total.update(result)
            gain = total["correct"] - total["reference_correct"]
            savings = total["layout_reference_fee"] - total["layout_fee"]
            screen = gain > 0 and savings > 0 and total["attained"] >= total["reference_attained"]
            search.append({"weight": weight, "gate": gate, "screen": screen, "gain": gain,
                           "layout_savings": savings, "pooled": dict(total), "groups": test})
    selected = max(search, key=lambda r: (r["screen"], r["gain"], r["layout_savings"], r["gate"], -r["weight"]))
    weight, gate = selected["weight"], selected["gate"]
    frozen = nested_recipe(groups, keys, weight, gate, fitted[weight], train_tails)
    return {"selected": selected, "search": search, "recipe": frozen}


def fit_models(study, cfg):
    groups = read_groups(study, cfg)
    assert list(groups) == list(range(TRAIN_GROUPS))
    return {
        name: fit_model(groups, tails, cfg["hold_tails"])
        for name, tails in ((SINGLE, (0,)), (MEAN, tuple(range(TRAIN_TAILS))))
    }


def prepare(root, development, audit_file):
    commit = source_version()
    cfg = validate_commitment(development)
    audit = read(audit_file)
    assert audit["commitment"] == sha(development / "input.json")
    assert set(audit["rows"]) == {f"dev-{s}.json.gz" for s in cfg["seeds"]}
    for name, digest in audit["rows"].items():
        assert sha(development / name) == digest
    record = fit_models(development, cfg)
    root.mkdir()
    store(root / "models.json", record)
    model_hash = sha(root / "models.json")
    print("Training complete before new histories drawn", model_hash, flush=True)
    for arm, model in record.items():
        m = model["selected"]
        print(arm, {key: m[key] for key in ("weight", "gate", "gain", "layout_savings", "screen")}, flush=True)
    seeds = draw_history_keys(CLOSED_SEEDS, FRESH)
    assert set(seeds).isdisjoint(cfg["seeds"])
    plan = {
        "protocol": PROTOCOL,
        "freeze": commit,
        "files": cfg["files"],
        "development": audit["commitment"],
        "training_audit": sha(audit_file),
        "locked_models": model_hash,
        "parent": cfg["parent"],
        "method": cfg["method"],
        "seeds": seeds,
        "faults": {str(s): 16*(i % 3) for i, s in enumerate(seeds)},
        "cohort": "fresh-expected-future",
        "bootstrap": 79406937,
    }
    store(root / "plan.json", plan)
    store(root / "draw.json", {"nonce": token_hex(20)})
    (root / "draw.json").chmod(0o600)
    store(root / "input.json", {name: sha(root / name) for name in ("models.json", "plan.json", "draw.json")})
    print("Sealed prospective histories", sha(root / "input.json"), flush=True)


def model_name(arm):
    return SINGLE if arm == SINGLE else MEAN


def method_for(cfg, models, arm):
    policy = None
    if arm in LEARNED:
        recipe = models[model_name(arm)]["recipe"]
        stages = ("first",) if arm == FIRST else ("second",) if arm == SECOND else ("first", "second")
        policy = {stage: recipe[stage] for stage in stages}
    return cfg["method"] | {"arm_name": arm, "control": policy}


def run(root, shard, jobs):
    cfg = validate_commitment(root)
    assert sha(root / "models.json") == cfg["locked_models"]
    models = read(root / "models.json")
    nonce = read(root / "draw.json")["nonce"]
    for i, seed in enumerate(cfg["seeds"]):
        if i % jobs != shard:
            continue
        started = monotonic()
        error = cfg["faults"][str(seed)]
        raw = readings(seed, error, nonce, None)
        arms = {}
        for name in ARMS:
            m = method_for(cfg, models, name)
            result = evaluate(seed, error, nonce, m, raw, with_branches=False, learner=Controller)
            arms[name] = result["rule"] | {"restart": result["cold"]}
        save_gzip(root / f"closed-{seed}.json.gz", {
            "seed": seed,
            "cohort": cfg["cohort"],
            "error_count": error,
            "layout": list(range(2, EPOCHS, 2)),
            "arms": arms,
        })
        print("Prospective history", seed, {a: r["scores"]["first"] for a, r in arms.items()},
              round(monotonic()-started, 3), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("mode", choices=("fit", "run"))
    p.add_argument("root", type=Path)
    p.add_argument("--development", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    if args.mode == "fit":
        if args.development is None or args.audit is None:
            p.error("fit requires --development and --audit")
        prepare(args.root, args.development, args.audit)
    else:
        if not 0 <= args.shard < args.jobs:
            p.error("shard must belong to the job set")
        run(args.root, args.shard, args.jobs)
