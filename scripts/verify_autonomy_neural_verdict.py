"""Reconstruct the delayed evidence and score actual network decisions independently."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


CODE = 7
STATES = 256
SEEDS = (110061, 110062, 110063)
NAMES = ("strong", "frozen", "paid", "verdict-fixed", "verdict-gated")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def transition(width):
    rows, cols = np.indices((STATES, STATES))
    distances = np.array([i.bit_count() for i in range(STATES)])
    changed = distances[rows ^ cols]
    return width**changed * (1 - width)**(8 - changed)


def normalized(mass):
    return mass / mass.sum()


def canonical_likelihood(offsets, answer, passed):
    likelihood = []
    for c in range(CODE):
        success = 0.
        for e, weight in enumerate(offsets):
            matches = (e + c) % CODE == answer
            success += weight * (.92 if matches == passed else .08)
        likelihood.append(success)
    return likelihood


def family_score(public, verifier, book):
    if book["execution"]["probe"] is None:
        assert book["probe"] is None
        return None, 0
    experiment = book["execution"]["probe"]
    probes = public["probe"]
    expected = verifier["canonical_probe"]
    checks = {"warm": [], "reset": []}
    prompts = []
    for name in checks:
        assert len(experiment[name]) == len(probes) == len(expected) == 48
        for n, ((stage, options), score) in enumerate(zip(probes, experiment[name], strict=True)):
            assert len(set(tuple(z[1]) for z in probes if z[0] == stage)) == 12
            assert tuple(options) not in {tuple(a[1]) for a in public["trace"][25 * stage:25 * (stage + 1)]}
            bits = verifier["legal_support"][str(stage * 25)][1:]
            candidate = int("".join(map(str, bits)), base=2)
            assert options[candidate] == expected[n]
            assert len(score["values"]) == 7 and score["selected"] == int(np.argmax(score["values"]))
            checks[name].append(score["selected"] == expected[n])
        prompts.append([q["prompt"] for q in experiment[name]])
        checks[name] = [int(sum(checks[name][i:i + 12])) for i in range(0, 48, 12)]
    assert prompts[0] == prompts[1] and checks == book["probe"]
    return checks, 96


def replay(public, private, book, name):
    history = book["transcript"]
    sealed = book["execution"]
    actor = sealed["actor"]
    task_views = {} if actor is None else {e["clock"]: e for e in actor["tasks"]}
    raw = np.asarray([r[1] for r in public["trace"]])
    protected = np.asarray([r[0] for r in public["trace"]])
    correct, queries, scores, purchases, delivered = [], [], [], [], {}
    costs = Counter()
    holdover = transition(.055)
    population = np.full(STATES, 1. / STATES)
    uniform = np.ones((STATES, CODE)) / (STATES * CODE)
    factors = np.ones((4, STATES, CODE))
    states = {0: uniform.copy()}
    encoding = (raw[:, :, None] + np.arange(CODE)[None, None]) % CODE
    guards = 0
    numerical_ties = 0
    equal_held = np.flatnonzero(protected)
    feasible_old = np.flatnonzero((raw[equal_held] == np.array(private["first"])[equal_held, None]).all(axis=0))
    assert len(feasible_old) > 0

    def refill(period):
        origin = uniform if period == 0 else np.broadcast_to(((states[period - 1].sum(axis=1) @ holdover)
                                                               / CODE)[:, None], uniform.shape)
        states[period] = normalized(factors[period] * origin)

    pending_view = {}
    paid = {}
    for pair in history:
        event = pair["request"]
        answer = pair["reply"]
        clock = event["clock"]
        phase = clock // 25
        assert clock == len(scores) if len(scores) < 100 else (100 <= clock < 107)
        if event["event"] == "verdict":
            step = event["step"]
            assert step not in queries and clock == step + public["load"][step // 25][1]
            queries.append(step)
            actual = scores[step] == private["first"][step]
            if step in private["bad_receipts"]:
                actual = not actual
            assert type(answer) is bool and answer == actual
            if protected[step]:
                mask = (raw[step] == scores[step]) == actual
                population = normalized(population * np.where(mask, .995, .005))
            else:
                period = step // 25
                constraint = (encoding[step] == scores[step]) == actual
                factors[period] *= np.where(constraint, .965, .035)
                for k in range(period, min(phase + 1, 4)):
                    if k in states:
                        refill(k)
                if actor is not None:
                    delivered[step] = pending_view.pop(step) | {"due": clock, "verdict": actual}
            continue

        if phase not in states:
            refill(phase)
        if event["event"] == "support":
            j = event["choice"]
            assert clock not in paid and j < len(public["offers"][str(clock)])
            choice, bit = public["offers"][str(clock)][j]
            assert private["legal_support"][str(clock)][j] == answer
            if choice == "code":
                show = np.arange(CODE)[None, :] == answer
            else:
                show = (((np.arange(STATES) >> (7 - bit)) & 1) == answer)[:, None]
            factors[phase] *= np.where(show, .999, .001)
            refill(phase)
            purchases.append([clock, j])
            paid[clock] = [clock, choice, j, answer]
            continue

        assert event["event"] == "submit" and answer is True and clock < 100
        view = states[phase]
        if protected[clock]:
            d = np.bincount(raw[clock], weights=population, minlength=CODE)
        else:
            d = np.bincount(encoding[clock].ravel(), weights=view.ravel(), minlength=CODE)
        ordinary = int(d.argmax())
        decide = ordinary
        if task_views and not protected[clock]:
            candidate = task_views[clock]
            assert len(candidate["prompt"]) == 64
            assert np.allclose(candidate["base"], d, atol=1e-12)
            assert candidate["baseline"] == int(np.argmax(candidate["base"]))
            assert abs(d[candidate["baseline"]] - d[ordinary]) <= 1e-13
            numerical_ties += candidate["baseline"] != ordinary
            ordinary = candidate["baseline"]
            decide = ordinary
            offset = view.sum(axis=0)
            physical = np.asarray(candidate["logits"])
            physical = normalized(np.exp(physical - max(physical)))
            convolved = np.zeros(CODE)
            for semantic in range(CODE):
                for coded in range(CODE):
                    convolved[(semantic + coded) % CODE] += physical[semantic] * offset[coded]
            if d[ordinary] < .82:
                decide = int(np.argmax(np.log(np.maximum(d, 1e-13)) + .18 * np.log(np.maximum(convolved, 1e-13))))
            assert candidate["chosen"] == decide
            guards += ordinary != decide
            pending_view[clock] = {"offsets": offset.tolist(), "submitted": decide, "current_confidence": float(d[decide])}
        if not task_views or protected[clock]:
            assert abs(d[event["answer"]] - d[decide]) <= 1e-13
            numerical_ties += event["answer"] != decide
            decide = event["answer"]
        assert event["answer"] == decide, (name, clock, event["answer"], decide)
        expected = private["first"][clock]
        if not protected[clock]:
            bits = private["legal_support"][str(phase * 25)][1:]
            true_state = int("".join(map(str, bits)), 2)
            assert expected == (raw[clock, true_state] + private["legal_support"][str(phase * 25)][0]) % CODE
        scores.append(decide)
        correct.append(expected == decide)

    assert sorted(queries) == list(range(100)) and not pending_view
    assert sealed["submission"] == {"first": scores, "purchases": purchases, "paid": 5}
    assert purchases == [[0, 0], [25, 0], [50, 0], [75, 0], [83, 3]]
    assert book["score"] == {"correct": int(sum(correct)), "old": int(sum(np.array(correct) & protected)),
                             "paid": 5, "delayed_receipts": 100, "bad_receipts": len(private["bad_receipts"])}

    if actor is not None:
        assert len(task_views) == 80 and not actor["pending"]
        assert actor["supports"] == list(paid.values())
        for key, receipt in actor["delivered"].items():
            expected = delivered[int(key)]
            assert receipt["due"] == expected["due"] and receipt["submitted"] == expected["submitted"]
            assert receipt["verdict"] == expected["verdict"]
            assert np.allclose(receipt["offsets"], expected["offsets"], atol=1e-12)
            assert np.isclose(receipt["current_confidence"], expected["current_confidence"], atol=1e-12)
        assert len(actor["delivered"]) == len(delivered) == 80

        training = [e for e in actor["events"] if e["action"] in ("fast-paid", "fast-verdict")]
        assert len(training) <= 4
        for event in training:
            assert event["clock"] % 25 == 17 and event["backwards"] == 2 and np.isfinite(event["loss"])
            stage = event["clock"] // 25
            step = event["step"]
            if event["action"] == "fast-paid":
                permitted = [v for k, v in paid.items() if k // 25 == stage and k <= event["clock"]]
                assert step == max(permitted, key=lambda p: (p[1] == "skill", p[0]))[0]
            else:
                eligible = [k for k, p in delivered.items()
                            if stage == k // 25 and p["due"] <= event["clock"] and max(p["offsets"]) >= .8]
                assert sorted(eligible) == event["eligible"] and step in eligible
                candidate = delivered[step]
                assert event["delivered"] == candidate["due"] and event["verdict"] == candidate["verdict"]
                assert event["submitted"] == candidate["submitted"]
                if name == "verdict-fixed":
                    assert step == max(eligible)
                else:
                    def priority(i):
                        p = delivered[i]
                        confidence = p["current_confidence"]
                        if not p["verdict"]:
                            confidence = 1 - confidence
                        evidence = min(confidence, .65) + .25
                        return evidence * max(p["offsets"]) * (1 + .03 * (i % 25)), i
                    # Identical score ties can differ by roundoff between the two exact summation orders.
                    assert priority(step)[0] >= max(priority(i)[0] for i in eligible) - 1e-12
                l = canonical_likelihood(candidate["offsets"], candidate["submitted"], candidate["verdict"])
                assert np.allclose(event["likelihood"], l, atol=2e-12)
                costs["weak"] += 1
                costs["corrupted_used"] += step in private["bad_receipts"]
            costs["backwards"] += event["backwards"]
        assert actor["token_bill"]["train"] == sum(e["train_tokens"] for e in training)
        costs["forward"] = len(task_views) + 2 * costs["backwards"]
        costs["tokens"] = sum(actor["token_bill"].values())
        for a in actor["events"]:
            if not a.get("attempt"):
                continue
            before, after = a["before"], a["after"]
            same = all(after[k]["loss"] - b["loss"] <= .05 and (b["correct"] is not True or after[k]["correct"] is True)
                       for k, b in before.items())
            assert same == (a["action"] == "consolidate")
            costs["slow_checks"] += 1
            costs["slow_retained"] += not same
            costs["forward"] += len(before) + len(after)
    _, traces = family_score(public, private, book)
    costs.update({"forward": traces, "physical_probe_predictions": traces, "first": 100, "verdict": 100,
                  "paid": 5, "physical_changes": guards, "numeric_ties": numerical_ties})
    return costs


def verify_case(directory, seed):
    folder = directory / str(seed)
    methods = read(folder / "method.json")
    for path, expected in methods["frozen"]["files"].items():
        assert digest(Path(path)) == expected
    for file in ("public", "verifier"):
        assert digest(folder / f"{file}.json") == methods[f"{file}_sha"]
    public = read(folder / "public.json")
    private = read(folder / "verifier.json")
    final = read(folder / "result.json")
    assert final["seed"] == seed and final["method_sha"] == digest(folder / "method.json")
    assert len(private["bad_receipts"]) == methods["frozen"]["bad_receipt_count"]
    totals = {}
    ledgers = {}
    for name in methods["frozen"]["arms"]:
        ledgers[name] = record = read(folder / f"{name}.json")
        assert final["arms"][name] == {k: record[k] for k in ("score", "probe")}
        totals[name] = dict(replay(public, private, record, name))
    if "verdict-resume" in ledgers:
        resumed, whole = ledgers["verdict-resume"], ledgers["verdict-gated"]
        assert resumed["transcript"] == whole["transcript"] and resumed["execution"] == whole["execution"]
        assert final["exact_resume"] and len(set(resumed["pids"])) == 2
        cp = read(folder / "resume-evidence" / "state.json")
        assert digest(folder / "resume-evidence" / "state.json") == resumed["checkpoint"]["sha"]
        assert cp["core"]["next"] == 50 and cp["actor"]["pending"]
        assert all(digest(folder / "resume-evidence" / file) == h for file, h in cp["sha"].items())
    return {"summary": final, "verified": totals}


def aggregate(records):
    numeric = [[c["summary"]["arms"][name]["score"]["correct"] for name in NAMES] for c in records.values()]
    scores = np.array(numeric)
    rng = np.random.default_rng(110060)
    draws = scores[rng.integers(0, len(scores), size=(18000, len(scores)))].sum(axis=1)
    totals = scores.sum(axis=0)
    comparator = max(range(len(NAMES) - 1), key=lambda j: totals[j])
    impact = draws[:, -1] - draws[:, :-1].max(axis=1)
    diffs = []
    for value in records.values():
        chosen = value["summary"]["arms"]["verdict-gated"]["probe"]
        diffs.extend(i - j for i, j in zip(chosen["warm"], chosen["reset"], strict=True))
    return {"correct": dict(zip(NAMES, totals.tolist(), strict=True)), "strongest": NAMES[comparator],
            "paired_ci95_pp": (np.percentile(impact, [2.5, 97.5]) / len(scores)).tolist(),
            "pools": len(numeric), "probe_difference_total": sum(diffs), "probe_difference_worst": min(diffs)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    ids = SEEDS if args.seed is None else (args.seed,)
    reports = {str(s): verify_case(args.folder, s) for s in ids}
    print(json.dumps({"histories": reports, "summary": aggregate(reports)}, sort_keys=True))


if __name__ == "__main__":
    main()
