"""Independent metering and scoring of live packed LoRA inference and learning."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from scripts.verify_autonomy_neural_verdict import digest, read, transition


SEEDS = (110091, 110092, 110093)
NAMES = ("strong", "packed-frozen", "fixed-late", "fixed-early", "random-early", "adaptive")
BITS = np.array(list(product([0, 1], repeat=8)), dtype=int)
CODES = 7
STATES = len(BITS)
HAZARD = {False: transition(.055), True: transition(.34)}


def probabilities(logit):
    prob = 1 / (1 + np.exp(np.asarray(logit)[:, 0] - np.asarray(logit)[:, 1]))
    return np.prod(np.where(BITS == 1, prob, 1 - prob), axis=1)


def soft_distribution(raw, joint):
    result = np.zeros(CODES)
    for idx in range(CODES):
        for code in range(CODES):
            result[(idx + code) % CODES] += joint[raw == idx, code].sum()
    return result


def score_probes(data, truth, row):
    if row["execution"]["probe"] is None:
        assert row["endpoints"] is None
        return {}
    boards, expected = data["program_probes"], truth["semantic_probe"]
    occupied = {tuple(raw) for _, raw in data["trace"]}
    for stage in range(20):
        assert len(boards[stage]) == len(expected[stage]) == 10
        state = int("".join(map(str, truth["legal_support"][str(stage * 25)][1:])), 2)
        for raw, label in zip(boards[stage], expected[stage], strict=True):
            assert tuple(raw) not in occupied and raw[state] == label
            occupied.add(tuple(raw))

    parsed = {}
    for phase, logits in row["execution"]["probe"].items():
        assert phase in ("warm", "slow", "reset", "historical") and len(logits) == 20
        submissions, successes = [], []
        for stage, source in enumerate(boards):
            decision = []
            pi = probabilities(logits[str(stage)])
            assert np.isclose(pi.sum(), 1, atol=1e-12)
            for raw in source:
                scores = np.array([pi[np.asarray(raw) == code].sum() for code in range(CODES)])
                selected = row["endpoints"][phase]["answer"][stage][len(decision)]
                assert abs(scores[selected] - scores.max()) < 1e-13
                decision.append(selected)
            submissions.append(decision)
            successes.append(sum(x == y for x, y in zip(decision, expected[stage], strict=True)))
        parsed[phase] = successes
        assert row["endpoints"][phase] == {"answer": submissions, "hits": successes}
    return parsed


def receipt_pair(tick, phase, posterior, history, condition, key, touched):
    if phase in touched or condition == "packed-frozen" or tick > 17:
        return None
    if condition == "fixed-late" and tick != 17:
        return None
    candidates = [j for j in sorted(history) if j // 25 == phase and max(history[j]["offset"]) >= .8]
    if len(candidates) < 2:
        return None
    if condition in ("fixed-early", "fixed-late"):
        return tuple(candidates[-2:])
    if condition == "random-early":
        rng = np.random.default_rng(key + phase * 10007)
        return tuple(sorted(rng.choice(candidates, 2, replace=False).tolist()))
    if tick != 17 and float(posterior.sum(axis=1).max()) >= .95:
        return None

    def utility(pair):
        x, y = [history[i] for i in pair]
        a, b = x["ops"], y["ops"]
        complement = len(a ^ b) / len(a | b)
        gain = .60 * complement + .12 * (x["result"] != y["result"])
        for v in (x, y):
            logical = v["confidence"] if v["result"] else 1 - v["confidence"]
            gain += max(v["offset"]) * (.45 + .55 * min(.85, logical))
        return gain

    options = list(combinations(candidates, 2))
    priority = max(options, key=lambda j: (utility(j), j))
    a, b = [history[i] for i in priority]
    if tick != 17 and a["ops"] == b["ops"] and a["result"] == b["result"]:
        return None
    return priority


def verify_route(seed, method, visible, private, experiment, arm):
    actor = experiment["execution"]["actor"]
    physical = {} if actor is None else {x["clock"]: x for x in actor["tasks"]}
    training = {} if actor is None else {x["clock"]: x for x in actor["events"] if "backwards" in x}
    decisions, purchases, learned, arrival, introduced = [], [], {}, {}, {}
    buffer = set()
    accuracy = []
    checkpoints = {}
    cost = Counter()
    tape = np.asarray([x[1] for x in visible["trace"]], dtype=int)
    cpu_old = np.full(STATES, 1. / STATES)
    ideal = np.full((STATES, CODES), 1. / (STATES * CODES))
    score = {0: ideal.copy()}
    exact = {0: np.ones_like(ideal)}
    known_bad = set(private["bad_receipts"])

    def propagate(stage):
        if stage == 0:
            unconditioned = ideal
        else:
            old = score[stage - 1].sum(axis=1)
            body = old @ HAZARD[stage % 4 == 0]
            unconditioned = body[:, None] / CODES
        next_state = unconditioned * exact[stage]
        score[stage] = next_state / next_state.sum()

    for data, answer in experiment["transcript"]:
        clock, action = data["clock"], data["event"]
        stage, tick = divmod(clock, 25)
        count = len(decisions)
        assert clock == count if count < 500 else 500 <= clock < 507
        if action == "verdict":
            step = data["step"]
            epoch = step // 25
            assert step not in buffer and clock == step + visible["load"][epoch][1]
            buffer.add(step)
            value = (decisions[step] == private["first"][step]) != (step in known_bad)
            assert type(answer) is bool and value == answer
            if visible["trace"][step][0]:
                encoded = decisions[step] == tape[step]
                cpu_old *= np.where(encoded == answer, .995, .005)
                cpu_old /= cpu_old.sum()
            else:
                possible = (tape[step, :, None] + np.arange(CODES)[None, :]) % CODES
                valid = (possible == decisions[step]) == answer
                exact[epoch] *= np.where(valid, .965, .035)
                for current in range(epoch, stage + 1):
                    if current in score:
                        propagate(current)
                if actor is not None:
                    arrival[step] = introduced[step] | {"result": answer, "due": clock}
            continue
        if stage not in score:
            exact[stage] = np.ones_like(ideal)
            propagate(stage)
        if action == "support":
            j = data["choice"]
            assert answer == private["legal_support"][str(clock)][j]
            assert clock not in {prev for prev, _ in purchases} and type(answer) is int
            option, bit = visible["offers"][str(clock)][j]
            qualifies = np.arange(CODES)[None, :] == answer if option == "code" else (BITS[:, bit] == answer)[:, None]
            exact[stage] *= np.where(qualifies, .999, .001)
            propagate(stage)
            purchases.append([clock, j])
            continue
        assert action == "submit" and answer is True and clock < 500
        old = visible["trace"][clock][0]
        baseline = np.bincount(tape[clock], weights=cpu_old, minlength=CODES) if old else soft_distribution(tape[clock], score[stage])
        ix = data["answer"]
        if old or not physical:
            assert abs(baseline.max() - baseline[ix]) < 1e-13
            cost["near_symbolic_ties"] += ix != int(baseline.argmax())
        else:
            item = physical[clock]
            assert ix == item["chosen"]
            assert np.allclose(baseline, item["base"], rtol=0, atol=2e-12)
            assert np.allclose(score[stage].sum(axis=0), item["offsets"], rtol=0, atol=2e-12)
            ordinary = item["baseline"]
            assert abs(baseline.max() - baseline[ordinary]) < 1e-13
            assert item["logits"] and np.array(item["logits"]).shape == (8, 2)
            mixture = probabilities(item["logits"])[:, None] * score[stage].sum(axis=0)
            response = soft_distribution(tape[clock], mixture)
            fused = np.log(np.maximum(baseline, 1e-13)) + .18 * np.log(np.maximum(response, 1e-13))
            if baseline.max() >= .82:
                assert ix == ordinary
            else:
                assert abs(fused.max() - fused[ix]) < 1e-10
            powers = [1 << x for x in range(7, -1, -1)]
            operands = {k for k, factor in enumerate(powers) if tape[clock, factor] != tape[clock, 0]}
            introduced[clock] = {"offset": item["offsets"], "confidence": item["base"][ix], "ops": operands}
            option = receipt_pair(tick, stage, score[stage], arrival, arm, seed, learned)
            assert (clock in training) == (option is not None), (arm, clock, option)
            if option is not None:
                record = training[clock]
                assert option == tuple(record["examples"]), (arm, clock, option, record["examples"])
                assert record["after_delivery"] == [arrival[i]["due"] for i in option]
                assert record["verdicts"] == [arrival[i]["result"] for i in option]
                assert all(arrival[i]["due"] <= clock < 25 * (stage + 1) for i in option)
                assert record["offsets"] == [arrival[i]["offset"] for i in option]
                assert record["backwards"] == 1 and np.isfinite(record["gradient_norm"]) and np.isfinite(record["loss"])
                learned[stage] = option
                cost.update({"fast_updates": 1, "gradient_examples": 2,
                             "before_old_slot": tick < 17, "negative_examples": sum(not arrival[i]["result"] for i in option),
                             "corrupted_examples": sum(i in known_bad for i in option)})
            cost["physical_tiebreak"] += ix != ordinary

        if not old:
            props = private["legal_support"][str(stage * 25)]
            latent = int("".join(map(str, props[1:])), 2)
            assert (tape[clock, latent] + props[0]) % CODES == private["first"][clock]
        decisions.append(ix)
        accuracy.append(ix == private["first"][clock])
        if clock + 1 in (175, 350):
            checkpoints[clock + 1] = (decisions[:], purchases[:])
    assert sorted(buffer) == list(range(500)) and purchases == method["frozen"]["tickets"]
    assert experiment["execution"]["submission"] == {"first": decisions, "paid": 25, "purchases": purchases}
    assert experiment["score"] == {"correct": sum(accuracy),
                                    "old": sum(ok and i[0] for i, ok in zip(visible["trace"], accuracy, strict=True)),
                                    "paid": 25, "delayed_receipts": 500, "bad_receipts": len(known_bad)}
    if actor is not None:
        assert sorted(learned) == actor["trained"] and len(physical) == 400
        used = {j for pair in learned.values() for j in pair}
        assert used == set(actor["used_weak"])
        for action in actor["events"]:
            if not action.get("attempt"):
                continue
            assert action["clock"] % 100 == 98
            guards = action["guards"]
            assert not set(guards).intersection(used)
            assert all(arrival[i]["due"] <= action["clock"] for i in guards)
            keep = all(action["post"][k] - v <= .06 for k, v in action["pre"].items())
            assert keep == (action["action"] == "consolidate")
            cost.update({"merge_checks": 1, "merge_rolled_back": not keep})
        bill = actor["bill_rows"]
        assert all(q["positions"] == 8 and len(q["sha"]) == 64 and 0 < q["tokens"] <= 240 for q in bill)
        assert sum(q["tokens"] for q in bill) == sum(actor["token_bill"].values())
        assert sum(q["purpose"] == "train" for q in bill) == cost["fast_updates"]
        assert len(actor["delivered"]) <= 60 and not actor["pending"]
        model = experiment["execution"]["snapshot"]["adapters.safetensors"]
        previous = method["frozen"]["adapter"]["adapters.safetensors"]
        assert (model != previous) == (arm != "packed-frozen")
        cost.update({"forward": len(bill), "gpu_input_tokens": sum(q["tokens"] for q in bill),
                     "probe_positions": sum(q["purpose"] == "probe" for q in bill) * 8})
    cost.update({"first": len(decisions), "verdict": len(buffer), "paid": len(purchases)})
    return dict(cost), checkpoints


def inspect_case(root, seed):
    folder = root / str(seed)
    method = read(folder / "method.json")
    for fname, value in method["frozen"]["files"].items():
        assert digest(Path(fname)) == value
    for kind in ("public", "verifier"):
        assert digest(folder / (kind + ".json")) == method[kind + "_sha"]
    visible, private, outcome = [read(folder / (p + ".json")) for p in ("public", "verifier", "result")]
    assert digest(folder / "method.json") == outcome["method_sha"] and method["frozen"]["public_seed"] == seed
    assert len(private["bad_receipts"]) == method["frozen"]["bad_receipt_count"]
    seen = {}
    records = {}
    for arm in method["frozen"]["arms"]:
        run = read(folder / (arm + ".json"))
        records[arm] = run
        effective = "adaptive" if arm == "adaptive-resume" else arm
        work, checkpoints = verify_route(seed, method, visible, private, run, effective)
        assert run["score"] == outcome["arms"][arm]
        seen[arm] = {"score": run["score"], "cost": work, "probes": score_probes(visible, private, run),
                     "peak_bytes": run["peak_bytes"], "elapsed": run["elapsed"]}
        for spec in run["checkpoint"]:
            path = folder / spec["path"]
            assert digest(path / "state.json") == spec["sha"]
            state = read(path / "state.json")
            assert (state["core"]["scores"], state["core"]["receipts"]) == checkpoints[spec["next"]]
            assert state["core"]["next"] == spec["next"]
            assert all(digest(path / name) == stamp for name, stamp in state["sha"].items())
            assert spec["bytes"] <= method["frozen"]["capacity_bytes"]
    if "adaptive-resume" in records:
        x, y = records["adaptive-resume"], records["adaptive"]
        assert x["transcript"] == y["transcript"] and x["execution"] == y["execution"] and outcome["resumed_valuewise"]
        assert len(set(x["pids"])) == 3 and [c["next"] for c in x["checkpoint"]] == [175, 350]
    return seen


def summarize(seen):
    raw = np.array([[row[a]["score"]["correct"] for a in NAMES] for row in seen.values()])
    totals = raw.sum(axis=0)
    best = int(totals[:-1].argmax())
    pooled = np.random.default_rng(110090).integers(0, len(raw), size=(18000, len(raw)))
    draws = raw[pooled].sum(axis=1)
    gains = (draws[:, -1] - np.max(draws[:, :-1], axis=1)) / (5 * len(raw))
    old = np.array([[row[a]["score"]["old"] for a in NAMES] for row in seen.values()])
    return {"paired_ci95_pp": np.percentile(gains, [2.5, 97.5]).tolist(),
            "score": dict(zip(NAMES, totals.tolist(), strict=True)), "strongest": NAMES[best],
            "old": dict(zip(NAMES, old.sum(axis=0).tolist(), strict=True))}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    seeds = SEEDS if args.seed is None else (args.seed,)
    seen = {str(s): inspect_case(args.folder, s) for s in seeds}
    print(json.dumps({"histories": seen, "totals": summarize(seen)}, sort_keys=True))


if __name__ == "__main__":
    main()
