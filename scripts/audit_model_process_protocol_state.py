"""Audit off-scope optimizer drift and same-supervision Bayesian binding."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load

from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import ARMS, LABELS, TASKS, compose, mapping
from scripts.run_model_process_protocol_factor import RUNS
from scripts.run_model_process_step_feedback import best
from scripts.verify_model_process_cycle_study import lookup_object, read, semantics


def members(node):
    return dict(node["dict"])


def bank_checkpoint(state, digest):
    from json import loads

    objects = loads(lookup_object(state, digest))["objects"]
    weights = load(lookup_object(state, objects["protocol-head.safetensors"]))["weights"].astype(np.float64)
    assert weights.shape == (20, 4, 4)
    tree = members(loads(lookup_object(state, objects["optimizer.json"])))
    fast = members(tree["fast"])
    group = members(fast["param_groups"]["list"][-1])
    ident, = group["params"]["list"]
    optim = members(fast["state"])
    policy = tuple(group["betas"]["tuple"]), group["lr"], group["eps"]
    assert group["weight_decay"] == 0 and not group["amsgrad"]
    if ident not in optim:
        return weights, np.zeros_like(weights), np.zeros_like(weights), 0, policy
    moments = members(optim[ident])
    data = load(lookup_object(state, objects["optimizer.safetensors"]))
    return (weights, data[moments["exp_avg"]["tensor"]].astype(np.float64),
            data[moments["exp_avg_sq"]["tensor"]].astype(np.float64), int(data[moments["step"]["tensor"]]),
            policy)


def project(weight):
    z = weight.copy()
    for _ in range(6):
        z -= np.logaddexp.reduce(z, axis=-1, keepdims=True)
        z -= np.logaddexp.reduce(z, axis=-2, keepdims=True)
    return np.exp(z - np.logaddexp.reduce(z, axis=-1, keepdims=True))


def validate_inactive(previous, current, scope, count):
    a, m, v, old_step, policy = previous
    b, first, second, step, new_policy = current
    assert old_step + 1 == step and policy == new_policy
    (beta1, beta2), lr, eps = policy
    inactive = np.arange(len(a)) != scope
    np.testing.assert_allclose(first[inactive], beta1*m[inactive], atol=1.e-7, rtol=5.e-7)
    np.testing.assert_allclose(second[inactive], beta2*v[inactive], atol=1.e-8, rtol=5.e-7)
    predictor = a - lr*(first/(1-beta1**step))/(np.sqrt(second/(1-beta2**step))+eps)
    residual = float(np.max(np.abs(b[inactive]-predictor[inactive])))
    assert residual < 1.e-5
    changed = np.flatnonzero(np.max(np.abs(b-a), axis=(1, 2)) > 1.e-7)
    count["off_scope_slices_changed"] += sum(i != scope for i in changed)
    count["updates_with_off_scope_changes"] += int(any(i != scope for i in changed))
    count["updates"] += 1
    return residual


def compare(totals, tag, captured, gold, old_weight, pairs, arm):
    actual = LABELS.index(gold["label"])
    hard = best(captured["code"])
    if arm == "factor":
        frozen_slice = compose(captured["mixed"], project(old_weight).tolist())
        matched_receipts = compose(captured["mixed"], mapping(pairs))
    else:
        p = np.asarray(captured["native_letter"]).clip(min=1.e-9)
        frozen_slice = (np.log(p) + p@old_weight).tolist()
        matched_receipts = None
    values = totals[tag]
    same = best(frozen_slice)
    values.update({"n": 1, "actual": int(hard==actual), "inactive_frozen": int(same==actual),
                   "changed_when_frozen": int(hard!=same), "distinct_training_pairs": len(pairs)})
    if matched_receipts is not None:
        values["exact_same_training_pairs"] += int(best(matched_receipts) == actual)


def per_arm(path, arm, stream_gold, held_gold, cycles):
    state = path/"state"
    previous = bank_checkpoint(state, read(path/"initial.json")["head"])
    last_weights = previous[0].copy()
    pairs = defaultdict(dict)
    totals = defaultdict(Counter)
    state_drift = Counter()
    residuals = []
    for cycle in range(1, cycles+1):
        file = read(path/f"cycle-{cycle:03d}.json")
        for prediction in file["predictions"]:
            target = stream_gold[prediction["index"]]
            scope = target["scope"]
            for tag in ("all", target["lane"]):
                compare(totals, tag, prediction["forecast"], target, last_weights[scope], pairs[scope], arm)
        current = bank_checkpoint(state, file["head"])
        target = stream_gold[(cycle-1)*TASKS]
        scope = file["update"]["metrics"]["scope"]
        assert scope == target["scope"] and file["update"]["metrics"]["source"] == target["task_id"]
        residuals.append(validate_inactive(previous, current, scope, state_drift))
        pairs[scope][target["digit"]] = LABELS.index(target["label"])
        last_weights[scope] = current[0][scope]
        previous = current
    held = defaultdict(Counter)
    for prediction, target in zip(read(path/"held.json")["results"], held_gold, strict=True):
        scope = target["scope"]
        for tag in ("all", target["lane"]):
            compare(held, tag, prediction, target, last_weights[scope], pairs[scope], arm)
    terminal = previous[0]
    observed = sorted(pairs)
    changed = np.max(np.abs(terminal-last_weights), axis=(1, 2))
    result = {"step_counts": {name: int(value) for name,value in state_drift.items()},
              "adam_zero_gradient_residual": max(residuals), "maximum_inactive_logit_drift": float(changed.max()),
              "terminal_scopes_with_inactive_drift": int(sum(changed[i] > 1.e-7 for i in observed)),
              "observed_scopes": len(observed), "stream": totals, "held": held}
    if arm == "factor":
        reset, current = project(last_weights), project(terminal)
        result["terminal_binding_argmax_changes"] = int(np.sum(reset.argmax(-1)!=current.argmax(-1)))
        result["maximum_binding_probability_change"] = float(np.max(np.abs(reset-current)))
    return result



def predecessor_shapes(method):
    sources = {}
    for name, fingerprint in method["previous"].items():
        folder = Path(name)
        registration = folder/"registration.json"
        assert file_hash(registration) == fingerprint
        previous = read(folder/"method.json")
        assert file_hash(folder/"method.json") == read(registration)["method"]
        path = folder/"excluded.json"
        if path.is_file():
            digest = previous.get("exclusion", previous.get("prior"))
            assert file_hash(path) == digest
            shapes = set(read(path))
            assert all(isinstance(shape, str) and len(shape) == 64 for shape in shapes)
            sources[name] = shapes
    return sources


def historical_matches(cohort, ancestry):
    matches = {}
    for label, key in (("public", "stream"), ("audit-public", "audit")):
        rows = read(cohort/f"{label}.json")[key]
        matched = {}
        for row in rows:
            shape = semantics(row["task"])[1]
            inherited = [name for name, marked in ancestry.items() if shape in marked]
            if inherited:
                matched[row["task"]["task_id"]] = inherited
        matches[key] = {"matched": matched, "n": len(rows)}
    return matches



def adjacent_score_sensitivity(root, method, stream, held, matches):
    result = defaultdict(Counter)
    excluded_stream = matches["stream"]["matched"]
    excluded_audit = matches["audit"]["matched"]
    result["stream"]["n"] = len(stream) - len(excluded_stream)
    for target in held:
        if target["task_id"] not in excluded_audit:
            result[target["lane"]]["n"] += 1
    for arm in RUNS:
        folder = root/arm
        for cycle in range(1, method["cycles"]+1):
            block = read(folder/f"cycle-{cycle:03d}.json")
            for item in block["predictions"]:
                target = stream[item["index"]]
                if target["task_id"] in excluded_stream:
                    continue
                result["stream"][arm] += int(item["action"] == target["label"])
                if arm == "frozen":
                    result["stream"]["rag"] += int(LABELS[best(item["forecast"]["rag"])] == target["label"])
        for forecast, target in zip(read(folder/"held.json")["results"], held, strict=True):
            if target["task_id"] in excluded_audit:
                continue
            result[target["lane"]][arm] += int(LABELS[best(forecast["code"])] == target["label"])
            if arm == "frozen":
                result[target["lane"]]["rag"] += int(LABELS[best(forecast["rag"])] == target["label"])
    return result


def audit(root, output):
    method, registry, scored = (read(root/name) for name in ("method.json", "registration.json", "verification.json"))
    registration = file_hash(root/"registration.json")
    assert scored["verified"] and scored["registration"] == registration
    ancestry = predecessor_shapes(method)
    cases = []
    for entry in registry["cohorts"]:
        cohort = root/"cohorts"/str(entry["seed"])
        streams = [cohort/f"{name}.json" for name in ("evaluator", "audit-private")]
        assert all(file_hash(path)==entry["objects"][path.stem] for path in streams)
        encountered, held = (read(path)[lane] for path,lane in zip(streams, ("stream", "audit"), strict=True))
        raw = root/"runs"/str(entry["seed"])
        results = {arm: per_arm(raw/arm, arm, encountered, held, method["cycles"]) for arm in ARMS}
        matches = historical_matches(cohort, ancestry)
        cases.append({"seed": entry["seed"], "arms": results, "prior_geometry_matches": matches,
                      "subset_excluding_historical_matches": adjacent_score_sensitivity(raw, method, encountered, held, matches)})
    put(output, {"registration": registration, "score": file_hash(root/"verification.json"), "cohorts": cases,
                 "ancestor_list_sizes": {name: len(shape) for name,shape in ancestry.items()}})
    for case in cases:
        print(case["seed"], {name: {
            "counts": val["step_counts"],
            "old_scope": val["stream"].get("old-protocol"),
            "transfer": val["held"]["transfer"],
        } for name, val in case["arms"].items()}, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    audit(args.root, args.output)
