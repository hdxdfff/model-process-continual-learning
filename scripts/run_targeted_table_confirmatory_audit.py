#!/usr/bin/env python3
"""Freeze and evaluate a new second-base cohort if the selected pilot qualified."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
from statistics import mean
import subprocess
import time

from model_process.store import canonical
from mpbench.h1_audit_journal import audit_journal
from mpbench.h1_audit_workload import draw_rng
from mpbench.mechanism_workload import DIGITS, LABELS, binding_from_support
from scripts.predict_h1_audit import verified_inputs
from scripts.run_targeted_table_development import backend
from scripts.score_mechanism_audit import interval, verify_export
from scripts.seal_h1_audit import payload, sha256
from scripts.train_h1_audit_histories import save_json
from scripts.train_targeted_table_confirmatory import PLAN, TRAIN_SOURCES

ARMS = ("initial", "learned")
METHODS = (*TRAIN_SOURCES, "scripts/run_targeted_table_confirmatory_audit.py",
           "src/mpbench/h1_audit_journal.py", "src/mpbench/h1_audit_workload.py",
           "scripts/predict_h1_audit.py", "scripts/score_mechanism_audit.py")


def new_table(rng, family, digit):
    groups = [("V", "Y"), ("V", "Y"), ("V", "Y"), ("V", "Z"), ("N", "Y"), ("N", "Z")]
    ranks = [2, 2, rng.choice((1, 3)), *rng.sample(range(4, 10), 3)]
    ties = rng.sample(range(1, 18), 6)
    rows = [{"team": t, "area": z, "rank": r, "tie": k, "value": rng.randrange(4)}
            for (t, z), r, k in zip(groups, ranks, ties, strict=True)]
    highest = bool(rng.randrange(2))
    in_scope = [r for r in rows if r["team"] == "V" and r["area"] == "Y"]
    order = "largest" if highest else "smallest"
    if family == 0:
        select = lambda r: (r["rank"] if highest else -r["rank"], r["tie"])
        selection = f"Among rows of team V and area Y, select the {order} rank. For a tie choose the larger tie number."
    else:
        in_scope = [r for r in rows if (r["team"] == "V" or r["area"] == "Y") and r["rank"] >= 2]
        select = lambda r: r["tie"] if highest else -r["tie"]
        selection = (f"Among rows whose team is V or area is Y and whose rank is at least 2, "
                     f"select the row with the {order} tie number.")
    max(in_scope, key=select)["value"] = digit
    rng.shuffle(rows)
    facts = [f"Team {r['team']}, area {r['area']}, rank {r['rank']}, tie {r['tie']}, value {r['value']}." for r in rows]
    return rows, selection, "\n".join([*facts, selection, "What is its value?"])


def retention(rng, family, digit):
    a, b, c, d = rng.sample("wxyz", 4)
    values = {name: rng.randrange(4) for name in "wxyz"}
    if family == 0:
        values[a] = digit
        commands = f"Copy {a} into {b}. Exchange {b} and {c}. Read {c}."
    else:
        commands = f"Set {a} to {digit}. Copy {a} into {d}. Read {d}."
    return values, commands, f"Initial registers {values}. {commands}"


def workload(plan, nonce):
    public, private = [], []
    for seed in plan["history_seeds"]:
        rng = draw_rng(nonce, seed, "targeted-confirmatory")
        cases, used = [], set()
        for domain in plan["domains"]:
            draw = new_table if domain == "table" else retention
            for family in (0, 1):
                for digit in range(4):
                    finished = 0
                    while finished < 2:
                        data, instruction, normalized = draw(rng, family, digit)
                        if normalized not in used:
                            used.add(normalized)
                            cases.append((domain, family, str(digit), data, instruction, normalized))
                            finished += 1
        for protocol in plan["protocols"]:
            local = draw_rng(nonce, seed, protocol)
            support = [list(x) for x in zip(DIGITS, local.sample(LABELS, 4), strict=True)]
            binding = dict(support)
            tasks = []
            for domain, family, digit, data, instruction, normalized in cases:
                key = sha256(canonical([nonce, seed, protocol, normalized]))[:24]
                wire = (data if protocol == "renamed-records" else {"fields": list(data[0]), "table": [list(r.values()) for r in data]}
                        if domain == "table" else {"registers": sorted(data.items()), "command": instruction})
                tasks.append({"id": key, "domain": domain, "normalized": normalized, "wire": wire, "rule": instruction})
                private.append({"id": key, "seed": seed, "domain": domain, "family": family, "label": binding[digit]})
            local.shuffle(tasks)
            public.append({"seed": seed, "protocol": protocol, "support": support, "queries": tasks})
    return public, private


def seal(study):
    if subprocess.check_output(["git", "status", "--porcelain", "--", *METHODS, "src/model_process"], text=True).strip():
        raise ValueError("commit the final independent methods before drawing queries")
    plan = json.loads(Path(PLAN).read_bytes())
    training = (study / "training-lock.json").read_bytes()
    snapshot = (study / "snapshots" / "manifest.json").read_bytes()
    manifest = json.loads(snapshot)
    if manifest["training_lock_sha256"] != sha256(training) or (
        set(manifest["streams"]) != set(map(str, plan["history_seeds"]))
    ):
        raise ValueError("missing preregistered completed histories")
    origin = json.loads(training)
    if origin["plan"] != plan or origin["training_commit"] != manifest["training_commit"]:
        raise ValueError("snapshot source used another training plan")
    if any(sha256(Path(name).read_bytes()) != digest for name, digest in origin["sources"].items()):
        raise ValueError("training sources differ from the recorded freeze")
    for seed, state in manifest["streams"].items():
        if sha256((study / "training" / seed / "report.json").read_bytes()) != state["report_sha256"]:
            raise ValueError("a training report changed")
        for arm, reference in state["arms"].items():
            directory = study / "snapshots" / seed / arm
            if any(sha256((directory / key).read_bytes()) != value for key, value in reference["objects"].items()):
                raise ValueError("frozen training snapshot changed")
    lock = payload({"plan": plan, "sources": {file: sha256(Path(file).read_bytes()) for file in METHODS},
                    "audit_code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    "snapshot_manifest_sha256": sha256(snapshot)})
    nonce = secrets.token_hex(32)
    public, evaluator = workload(plan, nonce)
    private = payload({"nonce": nonce, "answers": evaluator})
    folder = study / "sealed"
    folder.mkdir(exist_ok=False)
    (folder / "method-lock.json").write_bytes(lock)
    (folder / "evaluator").mkdir(mode=0o700)
    with open(folder / "evaluator" / "answers.json", "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as file:
        file.write(private)
    save_json(folder / "public.json", {"method_lock_sha256": sha256(lock), "evaluator_sha256": sha256(private),
                                      "nonce_sha256": sha256(bytes.fromhex(nonce)), "records": public})
    print(f"{len(evaluator)} fresh views sealed", flush=True)


def inputs(study):
    sealed = study / "sealed"
    plan, records, snapshots, identity = verified_inputs(sealed / "method-lock.json", sealed / "public.json",
                                                         study / "snapshots")
    identity["schema"] = "targeted-table-confirmatory-blind-v1"
    return plan, records, snapshots, identity


def predict(study, model):
    from scripts.probe_h1_bottlenecks import choose
    import torch

    plan, records, snapshots, identity = inputs(study)
    n = len(plan["protocols"]) * len(plan["domains"]) * plan["queries_per_domain_and_protocol"]
    torch.manual_seed(plan["history_seeds"][0])
    net = backend(model)
    with audit_journal(study / "blind", identity, plan) as ledger:
        ledger.calls_per_arm = n + plan["extra_inference_reservations_per_arm"]
        complete = {(r["seed"], r["arm"]) for r in ledger.arms()}
        for seed in plan["history_seeds"]:
            reference = snapshots[str(seed)]
            if reference["base"] != net.base_ref.to_dict():
                raise ValueError("frozen foundation model differs from the verifier identity")
            for arm in ARMS:
                if (seed, arm) in complete:
                    continue
                root = study / "snapshots" / str(seed) / arm
                objects = reference["arms"][arm]["objects"]
                state = {n: (root / n).read_bytes() for n in objects}
                if any(sha256(data) != objects[name] for name, data in state.items()):
                    raise ValueError("immutable adapter digest changed")
                net.restore(state)
                for world in (r for r in records if r["seed"] == seed):
                    binding = binding_from_support(world["support"])
                    for query in world["queries"]:
                        request = query["normalized"] + "\nReturn the task result as a single digit."
                        text = net.prompt(request) + "Value: "
                        cost = net.tokens(text)
                        txn = ledger.begin((seed, arm, query["id"], 4, "digit"), sha256(text.encode()), 1, cost)
                        if txn is not None:
                            started = time.monotonic_ns()
                            digit = choose(net, request, DIGITS, prefix="Value: ")
                            ledger.submit(txn, binding[digit], cost, (time.monotonic_ns() - started) // 1000, digit)
                ledger.verify_arm(seed, arm, sha256(net.snapshot()["adapters.safetensors"]), objects["adapters.safetensors"])
            print(f"{seed}: frozen paired readouts committed", flush=True)
        save_json(study / "blind" / "predictions.json",
                  {"identity": identity, "arms": ledger.arms(), "predictions": ledger.records()})
    net.unload()


def score(study):
    plan, records, streams, identity = inputs(study)
    export = json.loads((study / "blind" / "predictions.json").read_bytes())
    verify_export(study / "blind" / "ledger.sqlite", export, identity)
    queries = {q["id"]: (world["seed"], binding_from_support(world["support"]))
               for world in records for q in world["queries"]}
    completed, reserved = {}, {}
    for row in export["predictions"]:
        key = row["seed"], row["arm"], row["query_id"]
        if (key[1] not in ARMS or key[2] not in queries or queries[key[2]][0] != key[0] or
                row["q"] != 4 or row["readout"] != "digit" or row["model_calls"] != 1 or
                not 0 < row["upper_tokens"] <= plan["maximum_prompt_tokens"]):
            raise ValueError("unexpected blind reservation")
        reserved[key[:2]] = reserved.get(key[:2], 0) + 1
        if row["status"] == "interrupted":
            if any(row[field] is not None for field in ("answer", "intermediate", "actual_tokens", "elapsed_us")):
                raise ValueError("interrupted reservation contains committed output")
            continue
        if (row["status"] != "done" or key in completed or row["intermediate"] not in DIGITS or
                row["answer"] != queries[key[2]][1][row["intermediate"]] or
                not 0 < row["actual_tokens"] <= row["upper_tokens"]):
            raise ValueError("invalid or duplicate readout")
        completed[key] = row
    expected = {(seed, arm, q) for q, (seed, _) in queries.items() for arm in ARMS}
    n = len(plan["protocols"]) * len(plan["domains"]) * plan["queries_per_domain_and_protocol"]
    if set(completed) != expected or any(value > n + plan["extra_inference_reservations_per_arm"]
                                        for value in reserved.values()):
        raise ValueError("the full metered validation is required before reveal")
    for q, (seed, _) in queries.items():
        if completed[seed, "initial", q]["prompt_sha256"] != completed[seed, "learned", q]["prompt_sha256"]:
            raise ValueError("paired weights saw different prompts")
    hashes = {(r["seed"], r["arm"]): r["adapter_sha256"] for r in export["arms"]}
    if len(hashes) != len(reserved) or len(export["arms"]) != len(hashes) or any(
        hashes.get((seed, arm)) != streams[str(seed)]["arms"][arm]["objects"]["adapters.safetensors"]
        for seed, arm in reserved
    ):
        raise ValueError("weights changed during blind inference")
    sealed = json.loads((study / "sealed" / "public.json").read_bytes())
    private_blob = (study / "sealed" / "evaluator" / "answers.json").read_bytes()
    private = json.loads(private_blob)
    audit, answers = workload(plan, private["nonce"])
    if (sha256(private_blob) != sealed["evaluator_sha256"] or
            sha256(bytes.fromhex(private["nonce"])) != sealed["nonce_sha256"] or
            canonical(audit) != canonical(records) or canonical(answers) != canonical(private["answers"])):
        raise ValueError("fresh test data cannot be reconstructed from the matching commitment")
    counts = {str(seed): {d: {arm: {"n": 0, "correct": 0} for arm in ARMS} for d in plan["domains"]}
              for seed in plan["history_seeds"]}
    for t in answers:
        for arm in ARMS:
            row = counts[str(t["seed"])][t["domain"]][arm]
            row["n"] += 1
            row["correct"] += completed[t["seed"], arm, t["id"]]["answer"] == t["label"]
    effects = {}
    for domain in plan["domains"]:
        per_history = [100 * (r[domain]["learned"]["correct"] / r[domain]["learned"]["n"] -
                              r[domain]["initial"]["correct"] / r[domain]["initial"]["n"]) for r in counts.values()]
        effects[domain] = {"mean_pp": mean(per_history), "interval_pp": interval(per_history, plan),
                           "per_history_pp": per_history}
    eligible = (effects["table"]["mean_pp"] >= plan["minimum_gain_pp"] and effects["table"]["interval_pp"][0] > 0 and
                effects["dsl"]["mean_pp"] >= -plan["maximum_retention_loss_pp"])
    with (study / "result.json").open("xb") as handle:
        handle.write(payload({"effects": effects, "h2_entry": eligible, "rows": counts,
                              "blind_calls_completed": len(completed), "blind_calls_charged": sum(reserved.values())}))
    print(json.dumps({"effects": effects, "h2_entry": eligible}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "predict", "score"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.action == "seal":
        seal(args.study)
    elif args.action == "predict":
        if args.model is None:
            parser.error("--model is needed for blind prediction")
        predict(args.study, args.model)
    else:
        score(args.study)


if __name__ == "__main__":
    main()
