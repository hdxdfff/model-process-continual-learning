"""Verify paid LoRA history, actual resources and blind endpoint predictions."""

from argparse import ArgumentParser
from collections import Counter
from json import loads
from math import fsum, isfinite
from pathlib import Path
from random import Random
from sqlite3 import connect

from model_process.store import canonical
from mpbench.h1_workload import LABELS
from scripts.audit_model_process_paid_binding_effects import diff
from scripts.model_process_cycle_workload import TASKS, file_hash, put
from scripts.model_process_paid_rehearsal import ARMS, CURRENT, PRESERVE, REPLAY
from scripts.model_process_paid_rehearsal import context_digest, rehearsal_context
from scripts.model_process_private_transfer import LOCAL_DONOR_LOCAL_FIXED, ORIGIN_SUPPORT, step_observations
from scripts.replay_model_process_paid_evidence import attainment, pick, tally
from scripts.run_model_process_paid_binding import payload
from scripts.run_model_process_paid_lora import (
    DELAY, MODE, PACKED_ARMS, PACKED_INPUT_ABLATION, PACKED_MODES, TRAIN_SEALS, checked, inputs,
    measured_training, packed_context, run_folder, training_design, training_segment_stops,
)
from scripts.run_model_process_step_feedback import units
from scripts.verify_model_process_cycle_study import read


def worker(folder, note):
    log = folder / note["log"]
    assert note["log_sha256"] == file_hash(log)
    assert note["allocated_cuda"] > 0 and note["reaped"]
    assert log.read_text().count("Kernel denied evaluator read") == note["kernel_denied"] == 8


def score(rows, labels, *, key=None):
    counts = Counter()
    for answer, target in zip(rows, labels, strict=True):
        for name in ("digit", "code"):
            column = answer[name]
            assert len(column) == 4 and all(isfinite(p) and 0 <= p <= 1 for p in column)
            assert abs(fsum(column) - 1) < 2.e-6
        if key is None or target["lane"] == key:
            tally(counts, answer, target)
    return dict(counts)


def observed_replay(folder):
    database = (folder / "state" / "metadata.sqlite").resolve()
    with connect(database.as_uri() + "?mode=ro", uri=True) as db:
        return {episode: (loads(value), learned) for episode, value, learned
                in db.execute("SELECT episode_id,payload,learned_commit FROM experiences")}


def check_replay_event(metric, event, mode, seed, stream, earlier, first, submissions, observed):
    def receipt(step):
        return loads(submissions[step]["receipt"]["verified_target"])

    step = event["step"]
    context = rehearsal_context(stream, seed, step, earlier, first, receipt)
    alternative = context["replay"]
    prior = alternative["step"] if alternative else None
    source = submissions[step]
    expected = [source["task_id"],
                alternative["receipt"]["id"] if alternative and mode != CURRENT else source["task_id"]]
    assert metric["context_sha256"] == context_digest(context)
    assert metric["arm"] == mode and metric["passes"] == 2 and len(metric["tokens"]) == 4
    assert metric["replay_candidate"] == prior and metric["supervised_receipts"] == expected
    assert prior is None or any(row["step"] == prior and row["clock"] <= event["clock"] for row in earlier)
    assert metric["retained"] == (list(alternative["teacher"]) if alternative and mode == PRESERVE else [])
    raw, learned = observed[source["task_id"]]
    assert raw["observation"] == canonical(context).decode()
    assert raw["target"] == source["receipt"]["verified_target"]
    assert raw["evidence"] == canonical(source["receipt"]).decode() and learned == event["head"]
    assert all(isfinite(metric[key]) for key in ("loss", "grad", "kl"))
    assert metric["kl"] == 0.0 or metric["retained"]


def check_packed_event(metric, event, mode, row, source, observed):
    context = packed_context(row, mode)
    receipt = loads(source["receipt"]["verified_target"])
    assert metric["source"] == receipt["id"] == row["task"]["task_id"]
    assert metric["full_trace_labels_available"] == len(list(step_observations(row, receipt)))
    assert len(metric["tokens"]) == 2 and metric["shape"] == [2, metric["padded"]]
    projected = metric["projection_shape"]
    assert projected[0] == 2 and 0 < projected[1] <= metric["padded"] and projected[2] > 4
    assert metric["supervised_tokens"] > 2 if context["packed"] else metric["supervised_tokens"] == 2
    assert metric.get("final_input_hidden", False) == context.get("hide_final_input", False)
    raw, learned = observed[source["task_id"]]
    assert raw["observation"] == canonical(context).decode()
    assert raw["target"] == source["receipt"]["verified_target"]
    assert raw["evidence"] == canonical(source["receipt"]).decode() and learned == event["head"]
    assert all(isfinite(metric[key]) for key in ("loss", "grad")) and metric["peak_cuda_allocated"] > 0


def verify_history(root, dataset, method, entry, expected, mode=MODE):
    seed = str(entry["seed"])
    cohort = dataset / "cohorts" / seed
    folder = run_folder(root, entry["seed"], mode)
    seal = read(folder / "training-seal.json")
    trace, ledger, warmup = [checked(folder / name, seal[name]) for name in TRAIN_SEALS]
    tests = read(folder / "predictions.json")
    assert tests["training"] == file_hash(folder / "training-seal.json")
    training_workers = [*trace["workers"], *trace.get("replaced_workers", ())]
    for note in training_workers:
        worker(folder, note)
    worker(folder / "audit", tests["worker"])
    stops = training_segment_stops(method)
    assert len(trace["workers"]) == len(stops)
    assert len({note["log"] for note in training_workers}) == len(training_workers)
    assert len({note["pid"] for note in (*trace["workers"], tests["worker"])}) == len(stops) + 1
    windows = set(zip([0, *stops[:-1]], stops, strict=True))
    for note in trace.get("replaced_workers", ()):
        assert (note["start"], note["stop"]) in windows and note["start_tick"] > 0
    support = checked(cohort / ORIGIN_SUPPORT, entry["origin"]["files"][ORIGIN_SUPPORT])
    assert warmup["support"] == entry["origin"]["files"][ORIGIN_SUPPORT]
    assert len(warmup["updates"]) == len(support) == method["prior_receipts"]
    assert warmup["initial"]["adapters.safetensors"] != warmup["final"]["adapters.safetensors"]
    pretrain = Counter()
    for record, example in zip(warmup["updates"], support, strict=True):
        assert record["source"] == example["receipt"]["id"] and record["optimizer_steps"] == 1
        pretrain.update(units(record["tokens"], record["padded"], training=True))
    initial, _ = payload(folder, trace["first"][0]["head"])
    assert initial["objects"] == warmup["final"] and initial["state"]["accepted_updates"] == 0
    warm_reference = training_design(method).get("warm")
    if warm_reference is not None:
        bound = warm_reference["checkpoints"][seed]
        assert initial["objects"] == bound["objects"] and seal["warmup.json"] == bound["warmup"]
    reference = dataset / "runs" / seed / LOCAL_DONOR_LOCAL_FIXED
    reference_seal = read(reference / "training-seal.json")
    reference_trace = checked(reference / "trace.json", reference_seal["trace.json"])
    reference_ledger = checked(reference / "ledger.json", reference_seal["ledger.json"])
    assert trace["paid"] == reference_trace["purchased"] and len(trace["paid"]) == method["cycles"]
    assert len(trace["paid"]) == expected["resources"]["purchases"]
    attempts = ledger["attempts"]
    by_id = {a["id"]: a for a in attempts}
    paid = {a["step"]: a for a in attempts if a["kind"] == "probe" and a["step"] is not None}
    learned = {a["step"]: a for a in attempts if a["kind"] == "learn"}
    releases = {a["step"]: a for a in attempts if a["kind"] == "verify"}
    assert sorted(paid) == sorted(learned) == sorted(releases) == trace["paid"]
    for first, submission, ref in zip(trace["first"], ledger["submissions"], reference_ledger["submissions"], strict=True):
        i = first["step"]
        assert i == submission["step"] == ref["step"]
        assert submission["observation"] == ref["observation"] and submission["task_id"] == ref["task_id"]
        prediction = by_id[submission["attempt"]]
        a = first["answer"]
        recorded = prediction["outcome"].get("prediction")
        if method.get("durable_first_prediction") or recorded is not None:
            assert recorded == a
        assert prediction["head"] == first["head"] and LABELS[pick(a["code"])] == submission["action"]
        assert prediction["actual"] == units(a["tokens"], a["padded"]) | {"first_answers": 1}
        if i not in paid:
            assert submission["receipt"] is None and ref["receipt"] is None
            continue
        assert prediction["id"] < paid[i]["id"] < releases[i]["id"] < learned[i]["id"]
        assert submission["release_clock"] == ref["release_clock"] == i+1+DELAY
        assert submission["receipt"]["verified_target"] == ref["receipt"]["verified_target"]
    earlier, layout = [], []
    if mode != MODE:
        stream = checked(cohort / "public.json", entry["objects"]["public"])["stream"]
        observed = observed_replay(folder)
        assert len(observed) == len(trace["paid"])
    for event, actual in zip(trace["released"], reference_trace["releases"], strict=True):
        i = event["step"]
        assert (i, event["clock"]) == (actual["step"], actual["clock"])
        metric = event["metric"]
        assert metric["optimizer_steps"] == 1
        assert learned[i]["actual"] == measured_training(metric)
        if mode in ARMS:
            check_replay_event(metric, event, mode, entry["seed"], stream, earlier, trace["first"],
                               ledger["submissions"], observed)
            layout.append([i, metric["padded"], len(metric["tokens"]), metric["passes"]])
            earlier.append(event)
        elif mode in PACKED_MODES:
            check_packed_event(metric, event, mode, stream[i], ledger["submissions"][i], observed)
            layout.append([i, metric["shape"], metric["projection_shape"]])
        assert learned[i]["outcome"]["learned_commit"] == event["head"]
        head, _ = payload(folder, event["head"])
        assert head["parent"] == learned[i]["head"] and head["metadata"]["metrics"] == metric
        if event["clock"] < len(ledger["submissions"]):
            current = ledger["submissions"][event["clock"]]
            assert learned[i]["id"] < current["attempt"]
    spent = Counter()
    for a in attempts:
        assert a["status"] == "done"
        spent.update(a["actual"])
    assert all(spent[k] == amount <= method["budget"][k] for k, amount in trace["segments"][-1]["spent"].items())
    assert spent["backward_sequences"] == (4 if mode in ARMS else 2) * method["cycles"]
    total = TASKS * method["cycles"]
    assert spent["first_answers"] == total
    for stop, seg in zip(stops, trace["segments"], strict=True):
        checkpoint, _ = payload(folder, seg["head"])
        assert checkpoint["objects"] == seg["snapshot"] and checkpoint["metadata"]["kind"] == "hibernated"
        if "resident_window" in method:
            assert seg["stop"] == stop and (seg["witness"] is not None) == (stop == total // 2)
            if stop < total:
                assert trace["first"][stop]["head"] == seg["head"]
    if "resident_window" in method:
        before_witness, restored_witness = [
            a["outcome"] for a in attempts if a["kind"] == "probe" and a["step"] is None
        ]
        assert before_witness["purpose"] == "before-hibernation" and restored_witness["purpose"] == "restored"
        assert before_witness["input"] == restored_witness["input"]
        assert before_witness["response"] == restored_witness["response"]

    main = checked(cohort / "evaluator.json", entry["objects"]["evaluator"])["stream"]
    held = checked(cohort / "audit-private.json", entry["objects"]["audit-private"])["audit"]
    panel = checked(cohort / "panel-private.json", entry["objects"]["panel-private"])["panels"]
    before = [row for row in held if row["scope"] < len(panel)//2]
    old_end = [a for a, target in zip(tests["terminal"], held, strict=True) if target["scope"] < len(panel)//2]
    progression = [attainment(method, i, guesses, gold)
                   for i, (guesses, gold) in enumerate(zip(tests["prefix"], panel, strict=True))]
    assert sum(step["paid"] for step in progression) == len(trace["paid"])
    result = {"seed": entry["seed"], "stream": score([row["answer"] for row in trace["first"]], main),
              "transfer": score(tests["terminal"], held, key="transfer"),
              "old_before": score(tests["old_before"], before), "old_after": score(old_end, before),
              "threshold": progression, "resources": {"prior": dict(pretrain), "stream": dict(spent),
                                                      "audit": tests["audit_compute"]}}
    if "resident_window" in method:
        result["residency"] = {
            "stops": stops, "training_worker_load_ns": [note["time_ns"] for note in trace["workers"]],
            "segment_seconds": [seg["seconds"] for seg in trace["segments"]],
        }
        if trace.get("replaced_workers"):
            result["residency"]["replacement_loads_ns"] = [
                note["time_ns"] for note in trace["replaced_workers"]
            ]
    if mode != MODE:
        events = [row["metric"] for row in trace["released"]]
        result["training_layout"] = layout
        result["initial_state"] = initial["objects"]
        if mode in ARMS:
            result["replayed_updates"] = sum(m["supervised_receipts"][0] != m["supervised_receipts"][1] for m in events)
            result["retained_views"] = sum(len(m["retained"]) for m in events)
        else:
            result["supervised_tokens"] = sum(m["supervised_tokens"] for m in events)
            result["trace_labels_available"] = sum(m["full_trace_labels_available"] for m in events)
            result["peak_cuda_allocated"] = max(m["peak_cuda_allocated"] for m in events)
    return result


def verify_matched_training(root, dataset, method, reg, reference):
    modes = tuple(training_design(method)["arms"])
    assert modes in (ARMS, PACKED_ARMS, PACKED_INPUT_ABLATION)
    packed = modes != ARMS
    rows = []
    for entry in reg["cohorts"]:
        seed = entry["seed"]
        arms = {mode: verify_history(root, dataset, method, entry, reference[seed], mode) for mode in modes}
        baseline = arms[modes[0]]
        for result in arms.values():
            assert result["initial_state"] == baseline["initial_state"]
            assert result["training_layout"] == baseline["training_layout"]
            for key in ("forward_calls", "forward_sequences", "forward_padded", "backward_sequences", "backward_padded"):
                assert result["resources"]["stream"][key] == baseline["resources"]["stream"][key]
            if packed:
                key = "training_projection_positions"
                assert result["resources"]["stream"][key] == baseline["resources"]["stream"][key]
            if modes == PACKED_INPUT_ABLATION:
                assert result["supervised_tokens"] == baseline["supervised_tokens"]
                for key in ("train_tokens", "forward_tokens"):
                    assert result["resources"]["stream"][key] == baseline["resources"]["stream"][key]
            assert result["resources"]["audit"] == baseline["resources"]["audit"]
        rows.append({"seed": seed, "arms": arms})
        print("PAID MATCHED TRAINING VERIFIED", seed,
              {mode: {"stream": r["stream"], "held": r["transfer"]} for mode, r in arms.items()}, flush=True)
    rng = Random(524038)
    n = len(rows)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(20_000)] if n >= 3 else []
    pairs = {}
    contrasts = ((modes[1], modes[0]),) if packed else ((REPLAY, CURRENT), (PRESERVE, REPLAY), (PRESERVE, CURRENT))
    for left, right in contrasts:
        result = {}
        for field in ("code", "digit"):
            for group in ("stream", "transfer", "old_change"):
                def rate(arm):
                    if group == "old_change":
                        start, stop = arm["old_before"], arm["old_after"]
                        return stop[field] / stop["n"] - start[field] / start["n"]
                    return arm[group][field] / arm[group]["n"]

                actual = [rate(row["arms"][left]) for row in rows]
                control = [rate(row["arms"][right]) for row in rows]
                result[f"{group}/{field}"] = (diff(actual, control, draws) if draws else
                                            {"per_history": [a-b for a, b in zip(actual, control, strict=True)]})
        pairs[f"{left}/vs/{right}"] = result
    put(root / "verification.json", {"verified": True, "registration": file_hash(root / "registration.json"),
                                     "dataset": method["dataset"], "engineering": method["engineering"],
                                     "matched_tensor_shapes": True, "histories": rows, "paired": pairs})


def verify(root, dataset):
    method, reg = inputs(root, dataset)
    proven = read(dataset / "verification.json")
    assert proven["verified"] and proven["registration"] == method["dataset"]
    reference = {row["seed"]: row["arms"][LOCAL_DONOR_LOCAL_FIXED] for row in proven["histories"]}
    if training_design(method):
        verify_matched_training(root, dataset, method, reg, reference)
        return
    rows = []
    for entry in reg["cohorts"]:
        result = verify_history(root, dataset, method, entry, reference[entry["seed"]])
        rows.append(result)
        print("PAID LORA VERIFIED", entry["seed"], result["stream"], result["transfer"], flush=True)
    n = len(rows)
    rng = Random(524037)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(20_000)]
    paired = {}
    for view, group in (("stream", "stream/all"), ("transfer", "held/transfer")):
        for field in ("code", "digit"):
            model = [reference[result["seed"]]["scores"][group] for result in rows]
            result = [row[view] for row in rows]
            paired[view + "/" + field] = diff([v[field] / v["n"] for v in model],
                                             [v[field] / v["n"] for v in result], draws)
    put(root / "verification.json", {"verified": True, "registration": file_hash(root / "registration.json"),
                                     "dataset": method["dataset"], "engineering": method["engineering"],
                                     "histories": rows, "local_minus_ordinary_lora": paired})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--dataset", type=Path, required=True)
    args = cli.parse_args()
    verify(args.root, args.dataset)
