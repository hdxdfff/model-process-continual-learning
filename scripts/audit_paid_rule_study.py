"""Check the sealed rule study from raw forecasts, receipts and private objects."""

from argparse import ArgumentParser
from collections import Counter
from itertools import product
from json import dumps, loads
from pathlib import Path

from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import file_hash
from scripts.model_process_private_transfer import StepRetrieval, step_observations
from scripts.run_model_process_paid_lora import checked
from scripts.run_model_process_rule_study import ARMS, purchase_policy, trainable, verify_public_uniqueness
from scripts.verify_model_process_cycle_study import read, semantics


def selected(scores):
    return max(range(4), key=scores.__getitem__)


def state_chain(home, seal, arm):
    directory = home / "state" / "objects"
    start, stop = (segment["head"] for segment in seal["segments"])
    head = stop
    checked_objects, ancestry = set(), {}
    while head is not None:
        assert head not in ancestry
        manifesto = checked(directory / head, head)
        ancestry[head] = manifesto
        assert manifesto["process_id"] == f"rule-{home.parent.name}-{arm}"
        for blob in manifesto["objects"].values():
            if blob not in checked_objects:
                assert file_hash(directory / blob) == blob
                checked_objects.add(blob)
        head = manifesto["parent"]
    for segment in seal["segments"]:
        assert ancestry[segment["head"]]["objects"] == segment["snapshot"]
        assert ancestry[segment["head"]]["metadata"]["kind"] == "hibernated"
        assert segment["denied"] == 7
    assert start in ancestry and seal["segments"][0]["pid"] != seal["segments"][1]["pid"]
    return ancestry, {"state_versions": len(ancestry), "private_payloads": len(checked_objects),
                      "distinct_workers": 2}


def accepted_purchase(arm, step, item, prediction, counts, purchased, rag):
    period, offset = divmod(step, 25)
    which, slot = divmod(offset, 5)
    if item["scope"] != period or counts[period] >= 5 or slot not in (0, 2):
        return False
    if purchased and purchased[-1] // 5 == step // 5:
        return False
    if "-active" not in purchase_policy(arm):
        return slot == 0 and which < 5
    distribution = prediction["digit"]
    binding = rag.binding(item["scope"]) if rag is not None else prediction["binding"]
    unknown = [j for j, row in enumerate(binding) if max(row) < 1 - 1.e-8]
    if not unknown:
        return round(max(distribution), 12) < .70
    mass = round(sum(distribution[j] for j in unknown), 12)
    return slot == 2 or mass + 1.e-10 >= max(.60, len(unknown) / 4)


def study_first_and_updates(home, arm, public, truth, ledger, raw, states):
    events = {event["clock"]: event for event in raw["events"]}
    count, paid = Counter(), []
    rag = StepRetrieval([]) if arm.startswith("retrieval-") else None
    hypotheses = [list(product(range(4), repeat=4)) for _ in range(3)]
    estimate = [None] * len(hypotheses)
    accumulated = Counter()
    for step, (row, target, prediction, receipt_entry) in enumerate(
            zip(public, truth, raw["stream"], ledger["submissions"], strict=True)):
        if step in events:
            event = events.pop(step)
            earlier = ledger["submissions"][event["step"]]
            packet = loads(earlier["receipt"]["verified_target"])
            assert event["step"] < step and packet["id"] == earlier["task_id"]
            assert earlier["release_clock"] == step
            oracle = truth[event["step"]]
            assert packet["digit"] == oracle["digit"] and LABELS[packet["label"]] == oracle["label"]
            if rag is not None:
                rag.receive(public[event["step"]], packet)
            if arm.startswith("bilinear-"):
                for item, value in step_observations(public[event["step"]], packet):
                    if item[0] != "arithmetic":
                        continue
                    _, op, right, left = item
                    hypotheses[op] = [t for t in hypotheses[op]
                                      if (t[0] + t[1] * left + t[2] * right + t[3] * left * right) % 4 == value]
                    if len(hypotheses[op]) == 1 and estimate[op] is None:
                        estimate[op] = {"clock": step, "purchases_released": accumulated["released"] + 1,
                                        "coefficients": hypotheses[op][0]}
                metric = event["update"]["metrics"]
                assert metric["compatible_rules"] == [len(x) for x in hypotheses]
                assert metric["consistent"] and all(hypotheses)
                obj = states[event["head"]]["objects"]["private-rules.json"]
                stored = checked(home / "state" / "objects" / obj, obj)
                expected = [sum(1 << (a*64 + b*16 + c*4 + d) for a, b, c, d in t) for t in hypotheses]
                assert stored["rules"] == expected
            if trainable(arm):
                assert event["update"]["accepted"]
                meta = states[event["head"]]["metadata"]
                assert meta["kind"] == "learn" and meta["episode_id"] == earlier["task_id"]
                assert meta["metrics"] == event["update"]["metrics"]
            accumulated["released"] += 1
        should_buy = accepted_purchase(arm, step, row, prediction, count, paid, rag)
        assert should_buy == (receipt_entry["receipt"] is not None)
        if should_buy:
            count[step // 25] += 1
            paid.append(step)
        assert receipt_entry["action"] == LABELS[selected(prediction["code"])]
        accumulated["digit"] += selected(prediction["digit"]) == target["digit"]
        code = LABELS.index(target["label"])
        accumulated["code"] += selected(prediction["code"]) == code
        accumulated["code_brier"] += sum((p - (j == code)) ** 2 for j, p in enumerate(prediction["code"]))
    assert all(clock >= len(public) for clock in events)
    assert [raw["events"][i]["step"] for i in range(len(paid))] == paid
    for event in events.values():
        step = event["step"]
        assert event["clock"] == step + 3 and event["clock"] <= len(public) + 2
        if trainable(arm):
            assert event["update"]["accepted"]
            assert states[event["head"]]["metadata"]["episode_id"] == public[step]["task"]["task_id"]
    accumulated["released"] += len(events)
    assert accumulated["released"] == len(paid)
    accumulated["purchases"] = len(paid)
    accumulated["code_brier"] = round(accumulated["code_brier"] / len(public), 12)
    return dict(accumulated), estimate


def measure_held(raw, panels, targets):
    normal = Counter()
    for prediction, row in zip(raw["terminal"], targets, strict=True):
        if row["lane"] == "transfer":
            normal["transfer_digit"] += selected(prediction["digit"]) == row["digit"]
            normal["transfer_code"] += LABELS[selected(prediction["code"])] == row["label"]
    for prefix, panel in zip(raw["prefix"], panels, strict=True):
        hits = [sum(LABELS[selected(prediction["code"])] == row["label"]
                    for prediction, row in zip(forecasts, panel, strict=True)) for forecasts in prefix]
        first = next((i for i, size in enumerate(hits) if size >= 18), 6)
        normal["censored_feedback_sum"] += first
        normal["attained"] += first != 6
        normal["terminal_attained"] += hits[-1] >= 18
    return dict(normal)


def audit(work, dataset):
    reg = read(dataset / "registration.json")
    current = read(work / "registration.json")
    official = read(work / "scores.json")
    assert official["registration"] == file_hash(work / "registration.json")
    assert current["dataset"] == file_hash(dataset / "registration.json")
    assert verify_public_uniqueness(dataset, reg) == official["fresh_geometry"] == 3228
    result = {}
    for entry in reg["cohorts"]:
        seed = str(entry["seed"])
        f = dataset / "cohorts" / seed
        public = checked(f / "public.json", entry["objects"]["public"])["stream"]
        truth = checked(f / "evaluator.json", entry["objects"]["evaluator"])["stream"]
        targets = checked(f / "audit-private.json", entry["objects"]["audit-private"])["audit"]
        panels = checked(f / "panel-private.json", entry["objects"]["panel-private"])["panels"]
        learned_families = {semantics(item["task"])[2] for item in public}
        assert all(row["family"] not in learned_families for row in targets if row["lane"] == "transfer")
        result[seed] = {}
        for arm in ARMS:
            home = work / "runs" / seed / arm
            seal = read(home / "sealed.json")
            raw = checked(home / "predictions.json", seal["predictions"])
            ledger = checked(home / "ledger.json", seal["ledger"])
            state, versions = state_chain(home, seal, arm)
            stream, unique = study_first_and_updates(home, arm, public, truth, ledger, raw, state)
            panels_result = measure_held(raw, panels, targets)
            official_arm = official["histories"][seed][arm]["scores"]
            assert (stream["digit"], stream["code"]) == (official_arm["stream"]["digit"], official_arm["stream"]["code"])
            assert stream["purchases"] == official["histories"][seed][arm]["spent"]["purchases"]
            assert panels_result["attained"] == official_arm["protocols"]["attained"]
            assert panels_result["censored_feedback_sum"] == sum(r["first"] for r in official_arm["protocols"]["details"])
            assert panels_result["transfer_digit"] == official_arm["transfer"]["digit"]
            result[seed][arm] = {**stream, **panels_result, **versions, "unique_arithmetic": unique}
    return {"score": file_hash(work / "scores.json"), "fresh_geometry": 3228, "histories": result}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("dataset", type=Path)
    args = cli.parse_args()
    print(dumps(audit(args.work, args.dataset), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
