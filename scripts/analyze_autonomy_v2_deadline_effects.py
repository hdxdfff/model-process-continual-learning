"""Summarize paired on-time filings and observed amendment opportunities."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random

from scripts.autonomy_dual_project_world import Filing, make_world
from scripts.run_autonomy_dual_project_action_interventions import rules_for
from scripts.run_autonomy_v2_direct_duties import EFFECT_ARMS, STYLES, digest, read, save


RESAMPLES = 20_000
STRONG_PUBLIC = "visible-planner"


def interval(histories, differences, due):
    rng = Random(643104)
    groups = [
        [effect for history, effect in zip(histories, differences, strict=True) if history["style"] == style]
        for style in STYLES
    ]
    factor = 100 / due
    draws = sorted(factor * sum(sum(rng.choices(group, k=len(group))) for group in groups) for _ in range(RESAMPLES))
    return {"counts": differences, "pp": factor*sum(differences),
            "interval": [draws[RESAMPLES//40], draws[RESAMPLES-RESAMPLES//40-1]]}


def opportunities(root, world, directory):
    engine = Filing(world, root/"objects", read_only=True)
    steps = read(directory/"first.json") + read(directory/"last.json")
    seen = {}
    for event in steps:
        view = engine.view()
        confirmed = rules_for(view)
        decision = event["decision"]
        operation = event["step"]["operation"]
        clock = view["clock"]
        for job in view["jobs"]:
            ident = job["id"]
            rule = confirmed.get(ident)
            if not job["draft"] or rule is None or rule == job["draft"]["rule"] or clock + 1 > job["due"]:
                continue
            edit = {"kind": "draft", "id": ident, "rule": rule}
            if edit not in decision["options"]:
                continue
            entry = seen.setdefault(ident, {"job": ident, "first": clock, "due": job["due"],
                                           "first_choice_corrects": operation == edit, "revised": None})
            if operation == edit:
                entry["revised"] = clock
        assert engine.step(operation) == event["step"]
    return [row | {"accepted_on_time": ident in engine.state["accepted"]} for ident, row in seen.items()]


def audit(root, registration, score):
    plan, raw = read(registration), read(score)
    assert tuple(plan["model_arms"]) == EFFECT_ARMS
    assert raw["registration"] == digest(registration) and len(raw["histories"]) == 8
    assert len(plan["histories"]) == len(raw["histories"])
    control, candidate = EFFECT_ARMS
    estimates = {}
    for reference in (control, STRONG_PUBLIC):
        differences = [item["arms"][candidate]["accepted"] - item["arms"][reference]["accepted"]
                       for item in raw["histories"]]
        estimates[reference] = interval(raw["histories"], differences, raw["due_per_arm"])
    assert estimates[control]["counts"] == raw["effects_minus_native_count"]
    records = {arm: [] for arm in EFFECT_ARMS}
    branch = {arm: [] for arm in EFFECT_ARMS}
    for history, replay in zip(plan["histories"], raw["histories"], strict=True):
        assert all(replay[key] == value for key, value in history.items())
        world = make_world(history["seed"], periods=16, calendar=history["style"])
        for arm in EFFECT_ARMS:
            directory = root/f"{history['id']}-{arm}"
            rows = opportunities(root, world, directory)
            records[arm].extend(row | {"history": history["id"]} for row in rows)
            fork = replay["arms"][arm]["fork"]
            if fork is not None:
                branch[arm].append(fork["check_minus_submit"])
    amendments = {}
    for arm, rows in records.items():
        counts = Counter()
        for row in rows:
            counts["eligible"] += 1
            counts["corrected_at_first"] += row["first_choice_corrects"]
            counts["corrected"] += row["revised"] is not None
            counts["delivered"] += row["accepted_on_time"]
        amendments[arm] = dict(counts)
    return {"score_sha256": digest(score), "registration_sha256": digest(registration), "effects_minus": estimates,
            "amendments": amendments, "records": records, "fork_check_minus_submit": branch}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("root", "registration", "score", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    save(args.output, audit(args.root, args.registration, args.score))
