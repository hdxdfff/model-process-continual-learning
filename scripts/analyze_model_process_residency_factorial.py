"""Summarize the fixed 2-by-2 prospective single-slot engineering study."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
from json import dumps, loads
from pathlib import Path
from random import Random
from statistics import fmean


def read(path):
    return loads(path.read_bytes())


def paired(values):
    mean = fmean(values)
    rng = Random(718271)
    samples = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(12000))
    extreme = sum(
        abs(fmean(value * sign for value, sign in zip(values, signs, strict=True))) >= abs(mean) - 1.e-12
        for signs in product((-1, 1), repeat=len(values))
    )
    return {
        "mean": round(mean, 8), "interval": [round(samples[299], 8), round(samples[11699], 8)],
        "sign_flip_p": round(extreme / (2 ** len(values)), 8),
        "by_seed": [round(value, 8) for value in values],
    }


def summarize(root, source):
    reg = read(root / "registration.json")
    score = read(source)
    assert score["registration_sha256"] == sha256((root / "registration.json").read_bytes()).hexdigest()
    policies = reg["plan"]["policies"]
    assert policies == ["resident", "break-even", "plan-resident", "plan-break-even"]
    assert len(reg["seeds"]) == 6
    arms = {key: Counter() for key in policies}
    effects = {name: [] for name in (
        "planning_warm_delivery_pp", "planning_sleep_delivery_pp", "sleep_with_plan_delivery_pp",
        "joint_vs_edf_delivery_pp", "joint_vs_edf_resident_quanta", "sleep_with_plan_resident_quanta",
    )}
    maximum_queue = 0
    for seed, value in score["scores"].items():
        base, sleep, plan, joint = [value[key] for key in policies]
        for arm, data in value.items():
            arms[arm].update({k:v for k,v in data.items() if not k.endswith("_ns")})
            arms[arm]["wall_trajectory_ns"] += data["total_loop_wall_ns"]
        assert all(row["total"] == base["total"] for row in (sleep, plan, joint))
        for name, a, b in (
            ("planning_warm_delivery_pp", plan, base), ("planning_sleep_delivery_pp", joint, sleep),
            ("sleep_with_plan_delivery_pp", joint, plan), ("joint_vs_edf_delivery_pp", joint, base),
        ):
            effects[name].append(100 * (a["deadlines"] - b["deadlines"]) / a["total"])
        effects["joint_vs_edf_resident_quanta"].append(joint["resident_quanta"] - base["resident_quanta"])
        effects["sleep_with_plan_resident_quanta"].append(joint["resident_quanta"] - plan["resident_quanta"])
        tape = read(root / f"work-{seed}.json")
        for arm in policies:
            history = read(root / f"{seed}-{arm}" / "timeline.json")["timeline"]
            done = set()
            for line in history:
                t = line["clock"]
                visible = sum(row["ready"] <= t <= row["due"] and row["id"] not in done for row in tape)
                maximum_queue = max(maximum_queue, visible)
                if line["action"] in ("infer", "learn"):
                    done.add(line["info"]["job"])
    return {"registration": score["registration_sha256"], "by_arm": arms,
            "paired": {name: paired(values) for name,values in effects.items()}, "max_released_queue": maximum_queue}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("score", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = summarize(args.root, args.score)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(dumps(result, sort_keys=True), flush=True)
