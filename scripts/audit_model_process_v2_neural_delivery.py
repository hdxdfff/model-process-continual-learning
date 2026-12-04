"""Explain differences between two sealed filing policies on the same model drafts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from json import dumps, loads
from pathlib import Path

from scripts.autonomy_dual_project_world import make_world


def read(path):
    return loads(path.read_bytes())


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def activities(trace):
    return [row["operation"]["operation"] for row in trace]


def first_difference(left, right, left_trace, right_trace):
    for index, (one, two) in enumerate(zip(left, right, strict=True)):
        if one != two:
            assert left_trace[index]["view"] == right_trace[index]["view"]
            assert left_trace[index]["quality"] != right_trace[index]["quality"]
            return {"clock": index, "own": one, "public": two}
    return None


def partition_checks(operations, wrong, accepted):
    kinds = Counter()
    for operation in operations:
        if operation["kind"] != "check":
            continue
        job = operation["id"]
        verdict = "wrong" if job in wrong else "correct"
        status = "accepted" if job in accepted else "unaccepted"
        kinds[verdict + "/" + status] += 1
    return dict(kinds)


def submission_rejections(trace, end, wrong, required):
    active = {}
    rejected = {}
    for row in trace:
        step = row["operation"]
        operation = step["operation"]
        job = operation.get("id")
        if operation["kind"] == "draft":
            check = end["checks"].get(job)
            fixed = check is not None and check["visible"] <= step["clock"]
            active[job] = (operation["rule"] != required[job], job in wrong and not fixed)
        receipt = step["receiver"]
        if receipt is None or receipt["duplicate"]:
            continue
        assert (receipt["id"], receipt["clock"]) == (job, step["clock"])
        rule_wrong, finding_wrong = active[job]
        assert receipt["accepted"] == (not rule_wrong and not finding_wrong)
        if not receipt["accepted"]:
            variant = "rule-and-finding" if rule_wrong and finding_wrong else ("rule" if rule_wrong else "finding")
            rejected.setdefault(job, set()).add(variant)
    return {job: "+".join(sorted(variants)) for job, variants in rejected.items()}


def group_counter(parts, field):
    output = Counter()
    for part in parts:
        output.update(part[field])
    return dict(output)


def diagnose(root):
    delivery = root / "delivery"
    verified = read(delivery / "verification.json")
    assert verified["verified"] and verified["registration"] == fingerprint(root / "registration.json")
    public = read(root / "public.json")
    expected = read(root / "evaluator.json")["expected"]
    actors = {}
    capture_seal = read(root / "capture-seal.json")
    parts = []
    for history in verified["histories"]:
        calendar = make_world(history["seed"], periods=16, calendar=history["style"])
        available = {job["id"]: job["due"] for job in calendar["jobs"]}
        required = {job["id"]: job["required"] for job in calendar["jobs"]}
        questions = [(i, row) for i, row in enumerate(public) if row["history"] == history["history"]]
        assert set(available) == {row["job"] for _, row in questions}
        for actor in history["actors"]:
            seed = actor["seed"]
            if seed not in actors:
                forecasts = root / "capture" / str(seed) / "trained" / "outputs.json"
                assert capture_seal[forecasts.relative_to(root).as_posix()] == fingerprint(forecasts)
                actors[seed] = read(forecasts)["first"]
            predictions = actors[seed]
            wrong = {row["job"] for i, row in questions
                     if str(max(range(len(predictions[i])), key=predictions[i].__getitem__)) != expected[row["id"]]}
            assert len(wrong) == len(available) - actor["first"]["trained"]
            home = delivery / (history["history"] + f"-{seed}")
            left = home.with_name(home.name + "-trained-own")
            right = home.with_name(home.name + "-trained-public")
            lt, rt = [read(folder / "events.json") for folder in (left, right)]
            le, re = [read(folder / "end.json") for folder in (left, right)]
            la, ra = activities(lt), activities(rt)
            lo, ro = set(le["accepted"]), set(re["accepted"])
            assert len(lo) == actor["delivery"]["trained-own"]["accepted"]
            assert len(ro) == actor["delivery"]["trained-public"]["accepted"]
            diff = first_difference(la, ra, lt, rt)
            left_rejected = submission_rejections(lt, le, wrong, required)
            right_rejected = submission_rejections(rt, re, wrong, required)
            parts.append({
                "history": history["history"], "style": history["style"], "actor": seed,
                "clock_changes": sum(a != b for a, b in zip(la, ra, strict=True)),
                "first_change": diff,
                "own_checks": partition_checks(la, wrong, lo),
                "public_checks": partition_checks(ra, wrong, ro),
                "only_own": {job: {"miss": right_rejected.get(job, "no-submit"), "due": available[job],
                                    "initial_correct": job not in wrong} for job in sorted(lo - ro)},
                "only_public": {job: {"miss": left_rejected.get(job, "no-submit"), "due": available[job],
                                      "initial_correct": job not in wrong} for job in sorted(ro - lo)},
            })
    assert len(parts) == 24
    aggregate = {}
    for group in ("all", "regular", "contended"):
        rows = [row for row in parts if group == "all" or row["style"] == group]
        changed = [r for r in rows if r["first_change"]]
        first_kinds = Counter((r["first_change"]["own"]["kind"] + "/" + r["first_change"]["public"]["kind"])
                              for r in changed)
        aggregate[group] = {"pairs": len(rows), "changed_pairs": len(changed),
                            "clock_changes": sum(r["clock_changes"] for r in rows),
                            "first_kinds": dict(first_kinds)}
        for policy in ("own", "public"):
            events = [match for r in rows for match in r["only_" + policy].values()]
            aggregate[group][policy] = {"checks": group_counter(rows, policy + "_checks"),
                                        "unique_accepted": len(events),
                                        "unique_after_96": sum(e["due"] >= 96 for e in events),
                                        "other_path": dict(Counter(e["miss"] for e in events)),
                                        "initial_correct": sum(e["initial_correct"] for e in events)}
    return {"verification": fingerprint(delivery / "verification.json"), "aggregate": aggregate, "pairs": parts}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = diagnose(args.root)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(dumps(evidence["aggregate"], sort_keys=True))
