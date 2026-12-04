"""Score the previously frozen novelty subsets without changing the primary analysis."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from scripts.audit_model_process_paid_binding_effects import diff
from scripts.model_process_cycle_workload import file_hash, put
from scripts.replay_model_process_paid_evidence import read, tally


def predictions(home):
    for name, digest in read(home / "training-seal.json").items():
        assert file_hash(home / name) == digest
    tests = read(home / "sealed-predictions.json")
    assert tests["train_seal"] == file_hash(home / "training-seal.json")
    stream = [item["answer"] for item in read(home / "trace.json")["first"]]
    return {"stream": stream, "held": tests["terminal"]}


def score(root, mask_hash):
    registration, method, verification = (
        read(root / name) for name in ("registration.json", "method.json", "verification.json")
    )
    mask_path = root / "novelty-before-score.json"
    assert file_hash(mask_path) == mask_hash
    mask = read(mask_path)
    assert verification["verified"] and verification["registration"] == mask["registration"]
    assert file_hash(root / "registration.json") == mask["registration"]
    assert file_hash(root / "method.json") == registration["method"]
    local = method["factorial"]["local/local"]
    reference = method["strongest_control"]["policy"]
    assert reference == "frozen"
    observations = []
    full_mask_counts = Counter()
    for entry, tags, proof in zip(registration["cohorts"], mask["histories"], verification["histories"], strict=True):
        seed = entry["seed"]
        assert seed == tags["seed"] == proof["seed"]
        home = root / "runs" / str(seed)
        data = root / "cohorts" / str(seed)
        answers, controls = (
            predictions(home / mode) for mode in (local, reference)
        )
        matched = defaultdict(lambda: {local: Counter(), reference: Counter()})
        for group, name, key in (("stream", "evaluator", "stream"), ("held", "audit-private", "audit")):
            path = data / (name + ".json")
            assert file_hash(path) == entry["objects"][name]
            truth = read(path)[key]
            novel = set(tags["novel_tasks"][group])
            assert len(novel) == len(tags["novel_tasks"][group])
            assert novel <= {target["task_id"] for target in truth}
            full_mask_counts[group] += len(novel)
            for target, answer, control in zip(truth, answers[group], controls[group], strict=True):
                if group == "held" and target["lane"] != "transfer":
                    continue
                partition = "new-geometry" if target["task_id"] in novel else "shared-earlier-geometry"
                totals = matched[group + "/" + partition]
                tally(totals[local], answer, target)
                tally(totals[reference], control["rag"], target)
            scope = "stream/all" if group == "stream" else "held/transfer"
            for mode, key in ((local, scope), (reference, "rag-" + scope)):
                total = sum((row[mode] for label, row in matched.items() if label.startswith(group + "/")), Counter())
                expected = proof["arms"][mode]["scores"][key]
                assert all(total[field] == expected[field] for field in ("n", "code", "digit"))
        observations.append({"seed": seed, "scores": dict(matched)})
    for group in ("stream", "held"):
        assert full_mask_counts[group] == mask["count"][group] - mask["earlier_geometry_overlap"][group]
    rng = Random(method["bootstrap_seed"])
    n = len(observations)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(method["bootstrap_draws"])]
    comparisons = {}
    for group in observations[0]["scores"]:
        arms = {mode: [row["scores"][group][mode] for row in observations] for mode in (local, reference)}
        totals = {mode: sum(arms[mode], Counter()) for mode in arms}
        rate = {
            metric: diff([bucket[metric] / bucket["n"] for bucket in arms[local]],
                         [bucket[metric] / bucket["n"] for bucket in arms[reference]], draws)
            for metric in ("code", "digit")
        }
        comparisons[group] = {"totals": totals, "paired": rate}
    return {"registration": mask["registration"], "mask_sha256": mask_hash, "primary": False,
            "comparisons": comparisons, "histories": observations}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--mask-sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    put(args.output, score(args.root, args.mask_sha256))
