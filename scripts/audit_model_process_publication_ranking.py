"""Compare prospective rankings on the same fully evaluated candidate menus."""

from argparse import ArgumentParser
from itertools import combinations
from math import fsum, isclose
from pathlib import Path

from scripts.analyze_model_process_cycle_study import paired
from scripts.calibrate_model_process_gate import log_loss
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_publication_quota import ARMS
from scripts.verify_model_process_cycle_study import read, validate_dataset


PREDICTORS = ("calibrated", "visible_max")
TIE = 1e-12


def order_metrics(points, predictor):
    truth_ties = predictor_ties = correct = reversed_pairs = 0
    for a, b in combinations(points, 2):
        truth_order = a["true_worst_nll"] - b["true_worst_nll"]
        forecast_order = a[predictor] - b[predictor]
        if abs(truth_order) <= TIE:
            truth_ties += 1
        elif abs(forecast_order) <= TIE:
            predictor_ties += 1
        elif (truth_order < 0) == (forecast_order < 0):
            correct += 1
        else:
            reversed_pairs += 1
    return {"correct": correct, "reversed": reversed_pairs, "truth_ties": truth_ties,
            "predictor_ties": predictor_ties}


def concordance(counts):
    chosen = counts["correct"] + counts["reversed"] + counts["predictor_ties"]
    return (counts["correct"] + .5*counts["predictor_ties"])/chosen if chosen else None


def observations(folder, menu, probes, labels):
    artifact = read(folder / "audit-capture.json")
    choices = []
    reference = None
    grouping = [[i for i, task in enumerate(probes) if task["protocol"] == protocol]
                for protocol in sorted({row["protocol"] for row in probes})]
    for cycle, update in menu:
        artifact_entry = artifact["candidates"][str(cycle)]
        assert artifact_entry["objects"] == update["candidates_for_audit"]
        before, after = artifact_entry["predictions"]
        if reference is None:
            reference = before
        assert reference == before, "the full menu must start from the same actual predictions"
        spread = [log_loss(b, y)-log_loss(a, y) for a, b, y in zip(before, after, labels, strict=True)]
        mean = fsum(spread)/len(spread)
        by_protocol = [fsum(spread[i] for i in indices)/len(indices) for indices in grouping]
        choices.append({
            "cycle": cycle,
            "calibrated": update["decision"]["risk"],
            "visible_max": max(update["decision"]["features"][:2]),
            "true_worst_nll": round(max(mean, *by_protocol), 12),
            "true_mean_nll": round(mean, 12),
            "held_protocol_deltas": [round(x, 12) for x in by_protocol],
        })
    return choices


def menu_summary(points):
    mean = fsum(x["true_worst_nll"] for x in points)/len(points)
    best = min(x["true_worst_nll"] for x in points)
    output = {"uniform_expected_risk": round(mean, 12), "ideal": best, "predictors": {}}
    for rule in PREDICTORS:
        top = min(points, key=lambda x: (x[rule], x["cycle"]))
        counts = order_metrics(points, rule)
        output["predictors"][rule] = {
            **counts, "choice": top["cycle"], "top_held": top["true_worst_nll"],
            "vs_uniform": round(top["true_worst_nll"]-mean, 12),
            "top_true_tie": isclose(top["true_worst_nll"], best, rel_tol=0, abs_tol=TIE),
        }
    return output


def run(study, prereg, primary, output):
    protocol = read(prereg)
    assert protocol["freeze"] == "before formal seeds" and protocol["tie_rule"].startswith("truth pairs tied at 1e-12")
    registration = read(study / "registration.json")
    method = read(study / "method.json")
    primary_score = read(primary)
    assert primary_score["registration"] == file_hash(study / "registration.json")
    assert registration["method"] == file_hash(study / "method.json")
    summaries = {}
    for entry in registration["cohorts"]:
        seed = str(entry["seed"])
        _, _, probes, targets = validate_dataset(study / "cohorts" / seed, entry)
        labels = [x["label"] for x in targets]
        menus = {}
        start = 1
        for stop in method["windows"]:
            numbers = list(range(start, stop + 1))
            start = stop + 1
            if not all(i in method["candidate_marks"] for i in numbers):
                continue
            for arm in ARMS:
                folder = study / "runs" / seed / arm
                updates = [(i, read(folder / f"cycle-{i:03d}.json")["update"]) for i in numbers]
                digest = tuple(tuple(sorted(v["decision"]["candidate"].items())) for _, v in updates)
                key = (stop, digest)
                initial = updates[0][1]["before"]
                assert all(row["before"] == initial for _, row in updates)
                points = observations(folder, updates, probes, labels)
                if key not in menus:
                    menus[key] = {"slot": stop, "parent": initial, "choices": points,
                                  "arms": [], **menu_summary(points)}
                entry_menu = menus[key]
                assert entry_menu["parent"] == initial and entry_menu["choices"] == points
                entry_menu["arms"].append(arm)
        stats = {}
        for rule in PREDICTORS:
            keys = ("correct", "reversed", "truth_ties", "predictor_ties")
            combined = {k: sum(m["predictors"][rule][k] for m in menus.values()) for k in keys}
            agreement = concordance(combined)
            assert agreement is not None
            stats[rule] = {**combined, "agreement": round(agreement, 12),
                           "vs_uniform": round(fsum(m["predictors"][rule]["vs_uniform"] for m in menus.values())/len(menus), 12)}
        summaries[seed] = {"menus": list(menus.values()), "stats": stats}
    population = [row["stats"] for row in summaries.values()]
    aggregate = {rule: {quantity: round(fsum(r[rule][quantity] for r in population)/len(population), 12)
                        for quantity in ("agreement", "vs_uniform")} for rule in PREDICTORS}
    calibrated = [r["calibrated"]["agreement"] for r in population]
    controls = [r["visible_max"]["agreement"] for r in population]
    put(output, {"study": file_hash(study / "registration.json"), "plan": file_hash(prereg),
                 "unique_menus": sum(len(n["menus"]) for n in summaries.values()),
                 "agreement_difference_pp": paired(calibrated, controls, 1),
                 "aggregate": aggregate, "histories": summaries})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.study, args.prereg, args.primary, args.output)
