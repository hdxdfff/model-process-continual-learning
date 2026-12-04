"""Summarize all eight prespecified comparisons without selecting favorable histories."""

from argparse import ArgumentParser
from itertools import product
from json import dumps, loads
from pathlib import Path
from statistics import mean


def summary(rows):
    scores = [item["scores"] for item in rows]
    result = {}
    for lane in ("stream", "transfer", "retention", "old_before", "old_after"):
        result[lane] = {measure: sum(data[lane][measure] for data in scores)
                        for measure in ("code", "digit", "n")}
    result["protocols"] = {
        "attained": sum(data["protocols"]["attained"] for data in scores),
        "terminal": sum(data["protocols"]["terminal"] for data in scores),
        "cost_sum": sum(p["first"] for data in scores for p in data["protocols"]["details"]),
        "n": sum(data["protocols"]["count"] for data in scores),
    }
    result["resources"] = {
        unit: sum(row["spent"][unit] for row in rows)
        for unit in ("purchases", "updates", "transition_rows", "first", "retrieval_reads", "retrieval_audit_reads")
    }
    return result


def ordinary_old_value(record):
    part = record["scores"]
    return (part["old_after"]["code"] / part["old_after"]["n"]
            - part["old_before"]["code"] / part["old_before"]["n"])


def paired(histories, target, prior):
    rows = list(histories.values())
    left, right = ([row[name] for row in rows] for name in (target, prior))
    deltas = [100 * (a["scores"]["stream"]["code"] / a["scores"]["stream"]["n"]
                    - b["scores"]["stream"]["code"] / b["scores"]["stream"]["n"])
              for a, b in zip(left, right, strict=True)]
    draws = sorted(mean(deltas[i] for i in draw) for draw in product(range(len(rows)), repeat=len(rows)))
    permuted = [abs(mean(delta * sign for delta, sign in zip(deltas, signs, strict=True)))
                for signs in product((-1, 1), repeat=len(rows))]
    a, b = summary(left), summary(right)
    return {
        "target": target, "baseline": prior, "first_code_pp": mean(deltas),
        "first_code_pp_history": deltas,
        "first_code_pp_interval": [draws[int((len(draws) - 1) * q)] for q in (.025, .975)],
        "signflip_two_sided": sum(i + 1e-12 >= abs(mean(deltas)) for i in permuted) / len(permuted),
        "first_censored_feedback_relative_reduction": 1 - a["protocols"]["cost_sum"] / b["protocols"]["cost_sum"],
        "spent_feedback_relative_reduction": 1 - a["resources"]["purchases"] / b["resources"]["purchases"],
        "old_code_change_pp": 100 * mean(map(ordinary_old_value, left)),
        "old_code_change_difference_pp": 100 * mean(ordinary_old_value(l) - ordinary_old_value(r)
                                                   for l, r in zip(left, right, strict=True)),
        "transfer_digit_delta": a["transfer"]["digit"] - b["transfer"]["digit"],
    }


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("scores", type=Path)
    args = cli.parse_args()
    histories = loads(args.scores.read_text())["histories"]
    arms = next(iter(histories.values()))
    pairs = (("bilinear-fixed", "independent-fixed"), ("bilinear-active", "independent-active"),
             ("bilinear-fixed", "retrieval-fixed"), ("bilinear-active", "retrieval-active"),
             ("bilinear-fixed", "local-gradient-fixed"), ("bilinear-fixed", "frozen-fixed"),
             ("bilinear-active", "bilinear-fixed"), ("bilinear-active", "retrieval-fixed"))
    result = {"totals": {name: summary([row[name] for row in histories.values()]) for name in arms},
              "paired": [paired(histories, *names) for names in pairs]}
    print(dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
