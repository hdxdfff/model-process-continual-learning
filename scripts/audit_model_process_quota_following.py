"""Measure the next-window consequences of genuinely matched publication slots."""

from argparse import ArgumentParser
from pathlib import Path

from scripts.model_process_cycle_workload import TASKS, file_hash, put
from scripts.verify_model_process_cycle_study import read, validate_dataset


def offered(row):
    update = row["update"]
    return (row["predictions"], update["decision"]["candidate"], update["before"], update["gate"],
            update["result"]["metrics"], update["source"])


def run(study, protocol, primary, output):
    plan = read(protocol)
    assert plan["comparisons"] == ["risk-uniform", "risk-latest"]
    assert read(primary)["registration"] == file_hash(study / "registration.json")
    registration = read(study / "registration.json")
    method = read(study / "method.json")
    assert file_hash(study / "method.json") == registration["method"]
    comparisons = {key: {} for key in plan["comparisons"]}
    for item in registration["cohorts"]:
        seed = str(item["seed"])
        _, due, _, _ = validate_dataset(study / "cohorts" / seed, item)
        lanes = {}
        for arm in method["arms"]:
            folder = study / "runs" / seed / arm
            lanes[arm] = [read(folder / f"cycle-{clock:03d}.json") for clock in range(1, method["cycles"]+1)]
        starts = [0]+method["windows"][:-1]
        for other in ("uniform", "latest"):
            matches = []
            risk, control = lanes["risk"], lanes[other]
            for start, end, stop in zip(starts, method["windows"], method["windows"][1:]):
                scope_a = [offered(row) for row in risk[start:end]]
                scope_b = [offered(row) for row in control[start:end]]
                if scope_a != scope_b:
                    continue
                a = risk[end-1]["update"]["slot"]
                b = control[end-1]["update"]["slot"]
                assert a["before"] == b["before"]
                assert not any("slot" in row["update"] for wave in (risk, control) for row in wave[end:stop-1])
                actual = {}
                votes = {}
                for arm, history, accepted in (("risk", risk, a), (other, control, b)):
                    cells = history[end:stop]
                    assert all(row["update"]["before"] == accepted["after"] for row in cells)
                    answers = [pred for row in cells for pred in row["predictions"]]
                    assert [r["step"] for r in answers] == list(range(end*TASKS,stop*TASKS))
                    actual[arm] = sum(row["selected"] == due[row["step"]]["label"] for row in answers)
                    votes[arm] = answers
                same = a["after"] == b["after"]
                if same:
                    assert votes["risk"] == votes[other]
                matches.append({"slot": end, "next_end": stop, "same_outcome": same, "n": (stop-end)*TASKS,
                                "risk_candidate": a["chosen_cycle"], "control_candidate": b["chosen_cycle"],
                                "answers": actual})
            assert matches and matches[0]["slot"] == method["windows"][0]
            comparisons["risk-"+other][seed] = matches
    put(output, {"study": file_hash(study / "registration.json"), "protocol": file_hash(protocol), "pairs": comparisons})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.study, args.protocol, args.primary, args.output)
