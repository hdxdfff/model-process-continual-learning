"""Verify sealed closed-book forecasts using only the Python standard library."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
from json import loads
from math import fsum, ulp
from pathlib import Path


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read(path):
    return loads(path.read_bytes())


def score(queries, answers, labels):
    rows = defaultdict(Counter)
    for query, p, label in zip(queries, answers, labels, strict=True):
        assert query["task"]["task_id"] == label["id"] and 0 <= label["digit"] < 4
        assert len(p) == 4 and all(0 <= v <= 1 for v in p) and abs(fsum(p) - 1) < 1e-8
        found = max(enumerate(p), key=lambda item: item[1])[0]
        right = int(found == label["digit"])
        lane, domain = query["lane"], query["task"]["domain"]
        for group in ("all", lane, domain, lane + "/" + domain):
            rows[group].update(n=1, correct=right, brier=(max(p) - right) ** 2)
    return rows


def replay(root):
    record = read(root / "registration.json")
    verification = read(root / "verification.json")
    assert verification["verified"] and verification["registration"] == digest(root / "registration.json")
    for name, expected in record["files"].items():
        assert digest(root / "source" / name) == expected
    total = 0
    for registered, scored in zip(record["entries"], verification["histories"], strict=True):
        history = str(registered["seed"])
        assert scored["seed"] == registered["seed"]
        directory = root / "cohorts" / history
        query, labels = (directory / name for name in ("queries.json", "labels.json"))
        assert digest(query) == registered["queries"] and digest(labels) == registered["labels"]
        visible, truth = read(query), read(labels)
        for arm in record["arms"]:
            run = root / "runs" / history / arm
            data = read(run / "predictions.json")
            assert digest(run / "training.json") == data["training"]
            assert digest(run / "worker-3.log") == data["worker"]["log"]
            assert set(data["prediction"]) == {str(stage) for stage in record["stages"]}
            for stage, predictions in data["prediction"].items():
                actual = score(visible, predictions, truth)
                expected = scored["arms"][arm][stage]
                assert actual.keys() == expected.keys()
                for group, values in actual.items():
                    reference = expected[group]
                    assert (values["n"], values["correct"]) == (reference["n"], reference["correct"])
                    assert abs(values["brier"] - reference["brier"]) <= 8 * ulp(reference["brier"])
                total += len(predictions)
        print("TRACE SCORE MATCH", history, flush=True)
    print("NEURAL SCORES MATCH", total, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    replay(cli.parse_args().root)
