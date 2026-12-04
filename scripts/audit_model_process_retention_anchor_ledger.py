"""Independently match sealed online retention records to input and SQLite receipts."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from hashlib import sha256
from json import loads
from math import isclose
from pathlib import Path
from sqlite3 import Row, connect

from model_process.store import canonical


def verify_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return loads(path.read_bytes())


def unpack_row(row, keys):
    data = dict(row)
    for key in keys:
        data[key] = loads(data[key])
    return data


def ledger_state(folder, method, entry, arm, tasks, truths):
    metadata = folder / "state" / "metadata.sqlite"
    wal = metadata.with_name(metadata.name+"-wal")
    assert not wal.exists() or wal.stat().st_size == 0
    uri = metadata.resolve().as_uri() + "?mode=ro&immutable=1"
    exported = read(folder / "ledger.json")
    boundaries = method["boundaries"]
    final = read(folder / f"session-{boundaries[-1]:03d}.json")
    earlier = read(folder / f"session-{boundaries[0]:03d}.json")
    assert earlier["pid"] != final["pid"] and earlier["witness"] == final["resumed_witness"]
    with closing(connect(uri, uri=True)) as db:
        db.row_factory = Row
        process, = [dict(p) for p in db.execute("SELECT id, head, status FROM processes")]
        assert process == {"id": f"mp-{entry['seed']}-{arm}", "head": final["head"], "status": "HIBERNATED"}
        cursor, clock, body = db.execute("SELECT cursor, clock, body FROM stream_manifest").fetchone()
        identity = loads(body)
        assert cursor == len(tasks) == len(truths) and clock == cursor+identity["delay"]
        assert identity["task_ids"] == [row["task_id"] for row in tasks]
        assert identity["budgets"] == method["paired_budget"]
        attempts = [unpack_row(row, ("reserved", "actual", "outcome"))
                    for row in db.execute("SELECT * FROM stream_attempts ORDER BY id")]
        assert attempts[:-1] == exported["attempts"]
        assert all(a["status"] == "done" and a["reserved"] == a["actual"] for a in attempts)
        counts = Counter(a["kind"] for a in attempts)
        assert counts == Counter(predict=cursor, verify=cursor, learn=method["cycles"], probe=3)
        trailing = attempts[-1]
        assert trailing["kind"] == "probe" and trailing["outcome"] == {"resume_witness":final["witness"]}
        total = Counter()
        for operation in attempts:
            total.update(operation["actual"])
        assert {key: total[key] for key in identity["budgets"]} == final["measured"] == final["charged"]
        submissions = []
        for row in db.execute("""SELECT s.*,a.head FROM stream_submissions s
                                 JOIN stream_attempts a ON a.id=s.attempt ORDER BY step"""):
            item = unpack_row(row, ("receipt",))
            item["task_id"] = identity["task_ids"][item["step"]]
            submissions.append(item)
        assert submissions == exported["submissions"]
        for index, (event, truth) in enumerate(zip(submissions, truths, strict=True)):
            assert event["step"] == index and event["task_id"] == truth["task_id"]
            assert event["release_clock"] == index + 1 + identity["delay"]
            assert event["receipt"] == {"correct": event["action"] == truth["label"], "verified_target": truth["label"]}
        published = dict(db.execute("SELECT episode_id, learned_commit FROM experiences"))
    assert len(published) == method["cycles"]
    pairs = []
    committed = {}
    for cycle, attempt in enumerate((a for a in attempts if a["kind"] == "learn")):
        note = read(folder / f"cycle-{cycle+1:03d}.json")
        point = attempt["step"]
        assert note["cycle"] == cycle+1 and point == 5*cycle+1
        receipt = submissions[point]
        assert receipt["release_clock"] <= 5*(cycle+1)
        event = note["update"]
        assert note["head"] == attempt["outcome"]["learned_commit"] == published[event["task"]]
        assert point == event["source"] and event["task"] == receipt["task_id"]
        assert event["used"] == attempt["actual"] and event["used"]["backward_sequences"] == 2
        metric = event["metrics"]
        assert metric["examples"] == 2 and metric["steps"] == 1 and metric["gradient"] > 0
        assert metric["anchor_weight"] == method["weights"][arm]
        assert isclose(metric["loss"], metric["task_loss"] + metric["anchor_weight"]*metric["anchor_loss"],
                       rel_tol=2.e-6, abs_tol=1.e-7)
        assert metric["anchor_tokens"] + metric["task_tokens"] == attempt["actual"]["train_tokens"]
        for record in note["predictions"]:
            first = submissions[record["step"]]
            assert record["selected"] == first["action"] and record["task"] == first["task_id"]
            assert record["sources"] == []
        committed[event["task"]] = note["head"]
        pairs.append({"task": event["task"], "actual": attempt["actual"]})
    assert committed == published
    return {
        "attempts": len(attempts), "counts": dict(counts), "used": final["measured"],
        "distinct_execution_pids": 2, "ledger_sha256": verify_hash(metadata),
        "terminal_state": process["head"],
    }, pairs


def audit(study):
    method, registration = (read(study / name) for name in ("method.json", "registration.json"))
    assert registration["method"] == verify_hash(study/"method.json")
    notes = {}
    for entry in registration["cohorts"]:
        data = study / "cohorts" / str(entry["seed"])
        for name in ("public", "evaluator"):
            assert verify_hash(data / f"{name}.json") == entry["objects"][name]
        tasks, truths = (read(data / f"{name}.json")["stream"] for name in ("public", "evaluator"))
        outcomes, source = {}, {}
        for arm in method["arms"]:
            folder = study / "runs" / str(entry["seed"]) / arm
            outcomes[arm], source[arm] = ledger_state(folder, method, entry, arm, tasks, truths)
        first, second = method["arms"]
        assert source[first] == source[second]
        assert outcomes[first]["used"] == outcomes[second]["used"]
        notes[str(entry["seed"])] = outcomes
    totals = Counter()
    for arms in notes.values():
        for arm in arms.values():
            totals.update(arm["counts"])
    return {"registration":verify_hash(study/"registration.json"), "operations":sum(totals.values()),
            "operations_by_kind":dict(totals), "histories":notes, "matched":True}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.study)
    with args.output.open("xb") as out:
        out.write(canonical(result)+b"\n")
    print(result["operations"], result["operations_by_kind"], flush=True)


if __name__ == "__main__":
    main()
