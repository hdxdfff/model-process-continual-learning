"""Verify original Qwen witness linkage, private bytes, and single-worker lifecycle."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from hashlib import file_digest, sha256
from json import dumps, loads
from pathlib import Path
from sqlite3 import connect


def read(path):
    return loads(path.read_bytes())


def checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def verify(root, formal):
    report = read(root / "result.json")
    imported = read(root / "import-map.json")
    expected_hash = checksum(formal / "registration.json")
    assert report["formal_registration"] == expected_hash
    registered = read(formal / "registration.json")
    rounds = read(formal / "method.json")["plan"]["cycles"]
    store = root / "controller-only" / "store"
    order = []
    for entry in registered["cohorts"]:
        seed = entry["seed"]
        for arm in ("online-ce", "date-contrast"):
            original = formal / "runs" / str(seed) / arm
            last = read(original / f"session-{rounds}.json")
            prior = original / "state" / "objects" / last["head"]
            assert checksum(prior) == last["head"]
            manifest = read(prior)
            actor = manifest["process_id"]
            order.append(actor)
            saved = imported[actor]
            assert saved["state"] == manifest["objects"] == last["snapshot"]
            assert saved["source_commit"] == last["head"] and (saved["seed"], saved["arm"]) == (seed, arm)
            witness = read(original / "ledger.json")["submissions"][0]["observation"]
            assert saved["prompt_sha256"] == sha256(witness.encode()).hexdigest()
            assert saved["original_prediction"] == last["witness"]
            for identifier in saved["state"].values():
                assert checksum(store / "objects" / identifier) == identifier
    sequence = order + order + [order[-1]]
    workers, probes = report["workers"], report["probes"]
    assert report["individual_actors"] == len(order) == 6
    assert report["exact_replays"] == len(probes) == len(workers) == len(sequence) == 13
    assert len({item["pid"] for item in workers}) == len(workers)
    for actor, probe, worker in zip(sequence, probes, workers, strict=True):
        assert actor == probe["actor"] == worker["actor"] and probe["pid"] == worker["pid"]
        saved = imported[actor]
        assert probe["snapshot"] == saved["state"] and probe["forecast"] == saved["original_prediction"]
        assert probe["prompt"] == saved["prompt_sha256"] and probe["original"] == saved["source_commit"]
        assert probe["probe_ns"] > 0 and worker["time_ns"] > 0 and worker["allocated_cuda"] > 0
        source = store / "objects" / probe["head"]
        assert checksum(source) == probe["head"]
        assert read(source)["objects"] == probe["snapshot"]
        log = root / worker["log"]
        assert checksum(log) == worker["log_sha256"] and worker["reaped"] and worker["kernel_denied"] == 3
        assert log.read_bytes().count(b"Kernel denied evaluator read") == 3
    fault = report["fault"]
    assert fault["old_session_fenced"] and fault["head_preserved"]
    assert workers[-2]["pid"] == fault["pid"] and workers[-1]["pid"] == fault["replacement"]
    assert probes[-2]["head"] == probes[-1]["head"]
    uri = (store / "metadata.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(connect(uri, uri=True)) as db:
        indexes = db.execute("SELECT id,head,status,generation FROM processes ORDER BY id").fetchall()
        assert len(indexes) == len(order)
    starts = Counter(sequence)
    for actor, head, status, generation in indexes:
        assert status == "HIBERNATED"
        terminal = store / "objects" / head
        assert checksum(terminal) == head
        assert read(terminal)["objects"] == imported[actor]["state"]
        assert generation == 2 + 2 * starts[actor] - int(actor == order[-1])
    return {"formal_registration": expected_hash, "private_processes": len(order), "exact_replays": len(probes),
            "expected_denials": sum(w["kernel_denied"] for w in workers),
            "peak_observed_at_worker_load_cuda_bytes": max(w["allocated_cuda"] for w in workers),
            "forced_exit_preserves_commit": True, "reaped_workers": len(workers)}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("root", "formal", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    result = verify(a.root, a.formal)
    with a.output.open("x", encoding="utf-8", newline="\n") as file:
        file.write(dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(result, flush=True)
