#!/usr/bin/env python3
"""Recompute the published rule-study results from the verified evidence archive."""

from argparse import ArgumentParser, Namespace
from hashlib import file_digest
from json import dumps, loads
from pathlib import Path, PurePosixPath
from subprocess import check_output
import sys
from tarfile import open as open_tar
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def recover(archive, destination, provenance):
    if digest(archive) != provenance["archive_sha256"]:
        raise ValueError("Evidence archive does not match the release checksum.")
    with open_tar(archive, "r:gz") as package:
        entries = package.getmembers()
        expected = provenance["archive_regular_files"]
        if len(entries) != expected or sum(e.size for e in entries) > 256 * 1024**2:
            raise ValueError("Unexpected archive inventory.")
        names = set()
        for entry in entries:
            rel = PurePosixPath(entry.name)
            if (not entry.isfile() or rel.is_absolute() or ".." in rel.parts
                    or len(rel.parts) < 2 or rel.parts[0] != "paid-rule-study" or entry.name in names):
                raise ValueError(f"Unexpected archive entry: {entry.name}")
            names.add(entry.name)
        package.extractall(destination, members=entries, filter="data")
    work = destination / "paid-rule-study"
    inventory = loads((work / "SHA256.json").read_bytes())
    if names - {"paid-rule-study/SHA256.json"} != {f"paid-rule-study/{name}" for name in inventory}:
        raise ValueError("Manifest does not match the archived files.")
    for name, expected in inventory.items():
        if digest(work / name) != expected:
            raise ValueError(f"Archival hash mismatch: {name}")
    return work, inventory


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    from scripts.audit_paid_rule_study import audit
    from scripts.run_model_process_rule_study import score

    record_dir = ROOT / "research/paid-rule-study"
    provenance = loads((record_dir / "provenance.json").read_bytes())
    with TemporaryDirectory(prefix="paid-rule-reproduction-") as temp:
        folder = Path(temp)
        work, expected = recover(args.archive, folder, provenance)
        for name in ("scores.json", "independent.json", "comparisons.json"):
            if digest(record_dir / name) != expected[name]:
                raise ValueError(f"GitHub summary differs from the archived file: {name}")
        registration = loads((work / "registration.json").read_bytes())
        dataset = work / "dataset"
        registry = loads((dataset / "registration.json").read_bytes())
        method = loads((dataset / "method.json").read_bytes())
        assert digest(dataset / "registration.json") == registration["dataset"]
        assert digest(dataset / "method.json") == registry["method"]
        assert digest(work / "registered-design.md") == method["study"] == registration["design"]
        assert digest(ROOT / "scripts/run_model_process_rule_study.py") == registration["source"]
        (work / "scores.json").rename(folder / "archived-scores.json")
        score(Namespace(dataset=dataset, output=work), method, registry)
        assert digest(work / "scores.json") == expected["scores.json"]
        audit_bytes = dumps(audit(work, dataset), sort_keys=True, separators=(",", ":")).encode() + b"\n"
        assert audit_bytes == (work / "independent.json").read_bytes()
        paired = check_output([sys.executable, str(ROOT / "scripts/summarize_paid_rule_study.py"),
                               str(work / "scores.json")])
        assert paired == (work / "comparisons.json").read_bytes()
        print(dumps({"verified": True, "files": len(expected), "histories": len(registry["cohorts"]),
                     "scores_sha256": expected["scores.json"],
                     "independent_sha256": expected["independent.json"],
                     "comparisons_sha256": expected["comparisons.json"]}, indent=2))


if __name__ == "__main__":
    main()
