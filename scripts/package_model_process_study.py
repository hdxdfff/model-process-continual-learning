#!/usr/bin/env python3
"""Package the approved study results, source and assets with streaming digests."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def digest(stream):
    result = sha256()
    while chunk := stream.read(1024 * 1024):
        result.update(chunk)
    return result.hexdigest()


def collect(artifacts, publication):
    files = {}
    tasks = {
        "continual-learning-h4": ("paired-synthetic-v1", "paired-qwen-v1", "toy-endurance-1000-v1", "receiver-boundary-v1"),
        "continual-learning-factorial": ("development-v1", "neural-development-v1", "public-decomposition-v1"),
        "continual-learning-pressure": ("500-development-v1", "2000-extension-v1"),
        "continual-learning-weight-memory": ("independent-v2",),
        "continual-learning-revisit": ("development-v1", "qwen-baselines-v1", "qwen-lora-baselines-v1"),
        "continual-learning-h2": ("matched-development-v1",),
        "continual-learning-h3": ("controlled-development-v1",),
        "continual-learning-tools": ("development-v1",),
        "continual-learning-documents": ("document-fixtures-v2", "document-renders-v2"),
        "continual-learning-targeted-table": ("development-v1", "confirmation-v1"),
        "continual-learning-cross-domain": ("readout-v1",),
    }
    targeted = "continual-learning-targeted-table"
    for stage in ("conditional-h2-v1", "schedule-development-v1"):
        if (artifacts / targeted / stage).is_dir():
            tasks[targeted] += (stage,)
    for domain, runs in tasks.items():
        source = artifacts / domain
        for run in runs:
            selected = source / run
            if not selected.is_dir():
                raise FileNotFoundError(selected)
            for file in selected.rglob("*"):
                path = file.relative_to(source)
                if not file.is_file() or "store" in path.parts:
                    continue
                if file.name.endswith((".sqlite-shm", ".sqlite-wal")):
                    continue
                files[f"experiments/{domain}/{path.as_posix()}"] = file
        for file in source.iterdir():
            if file.is_file() and file.suffix in (".json", ".jsonl", ".log") and not file.name.startswith("."):
                files[f"experiments/{domain}/{file.name}"] = file

    previous = artifacts / "continual-learning-mechanisms" / "independent-v1"
    prefix = "weight-memory-source"
    files[f"{prefix}/snapshots/manifest.json"] = previous / "snapshots/manifest.json"
    for path in (previous / "history-cohort/public").glob("*.json"):
        files[f"{prefix}/{path.relative_to(previous).as_posix()}"] = path
    for path in (previous / "training").glob("*/canonical-value/report.json"):
        files[f"{prefix}/{path.relative_to(previous).as_posix()}"] = path
    for path in (previous / "snapshots").glob("*/*/*"):
        if path.parent.name in {"initial", "canonical-value"} and path.is_file():
            files[f"{prefix}/{path.relative_to(previous).as_posix()}"] = path
    for file in publication.rglob("*"):
        if file.is_file() and not file.name.endswith(":Zone.Identifier"):
            files[f"publication/{file.relative_to(publication).as_posix()}"] = file
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("artifacts", "publication", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    files = collect(args.artifacts, args.publication)
    required = {
        "publication/model-process-study.pdf", "publication/model-process-study.md",
        "publication/references.bib", "publication/model-process-study.bundle",
        "publication/REPRODUCE.md", "publication/acceptance.md", "publication/research-plan.docx",
        "publication/historical/h1-independent-audit-evidence.zip",
        "publication/historical/h1-mechanism-audit-evidence.zip",
        "experiments/continual-learning-targeted-table/development-v1-score.json",
        "experiments/continual-learning-targeted-table/confirmation-v1/result.json",
        "experiments/continual-learning-cross-domain/readout-v1/score.json",
        "experiments/continual-learning-weight-memory/independent-v2/result.json",
    }
    if not required <= files.keys():
        raise ValueError("the required final study artifacts are incomplete")
    table = "experiments/continual-learning-targeted-table/"
    h1 = json.loads(files[table + "confirmation-v1/result.json"].read_bytes())
    for seed in h1["rows"]:
        if table + f"confirmation-v1/training/{seed}/archived-training-ledger.sqlite" not in files:
            raise ValueError(f"missing archived training ledger for {seed}")
    if h1["h2_entry"]:
        for stage in ("conditional-h2-v1", "schedule-development-v1"):
            if table + stage + "/result.json" not in files:
                raise ValueError(f"qualified H1 requires the completed follow-up {stage}")
    hashes = {}
    with ZipFile(args.output, "x", ZIP_DEFLATED, compresslevel=5) as archive:
        for member, path in sorted(files.items()):
            with path.open("rb") as source:
                hashes[member] = digest(source)
            archive.write(path, member)
        checks = "".join(f"{value}  {member}\n" for member, value in hashes.items())
        archive.writestr("SHA256SUMS", checks.encode())
    with ZipFile(args.output) as archive:
        if set(archive.namelist()) != set(files) | {"SHA256SUMS"}:
            raise ValueError("unexpected study archive membership")
        for name, expected in hashes.items():
            with archive.open(name) as stored:
                if digest(stored) != expected:
                    raise ValueError(f"archive member was corrupted: {name}")
    print(json.dumps({"archive": args.output.name, "verified_members": len(hashes), "bytes": args.output.stat().st_size}))


if __name__ == "__main__":
    main()
