#!/usr/bin/env python3
"""Materialize a versioned MPBench task stream with separate agent/evaluator views."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpbench.generator import CareerConfig, generate_career, stream_hash


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "mini-career.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "pilot-001")
    args = parser.parse_args()

    source = json.loads(args.config.read_text(encoding="utf-8"))
    config = CareerConfig(
        seed=source["seed"],
        projects=source["projects"],
        tasks_per_project=source["tasks_per_project"],
    )
    career = generate_career(config)
    args.output.mkdir(parents=True, exist_ok=False)
    public = [task.public_record() for task in career]
    evaluator = [asdict(task) for task in career]
    write_jsonl(args.output / "tasks.public.jsonl", public)
    write_jsonl(args.output / "tasks.evaluator.jsonl", evaluator)
    manifest = {
        "benchmark": "MPBench v0",
        "career_id": args.output.name,
        "config": source,
        "task_count": len(career),
        "public_stream_sha256": stream_hash(career),
        "evaluator_stream_sha256": stream_hash(career, include_labels=True),
        "holdout_project": source["held_out_project"],
        "sealed": True,
        "note": "Do not alter task files after baseline manifests are created.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
