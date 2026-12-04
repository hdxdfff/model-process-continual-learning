#!/usr/bin/env python3
"""Pre-seal and materialize the ten Qwen3.5 career streams before GPU runs."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpbench.generator import CareerConfig, generate_career, stream_hash
from mpbench.microworld import materialize_micro_repositories, write_execution_manifest


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed-base", type=int, default=20260918)
    args = parser.parse_args()
    if args.count < 10:
        raise ValueError("The registered Qwen3.5 protocol requires at least ten seeds.")

    template = json.loads((ROOT / "configs" / "mini-career.json").read_text(encoding="utf-8"))
    for index in range(1, args.count + 1):
        career_id = f"qwen35-seed-{index:02d}"
        output = ROOT / "data" / career_id
        if output.exists():
            raise FileExistsError(f"refusing to alter pre-sealed career: {output}")
        source = {**template, "seed": args.seed_base + index - 1, "career_id": career_id}
        config = CareerConfig(seed=source["seed"], projects=source["projects"], tasks_per_project=source["tasks_per_project"])
        career = generate_career(config)
        output.mkdir(parents=True)
        write_jsonl(output / "tasks.public.jsonl", [task.public_record() for task in career])
        write_jsonl(output / "tasks.evaluator.jsonl", [asdict(task) for task in career])
        manifest = {
            "benchmark": "MPBench v0",
            "career_id": career_id,
            "config": source,
            "task_count": len(career),
            "public_stream_sha256": stream_hash(career),
            "evaluator_stream_sha256": stream_hash(career, include_labels=True),
            "holdout_project": source["held_out_project"],
            "sealed": True,
            "note": "Do not alter task files after baseline manifests are created.",
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        executions = materialize_micro_repositories(career, output)
        write_execution_manifest(executions, output)
        print(json.dumps({"career_id": career_id, "stream": manifest["public_stream_sha256"], "tasks": len(career)}))


if __name__ == "__main__":
    main()
