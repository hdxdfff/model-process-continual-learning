#!/usr/bin/env python3
"""Materialize the two lanes of the H1 development split."""
import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

from model_process.store import canonical
from mpbench.h1_workload import SEEDS, VERSION, development


def write_cohort(output, seeds):
    output.mkdir(parents=True, exist_ok=False)
    for seed in seeds:
        public, private = development(seed)
        manifest = {"version": VERSION, "seed": seed, "digests": {}}
        for name, lane in (("public", public), ("evaluator", private)):
            path = output / name / f"{seed}.json"
            payload = canonical({key: [asdict(row) for row in rows] for key, rows in lane.items()}) + b"\n"
            path.parent.mkdir(exist_ok=True, mode=0o700)
            path.write_bytes(payload)
            manifest["digests"][name] = hashlib.sha256(payload).hexdigest()
        (output / "public" / f"{seed}.manifest.json").write_bytes(canonical(manifest) + b"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_cohort(args.output, SEEDS)


if __name__ == "__main__":
    main()
