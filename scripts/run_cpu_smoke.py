#!/usr/bin/env python3
"""Validate the MPBench v0 contract without a model or GPU."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpbench.generator import CareerConfig, RULES, generate_career, stream_hash
from mpbench.metrics import forgetting, forward_transfer, plastic_state_efficiency


def main() -> None:
    career = generate_career(CareerConfig())
    projects = sorted({task.project_id for task in career})
    assert len(career) == 60
    assert len(projects) == 4
    assert all({task.latent_rule for task in career if task.project_id == project} >= set(RULES) for project in projects)
    assert len({task.surface for task in career}) == 4
    assert "latent_rule" not in career[0].public_record()

    # Synthetic numbers validate only metric direction and never represent model results.
    assert forward_transfer([False, False, True, False], [True, True, True, False]) == 0.5
    assert forgetting([True, True, True], [True, True, False]) > 0
    assert plastic_state_efficiency(0.2, 10 * 1024 * 1024) == 0.02

    print("MPBench v0 CPU smoke: PASS")
    print(f"tasks={len(career)} projects={','.join(projects)}")
    print(f"public_stream_sha256={stream_hash(career)}")
    print("note=structural validation only; no model capability was measured")


if __name__ == "__main__":
    main()
