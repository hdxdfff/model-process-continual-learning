from __future__ import annotations

import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpbench.generator import CareerConfig, RULES, generate_career, stream_hash
from mpbench.metrics import capability, forgetting, forward_transfer


class GeneratorTests(unittest.TestCase):
    def test_generation_is_deterministic_and_labeled_only_in_private_metadata(self) -> None:
        first = generate_career(CareerConfig(seed=7))
        second = generate_career(CareerConfig(seed=7))
        self.assertEqual(stream_hash(first), stream_hash(second))
        self.assertNotIn("latent_rule", first[0].public_record())

    def test_each_project_contains_every_rule(self) -> None:
        career = generate_career(CareerConfig(tasks_per_project=8))
        for project in {task.project_id for task in career}:
            observed = {task.latent_rule for task in career if task.project_id == project}
            self.assertEqual(observed, set(RULES))

    def test_metric_direction(self) -> None:
        self.assertEqual(capability([True, False]), 0.5)
        self.assertGreater(forward_transfer([False, False], [True, True]), 0)
        self.assertGreater(forgetting([True, True], [False, True]), 0)


if __name__ == "__main__":
    unittest.main()
