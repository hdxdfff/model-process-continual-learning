from collections import Counter, defaultdict
import unittest

from mpbench.mechanism_workload import PROTOCOLS, binding_from_support
from scripts.prepare_mechanism_study import SEEDS, materialize


class MechanismMatchedCohortTests(unittest.TestCase):
    def test_same_training_problem_under_both_protocols_and_family_split(self):
        for seed in SEEDS:
            public, private = materialize(seed)
            paired = defaultdict(set)
            for observation, answer in zip(public["stream"], private["stream"], strict=True):
                self.assertEqual(observation["task_id"], answer["task_id"])
                self.assertEqual(binding_from_support(observation["visible_support"])[answer["digit"]], answer["label"])
                self.assertEqual(set(observation), {"task_id", "cycle", "domain", "protocol", "problem", "normalized_problem", "visible_support"})
                paired[answer["semantic_id"]].add(observation["protocol"])
            self.assertEqual(len(paired), 50)
            self.assertTrue(all(views == set(PROTOCOLS) for views in paired.values()))
            self.assertEqual(Counter(row["cycle"] for row in public["stream"]), {cycle: 25 for cycle in range(4)})
            self.assertEqual(Counter(row["cycle"] for row in public["gate"]), {cycle: 8 for cycle in range(4)})
            self.assertFalse({x["family"] for x in private["stream"]} & {x["family"] for x in private["gate"]})
            self.assertEqual(len({x["semantic_id"] for x in private["gate"]}), 32)


if __name__ == "__main__":
    unittest.main()
