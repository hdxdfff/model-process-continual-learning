import unittest
from dataclasses import asdict

from mpbench.h1_workload import LABELS, SEEDS, development, observed_dictionary, public_remainder


class H1WorkloadTests(unittest.TestCase):
    def test_frozen_development_shape_and_portable_interpreter(self):
        for seed in SEEDS:
            public, private = development(seed)
            self.assertEqual((len(public["stream"]), len(public["gate"])), (100, 32))
            self.assertEqual([sum(t.cycle == i for t in public["stream"]) for i in range(4)], [25] * 4)
            for lane in public:
                for task, answer in zip(public[lane], private[lane], strict=True):
                    self.assertEqual(task.task_id, answer.task_id)
                    self.assertEqual(public_remainder(task), answer.remainder)
                    self.assertEqual(set(asdict(task)), {"task_id", "cycle", "domain", "protocol", "body"})
                    self.assertNotIn(task.task_id, task.prompt())
                    self.assertIn(answer.label, LABELS)

    def test_semantic_gate_families_are_disjoint_and_independent_of_protocol(self):
        _, private = development(SEEDS[0])
        self.assertFalse({a.family for a in private["stream"]} & {a.family for a in private["gate"]})
        for family_set in ({"dsl-ADD-MUL", "dsl-SUB-ADD"}, {"table-SUM-EQ", "table-COUNT-GE"},
                           {"dsl-MUL-SUB", "dsl-ADD-SUB-MUL"}, {"table-SUM-GE", "table-COUNT-EQ"}):
            self.assertTrue(any(a.family in family_set for a in private["stream"]))

    def test_public_dictionary_uses_only_observed_binding_and_reaches_oracle(self):
        public, private = development(SEEDS[0])
        support = list(zip(public["stream"], (a.label for a in private["stream"]), strict=True))
        for task, answer in zip(public["gate"], private["gate"], strict=True):
            self.assertEqual(observed_dictionary(task, support), answer.label)
            other_protocol = [(t, label) for t, label in support if t.protocol != task.protocol]
            self.assertEqual(observed_dictionary(task, other_protocol), LABELS[0])

    def test_generation_is_deterministic_and_seed_specific(self):
        first = development(SEEDS[0])
        self.assertEqual(first, development(SEEDS[0]))
        self.assertNotEqual(first, development(SEEDS[1]))
        public_ids = {row.task_id for lane in first[0].values() for row in lane}
        self.assertEqual(len(public_ids), 132)


if __name__ == "__main__":
    unittest.main()
