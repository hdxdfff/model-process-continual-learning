import json
import unittest
from collections import Counter

from mpbench.mechanism_workload import (
    FAMILIES, PROTOCOLS, Problem, binding_from_support, evaluate, make_problems, render, supports,
)


class MechanismWorkloadTests(unittest.TestCase):
    def test_family_holdout_and_balanced_tasks(self):
        train = make_problems(13191, "train", 3)
        dev = make_problems(13192, "development", 3)
        self.assertTrue({p.family for p in train}.isdisjoint(p.family for p in dev))
        for lane, problems in (("train", train), ("development", dev)):
            self.assertEqual(len(problems), 48)
            self.assertEqual(len(set(p.id for p in problems)), 48)
            counts = Counter((p.family, evaluate(p)) for p in problems)
            self.assertEqual(set(counts.values()), {3})
            self.assertEqual(set(p.family for p in problems), {f for fs in FAMILIES[lane].values() for f in fs})

    def test_protocol_renderer_preserves_paired_semantics(self):
        for problem in make_problems(13192, "development", 2):
            lines, obj = (render(problem, protocol) for protocol in PROTOCOLS)
            self.assertNotEqual(lines, obj)
            self.assertNotIn(problem.id, lines + obj)
            self.assertNotIn(problem.family, lines + obj)
            payload = json.loads(obj.rsplit("\n", maxsplit=1)[1])
            if problem.domain == "dsl":
                body = {"initial": payload["state"], "steps": payload["program"], "query": payload["return_register"]}
            else:
                (column, match), = payload["where"].items()
                body = {"rows": payload["entries"], "column": column, "match": match, "rank": payload["order"]}
            self.assertEqual(evaluate(Problem(problem.id, problem.domain, problem.family, body)), evaluate(problem))

    def test_support_cannot_silently_inject_incomplete_mapping(self):
        examples = supports(14143, "lines")
        self.assertEqual(len(binding_from_support(examples)), 4)
        with self.assertRaisesRegex(ValueError, "distinct verified"):
            binding_from_support(examples[:-1])


if __name__ == "__main__":
    unittest.main()
