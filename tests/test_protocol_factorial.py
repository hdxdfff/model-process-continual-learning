import unittest

from mpbench.protocol_factorial import CELLS, DOMAINS, legal_hypotheses, make_pair, normalize
from scripts.screen_protocol_factorial import Q, SEEDS, assess, screen


class FactorialProtocolTests(unittest.TestCase):
    def test_pair_shares_semantics_bodies_and_support_order(self):
        for domain in DOMAINS:
            records, evaluator = make_pair(SEEDS[0], domain)
            for lane in ("support", "query"):
                normalized = [
                    [normalize(domain, row["body"], study["schema"]) for row in study[lane]]
                    for study in records.values()
                ]
                self.assertTrue(all(items == normalized[0] for items in normalized))
            self.assertEqual(evaluator["stable"], evaluator["schema-only"])
            self.assertEqual(evaluator["stable"]["version"], evaluator["protocol"]["version"])
            self.assertNotEqual(evaluator["stable"]["version"], evaluator["semantic"]["version"])
            self.assertEqual(evaluator["semantic"]["binding"], evaluator["stable"]["binding"])
            self.assertEqual(evaluator["joint"]["binding"], evaluator["protocol"]["binding"])
            self.assertNotIn("version", records["joint"])
            self.assertNotIn("binding", records["joint"])
            self.assertNotIn("verified_label", records["joint"]["query"][0])

    def test_support_is_nested_and_unknown_mapping_is_symmetric(self):
        for seed in SEEDS:
            for domain in DOMAINS:
                records, evaluator = make_pair(seed, domain)
                for cell in CELLS:
                    previous = None
                    for q in Q:
                        hypotheses = set(legal_hypotheses(records[cell], q, revise_semantic=True, revise_binding=True))
                        actual = (evaluator[cell]["version"], tuple(evaluator[cell]["binding"]))
                        self.assertIn(actual, hypotheses)
                        if previous is not None:
                            self.assertLessEqual(hypotheses, previous)
                        previous = hypotheses
                    if cell in {"protocol", "joint"}:
                        score = assess(records[cell], evaluator[cell], 0, "joint")
                        self.assertEqual(score["conditional_guess_accuracy"], .25)
        _, _, results = screen()
        self.assertTrue(all(run["joint"]["scores"]["joint"][-1]["correct"] == 24 for run in results.values()))


if __name__ == "__main__":
    unittest.main()
