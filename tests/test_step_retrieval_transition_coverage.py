import unittest

from scripts.model_process_private_transfer import StepRetrieval


class StepRetrievalTransitionCoverageTests(unittest.TestCase):
    def test_probability_is_the_mass_that_reaches_an_unknown_arithmetic_key(self):
        model = StepRetrieval([])
        model.index["arithmetic", 0, 1, 0][1] = 1
        model.index["arithmetic", 2, 2, 1][2] = 1
        case = {"scope": 0, "task": {"domain": "dsl", "protocol": "text", "body": "START 0\nADD 1\nMUL 2"}}
        ordinary = model.infer(case, None)
        covered = model.infer(case, None, assess_coverage=True)
        self.assertAlmostEqual(covered.pop("unseen_transition_probability"), 1 - 1.01 / 1.04)
        self.assertEqual(ordinary, covered)

    def test_table_reducer_is_novel_only_if_the_observed_predicate_selects_it(self):
        model = StepRetrieval([])
        case = {"scope": 0, "task": {"domain": "table", "protocol": "text", "body": "MAX EQ 4\n4 1"}}
        model.index["predicate", 0, 4][0] = 4
        result = model.infer(case, None, assess_coverage=True)
        self.assertAlmostEqual(result["unseen_transition_probability"], .01 / 4.02)
        model.index["reducer", 0, 23][1] = 1
        result = model.infer(case, None, assess_coverage=True)
        self.assertAlmostEqual(result["unseen_transition_probability"], 0)
        del model.index["predicate", 0, 4]
        result = model.infer(case, None, assess_coverage=True)
        self.assertEqual(result["unseen_transition_probability"], 1)

class AcquisitionCoverageTests(unittest.TestCase):
    def test_coverage_only_restores_a_legal_late_slot(self):
        from scripts.model_process_protocol_factor import mapping
        from scripts.replay_model_process_transition_acquisition import POLICY, coverage_buy

        visible = {"digit": [.85, .05, .05, .05], "binding": mapping({0: 0, 1: 1}),
                   "unseen_transition_probability": 0.6}

        def chosen(step, scope=0, count=0, paid=()):
            return coverage_buy("rag-active5", POLICY, step, scope, count, paid, visible)

        self.assertFalse(chosen(0))
        self.assertTrue(chosen(2))
        self.assertFalse(chosen(2, count=1, paid=[0]))
        self.assertFalse(chosen(2, count=5))
        self.assertFalse(chosen(27, scope=0))
        visible["unseen_transition_probability"] = .499
        self.assertFalse(chosen(2))
