"""Check that censored episodes cannot certify faster attainment."""
import unittest

from scripts.score_autonomy_confirmatory import EXPANSION, RESOURCE_KINDS, evaluate


def example(candidate_fees, reference_fees):
    arms = {"fixed": "fixed", "random": "random", "rule": "rule",
            "strong": "strong", "retrieval": "strong"}
    names = [str(i) for i in range(len(candidate_fees))]
    plan = {
        "phase": "confirmation", "plan_sha256": "fixture", "frozen_at_unix": 1,
        "first_answer_count": 500, "support_counts": [0, 1, 2, 4, 8, 16],
        "cycle_count": 20, "expansion": EXPANSION, "required_protocol_savings": .20,
        "history_ids": names, "candidate": "learned", "comparators": arms,
        "support_comparators": ["strong"], "per_history_caps": dict.fromkeys(RESOURCE_KINDS, 100),
        "bootstrap_seed": 117, "bootstrap_draws": 1000,
    }
    histories = {}
    for name, candidate, reference in zip(names, candidate_fees, reference_fees, strict=True):
        histories[name] = {
            "human_model_interventions": 0,
            "cost": {key: dict.fromkeys(RESOURCE_KINDS, 10) for key in ("learned", *arms)},
            "endpoints": {
                "first": {"learned": 400, **dict.fromkeys(arms, 360)},
                "warmed_closed_book": [26, 30], "reset_closed_book": [10, 30],
                "old_at_stable": {"legacy": [30, 30]}, "old_at_end": {"legacy": [30, 30]},
                "protocol_candidate": candidate, "protocol_controls": {"strong": reference},
            },
        }
    return evaluate(plan, {"phase": "independent-confirmation", "locked_plan_sha256": "fixture",
                           "generated_at_unix": 2, "histories": histories})


class ProtocolAttainmentTest(unittest.TestCase):
    def test_larger_censoring_does_not_certify_same_qualification(self):
        audited = example([0] * 8 + [17, 17], [8] * 10)
        self.assertGreater(audited["feedback_fraction_saved"], .20)
        self.assertFalse(audited["comparable_attainment"])
        self.assertFalse(audited["gates"]["support"])
        self.assertFalse(audited["expansion"]["primary_metric_gates_met"])

    def test_saving_is_measured_among_actual_paired_attainments(self):
        audited = example([8] * 6 + [1] * 4, [8] * 6 + [17] * 4)
        self.assertGreater(audited["feedback_fraction_saved"], .20)
        self.assertEqual(audited["jointly_attained_histories"], 6)
        self.assertEqual(audited["feedback_fraction_saved_when_both_attain"], 0.)
        self.assertFalse(audited["gates"]["support"])

    def test_same_coverage_with_true_feedback_saving_can_pass(self):
        audited = example([4] * 9 + [17], [8] * 9 + [17])
        self.assertTrue(audited["comparable_attainment"])
        self.assertEqual(audited["jointly_attained_histories"], 9)
        self.assertEqual(audited["feedback_fraction_saved_when_both_attain"], .5)
        self.assertTrue(audited["metric_gates_passed"])
