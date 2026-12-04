"""Keep proof codes and single-receipt anchors stable at floating-point ties."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.run_autonomy_affine_recombined_factors import STATES
from scripts.study_autonomy_affine_evidence_mixture import stable_quote
from scripts.study_autonomy_affine_prefix_budget import affordable_code, marginal


class StableQuoteTest(unittest.TestCase):
    def test_near_ties_have_a_fixed_order_at_both_budget_boundaries(self):
        def actor(delta, remaining):
            mass = np.full(20, 1. / 20)
            mass[1] += delta
            mass[2] -= delta
            posterior = mass[STATES[:, 0]] / 400
            return SimpleNamespace(p=posterior, limit=32, receipts=32 - remaining, style="short")

        for remaining in (1, 32):
            with self.subTest(remaining=remaining):
                first = actor(1e-15, remaining)
                second = actor(-1e-15, remaining)
                unfixed = [affordable_code(marginal(item.p, 0), remaining, item.style)[0]
                           for item in (first, second)]
                self.assertNotEqual(*unfixed)
                self.assertEqual(stable_quote(first, 0), stable_quote(second, 0))
