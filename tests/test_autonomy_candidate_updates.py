import unittest
from types import SimpleNamespace

import torch
from torch import nn

from model_process.neural import AdapterConfig, DualLoRALinear
from scripts.autonomy_candidate_updates import compact_to_slow


class RankCompactionTests(unittest.TestCase):
    @staticmethod
    def adapter():
        model = DualLoRALinear(nn.Linear(6, 6),
                               AdapterConfig(slow_rank=2, fast_rank=2, alpha=2.))
        wrapped = SimpleNamespace(
            model=model,
            layers={"probe": model},
            fast_optimizer=torch.optim.AdamW(model.fast.parameters()),
            slow_optimizer=torch.optim.AdamW(model.slow.parameters()),
        )
        return model, wrapped

    @staticmethod
    def delta(model):
        return (model.slow.B @ model.slow.A) * model.slow.scale + (model.fast.B @ model.fast.A) * model.fast.scale

    def test_exact_move_when_capacity_is_available(self):
        torch.manual_seed(101)
        model, net = self.adapter()
        with torch.no_grad():
            model.fast.B.normal_()
        expected = self.delta(model).detach().clone()
        discarded = compact_to_slow(net)
        torch.testing.assert_close(self.delta(model), expected, rtol=2e-5, atol=2e-6)
        self.assertAlmostEqual(discarded["probe"], 0., places=12)
        self.assertEqual(torch.count_nonzero(model.fast.B).item(), 0)

    def test_fixed_rank_keeps_the_larger_singular_modes(self):
        model, net = self.adapter()
        with torch.no_grad():
            model.fast.A.copy_(torch.eye(6)[2:4])
            model.slow.A.copy_(torch.eye(6)[:2])
            model.fast.B.zero_()
            model.slow.B.zero_()
            model.slow.B[0, 0], model.slow.B[1, 1] = 4., 3.
            model.fast.B[2, 0], model.fast.B[3, 1] = 2., 1.
        discarded = compact_to_slow(net)
        expected = torch.diag(torch.tensor([4., 3., 0., 0., 0., 0.]))
        torch.testing.assert_close(self.delta(model), expected)
        self.assertAlmostEqual(discarded["probe"], 5/30)


if __name__ == "__main__":
    unittest.main()
