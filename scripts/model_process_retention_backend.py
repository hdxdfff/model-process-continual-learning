"""Aligned neural readout with one metered retention example per update."""

from random import Random

import torch
from torch.nn import functional as F

from scripts.model_process_cycle_backend import CycleBackend
from scripts.model_process_cycle_workload import LABELS


WEIGHTS = {"unprotected": 0.0, "anchored": 0.5}


def retention_example(seed, cycle):
    """Public lookup exercises in a format distinct from the held probes."""
    block, position = divmod(cycle, len(LABELS))
    rng = Random(f"retention-anchor/{seed}/{block}")
    mapping = rng.sample(LABELS, len(LABELS))
    queries = rng.sample(range(len(LABELS)), len(LABELS))
    query = queries[position]
    order = rng.sample(range(len(LABELS)), len(LABELS))
    rules = " ".join(f"Input {k} must be written as {mapping[k]}." for k in order)
    return f"{rules} Write the single letter for input {query}.", mapping[query]


class RetentionBackend(CycleBackend):
    def __init__(self, snapshot, seed, arm):
        super().__init__(snapshot, seed, True)
        self.anchor_weight = WEIGHTS[arm]
        self.anchor = None
        codes = [self.tokenize(" " + letter) for letter in LABELS]
        if not all(len(item) == 1 for item in codes) or len({item[0] for item in codes}) != len(LABELS):
            raise ValueError("the aligned answer labels must have distinct single tokens")
        self.labels = torch.tensor([item[0] for item in codes], device=self.device)

    def _train(self, examples, steps, kind):
        if len(examples) != 1 or steps != 1 or kind != "fast" or self.anchor is None:
            raise ValueError("one stateful fast update needs one issued receipt and one metered anchor")
        sample, anchor = examples[0], self.anchor
        encoded = [self.tokenize(sample.prompt), self.tokenize(anchor[0])]
        targets = torch.tensor([LABELS.index(sample.target), LABELS.index(anchor[1])], device=self.device)
        fit = self.fast_optimizer
        try:
            for layer in self.layers.values():
                layer.fast.requires_grad_(True)
                layer.slow.requires_grad_(True)
            fit.zero_grad(set_to_none=True)
            losses = F.cross_entropy(self._logits_for(encoded), targets, reduction="none")
            total = losses[0] + self.anchor_weight * losses[1]
            if not torch.isfinite(total):
                raise ValueError("nonfinite task or retention loss")
            total.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                [p for group in fit.param_groups for p in group["params"]], 1.0, error_if_nonfinite=True
            )
            fit.step()
        finally:
            for layer in self.layers.values():
                layer.slow.requires_grad_(False)
            fit.zero_grad(set_to_none=True)
        return {
            "loss": float(total.detach().cpu()), "task_loss": float(losses[0].detach().cpu()),
            "anchor_loss": float(losses[1].detach().cpu()), "gradient": float(gradient.detach().cpu()),
            "task_tokens": len(encoded[0]), "anchor_tokens": len(encoded[1]),
            "examples": len(encoded), "steps": steps, "anchor_weight": self.anchor_weight,
        }
