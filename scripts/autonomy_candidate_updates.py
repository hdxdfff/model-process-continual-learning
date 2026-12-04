"""Candidate actions for the controlled table learner."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from mpbench.mechanism_workload import DIGITS


def update_answer_tokens(net, examples):
    """Fit one update to the same four decisions used at evaluation."""
    if not examples:
        raise ValueError("verified training examples required")
    words = [net.tokenizer.encode(digit, add_special_tokens=False) for digit in DIGITS]
    if any(len(ids) != 1 for ids in words) or len({ids[0] for ids in words}) != len(DIGITS):
        raise ValueError("answer codes must be distinct single tokens")
    allowed = torch.tensor([x[0] for x in words], device=net.device)
    input_ids = [net.tokenizer.encode(e.prompt, add_special_tokens=False) for e in examples]
    if any(not ids or len(ids) + 1 > net.config.max_length for ids in input_ids):
        raise ValueError("prompt outside the known context budget")
    targets = [DIGITS.index(e.target) for e in examples]

    def answer_logits(tokens):
        batch = torch.tensor([tokens], device=net.device)
        output = net.model(input_ids=batch, use_cache=False, logits_to_keep=1)
        return output.logits[:, -1].index_select(-1, allowed).float()

    net.model.eval()
    with torch.no_grad():
        anchors = [answer_logits(tokens).softmax(-1) for tokens in input_ids]
    optimizer = net.fast_optimizer
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    try:
        for tokens, digit, teacher in zip(input_ids, targets, anchors, strict=True):
            prediction = answer_logits(tokens).log_softmax(-1)
            loss = (-prediction[0, digit] +
                    net.config.anchor_kl * F.kl_div(prediction, teacher, reduction="batchmean"))
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite answer loss")
            (loss / len(examples)).backward()
            total += float(loss.detach()) / len(examples)
        torch.nn.utils.clip_grad_norm_(
            [p for group in optimizer.param_groups for p in group["params"]], 1.)
        optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)
    return {
        "loss": total,
        "examples": len(examples),
        "anchor_forwards": len(examples),
        "train_forwards": len(examples),
        "prompt_tokens": sum(map(len, input_ids)),
        "supervised_tokens": len(examples),
    }


def compact_to_slow(net):
    """Project the combined adapter to the existing slow rank before clearing fast output."""
    discarded = {}
    net.model.eval()
    with torch.no_grad():
        replacements = {}
        for name, layer in net.layers.items():
            slow, fast = layer.slow, layer.fast
            if slow.scale <= 0 or fast.scale <= 0:
                raise ValueError("positive adapter scales required")
            # Factored QR and small SVD avoid a dense base-weight-shaped delta.
            left = torch.cat((slow.B.float(), fast.B.float() * (fast.scale / slow.scale)), dim=1)
            right = torch.cat((slow.A.float(), fast.A.float()), dim=0)
            q_left, r_left = torch.linalg.qr(left, mode="reduced")
            q_right, r_right = torch.linalg.qr(right.T, mode="reduced")
            u, singular, vh = torch.linalg.svd(r_left @ r_right.T, full_matrices=False)
            rank = slow.A.shape[0]
            scale = singular[:rank].sqrt()
            new_b = (q_left @ u[:, :rank]) * scale
            new_a = scale[:, None] * (vh[:rank] @ q_right.T)
            replacements[name] = (new_a, new_b)
            energy = singular.square().sum().item()
            discarded[name] = singular[rank:].square().sum().item() / energy if energy else 0.
        for name, layer in net.layers.items():
            a, b = replacements[name]
            layer.slow.A.copy_(a)
            layer.slow.B.copy_(b)
            layer.fast.reset()
        # Optimizer moments belong to the prior coordinate system.
        net.fast_optimizer.state.clear()
        net.slow_optimizer.state.clear()
    return discarded
