"""Train shared primitive predictions from legitimate delayed program verdicts."""
from __future__ import annotations

from functools import lru_cache
import itertools
import json

import numpy as np

from scripts.autonomy_neural_verdict_actor import ReceiptActor, observed_likelihood
from scripts.autonomy_online_neural_controller import affine, snapshot_hash
from scripts.run_autonomy_delayed_skill_return import CODE, OPS, SIGN
from scripts.run_targeted_table_schedule import sha


ARMS = ("strong", "packed-frozen", "fixed-late", "fixed-early", "random-early", "adaptive")
GUARD = .82
WEIGHT = .18
EARLY_END = 17
STAGES = 20


def panel(net, phase, style):
    """Request binary primitive logits at eight fixed causal readout positions."""
    if style == 0:
        opening = f"Report the binary operation settings for environment window {phase + 1}. Each setting is 0 or 1."
        field = "Operation {i} bit:"
    elif style == 1:
        opening = f"Record in order the eight active primitive values in epoch {phase + 1}, using binary digits."
        field = "Primitive {i}="
    else:
        opening = f"Use the learned configuration for period {phase + 1}. Give each operation's zero or one value."
        field = "Binary slot {i} value:"
    encode = lambda text: net.tokenizer.encode(text, add_special_tokens=False)
    tokens = encode(net.prompt(opening))
    positions = []
    for i in range(1, OPS + 1):
        tokens.extend(encode("\n" + field.format(i=i)))
        positions.append(len(tokens) - 1)
        tokens.extend(encode(" ?"))
    if len(tokens) > min(240, net.config.max_length):
        raise ValueError("packed part forecast exceeded the fixed context cap")
    fingerprint = sha(json.dumps([tokens, positions], separators=(",", ":")).encode())
    return tokens, positions, fingerprint


def latent_probability(logits):
    logits = np.asarray(logits, dtype=float)
    logbits = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    bits = ((SIGN + 1) // 2).astype(int)
    rows = logbits[np.arange(OPS), bits].sum(axis=1)
    return np.exp(rows - np.logaddexp.reduce(rows))


def answer_distribution(raw, offset, packed):
    code = np.bincount(raw, weights=latent_probability(packed), minlength=CODE)
    return np.array([sum(code[(v - k) % CODE] * offset[k] for k in range(CODE)) for v in range(CODE)])


def information_pair(eligible, payload):
    """Choose two legal outcomes on complementary operand subsets."""
    pairs = list(itertools.combinations(eligible, 2))

    def merit(pair):
        a, b = pair
        ea, eb = payload[a], payload[b]
        wa, wb = set(ea["operands"]), set(eb["operands"])
        overlap = len(wa & wb) / max(1, len(wa | wb))
        alignment = []
        for e in (ea, eb):
            p = e["current_confidence"]
            v = p if e["verdict"] else 1 - p
            alignment.append(max(e["offsets"]) * (.45 + .55 * min(.85, v)))
        return sum(alignment) + .60 * (1 - overlap) + .12 * (ea["verdict"] != eb["verdict"])

    return max(pairs, key=lambda pair: (merit(pair), pair))


class PackedActor(ReceiptActor):
    def __init__(self, net, arm, adapter, programs, seed, saved=None):
        import torch

        super().__init__(net, arm, adapter, programs, saved)
        self.seed = seed
        self.bits = torch.tensor((SIGN + 1) // 2, dtype=torch.long, device=net.device)
        self.slot = torch.arange(OPS, device=net.device)
        self.binary = self.allowed[:2]
        self.operands = [tuple(i for i, term in enumerate(affine(x)[1]) if term) for x in programs]
        self.cached = {} if saved is None else {int(k): v for k, v in saved["cached"].items()}
        self.trained = set() if saved is None else set(saved["trained"])
        self.stage_end = {} if saved is None else {int(k): v for k, v in saved["stage_end"].items()}
        self.bill_rows = [] if saved is None else saved["bill_rows"]

    def records(self):
        return super().records() | {
            "cached": self.cached, "trained": sorted(self.trained), "stage_end": self.stage_end,
            "bill_rows": self.bill_rows,
        }

    @lru_cache(maxsize=64)
    def encode_panel(self, phase, style):
        return panel(self.net, phase, style)

    def read_panel(self, phase, style, cost):
        import torch

        ids, positions, fingerprint = self.encode_panel(phase, style)
        response = self.net.model(input_ids=torch.tensor([ids], device=self.net.device), use_cache=False,
                                  logits_to_keep=torch.tensor(positions, device=self.net.device))
        packed = response.logits[0].index_select(-1, self.binary).float()
        self.bill_rows.append({"phase": phase, "style": style, "purpose": cost, "tokens": len(ids),
                               "sha": fingerprint, "positions": len(positions)})
        self.token_bill[cost] += len(ids)
        return packed

    def from_model(self, phase, style, cost):
        import torch

        with torch.inference_mode():
            return self.read_panel(phase, style, cost).cpu().tolist()

    def legal_mask(self, i):
        evidence = self.delivered[i]
        likelihood = observed_likelihood(evidence["offsets"], evidence["submitted"], evidence["verdict"])
        return likelihood[self.programs[i]]

    def weak_evidence(self, states, log_rule):
        import torch

        return -torch.logsumexp(states[None, :] + log_rule, dim=1).mean()

    def learn_pair(self, stage, pair, clock):
        import torch
        from torch.nn.functional import kl_div

        with torch.no_grad():
            prior = self.read_panel(stage, 0, "anchor").softmax(dim=-1).detach()
        rule = np.stack([self.legal_mask(j) for j in pair])
        log_rule = torch.tensor(np.log(rule), dtype=torch.float32, device=self.net.device)
        opt = self.net.fast_optimizer
        opt.zero_grad(set_to_none=True)
        try:
            logbits = self.read_panel(stage, 0, "train").log_softmax(dim=-1)
            states = logbits[self.slot, self.bits].sum(dim=1)
            evidence = self.weak_evidence(states, log_rule)
            loss = evidence + .10 * kl_div(logbits, prior, reduction="batchmean")
            if not torch.isfinite(loss):
                raise FloatingPointError("program verdict gradient did not remain finite")
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.))
            if not np.isfinite(grad):
                raise FloatingPointError("non-finite program verdict gradient norm")
            opt.step()
        finally:
            opt.zero_grad(set_to_none=True)
        self.cached.clear()
        self.trained.add(stage)
        self.used_weak.extend(pair)
        self.events.append({"clock": clock, "action": "fast-program-verdict", "examples": list(pair),
                            "after_delivery": [self.delivered[j]["due"] for j in pair],
                            "verdicts": [self.delivered[j]["verdict"] for j in pair],
                            "offsets": [self.delivered[j]["offsets"] for j in pair],
                            "loss": float(loss.detach()), "gradient_norm": grad, "backwards": 1})

    def select(self, stage, tick, belief):
        if self.arm == "packed-frozen" or stage in self.trained or tick > EARLY_END:
            return None
        if self.arm == "fixed-late" and tick < EARLY_END:
            return None
        available = sorted(i for i, e in self.delivered.items() if i // 25 == stage and max(e["offsets"]) >= .80)
        if len(available) < 2:
            return None
        if self.arm == "random-early":
            rng = np.random.default_rng(self.seed + stage * 10007)
            return tuple(sorted(rng.choice(available, 2, replace=False).tolist()))
        if self.arm != "adaptive":
            return tuple(available[-2:])
        pair = information_pair(available, self.delivered)
        # An earlier update requires varying the operands or observing the opposite verdict.
        x, y = (self.delivered[j] for j in pair)
        differing = x["operands"] != y["operands"] or x["verdict"] != y["verdict"]
        uncertain = float(belief.sum(axis=1).max()) < .95
        if tick < EARLY_END and not (differing and uncertain):
            return None
        return pair

    def retention_score(self, examples):
        choices = {}
        for i in examples:
            stage = i // 25
            if stage not in choices:
                choices[stage] = latent_probability(self.from_model(stage, 1, "consolidate"))
        return {str(i): -float(np.log(choices[i // 25] @ self.legal_mask(i))) for i in examples}

    def attempt_merge(self, clock):
        from scripts.autonomy_candidate_updates import compact_to_slow

        used = set(self.used_weak)
        stage = clock // 25
        guards = []
        for k in range(max(0, stage - 2), stage + 1):
            able = sorted(i for i in self.delivered if i // 25 == k and i not in used)
            guards.extend(able[-2:])
        if stage not in self.trained or len(guards) < 4:
            self.events.append({"clock": clock, "action": "retain", "reason": "insufficient-held-legal-outcomes"})
            return
        baseline = self.net.snapshot()
        pre = self.retention_score(guards)
        lossiness = compact_to_slow(self.net)
        post = self.retention_score(guards)
        ok = all(post[k] <= value + .06 for k, value in pre.items())
        if ok:
            self.cached.clear()
        else:
            self.net.restore(baseline)
            if snapshot_hash(self.net.snapshot()) != snapshot_hash(baseline):
                raise ValueError("failed to restore state after declining compaction")
        self.events.append({"clock": clock, "action": "consolidate" if ok else "retain", "attempt": True,
                            "pre": pre, "post": post, "guards": guards, "lost_rank_energy": lossiness,
                            "snapshot": snapshot_hash(self.net.snapshot())})

    def receive_verdict(self, clock, step, verdict, protected):
        super().receive_verdict(clock, step, verdict, protected)
        if not protected:
            self.delivered[step]["operands"] = list(self.operands[step])
        for form in tuple(self.delivered):
            if form // 25 < clock // 25 - 2:
                del self.delivered[form]

    def decide(self, clock, belief, raw, dist, delay):
        stage, tick = divmod(clock, 25)
        pair = self.select(stage, tick, belief)
        if pair:
            self.learn_pair(stage, pair, clock)
        if self.arm != "packed-frozen" and clock % 100 == 98:
            self.attempt_merge(clock)
        if tick == 23:
            self.stage_end[stage] = self.from_model(stage, 2, "probe")
        if stage not in self.cached:
            self.cached = {stage: self.from_model(stage, 0, "decoding")}
        packed = self.cached[stage]
        offset = belief.sum(axis=0)
        readout = answer_distribution(raw, offset, packed)
        ordinary = int(dist.argmax())
        choice = ordinary if dist[ordinary] >= GUARD else int((np.log(np.maximum(dist, 1e-13)) +
                                                WEIGHT * np.log(np.maximum(readout, 1e-13))).argmax())
        self.tasks.append({"clock": clock, "chosen": choice, "baseline": ordinary, "base": dist.tolist(),
                           "offsets": offset.tolist(), "logits": packed})
        self.pending[clock] = {"offsets": offset.tolist(), "submitted": choice,
                               "current_confidence": float(dist[choice])}
        return choice

    def program_probe(self, probes):
        current = self.net.snapshot()
        out = {"historical": self.stage_end.copy()}
        for stage in ("warm", "slow", "reset"):
            if stage == "slow":
                for layer in self.net.layers.values():
                    layer.fast_enabled = False
            if stage == "reset":
                self.net.restore(self.initial)
            out[stage] = {i: self.from_model(i, 2, "probe") for i in range(STAGES)}
        self.net.restore(current)
        if snapshot_hash(self.net.snapshot()) != snapshot_hash(current):
            raise ValueError("closed-book state intervention could not restore the exact live model")
        return out
