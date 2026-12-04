"""Bounded two-example LoRA updates over verified terminal or intermediate digits."""

from hashlib import sha256

import torch
from torch.nn import functional as F

from model_process import BaseRef
from model_process.neural import AdapterConfig, TransformerBackend, base_fingerprint
from scripts.audit_model_process_semantic_transfer import TARGET
from scripts.model_process_step_feedback import DIGITS, MAX_TOKENS, parse_target
from scripts.probe_factorial_bottleneck import get_backend


CONFIG = AdapterConfig(targets=("q_proj", "v_proj"), fast_rank=4, slow_rank=1, alpha=16.0,
                       max_length=MAX_TOKENS, learning_rate=0.0005, anchor_kl=0.0)


class StepBackend(TransformerBackend):
    def __init__(self, model_path, seed):
        assert model_path.resolve().name == TARGET
        torch.manual_seed(seed)
        core = get_backend(model_path)
        base = BaseRef("Qwen/Qwen3.5-2B", TARGET, base_fingerprint(core.model))
        super().__init__(core.model, core.tokenizer, base, CONFIG)
        choices = [self.tokens_for(digit) for digit in DIGITS]
        assert all(len(ids) == 1 for ids in choices) and len({ids[0] for ids in choices}) == 9
        self.digit_ids = torch.tensor([ids[0] for ids in choices], device=self.device)
        self.training = None

    def prompt(self, text):
        return self.tokenizer.apply_chat_template([{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Value: "

    def tokens_for(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def length(self, text):
        length = len(self.tokens_for(text))
        assert 0 < length <= MAX_TOKENS
        return length

    def logits(self, prompts, width):
        encoded = [self.tokens_for(prompt) for prompt in prompts]
        lengths = [len(seq) for seq in encoded]
        assert min(lengths) > 0 and max(lengths) <= width <= MAX_TOKENS
        if len(prompts) == 1 and width == lengths[0]:
            ids = torch.tensor(encoded, device=self.device)
            values = self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
        else:
            pad_token = self.tokenizer.pad_token_id
            assert pad_token is not None
            ids = torch.tensor([[pad_token] * (width - len(seq)) + seq for seq in encoded], device=self.device)
            mask = torch.arange(width, device=self.device)[None, :] >= (
                width - torch.tensor(lengths, device=self.device)[:, None])
            position = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
            values = self.model(input_ids=ids, attention_mask=mask.long(),
                                position_ids=position, use_cache=False, logits_to_keep=1).logits[:, -1]
        assert values.shape[0] == len(encoded)
        return values.index_select(1, self.digit_ids).float()

    def infer(self, observation):
        return self.probabilities([observation], [4])[0]

    def probabilities(self, prompts, limits):
        width = max(map(self.length, prompts))
        with torch.inference_mode():
            logits = self.logits(prompts, width)
            rows = [values[:n].softmax(0).cpu().tolist() for values, n in zip(logits, limits, strict=True)]
        return [[round(prob, 9) for prob in row] for row in rows]

    def update_fast(self, examples, steps):
        primary, = examples
        assert steps == 1 and self.training is not None
        secondary, view, evidence, width, secondary_cap = self.training
        released = parse_target(primary.target)
        first = released["terminal"]
        second = (evidence["terminal"] if view == "verbal" else evidence["intermediate"])
        cap = secondary_cap
        a = torch.tensor([first], device=self.device)
        b = torch.tensor([second], device=self.device)
        optimizer = self.fast_optimizer
        optimizer.zero_grad(set_to_none=True)
        try:
            logits = self.logits([primary.prompt, secondary], width)
            loss_a = F.cross_entropy(logits[:1, :4], a)
            loss_b = F.cross_entropy(logits[1:, :cap], b)
            loss = (loss_a + loss_b) * 0.5
            assert torch.isfinite(loss)
            loss.backward()
            magnitude = torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], 1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
            return {"loss": float(loss.detach().cpu()), "gradient": float(magnitude.detach().cpu()),
                    "row_losses": [float(loss_a.detach().cpu()), float(loss_b.detach().cpu())],
                    "row_input_tokens": [self.length(primary.prompt), self.length(secondary)],
                    "windows": width, "row_targets": [first, second], "secondary": evidence["id"],
                    "row_prompt_sha256": [sha256(p.encode("utf-8")).hexdigest() for p in (primary.prompt, secondary)],
                    "row_alphabets": [4, cap], "view": view, "rows": 2, "optimizer_steps": 1}
        finally:
            optimizer.zero_grad(set_to_none=True)
