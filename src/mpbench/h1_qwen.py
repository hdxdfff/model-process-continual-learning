"""Pinned Qwen3 scorer with a shared four-label output constraint."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_process import BaseRef
from model_process.neural import AdapterConfig, TransformerBackend, base_fingerprint
from mpbench.h1_workload import LABELS

BASE_ID = "Qwen/Qwen3-0.6B"
BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
ADAPTER = AdapterConfig(targets=("q_proj", "v_proj"), slow_rank=4, fast_rank=4,
                        max_length=1024, learning_rate=0.0005)


class H1Backend(TransformerBackend):
    def __init__(self, model, tokenizer, base):
        super().__init__(model, tokenizer, base, ADAPTER)
        token_lists = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
        if not all(len(ids) == 1 for ids in token_lists) or len({ids[0] for ids in token_lists}) != len(LABELS):
            raise ValueError("choices must each have a distinct single token")
        self.label_tokens = torch.tensor([ids[0] for ids in token_lists], device=self.device)
        self.rehearsal = ()

    def prompt(self, user_text):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )

    def tokens(self, observation):
        return len(self.tokenizer.encode(observation, add_special_tokens=False))

    def infer(self, observation):
        if self.tokens(observation) > self.config.max_length:
            raise ValueError("prompt exceeds the shared input limit")
        encoded = self.tokenizer(observation, return_tensors="pt", add_special_tokens=False)
        with torch.inference_mode():
            scored = self.model(input_ids=encoded["input_ids"].to(self.device),
                                use_cache=False, logits_to_keep=1)
            position = scored.logits[0, -1].index_select(0, self.label_tokens).argmax().item()
        return LABELS[position]

    def update_fast(self, examples, steps):
        if len(examples) != 1:
            raise ValueError("each update has one primary receipt")
        return super().update_fast([*examples, *self.rehearsal], steps)


def load_backend(snapshot, seed, device, *, dtype=torch.bfloat16):
    if snapshot.resolve().name != BASE_REVISION:
        raise ValueError("expected the pinned Qwen3 snapshot")
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    base_model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=dtype)
    ref = BaseRef(BASE_ID, BASE_REVISION, base_fingerprint(base_model))
    return H1Backend(base_model.to(device), tokenizer, ref)
