"""Bounded four-label neural backend shared by the real cycle-study arms."""

from math import isfinite

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_process import BaseRef
from model_process.neural import AdapterConfig, TransformerBackend, base_fingerprint
from scripts.model_process_cycle_workload import LABELS, REVISION


LIMIT = 320
CONFIG = AdapterConfig(targets=("v_proj",), fast_rank=2, slow_rank=2, alpha=4.,
                       learning_rate=.0005, anchor_kl=.1, max_length=LIMIT)


class CycleBackend(TransformerBackend):
    def __init__(self, snapshot, seed, online):
        if snapshot.resolve().name != REVISION:
            raise ValueError("expected the pinned Qwen3-0.6B snapshot")
        self.online = online
        torch.manual_seed(seed)
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.bfloat16)
        base = BaseRef("Qwen/Qwen3-0.6B", REVISION, base_fingerprint(model))
        super().__init__(model.to("cuda"), tokenizer, base, CONFIG)
        options = [tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
        if not all(len(ids) == 1 for ids in options) or len({ids[0] for ids in options}) != len(LABELS):
            raise ValueError("labels must each have one distinct token")
        self.labels = torch.tensor([ids[0] for ids in options], device=self.device)

    def _optimizer(self, kind):
        if self.online and kind == "fast":
            # The sum of two same-scale rank-two products is one rank-four adapter.
            parameters = [p for layer in self.layers.values()
                          for slot in (layer.fast, layer.slow) for p in slot.parameters()]
            return torch.optim.AdamW(parameters, lr=self.config.learning_rate, weight_decay=0.)
        return super()._optimizer(kind)

    def prompt(self, user_text):
        return self.tokenizer.apply_chat_template(
            [{"role":"user","content":user_text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        ) + "Answer:"

    def tokenize(self, prompt):
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def _logits_for(self, sequences):
        sizes = [len(seq) for seq in sequences]
        if not sizes or min(sizes) == 0 or max(sizes) > LIMIT:
            raise ValueError("sequence violates the shared token ceiling")
        if self.tokenizer.pad_token_id is None:
            raise ValueError("the pinned tokenizer needs a pad token")
        ids = torch.tensor([[self.tokenizer.pad_token_id]*(LIMIT-n)+seq
                            for seq, n in zip(sequences, sizes, strict=True)], device=self.device)
        mask = torch.arange(LIMIT, device=self.device)[None, :] >= (
            LIMIT-torch.tensor(sizes, device=self.device)[:, None])
        position = (mask.long().cumsum(dim=-1)-1).clamp_min(0)
        result = self.model(input_ids=ids, attention_mask=mask.long(), position_ids=position,
                            use_cache=False, logits_to_keep=1)
        return result.logits[:, -1].index_select(1,self.labels).float()

    def infer(self, observation):
        return self.probabilities([observation])[0]

    def probabilities(self, prompts):
        encoded = [self.tokenize(value) for value in prompts]
        with torch.inference_mode():
            probabilities = self._logits_for(encoded).softmax(dim=-1).cpu().tolist()
        if not all(isfinite(v) for row in probabilities for v in row):
            raise ValueError("non-finite four-label prediction")
        return [[round(v,9) for v in row] for row in probabilities]

    def _train(self, examples, steps, kind):
        if len(examples)!=1 or steps!=1:
            raise ValueError("the matched trial assigns one example and one backward per candidate")
        sample=examples[0]
        encoded=[self.tokenize(sample.prompt)]
        target=torch.tensor([LABELS.index(sample.target)],device=self.device)
        with torch.no_grad():
            teacher=self._logits_for(encoded).softmax(dim=-1)
        fit=self.fast_optimizer if kind=="fast" else self.slow_optimizer
        try:
            for layer in self.layers.values():
                layer.fast_enabled=kind=="fast"
                layer.fast.requires_grad_(kind=="fast")
                layer.slow.requires_grad_(kind=="slow" or self.online)
            fit.zero_grad(set_to_none=True)
            logits=self._logits_for(encoded)
            label_loss=F.cross_entropy(logits,target)
            loss=label_loss+CONFIG.anchor_kl*F.kl_div(logits.log_softmax(dim=-1),teacher,reduction="batchmean")
            if not torch.isfinite(loss):
                raise ValueError("non-finite candidate loss")
            loss.backward()
            gradient=torch.nn.utils.clip_grad_norm_([p for group in fit.param_groups for p in group["params"]],
                                                    1.,error_if_nonfinite=True)
            fit.step()
            if kind=="slow":
                for layer in self.layers.values():
                    layer.fast.reset()
                self.fast_optimizer=self._optimizer("fast")
        finally:
            for layer in self.layers.values():
                layer.fast_enabled=True
                layer.fast.requires_grad_(True)
                layer.slow.requires_grad_(False)
            fit.zero_grad(set_to_none=True)
        return {"loss":float(loss.detach().cpu()),"gradient":float(gradient.detach().cpu()),
                "tokens":len(encoded[0]),"trained_state":kind,"examples":1,"steps":1}
