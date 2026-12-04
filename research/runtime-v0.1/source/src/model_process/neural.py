"""Additive dual-LoRA backend for ordinary, unquantized Transformers linear layers."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import torch
from safetensors.torch import load, save
from torch import nn
from torch.nn import functional as F

from .records import BaseRef
from .store import canonical


@dataclass(frozen=True)
class AdapterConfig:
    targets: tuple[str, ...] = ("q_proj", "v_proj", "o_proj", "down_proj")
    slow_rank: int = 16
    fast_rank: int = 4
    alpha: float = 16.0
    learning_rate: float = 1e-3
    anchor_kl: float = .1
    max_length: int = 256

    def __post_init__(self):
        if not self.targets or self.slow_rank < 1 or self.fast_rank < 1 or self.max_length < 2:
            raise ValueError("invalid adapter dimensions")
        if any(not math.isfinite(v) or v < 0 for v in
               (self.alpha, self.learning_rate, self.anchor_kl)) or self.learning_rate == 0:
            raise ValueError("invalid adapter hyperparameters")


class LoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, linear.in_features, device=linear.weight.device))
        self.B = nn.Parameter(torch.zeros(linear.out_features, rank, device=linear.weight.device))
        self.reset()

    def reset(self):
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.B.zero_()

    def forward(self, x):
        return F.linear(F.linear(x.to(self.A.dtype), self.A), self.B).to(x.dtype) * self.scale


class DualLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, config: AdapterConfig):
        super().__init__()
        # Quantized kernels need a separate integration and are deliberately refused.
        if type(base) is not nn.Linear:
            raise TypeError("v0 dual LoRA supports plain nn.Linear only, not quantized layers")
        self.base = base.requires_grad_(False)
        self.slow = LoRA(base, config.slow_rank, config.alpha)
        self.fast = LoRA(base, config.fast_rank, config.alpha)
        self.slow.requires_grad_(False)
        self.fast_enabled = True

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        result = self.base(x) + self.slow(x)
        return result + self.fast(x) if self.fast_enabled else result


def base_fingerprint(model):
    """Hash configuration and exact tensors before injecting adapters."""
    digest = hashlib.sha256(canonical(model.config.to_dict()))
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(canonical([name, str(tensor.dtype), list(tensor.shape)]))
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def pack_tree(tree):
    """Optimizer and RNG snapshots without pickle or executable payloads."""
    tensors = {}

    def encode(value):
        if isinstance(value, torch.Tensor):
            key = str(len(tensors))
            tensors[key] = value.detach().cpu().contiguous().clone()
            return {"tensor": key}
        if isinstance(value, dict):
            return {"dict": [[encode(k), encode(v)] for k, v in value.items()]}
        if isinstance(value, (tuple, list)):
            return {"tuple" if isinstance(value, tuple) else "list": [encode(v) for v in value]}
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"unsupported snapshot type: {type(value)}")

    structure = canonical(encode(tree))
    return save(tensors), structure


def unpack_tree(tensors, structure):
    values = load(tensors)

    def decode(value):
        if not isinstance(value, dict):
            return value
        if "tensor" in value:
            return values[value["tensor"]]
        if "dict" in value:
            return {decode(k): decode(v) for k, v in value["dict"]}
        if "tuple" in value:
            return tuple(decode(v) for v in value["tuple"])
        return [decode(v) for v in value["list"]]

    return decode(json.loads(structure))


class TransformerBackend:
    """A bounded SFT learner; no retrieval path and no arbitrary trajectory imitation.

    One backend owns its injected model. Cross-process shared-base GPU serving is
    not implemented here: never inject two private states into the same model.
    """

    def __init__(self, model, tokenizer, base_ref: BaseRef, config=None):
        self.base_ref = base_ref
        self.config = config or AdapterConfig()
        self.model, self.tokenizer = model, tokenizer
        if any(isinstance(m, DualLoRALinear) for m in model.modules()):
            raise ValueError("model already has private state; do not reuse injected model")
        if base_fingerprint(model) != base_ref.sha256:
            raise ValueError("loaded base weights/config do not match base_ref fingerprint")
        model.requires_grad_(False)
        matches = [(name, module) for name, module in model.named_modules()
                   if name.rsplit(".", 1)[-1] in self.config.targets]
        if not matches:
            raise ValueError("no adapter target modules matched")
        if any(type(module) is not nn.Linear for _, module in matches):
            raise TypeError("all targets must be unquantized nn.Linear")
        self.layers = {}
        for name, linear in matches:
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            layer = DualLoRALinear(linear, self.config)
            setattr(parent, attr, layer)
            self.layers[name] = layer
        self.fast_optimizer = self._optimizer("fast")
        self.slow_optimizer = self._optimizer("slow")
        self.model.eval()

    def _optimizer(self, kind):
        return torch.optim.AdamW([p for layer in self.layers.values()
                                 for p in getattr(layer, kind).parameters()],
                                lr=self.config.learning_rate, weight_decay=0)

    @property
    def device(self):
        if self.model is None:
            raise RuntimeError("backend unloaded; reconstruct and resume")
        return next(self.model.parameters()).device

    def snapshot(self):
        if self.model is None:
            raise RuntimeError("backend unloaded")
        adapters = {f"{name}.{kind}.{key}": tensor.detach().cpu().contiguous().clone()
                    for name, layer in self.layers.items() for kind in ("slow", "fast")
                    for key, tensor in getattr(layer, kind).state_dict().items()}
        tree = {"fast": self.fast_optimizer.state_dict(), "slow": self.slow_optimizer.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else []}
        tensors, structure = pack_tree(tree)
        return {"adapters.safetensors": save(adapters), "optimizer.safetensors": tensors,
                "optimizer.json": structure, "config.json": canonical(asdict(self.config))}

    def restore(self, snapshot):
        if snapshot["config.json"] != canonical(asdict(self.config)):
            raise ValueError("adapter schema/config mismatch")
        adapters = load(snapshot["adapters.safetensors"])
        expected = {f"{name}.{kind}.{key}" for name in self.layers for kind in ("slow", "fast")
                    for key in ("A", "B")}
        if adapters.keys() != expected:
            raise ValueError("adapter layer names mismatch")
        for name, layer in self.layers.items():
            for kind in ("slow", "fast"):
                module = getattr(layer, kind)
                module.load_state_dict({key: adapters[f"{name}.{kind}.{key}"] for key in ("A", "B")})
            layer.fast_enabled = True
            layer.fast.requires_grad_(True)
            layer.slow.requires_grad_(False)
        tree = unpack_tree(snapshot["optimizer.safetensors"], snapshot["optimizer.json"])
        self.fast_optimizer.load_state_dict(tree["fast"])
        self.slow_optimizer.load_state_dict(tree["slow"])
        self.fast_optimizer.zero_grad(set_to_none=True)
        self.slow_optimizer.zero_grad(set_to_none=True)
        torch.set_rng_state(tree["cpu_rng"])
        if tree["cuda_rng"]:
            if not torch.cuda.is_available() or len(tree["cuda_rng"]) != torch.cuda.device_count():
                raise ValueError("CUDA RNG topology mismatch; explicit migration required")
            torch.cuda.set_rng_state_all(tree["cuda_rng"])
        self.model.eval()

    def infer(self, observation, max_new_tokens=32):
        encoded = self.tokenizer(observation, return_tensors="pt", truncation=True,
                                 max_length=self.config.max_length).to(self.device)
        # Generic fast tokenizers may emit token_type_ids unsupported by causal LMs.
        encoded = {key: value for key, value in encoded.items()
                   if key in ("input_ids", "attention_mask")}
        self.model.eval()
        with torch.inference_mode():
            result = self.model.generate(**encoded, max_new_tokens=max_new_tokens,
                                         do_sample=False, use_cache=False,
                                         pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(result[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)

    def _batch(self, example):
        prompt = self.tokenizer.encode(example.prompt, add_special_tokens=False)
        target = self.tokenizer.encode(example.target, add_special_tokens=False)
        if self.tokenizer.eos_token_id is not None:
            target += [self.tokenizer.eos_token_id]
        if not prompt or not target or len(prompt) + len(target) > self.config.max_length:
            raise ValueError("empty or oversized training example; no silent target truncation")
        ids = torch.tensor([prompt + target], device=self.device)
        labels = ids.clone()
        labels[:, :len(prompt)] = -100
        return {"input_ids": ids, "labels": labels, "use_cache": False}

    def _logits(self, batch):
        return self.model(**batch).logits[:, :-1].float()

    @staticmethod
    def _kl(logits, teacher, mask):
        selected = logits[mask]
        return F.kl_div(F.log_softmax(selected, -1), F.softmax(teacher[mask], -1),
                        reduction="batchmean")

    def _train(self, examples, steps, kind):
        if not examples:
            raise ValueError("training examples required")
        batches = [self._batch(e) for e in examples]
        self.model.eval()  # No dropout: the before policy is a deterministic anchor.
        with torch.no_grad():
            teachers = [self._logits(batch).detach().cpu() for batch in batches]
        optimizer = self.fast_optimizer if kind == "fast" else self.slow_optimizer
        for layer in self.layers.values():
            layer.fast.requires_grad_(kind == "fast")
            layer.slow.requires_grad_(kind == "slow")
            if kind == "slow":
                layer.fast_enabled = False
        losses = []
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            for batch, teacher in zip(batches, teachers):
                output = self.model(**batch)
                logits = output.logits[:, :-1].float()
                mask = batch["labels"][:, 1:] != -100
                loss = (output.loss + self.config.anchor_kl * self._kl(logits, teacher.to(self.device), mask)) / len(batches)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                loss.backward()
                total += float(loss.detach().cpu())
            torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], 1.)
            optimizer.step()
            losses.append(total)
        if kind == "slow":
            for layer in self.layers.values():
                layer.fast.reset()
            self.fast_optimizer = self._optimizer("fast")
        for layer in self.layers.values():
            layer.fast_enabled = True
            layer.fast.requires_grad_(True)
            layer.slow.requires_grad_(False)
        optimizer.zero_grad(set_to_none=True)
        return {"losses": losses, "examples": len(examples), "trained_state": kind}

    def update_fast(self, examples, steps):
        return self._train(examples, steps, "fast")

    def consolidate(self, examples, steps):
        # Teacher is slow+fast; student sees slow alone, then fast is reset.
        return self._train(examples, steps, "slow")

    def unload(self):
        self.model = None
        self.layers.clear()
        self.fast_optimizer = self.slow_optimizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
