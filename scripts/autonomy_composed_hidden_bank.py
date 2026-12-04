"""A fitted low-rank output adapter for the frozen Qwen contract representation."""

from pathlib import Path
from sys import stdin, stdout


SLOTS = 12
WIDTH = 24
RANK = 2
FEATURES = 7
FAST = SLOTS


class HiddenBank:
    def __init__(self, model):
        import torch
        from torch import nn

        from model_process.neural import base_fingerprint
        from model_process.records import BaseRef
        from scripts.probe_factorial_bottleneck import QWEN2, get_backend

        self.torch = torch
        self.backbone = get_backend(model)
        self.backbone.model.requires_grad_(False)
        self.model_ref = BaseRef("Qwen/Qwen3.5-2B", QWEN2, base_fingerprint(self.backbone.model)).to_dict()
        dimension = self.backbone.model.config.text_config.hidden_size

        class RankAdapter(nn.Module):
            def __init__(self):
                super().__init__()
                self.input = nn.Parameter(torch.zeros((SLOTS + 1, RANK, dimension), device="cuda"))
                self.output = nn.Parameter(torch.zeros((SLOTS + 1, RANK, WIDTH * FEATURES), device="cuda"))

            def forward(self, hidden, position, erased=False):
                coefficients = self.output[position]
                if erased:
                    coefficients = torch.zeros_like(coefficients)
                return ((hidden @ self.input[position].T) @ coefficients).mean(dim=0).reshape(WIDTH, FEATURES)

        self.adapter = RankAdapter()
        self.backbone.model.add_module("contract_rank_adapter", self.adapter)
        self.reset()

    def reset(self):
        with self.torch.no_grad():
            self.adapter.input.zero_()
            self.adapter.output.zero_()
        self.active = None
        self.slots = [None] * SLOTS
        self.features = {}
        # Actual transformer forwards, tokens, least-squares writes, and adapter reads.
        self.bill = [0, 0, 0, 0]
        return True

    def charge_parameter_count(self):
        return sum(p.numel() for p in self.adapter.parameters())

    def hidden(self, scope):
        from scripts.run_autonomy_composed_ordinal_lora import addresses

        names, _, version = scope.partition(":")
        assert version.isdecimal()
        encoded = []
        for sentence in addresses(names.split("/")):
            prompt = self.backbone.prompt(f"Public contract version {version}. {sentence}")
            ids = self.backbone.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
            ids = ids.to("cuda")
            with self.torch.no_grad():
                result = self.backbone.model(input_ids=ids, use_cache=False, output_hidden_states=True,
                                             logits_to_keep=1)
                vector = result.hidden_states[-1][0, -1].float()
                encoded.append(self.torch.nn.functional.normalize(vector, dim=0))
            self.bill[0] += 1
            self.bill[1] += ids.numel()
        return self.torch.stack(encoded)

    def read(self, scope, slot, erased=False):
        import numpy as np

        with self.torch.no_grad():
            projected = self.adapter(self.features[scope], slot, erased)
            self.bill[3] += 1
            return np.round(projected.cpu().numpy().astype(np.float64), 6).tolist()

    def start(self, scope):
        assert self.active is None and scope not in self.features
        self.active = scope
        features = self.hidden(scope)
        self.features[scope] = features
        with self.torch.no_grad():
            vectors, _ = self.torch.linalg.qr(features.double().T, mode="reduced")
            self.adapter.input[FAST].copy_(vectors.T)
            self.adapter.output[FAST].zero_()
        return self.read(scope, FAST)

    def fit(self, support):
        torch = self.torch
        target = torch.tensor(support, dtype=torch.float64, device="cuda")
        assert tuple(target.shape) == (WIDTH, FEATURES) and torch.isfinite(target).all()
        with torch.no_grad():
            # Full-rank on the two public Qwen representations. This is an exact
            # least-squares update of the output factor, with the input basis fixed.
            design = self.features[self.active].double() @ self.adapter.input[FAST].double().T
            assert float(torch.linalg.cond(design)) < 1024.
            target = target.reshape(1, -1).expand(RANK, -1)
            coefficients = torch.linalg.solve(design, target.contiguous())
            self.adapter.output[FAST].copy_(coefficients)
            self.bill[2] += 1
        actual = self.read(self.active, FAST)
        error = (torch.tensor(actual, device="cuda", dtype=torch.float64).flatten() - target[0]).abs().max()
        assert float(error) <= 2.e-5
        return {"support": actual, "max_error": round(float(error), 8)}

    def release(self, slot):
        assert self.active is not None and 0 <= slot < SLOTS
        scope = self.active
        previous = self.slots[slot]
        if previous is not None:
            del self.features[previous]
        with self.torch.no_grad():
            self.adapter.input[slot].copy_(self.adapter.input[FAST])
            self.adapter.output[slot].copy_(self.adapter.output[FAST])
            self.adapter.input[FAST].zero_()
            self.adapter.output[FAST].zero_()
        self.slots[slot] = scope
        self.active = None
        return {"support": self.read(scope, slot), "evicted": previous, "slots": self.slots.copy()}

    def audit(self, erased):
        assert self.active is None
        return {scope: self.read(scope, slot, erased) for slot, scope in enumerate(self.slots) if scope is not None}

    def save(self, directory):
        from safetensors.torch import save

        from scripts.autonomy_dual_project_isolated import durable
        from scripts.verify_autonomy_verified_value_replay import sha

        assert self.active is None
        directory.mkdir()
        tensor_path = directory / "adapter.safetensors"
        with tensor_path.open("xb") as out:
            out.write(save({"input": self.adapter.input.detach().cpu(), "output": self.adapter.output.detach().cpu(),
                            "cpu_rng": self.torch.get_rng_state(), "cuda_rng": self.torch.cuda.get_rng_state()}))
        meta = directory / "route.json"
        durable(meta, {"slots": self.slots, "base": self.model_ref, "optimizer": "closed-form"})
        return {path.name: sha(path) for path in (tensor_path, meta)}

    def restore(self, directory):
        from safetensors.torch import load

        from scripts.verify_autonomy_verified_value_replay import read

        self.reset()
        metadata = read(directory / "route.json")
        assert metadata["base"] == self.model_ref and metadata["optimizer"] == "closed-form"
        self.slots = metadata["slots"]
        restored = load((directory / "adapter.safetensors").read_bytes())
        with self.torch.no_grad():
            for key in ("input", "output"):
                getattr(self.adapter, key).copy_(restored[key])
                assert self.torch.equal(getattr(self.adapter, key).cpu(), restored[key])
        self.torch.set_rng_state(restored["cpu_rng"])
        self.torch.cuda.set_rng_state(restored["cuda_rng"])
        for scope in self.slots:
            if scope is not None:
                self.features[scope] = self.hidden(scope)
        return self.audit(False)


def worker(model, checkpoints, denied):
    from scripts.autonomy_dual_project_isolated import receive, send

    for path in denied:
        try:
            path.read_bytes()
        except PermissionError:
            continue
        raise RuntimeError("isolated model could read sealed evaluation input")
    bank = HiddenBank(model)
    send(stdout, {"base": bank.model_ref, "parameters": bank.charge_parameter_count(), "denied": len(denied)})
    while request := receive(stdin):
        action = request["op"]
        if action == "reset":
            value = bank.reset()
        elif action == "start":
            value = bank.start(request["scope"])
        elif action == "fit":
            value = bank.fit(request["support"])
        elif action == "commit":
            value = bank.release(request["slot"])
        elif action == "audit":
            value = bank.audit(request["erase"])
        elif action in ("save", "restore"):
            name = request["name"]
            assert name != "" and all(c in "1234567890abcdefghijklmnopqrstuvwxyz-" for c in name)
            path = checkpoints / name
            value = bank.save(path) if action == "save" else bank.restore(path)
        else:
            raise ValueError(f"unknown rank adapter operation {action}")
        send(stdout, {"reply": value, "cost": bank.bill.copy(),
                      "peak": bank.torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--deny", type=Path, action="append", default=[])
    options = parser.parse_args()
    worker(options.model, options.checkpoints, options.deny)
