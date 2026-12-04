"""Physically reconstruct public Qwen input bases; persist only private output factors."""

from collections import OrderedDict
from pathlib import Path
from sys import stdin, stdout

import numpy as np

from scripts.autonomy_composed_hidden_bank import FEATURES, RANK, WIDTH, HiddenBank
from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.verify_autonomy_verified_value_replay import read, sha


CAPACITY = 20
WORKING = CAPACITY
VALUES_PER_FACTOR = RANK * WIDTH * FEATURES
PARAMETERS = (CAPACITY + 1) * VALUES_PER_FACTOR
PUBLIC_BASIS = RANK * 2048
PUBLIC_CACHE = 8


class OutputFactorBank:
    hidden = HiddenBank.hidden

    def __init__(self, model):
        import torch
        from torch import nn

        from model_process.neural import base_fingerprint
        from model_process.records import BaseRef
        from scripts.probe_factorial_bottleneck import QWEN2, get_backend

        self.torch = torch
        self.backbone = get_backend(model)
        self.backbone.model.requires_grad_(False)
        self.base = BaseRef("Qwen/Qwen3.5-2B", QWEN2, base_fingerprint(self.backbone.model)).to_dict()
        assert RANK * self.backbone.model.config.text_config.hidden_size == PUBLIC_BASIS

        class OutputFactors(nn.Module):
            def __init__(self):
                super().__init__()
                self.factor = nn.Parameter(torch.zeros((CAPACITY + 1, RANK, WIDTH * FEATURES), device="cuda"))

            def forward(self, design, slot, erased=False):
                weights = self.factor[slot]
                if erased:
                    weights = torch.zeros_like(weights)
                return (design @ weights).mean(dim=0).reshape(WIDTH, FEATURES)

        self.adapter = OutputFactors()
        self.backbone.model.add_module("contract_output_factors", self.adapter)
        self.reset()

    def reset(self):
        with self.torch.no_grad():
            self.adapter.factor.zero_()
        self.slots = [None] * CAPACITY
        self.active = None
        self.design = None
        self.public_cache = OrderedDict()
        # Backbone forwards, input tokens, factor writes and reads, old recalls, old cache misses.
        self.bill = [0,0,0,0,0,0]
        return True

    def design_for(self, scope):
        """Keep the 2x2 projected design; the public input basis is regenerated per scope."""
        h = self.hidden(scope)
        torch = self.torch
        with torch.no_grad():
            basis = torch.linalg.qr(h.double().T,mode="reduced")[0].T.float()
            return h @ basis.T, h.double() @ basis.double().T

    def online_design(self, scope):
        if scope in self.public_cache:
            self.public_cache.move_to_end(scope)
        else:
            self.public_cache[scope] = self.design_for(scope)
            if len(self.public_cache)>PUBLIC_CACHE:
                self.public_cache.popitem(last=False)
        return self.public_cache[scope]

    def predict(self, design, slot, erased=False):
        with self.torch.no_grad():
            outputs = self.adapter(design,slot,erased)
            self.bill[3] += 1
            return np.round(outputs.cpu().numpy().astype(np.float64),6).tolist()

    def start(self, scope):
        assert self.active is None and scope not in self.slots
        self.active = scope
        self.design = self.online_design(scope)
        assert not self.torch.count_nonzero(self.adapter.factor[WORKING])
        return self.predict(self.design[0],WORKING)

    def fit(self, support):
        torch = self.torch
        target = torch.tensor(support,device="cuda",dtype=torch.float64)
        assert self.active is not None and tuple(target.shape)==(WIDTH,FEATURES) and torch.isfinite(target).all()
        with torch.no_grad():
            assert float(torch.linalg.cond(self.design[1])) < 1024.
            outcome = target.reshape(1,-1).expand(RANK,-1)
            fitted = torch.linalg.solve(self.design[1],outcome.contiguous())
            self.adapter.factor[WORKING].copy_(fitted)
            self.bill[2] += 1
        value = self.predict(self.design[0],WORKING)
        error = float(np.max(np.abs(np.asarray(value) - np.asarray(support))))
        assert error<=2e-5
        return {"support":value,"max_error":round(error,8)}

    def recall(self, scope):
        assert self.active is not None and scope != self.active and scope in self.slots
        self.bill[4] += 1
        self.bill[5] += int(scope not in self.public_cache)
        design,_ = self.online_design(scope)
        return self.predict(design,self.slots.index(scope))

    def commit(self, slot):
        assert self.active is not None and 0<=slot<CAPACITY
        old = self.slots[slot]
        with self.torch.no_grad():
            self.adapter.factor[slot].copy_(self.adapter.factor[WORKING])
            self.adapter.factor[WORKING].zero_()
        value = self.predict(self.design[0],slot)
        self.slots[slot] = self.active
        self.active = self.design = None
        return {"support":value,"evicted":old,"slots":self.slots.copy()}

    def audit(self):
        assert self.active is None and self.design is None
        readouts, erased = {}, {}
        for position, scope in enumerate(self.slots):
            if scope is not None:
                design,_ = self.design_for(scope)
                readouts[scope] = self.predict(design,position)
                erased[scope] = self.predict(design,position,erased=True)
        return {"readouts":readouts,"erased":erased}

    def save(self, directory):
        from safetensors.torch import save

        assert self.active is None and self.design is None
        directory.mkdir()
        path = directory/"factor.safetensors"
        with path.open("xb") as stream:
            stream.write(save({"output":self.adapter.factor.detach().cpu(),
                               "cpu_rng":self.torch.get_rng_state(),"cuda_rng":self.torch.cuda.get_rng_state()}))
        route = directory/"route.json"
        durable(route,{"base":self.base,"capacity":CAPACITY,"slots":self.slots,"optimizer":"closed-form"})
        return {p.name:sha(p) for p in (path,route)}

    def restore(self, directory):
        from safetensors.torch import load

        self.reset()
        meta = read(directory/"route.json")
        slots = meta["slots"]
        assert meta == {"base":self.base,"capacity":CAPACITY,"slots":slots,"optimizer":"closed-form"}
        assert len(slots)==CAPACITY and len(set(v for v in slots if v is not None))==sum(v is not None for v in slots)
        data = load((directory/"factor.safetensors").read_bytes())
        output = data["output"]
        assert output.shape==self.adapter.factor.shape and not self.torch.count_nonzero(output[WORKING])
        with self.torch.no_grad():
            self.adapter.factor.copy_(output)
            assert self.torch.equal(self.adapter.factor.detach().cpu(),output)
        self.torch.set_rng_state(data["cpu_rng"])
        self.torch.cuda.set_rng_state(data["cuda_rng"])
        self.slots = slots
        return slots.copy()


def worker(model, checkpoints, denied):
    for path in denied:
        try:
            path.read_bytes()
        except PermissionError:
            continue
        raise RuntimeError("isolated model worker saw sealed evidence")
    bank=OutputFactorBank(model)
    send(stdout,{"base":bank.base,"parameters":bank.adapter.factor.numel(),"denied":len(denied)})
    while request := receive(stdin):
        action = request["op"]
        if action=="reset":
            value = bank.reset()
        elif action=="start":
            value = bank.start(request["scope"])
        elif action=="recall":
            value = bank.recall(request["scope"])
        elif action=="fit":
            value = bank.fit(request["support"])
        elif action=="commit":
            value = bank.commit(request["slot"])
        elif action=="audit":
            value = bank.audit()
        elif action in ("save","restore"):
            name = request["name"]
            assert name and all(c in "0123456789abcdefghijklmnopqrstuvwxyz-" for c in name)
            target = checkpoints/name
            value = bank.save(target) if action=="save" else bank.restore(target)
        else:
            raise ValueError(f"unknown compact factor command {action}")
        send(stdout,{"reply":value,"cost":bank.bill.copy(),"peak":bank.torch.cuda.max_memory_allocated()})


if __name__=="__main__":
    from argparse import ArgumentParser

    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--checkpoints",type=Path,required=True)
    parser.add_argument("--deny",type=Path,action="append",default=[])
    args=parser.parse_args()
    worker(args.model,args.checkpoints,args.deny)
