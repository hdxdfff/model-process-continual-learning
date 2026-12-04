"""Physical parameter readout and authenticated receipt updates for Qwen factors."""

from argparse import ArgumentParser
from pathlib import Path
from sys import stdin, stdout

from scripts.autonomy_composed_output_factors import CAPACITY, OutputFactorBank, PARAMETERS, WIDTH, WORKING
from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.verify_autonomy_verified_value_replay import read, sha


WEIGHT_COUNT = (CAPACITY + 1) * WIDTH
TOTAL_SCALARS = PARAMETERS + WEIGHT_COUNT


class WeightedBank(OutputFactorBank):
    def __init__(self, model):
        super().__init__(model)
        torch = self.torch
        self.adapter.register_parameter("mass", torch.nn.Parameter(
            torch.full((CAPACITY + 1, WIDTH), 1. / WIDTH, dtype=torch.float64, device="cuda"),
            requires_grad=False,
        ))
        self.reset()

    def reset(self):
        super().reset()
        if hasattr(self.adapter, "mass"):
            with self.torch.no_grad():
                self.adapter.mass.fill_(1. / WIDTH)
        self.bill.extend((0, 0, 0, 0))
        return True

    def fit(self, support):
        value = super().fit(support)
        with self.torch.no_grad():
            self.adapter.mass[WORKING].fill_(1. / WIDTH)
        return value

    def read_slot(self, scope):
        if scope == self.active:
            return WORKING, self.design[0]
        self.bill[4] += 1
        self.bill[5] += int(scope not in self.public_cache)
        return self.slots.index(scope), self.online_design(scope)[0]

    def decoded(self, scope, fields, offsets, codes):
        torch = self.torch
        slot, design = self.read_slot(scope)
        with torch.no_grad():
            coeff = torch.round(self.adapter(design, slot).double() * 1.e6) / 1.e6
            rows = torch.as_tensor(fields, dtype=torch.double, device=coeff.device)
            ties = torch.as_tensor(offsets, dtype=torch.double, device=coeff.device)
            labels = torch.as_tensor(codes, dtype=torch.long, device=coeff.device)
            assert rows.shape == (6, coeff.shape[1]) and ties.shape == labels.shape == (6,)
            row = (rows @ coeff.T - ties[:, None]).argmax(dim=0)
        self.bill[3] += 1
        return slot, labels[row]

    def vote(self, scope, fields, offsets, codes):
        torch = self.torch
        slot, winners = self.decoded(scope, fields, offsets, codes)
        with torch.no_grad():
            agree = winners[None, :] == torch.arange(6, device=winners.device)[:, None]
            probability = (agree * self.adapter.mass[slot][None, :]).sum(dim=-1)
            answer = (probability * 1.e11).round().argmax()
        self.bill[6] += 1
        return int(answer.item())

    def observe(self, scope, fields, offsets, codes, answer, bit, error, power, enable):
        torch = self.torch
        assert 0. < error < .5 and power in (.5, 1.) and type(bit) is bool and type(enable) is bool
        slot, labels = self.decoded(scope, fields, offsets, codes)
        mass = self.adapter.mass[slot]
        expected = labels == answer
        changes = bool(expected.any().item()) and not bool(expected.all().item())
        assert (slot == WORKING) == (power == 1.)
        with torch.no_grad():
            p = error + (1. - 2. * error) * float((mass * expected).sum().item())
            if enable and (slot == WORKING or changes):
                penalty = torch.where(expected == bit, torch.full_like(mass, 1. - error),
                                      torch.full_like(mass, error)).pow(power)
                new = mass * penalty
                mass.copy_(new / new.sum())
                self.bill[8 if slot == WORKING else 9] += 1
            value = mass.detach().cpu().tolist()
        self.bill[7] += 1
        return {"mass": value, "posterior_probability": p, "informative": changes}

    def commit(self, slot):
        result = super().commit(slot)
        with self.torch.no_grad():
            self.adapter.mass[slot].copy_(self.adapter.mass[WORKING])
            self.adapter.mass[WORKING].fill_(1. / WIDTH)
        return result | {"mass": self.adapter.mass[slot].detach().cpu().tolist()}

    def audit(self):
        result = super().audit()
        masses = {scope: self.adapter.mass[slot].detach().cpu().tolist()
                  for slot, scope in enumerate(self.slots) if scope is not None}
        return result | {"mass": masses}

    def save(self, directory):
        from safetensors.torch import save

        assert self.active is None and self.design is None
        directory.mkdir()
        path = directory / "weighted.safetensors"
        with path.open("xb") as stream:
            stream.write(save({"output": self.adapter.factor.detach().cpu(),
                               "mass": self.adapter.mass.detach().cpu(),
                               "cpu_rng": self.torch.get_rng_state(), "cuda_rng": self.torch.cuda.get_rng_state()}))
        route = directory / "route.json"
        durable(route, {"base": self.base, "capacity": CAPACITY, "slots": self.slots, "weights": WEIGHT_COUNT})
        return {p.name: sha(p) for p in (path, route)}

    def restore(self, directory):
        from safetensors.torch import load

        self.reset()
        state = read(directory / "route.json")
        slots = state["slots"]
        assert state == {"base": self.base, "capacity": CAPACITY, "slots": slots, "weights": WEIGHT_COUNT}
        assert len(slots) == CAPACITY and len(set(s for s in slots if s is not None)) == sum(s is not None for s in slots)
        data = load((directory / "weighted.safetensors").read_bytes())
        assert data["output"].shape == self.adapter.factor.shape and data["mass"].shape == self.adapter.mass.shape
        assert not self.torch.count_nonzero(data["output"][WORKING]) and (data["mass"] > 0).all()
        with self.torch.no_grad():
            for key, tensor in (("output", self.adapter.factor), ("mass", self.adapter.mass)):
                tensor.copy_(data[key])
                assert self.torch.equal(tensor.detach().cpu(), data[key])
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
        raise RuntimeError("model worker can read a sealed evaluator file")
    bank = WeightedBank(model)
    send(stdout, {"base": bank.base, "parameters": TOTAL_SCALARS, "denied": len(denied)})
    commands = {name: getattr(bank, name) for name in ("reset", "start", "fit", "vote", "observe", "commit", "audit")}
    while request := receive(stdin):
        action = request.pop("op")
        if action in ("save", "restore"):
            name = request.pop("name")
            assert not request and name and all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in name)
            result = getattr(bank, action)(checkpoints / name)
        else:
            result = commands[action](**request)
        send(stdout, {"reply": result, "cost": bank.bill.copy(), "peak": bank.torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--deny", type=Path, action="append", default=[])
    args = parser.parse_args()
    worker(args.model, args.checkpoints, args.deny)
