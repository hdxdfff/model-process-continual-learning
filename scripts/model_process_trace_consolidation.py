"""Train private transition weights on the same previously purchased supervision."""

from json import loads

import torch
from torch.nn import functional as F

from model_process import BaseRef
from scripts.model_process_numeric_cell import NumericalCell, WEIGHT_SHAPES, distribution, tensor
from scripts.model_process_protocol_factor import key


VERSION = "model-process-trace-consolidation-v1"
MODES = ("joint", "trace-only", "local")
MARGIN = 4.0


class TraceCell(NumericalCell):
    def __init__(self, seed, mode):
        if mode not in MODES:
            raise ValueError("unknown trace learning mode")
        super().__init__(seed, "shared-trace")
        self.mode = mode
        self.base_ref = BaseRef("trace-consolidation-cell", VERSION,
                                key([VERSION, self.base_ref.sha256, mode, MARGIN]))
        if mode == "local":
            self.optimizer = local_optimizer(self)

    def update_fast(self, examples, steps):
        if self.mode == "joint":
            return super().update_fast(examples, steps)
        return trace_update(self, examples, steps, local=self.mode == "local")

    def infer(self, observation):
        row = loads(observation)
        with torch.inference_mode():
            records = row.get("batch", [row])
            return [distribution(self.cells(item)[0]) for item in records]


def local_optimizer(model):
    groups = [{"params": [weight], "lr": MARGIN * WEIGHT_SHAPES[name][0]}
              for name, weight in model.weights.items()]
    groups.append({"params": model.codec.parameters(), "lr": .5})
    return torch.optim.SGD(groups)


def local_loss(states, expected):
    if "moves" in states:
        path = tensor(expected["residues"])
        return F.cross_entropy(states["moves"][torch.arange(len(path) - 1), path[:-1]], path[1:],
                               reduction="sum")
    selected, previous, take = (tensor(expected[k]) for k in ("selected", "previous", "take"))
    filters = F.cross_entropy(states["filter"], selected, reduction="sum")
    observed = states["reduce"][torch.arange(len(selected)), previous]
    reducers = (F.cross_entropy(observed, take, reduction="none") * selected).sum()
    return filters + reducers


def trace_update(model, examples, steps, *, local):
    if steps != 1:
        raise ValueError("one registered update")
    example, = examples
    row, target = loads(example.prompt), loads(example.target)
    assert row["task"]["task_id"] == target["id"] and row["scope"] == target["scope"]
    model.optimizer.zero_grad(set_to_none=True)
    belief, transitions = model.cells(row)
    trace = local_loss(transitions, target["trace"]) if local else model.trace_loss(
        transitions, target["trace"])
    binding = -model.code(row["scope"])[target["digit"], target["label"]].clamp_min(1e-12).log()
    loss = trace + .25 * binding
    assert bool(torch.isfinite(loss))
    loss.backward()
    model.optimizer.step()
    model.work += 1
    return {"steps": 1, "transition_rows": 4 if "moves" in transitions else 16,
            "loss": float(loss.detach()), "source": target["id"],
            "terminal_nll": float(-belief[target["digit"]].detach().clamp_min(1e-12).log())}
