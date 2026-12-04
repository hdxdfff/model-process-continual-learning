"""Differentiable finite-state cells learned from delayed numerical receipts."""

from json import loads

import torch
from safetensors.torch import load, save
from torch import nn
from torch.nn import functional as F

from model_process import BaseRef
from model_process.neural import pack_tree, unpack_tree
from model_process.store import canonical
from scripts.model_process_protocol_factor import key


VERSION = "model-process-numerical-transitions-v1"
ARMS = ("shared-trace", "position-trace", "shared-terminal", "frozen")
DSL = ("ADD", "SUB", "MUL")
FILTER = ("EQ", "GE")
REDUCE = ("MAX", "MIN")
EMPTY = 12
SCOPES = 20
WEIGHT_SHAPES = {"arithmetic": (4, 3, 4, 4, 4), "predicate": (8, 2, 9, 2), "reducer": (8, 2, 24, 2)}


def inputs(item):
    """Decode only visible syntax. Numerical semantics live in the cells."""
    task = item["task"]
    text = task["body"]
    if task["protocol"] == "json":
        fields = loads(text)
    else:
        head, *rows = (line.split() for line in text.splitlines())
        if task["domain"] == "dsl":
            fields = [int(head[1]), [(name, int(arg)) for name, arg in rows]]
        else:
            fields = [*head[:2], int(head[2]), [tuple(map(int, row)) for row in rows]]
    if task["domain"] == "dsl":
        start, ops = fields
        return "dsl", (start % 4, [(DSL.index(op), arg % 4) for op, arg in ops])
    op, predicate, boundary, pairs = fields
    return "table", (REDUCE.index(op), FILTER.index(predicate), [(k-boundary+4, v) for k,v in pairs])


def vector(index, choices):
    return F.one_hot(torch.as_tensor(index), choices).to(torch.float64)


def tensor(values):
    return torch.tensor(values, dtype=torch.long)


def distribution(values):
    return [round(p, 12) for p in values.detach().tolist()]


class NumericalCell:
    def __init__(self, seed, arm):
        if arm not in ARMS:
            raise ValueError("unregistered numerical architecture")
        self.arm = arm
        self.base_ref = BaseRef("numerical-transition-cell", VERSION,
            key([VERSION, WEIGHT_SHAPES, SCOPES, seed, arm, "float64", .28, .5]))
        random = torch.Generator().manual_seed(seed)
        self.weights = nn.ParameterDict()
        self.routes = {}
        for name, (slots, *shape) in WEIGHT_SHAPES.items():
            weights = .025*torch.randn(shape, generator=random, dtype=torch.float64)
            self.weights[name] = nn.Parameter(weights.expand(slots, *shape).clone())
            self.routes[name] = (torch.eye(slots, dtype=torch.float64) if arm == "position-trace"
                                 else torch.full((slots, slots), 1.0/slots, dtype=torch.float64))
        self.codec = nn.ParameterList([nn.Parameter(torch.zeros((4, 4), dtype=torch.float64)) for _ in range(SCOPES)])
        self.optimizer = torch.optim.AdamW([
            {"params": self.weights.parameters(), "lr": .28},
            {"params": self.codec.parameters(), "lr": .5},
        ], weight_decay=0)
        self.work = 0

    def bank(self, name):
        weights = self.weights[name]
        # The very same contraction runs with mean routing or position routing.
        return (self.routes[name] @ weights.flatten(1)).reshape(weights.shape)

    def cells(self, item):
        domain, parts = inputs(item)
        if domain == "dsl":
            start, program = parts
            slots = len(program)
            assert slots == WEIGHT_SHAPES["arithmetic"][0]
            ops, args = map(tensor, zip(*program, strict=True))
            weights = self.bank("arithmetic")
            matrices = weights[torch.arange(slots), ops, args]
            belief = vector(start, 4)
            for step in matrices.softmax(-1):
                belief = belief @ step
            return belief, {"moves": matrices}
        reducer, predicate, rows = parts
        assert len(rows) == WEIGHT_SHAPES["predicate"][0]
        tests, values = map(tensor, zip(*rows, strict=True))
        slots = torch.arange(len(rows))
        filters = self.bank("predicate")[slots, predicate, tests]
        prior = torch.arange(EMPTY)
        comparisons = torch.cat((values[:, None]-prior+11, torch.full((len(rows), 1), 23)), dim=1)
        reductions = self.bank("reducer")[slots[:, None], reducer, comparisons]
        belief = vector(EMPTY, EMPTY+1)
        for match, actions, value in zip(filters.softmax(-1)[:, 1], reductions.softmax(-1)[:, :, 1], values, strict=True):
            take = match*actions
            belief = belief*(1-take) + vector(value, EMPTY+1)*(belief @ take)
        digits = torch.cat((torch.arange(EMPTY) % 4, torch.zeros(1, dtype=torch.long)))
        return belief @ F.one_hot(digits, 4).to(torch.float64), {"filter": filters, "reduce": reductions}

    def code(self, scope):
        log = self.codec[scope]
        for _ in range(6):
            log = log-torch.logsumexp(log, dim=-1, keepdim=True)
            log = log-torch.logsumexp(log, dim=-2, keepdim=True)
        return log.softmax(-1)

    def infer(self, observation):
        item = loads(observation)
        with torch.inference_mode():
            belief, _ = self.cells(item)
            code = self.code(item["scope"])
            return {"digit": distribution(belief), "code": distribution(belief @ code),
                    "binding": [distribution(row) for row in code]}

    def trace_loss(self, states, target):
        if "moves" in states:
            visits = tensor(target["residues"])
            steps = states["moves"]
            return F.cross_entropy(steps[torch.arange(len(steps)), visits[:-1]], visits[1:])
        mask, visits, taken = (tensor(target[k]) for k in ("selected", "previous", "take"))
        gate = F.cross_entropy(states["filter"], mask)
        reduct = states["reduce"][torch.arange(len(mask)), visits]
        reducer = (F.cross_entropy(reduct, taken, reduction="none")*mask).sum()/mask.sum().clamp_min(1)
        return (gate+reducer)*.5

    def update_fast(self, examples, steps):
        if steps != 1 or self.arm == "frozen":
            raise ValueError("this mechanism uses one registered update")
        example, = examples
        item, target = loads(example.prompt), loads(example.target)
        assert item["scope"] == target["scope"] and item["task"]["task_id"] == target["id"]
        self.optimizer.zero_grad(set_to_none=True)
        p, transitions = self.cells(item)
        trace = self.trace_loss(transitions, target["trace"])
        final = -p[target["digit"]].clamp_min(1.e-12).log()
        binding = -self.code(item["scope"])[target["digit"], target["label"]].clamp_min(1.e-12).log()
        weight = 0.0 if self.arm == "shared-terminal" else .75
        loss = (1-weight)*final + weight*trace + .25*binding
        assert bool(torch.isfinite(loss))
        loss.backward()
        self.optimizer.step()
        self.work += 1
        return {"steps": 1, "transition_rows": 4 if "moves" in transitions else 16,
                "loss": float(loss.detach()), "terminal_nll": float(final.detach()), "trace_nll": float(trace.detach()),
                "binding_nll": float(binding.detach()), "source": target["id"]}

    def snapshot(self):
        state = {"cell."+name: value.detach().contiguous() for name,value in self.weights.items()}
        state.update({"codec."+str(i): value.detach().contiguous() for i,value in enumerate(self.codec)})
        moments, tree = pack_tree(self.optimizer.state_dict())
        return {"weights.safetensors": save(state), "optimizer.safetensors": moments,
                "optimizer.json": tree, "state.json": canonical({"arm": self.arm, "updates": self.work})}

    def restore(self, snapshot):
        meta = loads(snapshot["state.json"])
        assert meta["arm"] == self.arm and type(meta["updates"]) is int
        state = load(snapshot["weights.safetensors"])
        with torch.no_grad():
            for name, weight in self.weights.items():
                weight.copy_(state.pop("cell."+name))
            for i, weight in enumerate(self.codec):
                weight.copy_(state.pop("codec."+str(i)))
        assert not state
        self.optimizer.load_state_dict(unpack_tree(snapshot["optimizer.safetensors"], snapshot["optimizer.json"]))
        self.optimizer.zero_grad(set_to_none=True)
        self.work = meta["updates"]

    def unload(self):
        self.optimizer = None
        self.weights = None
        self.codec = None
