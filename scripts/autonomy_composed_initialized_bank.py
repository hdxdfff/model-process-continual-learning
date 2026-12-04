"""Run the weighted CUDA bank with an optional positive initial simplex mass."""

from argparse import ArgumentParser
from pathlib import Path
from sys import stdin, stdout

from scripts.autonomy_composed_output_factors import WIDTH, WORKING
from scripts.autonomy_composed_weighted_output_factors import TOTAL_SCALARS, WeightedBank
from scripts.autonomy_dual_project_isolated import receive, send


class InitializedBank(WeightedBank):
    def fit(self, support, initial_mass=None):
        if initial_mass is not None:
            assert len(initial_mass) == WIDTH and min(initial_mass) > 0.
            assert abs(sum(initial_mass) - 1.) < 1e-12
        value = super().fit(support)
        if initial_mass is not None:
            with self.torch.no_grad():
                active = self.adapter.mass[WORKING]
                active.copy_(self.torch.as_tensor(initial_mass, dtype=active.dtype, device=active.device))
        return value


def worker(model, checkpoints, denied):
    for path in denied:
        try:
            path.read_bytes()
        except PermissionError:
            continue
        raise RuntimeError("model worker can read a sealed evaluator file")
    bank = InitializedBank(model)
    send(stdout, {"base": bank.base, "parameters": TOTAL_SCALARS, "denied": len(denied)})
    commands = {name: getattr(bank, name) for name in ("reset", "start", "fit", "vote", "observe", "commit", "audit")}
    while request := receive(stdin):
        action = request.pop("op")
        if action in ("save", "restore"):
            name = request.pop("name")
            assert not request and name and all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in name)
            value = getattr(bank, action)(checkpoints / name)
        else:
            value = commands[action](**request)
        send(stdout, {"reply": value, "cost": bank.bill.copy(), "peak": bank.torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--deny", type=Path, action="append", default=[])
    args = parser.parse_args()
    worker(args.model, args.checkpoints, args.deny)
