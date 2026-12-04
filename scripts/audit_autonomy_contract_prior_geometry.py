"""Compare a lawful archived-shape estimate with judge-only geometry on fixed paths."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

from scripts.audit_autonomy_contract_prior import NAMES as ORIGINAL, Shadow, groups
from scripts.autonomy_composed_finite_prior import MARGINAL
from scripts.autonomy_composed_posterior import BASE_WIDTH
from scripts.autonomy_composed_rank import DIM, PERIOD, RANK, SIDES
from scripts.autonomy_composed_receipt_model import MIXED, ReceiptLearner
from scripts.autonomy_composed_transfer import trace_match
from scripts.autonomy_contract_prior_ablation import REFERENCE, describe, intervene
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_hidden_rank_bank import MID, binding
from scripts.run_autonomy_physical_reserved_write import ARMS, inputs
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_physical_late_receipts import Trace
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


JOINT = "shared-carry"
ALTERNATIVE = "archive-weighted-rank"
ORACLE = "judge-only-geometry"
MODES = (REFERENCE, JOINT, ALTERNATIVE, ORACLE)
NAMES = ("physical", *(f"{x}:{y}" for x in MODES for y in ("full", "24")))
BOOTSTRAP = 401053257
MIN_HISTORY = 5


def archive_shape(bank, shared):
    """Restore uncertainty from the lawful compressed rows before fitting a shared span."""
    outer = np.zeros((DIM, DIM))
    for _, packed, scale, quantized_mass in bank.values():
        points = packed.astype(float) * scale
        mass = quantized_mass.astype(float) / 15.
        mean = mass @ points
        signal = float(mean @ mean)
        if signal:
            variance = float(mass @ ((points - mean) ** 2).sum(axis=1))
            reliability = signal / (signal + variance + .25 * BASE_WIDTH ** 2)
            outer += reliability * np.outer(mean, mean) / signal
    values, axes = np.linalg.eigh(outer)
    if not float(values[-RANK:].sum()) > 1e-10:
        return shared
    span = (axes[:, -RANK:] * values[-RANK:]) @ axes[:, -RANK:].T
    adjusted = .8 * trace_match(span, DIM * BASE_WIDTH ** 2) + .2 * BASE_WIDTH ** 2 * np.eye(DIM)
    return np.round(.45 * shared + .55 * adjusted, 8)


def judge_covariance(seed, nonce):
    """Return only the hidden span moment for an explicitly privileged diagnostic arm."""
    hidden = Random(f"compose-rank-hidden-v1:{seed}:{nonce}")
    for _ in range(2 * SIDES * RANK):
        hidden.choice((-2, -1, 1, 2))
    basis = np.asarray([[hidden.choice((-2, -1, 1, 2)) for _ in range(DIM)] for _ in range(RANK)])
    scale = MARGINAL / 90.
    basis = basis * scale
    pulse = (18. / DIM) * np.diag(scale ** 2)
    return np.round(trace_match(6.25 * (basis.T @ basis) + pulse, DIM * BASE_WIDTH ** 2), 8)


def reset_shape(learner, shape):
    intervene(learner, JOINT)
    learner.chol = np.linalg.cholesky(shape)
    noise = learner.rng(0).normal(size=learner.points.shape)
    learner.points = np.round(learner.prior_mean + noise @ learner.chol.T, 8)


class Probe(Shadow):
    def __init__(self, *args, judge):
        super().__init__(*args)
        self.judge = judge
        self.geometry = []

    def start(self, era, card):
        super().start(era, card)
        if not self.variants:
            return
        options = {mode: self.variants[mode] for mode in (REFERENCE, JOINT)}
        initial = self.learner.save()
        for mode, shape in ((ALTERNATIVE, archive_shape(self.learner.bank, self.learner.shared)
                             if era >= MIN_HISTORY else self.learner.shared),
                            (ORACLE, self.judge if era >= MIN_HISTORY else self.learner.shared)):
            learner = ReceiptLearner(self.seed, self.recipe["price"], MIXED)
            learner.restore(initial)
            reset_shape(learner, shape)
            options[mode] = learner
        self.variants = options
        self.geometry.append([era, {mode: describe(a)["shape"] for mode, a in options.items()}])


def run_history(root, cfg, draw, capture, held):
    seed = held["seed"]
    fixture = binding(draw, seed)
    judge = judge_covariance(seed, draw["nonce"])
    batches = {}
    reference_names = ("physical", *(f"{x}:{q}" for x in (REFERENCE, JOINT) for q in ("full", "24")))
    keep = [ORIGINAL.index(x) for x in reference_names]
    for arm in ARMS:
        previous = None
        scored, extra = [], []
        for half in (0, 1):
            f = root / f"run-{seed}-{arm}-{half}.json.gz"
            assert sha(f) == capture["records"][f.name]
            source = load_gzip(f)
            trace = Trace(source)
            agent = Probe(seed, arm, *fixture, cfg, trace, judge=judge)
            if previous is None:
                assert agent.call("reset") is True
            else:
                agent.restore(previous["state"])
                assert agent.call("restore", name=f"{seed}-{arm}-{MID}") == agent.slots
                assert agent.call("audit") == previous["audit"]
            for t in range(half * MID, (half + 1) * MID):
                agent.step(t)
            assert agent.rows == source["rows"] and agent.events == source["events"]
            assert agent.actions == source["actions"] and agent.allocations == source["allocations"]
            assert agent.checkpoint() == source["state"] and agent.call("audit") == source["audit"]
            assert agent.call("save", name=f"{seed}-{arm}-{(half + 1) * MID}") == source["weights"]
            trace.complete()
            scored.extend([t, source["rows"][t - half * MID][2], pred] for t, pred in agent.rows_for_audit)
            extra.extend(agent.geometry)
            previous = source
        original = held["arms"][arm]["rows"]
        assert [[t, y, pred[:len(keep)]] for t, y, pred in scored] == [
            [t, y, [pred[i] for i in keep]] for t, y, pred in original]
        assert all(v[JOINT] == v[ALTERNATIVE] == v[ORACLE] for e, v in extra if e < MIN_HISTORY)
        batches[arm] = {"rows": scored, "geometry": extra}
    print("Replayed history with lawful and privileged shape comparators", seed, flush=True)
    return {"seed": seed, "cohort": "shared-geometry-opportunity", "error_count": held["error_count"], "arms": batches}


def summarize(physical, histories, out):
    picked = samples_by_history(histories, BOOTSTRAP)
    summary = {}
    for arm in ARMS:
        grouped = [groups([r for r in node["arms"][arm]["rows"] if r[0] // PERIOD >= MIN_HISTORY])
                   for node in histories]
        cells = {}
        for stage in ("pre", "one", "two", "all"):
            sizes = np.asarray([len(z[stage]) for z in grouped])
            raw = np.asarray([[sum(pred[i] == y for y, pred in z[stage]) for i in range(len(NAMES))] for z in grouped])
            n = int(sizes.sum())
            values = {}
            for i, mode in enumerate(NAMES):
                comparator = JOINT + (":full" if mode.endswith(":full") else ":24")
                delta = raw[:, i] - raw[:, NAMES.index(comparator)]
                values[mode] = {"first": [int(raw[:, i].sum()), n],
                                "vs_shared": ci(100. * delta[picked].sum(axis=1) / sizes[picked].sum(axis=1),
                                                100. * delta.sum() / n)}
            cells[stage] = values
        summary[arm] = cells
        print(arm, {stage: {k: v["first"][0] for k, v in values.items()} for stage, values in cells.items()}, flush=True)
    durable(out, {"physical": sha(physical), "min_past": MIN_HISTORY, "summary": summary, "histories": histories})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("shadow", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recorded", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    cfg, draw = inputs(a.root)
    reference = read(a.shadow)
    assert reference["input"] == sha(a.root / "input.json")
    training = reference["histories"]
    assert [x["seed"] for x in training] == draw["seeds"]
    if a.recorded is None:
        capture = read(a.root / "capture.json")
        n = len(training)
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            data = list(pool.map(run_history, [a.root] * n, [cfg] * n, [draw] * n, [capture] * n, training))
    else:
        saved = read(a.recorded)
        assert saved["physical"] == sha(a.shadow)
        data = saved["histories"]
        assert [x["seed"] for x in data] == draw["seeds"]
    summarize(a.shadow, data, a.out)
