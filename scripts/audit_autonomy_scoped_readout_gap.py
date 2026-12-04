"""Decompose the observed physical readout gap at fixed, legally reached states."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_posterior import score_set
from scripts.autonomy_composed_rank import PERIOD, example, independent_answer, soft
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_composed_rank import store
from scripts.run_autonomy_composed_scoped_ordinal import (
    KEEP, PART, TEACHING, TEMPERATURE, Driver, protocol, teacher, world_for,
)
from scripts.verify_autonomy_composed_scoped_ordinal import RecordedWorker, verify_replayed_record
from scripts.verify_autonomy_verified_value_replay import sha


WIDTHS = (8, 24, 48)


def reduced_support(points, mass, width):
    """A deterministic equally weighted projection of the legal particle law."""
    quantiles = (np.arange(width) + .5) / width
    indexes = np.searchsorted(np.cumsum(mass), quantiles)
    assert indexes.max() < len(points)
    return np.round(points[indexes], 6)


def vote(fields, ties, codes, points, mass=None):
    if mass is None:
        mass = np.full(len(points), 1. / len(points))
    return int(score_set(points, mass, fields[None], ties[None], codes[None])[0])


def fitted_marker_readout(winners, proof, posterior, points, mass):
    """Fit the same two-component readout directly, factoring out transformer optimization."""
    rows, ties = TEACHING
    rows = np.concatenate((rows, proof[3][None]))
    ties = np.concatenate((ties, proof[-1][None]))
    hard = np.eye(6)[winners]
    target = np.concatenate((posterior / len(posterior), .5 * hard[None]))

    def objective(flat):
        theta = flat.reshape(2, 7)
        draws = soft((np.einsum("kf,nrf->nkr", theta, rows) - ties[:, None]) / TEMPERATURE)
        combined = draws.mean(axis=1)
        sensitivity = -.5 * target[:, None] / combined[:, None].clip(1e-30)
        derivative = draws * (sensitivity - (draws * sensitivity).sum(axis=-1, keepdims=True))
        regularization = 1e-4
        return (-float((target * np.log(combined.clip(1e-30))).sum()) + regularization * float(flat @ flat),
                np.einsum("nkr,nrf->kf", derivative, rows).ravel() / TEMPERATURE
                + 2 * regularization * flat)

    start = np.average(points, weights=mass, axis=0)
    spread = np.sqrt(np.average((points - start) ** 2, weights=mass, axis=0))
    initial = np.stack((start + .3 * spread, start - .3 * spread))
    flat = initial.ravel()
    moment = np.zeros_like(flat)
    square = np.zeros_like(flat)
    for step in range(1, 401):
        _, gradient = objective(flat)
        moment = .9 * moment + .1 * gradient
        square = .999 * square + .001 * gradient ** 2
        scale = (square / (1 - .999 ** step)) ** .5 + 1e-8
        flat -= .03 * (moment / (1 - .9 ** step)) / scale
    return np.round(flat.reshape(2, 7), 8)


class GapDriver(Driver):
    def __init__(self, *args):
        super().__init__(*args)
        self.rows_by_arm = {}
        self.receipt = None

    def buy(self, clock):
        option, label = super().buy(clock)
        points, mass = self.learner.points.copy(), self.learner.weights().copy()
        proof = example(self.world["offer"][str(clock)][option])
        winner = int(np.flatnonzero(proof[4] == label)[0])
        fitted = fitted_marker_readout(winner, proof, teacher(self.learner, TEACHING), points, mass)
        self.receipt = points, mass, fitted, {width: reduced_support(points, mass, width) for width in WIDTHS}
        return option, label

    def step(self, clock):
        super().step(clock)
        card = self.world["tasks"][clock]
        era = clock // PERIOD
        if card["date"] != era or not self.certificates:
            return
        assert self.receipt is not None
        _, _, _, rows, codes, ties = example(card)
        points, mass, fitted, packed = self.receipt
        row = self.rows[-1]
        answer, correct, matched = row[1], row[2], row[-1]
        probabilities = soft((fitted @ rows.T - ties) / TEMPERATURE).mean(axis=0)
        direct = int(np.round(np.bincount(codes, weights=probabilities, minlength=6), 11).argmax())
        prediction = {"physical": answer, "same_state_live": matched, "receipt_time_full": vote(rows, ties, codes, points, mass),
                      "same_head_direct_fit": direct}
        prediction.update({f"receipt_time_{width}": vote(rows, ties, codes, belief) for width, belief in packed.items()})
        self.rows_by_arm[str(clock)] = {"receipt": self.certificates, "truth": correct, "answers": prediction}


def replay_history(root, seed, config, draw, driver):
    world, truth, faults = world_for(seed, draw)
    paths = [root / f"run-{seed}-{KEEP}-{part}.json.gz" for part in (0, 1)]
    halves = [load_gzip(f) for f in paths]
    for part, half in enumerate(halves):
        prev = halves[0]["state"] if part else None
        worker = RecordedWorker(half["rpcs"], prev["slots"] if part else None, half["state"]["slots"])
        run = driver(seed, KEEP, world, truth, faults, config, worker)
        if part:
            run.restore(prev)
            assert run.call("restore", name=f"{seed}-{KEEP}-{PART}", arm=KEEP, slots=run.slots) == run.coefficients
        else:
            assert run.call("reset", arm=KEEP) is True
        for clock in range(part * PART, (part+1) * PART):
            run.step(clock)
        weights = run.call("save", name=f"{seed}-{KEEP}-{(part+1)*PART}")
        measured = {"seed": seed, "arm": KEEP, "part": part, "state": run.checkpoint(), "snapshot": weights,
                    "events": run.events, "rows": run.rows, "rpcs": run.rpcs, "peak": run.peak}
        if part:
            erased = run.call("erase", scopes=half["rpcs"][-1][0]["scopes"])
            assert all(np.count_nonzero(v) == 0 for v in erased.values())
            measured["peak"] = max(measured["peak"], run.peak)
        worker.consumed()
        verify_replayed_record(measured, {k: half[k] for k in measured})
        yield paths[part], run


def audit(root, output):
    config, draw = protocol(root)
    records = []
    for seed in draw["seeds"]:
        observed, inputs = {}, {}
        for path, run in replay_history(root, seed, config, draw, GapDriver):
            observed.update(run.rows_by_arm)
            inputs[path.name] = sha(path)
        records.append({"seed": seed, "input": inputs, "rows": observed})
    total = {str(receipts): Counter() for receipts in (1, 2)}
    for record in records:
        for row in record["rows"].values():
            target = total[str(row["receipt"])]
            target["count"] += 1
            for name, prediction in row["answers"].items():
                target[name] += int(prediction == row["truth"])
    store(output, {"source": sha(root/"input.json"), "support_widths": WIDTHS, "summary": total, "runs": records})
    print(total, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.root, args.out)
