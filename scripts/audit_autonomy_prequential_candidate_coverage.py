"""Inspect the directions covered by sealed development posteriors and heads."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.autonomy_composed_finite_prior import coordinates
from scripts.autonomy_composed_rank import PERIOD
from scripts.autonomy_composed_refresh_schedule import MASS, WIDTH
from scripts.autonomy_dual_project_isolated import durable
from scripts.audit_autonomy_scoped_readout_gap import reduced_support
from scripts.run_autonomy_early_factor_learning import ROOTS
from scripts.run_autonomy_hidden_rank_bank import MID, STEPS, binding
from scripts.run_autonomy_moment_proof import switch_session
from scripts.run_autonomy_prequential_protocol_calibration import EARLY, Driver, inputs, records
from scripts.verify_autonomy_verified_value_replay import sha


ARMS = ("numeric", "mixture", "calibrated", "projected", "calibrated_projection")


def direction(points, mass, target):
    length = np.linalg.norm(points, axis=1) * np.linalg.norm(target)
    cosine = np.divide(points @ target, length, out=np.zeros(len(points)), where=length > 0)
    degrees = np.rad2deg(np.arccos(cosine.clip(-1., 1.)))
    return [round(float(degrees.min()), 7), round(float(mass[degrees <= 15.].sum()), 9),
            round(float(mass[degrees <= 30.].sum()), 9)]


class Observer(Driver):
    def __init__(self, seed, fixture, cfg):
        super().__init__(seed, EARLY, *fixture, cfg)
        self.capture_laws = False
        self.coverage = {}

    def buy(self, t):
        if t // PERIOD in ROOTS:
            state = self.learner
            true = coordinates(np.asarray(self.truth["weights"][t // PERIOD]))
            x, m, _ = self.early.view(state)
            y, n, _ = self.calibrate().view(state)
            sources = ((state.points, state.weights()), (x, m), (y, n),
                       (reduced_support(x, m, WIDTH), MASS), (reduced_support(y, n, WIDTH), MASS))
            self.coverage[t] = [direction(p, mass, true) for p, mass in sources]
        return super().buy(t)


def verify(cfg, draw, archive):
    seed = archive["seed"]
    fixture = binding(draw, seed)

    def create():
        return Observer(seed, fixture, cfg)

    live = create()
    for t in range(MID):
        live.step(t)
    cold, middle = switch_session(live, create)
    for t in range(MID, STEPS):
        cold.step(t)
    assert middle == archive["mid"] and live.rows + cold.rows == archive["rows"]
    return {"seed": seed, "errors": archive["error_count"], "cases": live.coverage | cold.coverage}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("development", type=Path)
    p.add_argument("held", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--library", type=Path, required=True)
    a = p.parse_args()
    cfg, draw = inputs(a.development, "development", a.library)
    model, _ = inputs(a.held, "held", a.library)
    assert model["development"] == sha(a.development / "input.json")
    collect = records(a.development, draw, "branch")
    n = len(collect)
    with ProcessPoolExecutor(max_workers=4) as pool:
        raw = list(pool.map(verify, [cfg | {"fit": model["fit"]}] * n, [draw] * n, collect))
    totals = {}
    for tick in (2, 8):
        data = np.asarray([v for archive in raw for clock, v in archive["cases"].items() if int(clock) % PERIOD == tick])
        totals[str(tick)] = {"cases": len(data), "median_nearest_degrees": np.median(data[:, :, 0], axis=0).round(6).tolist(),
                             "states_with_candidate_within_15": (data[:, :, 0] <= 15.).sum(axis=0).tolist(),
                             "mean_mass_within_cones": data[:, :, 1:].mean(axis=0).round(8).tolist()}
    durable(a.out, {"development": model["development"], "arms": list(ARMS), "totals": totals, "rows": raw})
    print(totals)
