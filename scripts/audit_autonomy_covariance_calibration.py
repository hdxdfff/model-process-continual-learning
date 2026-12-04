"""Measure precommitted predictions and fixed-evidence answers on physical histories."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.audit_autonomy_contract_prior import groups
from scripts.audit_autonomy_contract_prior_geometry import NAMES as GEOMETRY, Probe, judge_covariance
from scripts.autonomy_composed_rank import PERIOD, stamp
from scripts.autonomy_composed_receipt_model import MIXED, ReceiptLearner
from scripts.autonomy_covariance_calibration import ADAPTIVE, BASELINE, SHAPES, Calibration, install, preferred
from scripts.autonomy_dual_project_isolated import durable
from scripts.run_autonomy_composed_multisuffix import load_gzip
from scripts.run_autonomy_hidden_rank_bank import MID, binding
from scripts.run_autonomy_physical_reserved_write import ARMS, inputs
from scripts.verify_autonomy_composed_feedback import samples_by_history
from scripts.verify_autonomy_physical_late_receipts import Trace
from scripts.verify_autonomy_verified_value_replay import ci, read, sha


MODES = (*SHAPES, *ADAPTIVE)
NAMES = (*GEOMETRY, *(f"{mode}:{width}" for mode in MODES for width in ("full", "24")))
BOOTSTRAP = 161229371


class Shadow(Probe):
    def __init__(self, *args, judge, calibration):
        super().__init__(*args, judge=judge)
        self.calibration = calibration
        self.committed = []
        self.predicted = []

    def start(self, era, card):
        super().start(era, card)
        shapes = self.calibration.open(self.learner, bool(self.variants))
        if not self.variants:
            return
        base = self.learner.save()
        choices = {}
        for route in MODES:
            selected = preferred(self.calibration.trust, route)
            worker = ReceiptLearner(self.seed, self.recipe["price"], MIXED)
            worker.restore(base)
            install(worker, None if shapes is None else shapes[SHAPES.index(selected)])
            self.variants[route] = worker
            choices[route] = selected
        if shapes is not None:
            self.committed.append({"era": era, "shape": stamp(shapes.tolist()), "prior": self.calibration.trust.tolist(),
                                   "selected": choices})

    def release(self, clock, panel):
        calibration = self.calibration.close(self.learner)
        if calibration is not None:
            self.predicted.append(calibration)
        super().release(clock, panel)


def run_history(root, cfg, draw, capture, prior_row, names):
    seed = prior_row["seed"]
    fixture = binding(draw, seed)
    judge = judge_covariance(seed, draw["nonce"])
    output = {}
    correspond = [names.index(n) for n in GEOMETRY]
    factor = [names.index(f"factor-directions:{width}") for width in ("full", "24")]
    own = [NAMES.index(f"{BASELINE}:{width}") for width in ("full", "24")]
    for arm in ARMS:
        pred, opened, rows = [], [], []
        calibration = Calibration(seed)
        original = None
        for half in (0, 1):
            p = root / f"run-{seed}-{arm}-{half}.json.gz"
            assert sha(p) == capture["records"][p.name]
            saved = load_gzip(p)
            trace = Trace(saved)
            if half:
                check = calibration.save()
                calibration = Calibration(seed)
                calibration.restore(check)
                assert calibration.save() == check
            engine = Shadow(seed, arm, *fixture, cfg, trace, judge=judge, calibration=calibration)
            if original is None:
                assert engine.call("reset") is True
            else:
                engine.restore(original["state"])
                assert engine.call("restore", name=f"{seed}-{arm}-{MID}") == engine.slots
                assert engine.call("audit") == original["audit"]
            for t in range(half * MID, (half + 1) * MID):
                engine.step(t)
            assert engine.rows == saved["rows"] and engine.events == saved["events"]
            assert engine.actions == saved["actions"] and engine.allocations == saved["allocations"]
            assert engine.checkpoint() == saved["state"] and engine.call("audit") == saved["audit"]
            assert engine.call("save", name=f"{seed}-{arm}-{(half + 1) * MID}") == saved["weights"]
            trace.complete()
            rows.extend([t, saved["rows"][t - half * MID][2], a] for t, a in engine.rows_for_audit)
            opened.extend(engine.committed)
            pred.extend(engine.predicted)
            original = saved
        for (t, y, a), (old_t, old_y, older) in zip(rows, prior_row["arms"][arm]["rows"], strict=True):
            assert (t, y) == (old_t, old_y)
            assert a[:len(GEOMETRY)] == [older[i] for i in correspond]
            assert [a[i] for i in own] == [older[i] for i in factor]
        for start, finish in zip(opened, pred, strict=True):
            assert start["era"] == finish["clock"] and start["shape"] == finish["shape"]
            assert start["prior"] == finish["before"]
        output[arm] = {"rows": rows, "openings": opened, "scores": pred,
                       "structured_rows": calibration.fit_rows, "private": calibration.archive_bytes}
    print("Physical replay held all true submissions fixed", seed, flush=True)
    return {"seed": seed, "error_count": prior_row["error_count"], "cohort": "legal-covariance-calibration",
            "arms": output}


def summarize(path, records, out):
    index = samples_by_history(records, BOOTSTRAP)
    result = {}
    for arm in ARMS:
        observed = [h["arms"][arm] for h in records]
        stages = [groups([r for r in h["rows"] if r[0] // PERIOD >= 5]) for h in observed]
        accuracy = {}
        for stage in ("one", "two", "all"):
            chosen = [s[stage] for s in stages]
            sizes = np.asarray([len(s) for s in chosen])
            count = int(sizes.sum())
            raw = np.asarray([[sum(a[i] == y for y, a in arows) for i in range(len(NAMES))] for arows in chosen])
            line = {}
            for j, name in enumerate(NAMES):
                width = "full" if name.endswith(":full") else "24"
                diff = raw[:, j] - raw[:, NAMES.index(f"{BASELINE}:{width}")]
                line[name] = {"first": [int(raw[:, j].sum()), count],
                              "vs_baseline": ci(100. * diff[index].sum(axis=1) / sizes[index].sum(axis=1),
                                                100. * diff.sum() / count)}
            accuracy[stage] = line
        mean_score = np.asarray([v["scores"] for h in observed for v in h["scores"]]).mean(axis=0)
        active = {mode: Counter(p["selected"][mode] for h in observed for p in h["openings"]) for mode in ADAPTIVE}
        agreement = np.zeros(len(ADAPTIVE), dtype=int)
        comparisons = 0
        for h in observed:
            for sc in h["scores"]:
                relevant = [(truth, pred) for t, truth, pred in h["rows"] if t // PERIOD == sc["clock"]]
                hits = [sum(ans[NAMES.index(f"{key}:24")] == truth for truth, ans in relevant) for key in SHAPES]
                for i, predicted in enumerate(sc["scores"]):
                    forecast = int(np.argmax(predicted))
                    agreement[i] += int(hits[forecast] == max(hits))
                comparisons += 1
        result[arm] = {"accuracy": accuracy, "log_score": np.round(mean_score, 9).tolist(),
                       "selected": active, "choice_matches_maximum": agreement.tolist(), "windows": comparisons}
        print(arm, {k: v["first"] for k, v in accuracy["all"].items()}, active, mean_score, flush=True)
    durable(out, {"previous": sha(path), "names": list(NAMES), "summary": result, "histories": records})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recorded", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    cfg, draw = inputs(a.root)
    baseline = read(a.previous)
    histories = baseline["histories"]
    assert [h["seed"] for h in histories] == draw["seeds"]
    if a.recorded is None:
        n = len(histories)
        capture = read(a.root / "capture.json")
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            data = list(pool.map(run_history, [a.root] * n, [cfg] * n, [draw] * n,
                                 [capture] * n, histories, [baseline["names"]] * n))
    else:
        body = read(a.recorded)
        assert body["previous"] == sha(a.previous)
        data = body["histories"]
        assert [x["seed"] for x in data] == draw["seeds"]
    summarize(a.previous, data, a.out)
