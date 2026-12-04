#!/usr/bin/env python3
"""Study exact legal support for reusable noncommuting DSL transformations."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import subprocess

import numpy as np

from scripts.train_h1_audit_histories import save_json

OPS = 5
K = 3
C = 5
HYPOTHESES = np.asarray(list(product(range(K), repeat=OPS)))
N = len(HYPOTHESES)
POWERS = K ** np.arange(OPS - 1, -1, -1)
MULTIPLIER = np.asarray((1, 2, 4))
SHIFT = np.asarray((1, 2, 0))
VALUES = np.arange(C)
ARM = ("fixed", "entropy", "short", "fixed-long", "learned")
GRID = tuple(product((.2, .55, 1.1), (.035, .065, .11)))
FIT = tuple(range(104321, 104329))
VALID = tuple(range(104341, 104357))
FILES = ("docs/autonomy-noncommutative-dsl.md", "scripts/run_autonomy_noncommutative_dsl.py")
PROXY = (
    (.30, .26, .28, .08, .08),
    (.10, .26, .10, .26, .28),
    (.28, .14, .28, .16, .14),
    (.20, .20, .20, .20, .20),
)


def expression(rng, phase, depth=None):
    length = int(rng.integers(2, 6)) if depth is None else depth
    operand = np.full(N, rng.integers(C), dtype=np.int64)
    choices = rng.choice(OPS, size=length, replace=True, p=PROXY[phase])
    for operator in choices:
        coefficient = HYPOTHESES[:, operator]
        operand = (MULTIPLIER[coefficient] * operand + SHIFT[coefficient] + operator) % C
    return operand


def transfer(pdf, rate):
    tensor = pdf.reshape((K,) * OPS)
    for axis in range(OPS):
        alternate = (tensor.sum(axis=axis, keepdims=True) - tensor) / (K - 1)
        tensor = (1 - rate) * tensor + rate * alternate
    return tensor.ravel()


def fixtures(seed, cycles):
    rng = np.random.default_rng(seed)
    current = rng.integers(K, size=OPS)
    protected = int(rng.integers(N))
    observations = []
    exact = []
    private = {}
    public = {}
    for phase in range(cycles):
        modal = phase % 4
        if phase:
            flips = rng.random(OPS) < (.30 if modal == 0 else .08)
            current = (current + flips * rng.integers(1, K, size=OPS)) % K
        setting = int(current @ POWERS)
        label = int(rng.integers(C))
        for s in range(25):
            old = s % 5 == 4
            base = expression(rng, modal)
            observations.append((old, base))
            exact.append(int(base[protected]) if old else int((base[setting] + label) % C))
            if s in (0, 3, 8):
                candidates = [("code", None)] + [("mode", HYPOTHESES[:, p]) for p in range(OPS)]
                for length in (2, 3, 3, 4):
                    candidates.append(("program", expression(rng, modal, length)))
                step = phase * 25 + s
                public[step] = candidates
                private[step] = [label] + [int(v[setting]) for mode, v in candidates[1:]]
    return observations, exact, public, private


def compiled():
    rng = np.random.default_rng(104320)
    coded, original = {}, {}
    look = np.eye(C)
    for modal in range(4):
        program = np.stack([expression(rng, modal) for _ in range(12)])
        coded[modal] = look[(program[:, :, None] + VALUES[None, None, :]) % C].transpose(1, 2, 0, 3).reshape(N * C, -1)
        after = np.stack([expression(rng, (modal + 1) % 4) for _ in range(12)])
        original[modal] = look[after].transpose(1, 0, 2).reshape(N, -1)
    return coded, original


def with_evidence(p, menu):
    pieces = []
    ranges = []
    index = 0
    for kind, vector in menu:
        if kind == "code":
            likelihood = VALUES[None, None, :] == VALUES[:, None, None]
        else:
            valid = np.arange(K) if kind == "mode" else VALUES
            likelihood = vector[None, :, None] == valid[:, None, None]
        weights = p[None] * np.where(likelihood, .998, .002)
        pieces.append(weights)
        ranges.append(slice(index, index + len(weights)))
        index += len(weights)
    return np.concatenate(pieces), ranges


def score(matrix, posterior, regions):
    planned = (posterior @ matrix).reshape(len(posterior), -1, C).max(axis=2).mean(axis=1)
    return np.asarray([planned[section].sum() for section in regions])


def choice(clock, state, spent, menu, short, reusable, arm, weighting):
    if arm == "fixed":
        return 0 if clock % 25 == 0 else 1 + clock // 25 % OPS if spent == 4 and clock % 100 >= 75 else None
    phase = clock // 25 % 4
    posterior, region = with_evidence(state, menu)
    pure = posterior.sum(axis=(1, 2))
    spend = max(0., spent / 5 - clock % 100 / 100)
    if arm == "entropy":
        log = -pure * np.log(np.maximum(1e-12, pure))
        value = np.asarray([log[s].sum() for s in region])
        answer = int(value.argmax())
        return answer if value[answer] >= .32 + .7 * spend else None
    today = short[phase]
    current = score(today, posterior.reshape(len(posterior), -1), region)
    maximum = float((state.reshape(1, -1) @ today).reshape(-1, C).max(axis=1).mean())
    improvement = max(2, 9 - clock % 25) / 8 * (current - maximum)
    if arm != "short":
        late = reusable[phase]
        prior = state.sum(axis=1)
        prior = transfer(prior, .30 if phase == 3 else .08)
        potential = np.stack([transfer(row, .30 if phase == 3 else .08) for row in posterior.sum(axis=2)])
        future = score(late, potential, region)
        base = (prior @ late).reshape(-1, C).max(axis=1).mean()
        future_weight, fee = weighting if arm == "learned" else (.55, .065)
        improvement += future_weight * (future - base)
    else:
        fee = .065
    item = int(improvement.argmax())
    return item if improvement[item] >= fee + .13 * spend else None


def initial(previous, phase):
    if previous is None:
        return np.full((N, C), 1 / (N * C))
    return np.repeat((transfer(previous.sum(axis=1), .30 if phase % 4 == 0 else .08) / C)[:, None], C, axis=1)


def run(tape, arm, rule, reference):
    rows, truth, offer, judge = tape
    recent = {}
    factors = {}
    private_old = np.full(N, 1 / N)
    pending = {}
    bought = {}
    decisions = []
    first = []
    for step in range(len(rows) + 7):
        phase = step // 25
        for paid_back in pending.pop(step, []):
            protected, evaluation = rows[paid_back]
            right = first[paid_back] == truth[paid_back]
            if protected:
                private_old *= np.where((evaluation == first[paid_back]) == right, .995, .005)
                private_old /= private_old.sum()
                continue
            origin = paid_back // 25
            emitted = (evaluation[:, None] + VALUES[None, :]) % C
            factors[origin] *= np.where((emitted == first[paid_back]) == right, .995, .005)
            for history in range(origin, phase + 1):
                if history in recent:
                    updated = initial(recent.get(history - 1), history) * factors[history]
                    recent[history] = updated / updated.sum()
        if step >= len(rows):
            continue
        if phase not in recent:
            recent[phase] = initial(recent.get(phase - 1), phase)
            factors[phase] = np.ones((N, C))
            if phase > 2:
                del recent[phase - 3], factors[phase - 3]
        block = step // 100
        count = bought.get(block, 0)
        if step in offer and count < 5:
            option = choice(step, recent[phase], count, offer[step], *reference, arm, rule)
            if option is not None:
                form, vector = offer[step][option]
                verdict = judge[step][option]
                mask = (VALUES == verdict)[None, :] if form == "code" else (vector == verdict)[:, None]
                evidence = np.where(mask, .998, .002)
                recent[phase] *= evidence
                recent[phase] /= recent[phase].sum()
                factors[phase] *= evidence
                bought[block] = count + 1
                decisions.append([step, option, verdict])
        protective, raw = rows[step]
        if protective:
            p = np.bincount(raw, weights=private_old, minlength=C)
        else:
            emitted = (raw[:, None] + VALUES[None, :]) % C
            p = np.bincount(emitted.ravel(), weights=recent[phase].ravel(), minlength=C)
        first.append(int(p.argmax()))
        pending.setdefault(step + 7, []).append(step)
    hit = [a == b for a, b in zip(first, truth, strict=True)]
    return {"correct": sum(hit), "old": sum(x and t[0] for x, t in zip(hit, rows, strict=True)),
            "paid": len(decisions), "receipt": decisions, "first": first}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain", "--", *FILES], text=True).strip():
        raise ValueError("freeze DSL semantics before developmental policy fitting")
    ref = compiled()
    dev = [fixtures(seed, 8) for seed in FIT]
    fit = []
    for config in GRID:
        results = [run(tape, "learned", config, ref) for tape in dev]
        fit.append(sum(x["correct"] - .15 * x["paid"] for x in results))
    rule = GRID[int(np.argmax(fit))]
    verdict = {}
    for seed in VALID:
        tape = fixtures(seed, 20)
        verdict[str(seed)] = {arm: run(tape, arm, rule, ref) for arm in ARM}
    summary = {arm: {k: sum(row[arm][k] for row in verdict.values()) for k in ("correct", "old", "paid")} for arm in ARM}
    save_json(args.output, {"fit": fit, "chosen": rule, "summary": summary, "runs": verdict})
    print(rule, summary)


if __name__ == "__main__":
    main()
