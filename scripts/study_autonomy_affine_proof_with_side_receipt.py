"""Evaluate two five-symbol receipts that always identify a component."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.autonomy_affine_receipt_graph import COLD, FACTOR_BYTES, FORMS, WINDOW
from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, OLD, STATES
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_physical_affine_capacity import certify, evaluate
from scripts.run_autonomy_protected_affine_control import (
    OPEN, WIDTH, ProgramStore, fixture_forms, scope, verify_panel,
)
from scripts.study_autonomy_affine_chronological_receipts import pack, unpack
from scripts.study_autonomy_affine_complementary_fields import mask
from scripts.study_autonomy_affine_fresh_write import invoke
from scripts.study_autonomy_affine_lookahead import Menu
from scripts.study_autonomy_affine_mixed_fields import ScalarTransaction, field_factors, scalar_history
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.study_autonomy_affine_rich_fields import Rich, history as relation_history, relationless
from scripts.study_autonomy_affine_temporal_messages import combine
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

PRIMARY = "side-adaptive-carry"
SCALAR = -1
SIDE = len(FORMS) + 15
WORD = np.asarray(ATOMS)[STATES]
OPTIONS = {
    "proof-packed": ("packed", 8., False),
    "side-fixed-carry": ("fixed", 8., True),
    "side-adaptive-open": ("adaptive", 8., False),
    PRIMARY: ("adaptive", 8., True),
    "side-adaptive-qualify": ("adaptive", 24., True),
}


def tag_for(gain, bias, anchor):
    if anchor == SCALAR:
        return gain
    best_gain, best_bias = ATOMS[anchor]
    return np.where((gain == best_gain) & (bias == best_bias), 0, gain)


@lru_cache(maxsize=None)
def first_values(role, anchor):
    gain, bias = WORD[:, role].T
    return tag_for(gain, bias, anchor)


@lru_cache(maxsize=None)
def side_values(query):
    role, x = divmod(query, 5)
    gain, bias = WORD[:, role].T
    return (gain * x + bias) % 5


def side_options(role):
    return tuple(5 * partner + x for partner in range(3) if partner != role for x in (0, 1, 3))


def get_first(scene, role, anchor):
    zero = evaluate(scene["current"], str(role), 0)
    one = evaluate(scene["current"], str(role), 1)
    return int(tag_for((one - zero) % 5, zero, anchor))


def get_second(scene, role, anchor, tag, query):
    if anchor == SCALAR:
        return certify(scene["current"], role, "sum")
    if tag != 0:
        return certify(scene["current"], role, "sum")
    # The first receipt proved the target atom. Its public inverse turns a
    # two-primitive composition into a probe of the partner at the chosen x.
    gain, bias = ATOMS[anchor]
    partner, x = divmod(query, 5)
    preimage = pow(gain, -1, 5) * (x - bias) % 5
    return evaluate(scene["current"], f"{role}{partner}", preimage)


def known_atom(anchor, first, second):
    if first == 0:
        assert anchor != SCALAR
        return ATOMS[anchor]
    return first, 3 * (second - first) % 5


def side_factors(archive, retained, written, projection):
    stripped = []
    visible = defaultdict(list)
    for packet in archive:
        regular = bytearray(packet[:4])
        for offset in range(4, len(packet), 3):
            tag, key, value = packet[offset:offset + 3]
            if tag == SIDE:
                assert 0 <= value < 5
                visible[packet[0]].append((key, value))
            else:
                regular.extend((tag, key, value))
        stripped.append(bytes(regular))
    factors = []
    for phase, parts, tensor in field_factors(stripped, retained, written):
        if len(parts) == 3 and visible[phase]:
            factor = tensor.ravel().copy()
            for key, value in visible[phase]:
                factor[projection(key) != value] = 0.
            assert factor.sum() > 0.
            tensor = (factor / factor.mean()).reshape(tensor.shape)
        factors.append((phase, parts, tensor))
    return factors


class Offer:
    def __init__(self, actor, tick):
        self.actor = actor
        self.menu = Menu(DEV, actor.p)
        self.late = sum(t not in OLD for t in range(tick + 2, WIDTH))
        keys = set().union(*(actor.side_options(role) for role in range(3)))
        self.side = {key: actor.projection(key)[self.menu.support] for key in keys}
        self.sums = [mask(2 * role + 1)[self.menu.support] for role in range(3)]

    def groups(self, weight, values):
        labels = np.unique(values[weight > 0.])
        return [(label, weight * (values == label)) for label in labels]

    def step(self, weight, values):
        return sum((self.late - 1) * self.menu.reward(row)
                   + self.menu.reward(row, self.actor.qualification)
                   for _, row in self.groups(weight, values))

    def second(self, role):
        return max(self.actor.side_options(role),
                   key=lambda key: round(self.step(self.menu.weight, self.side[key]), 9))

    def rank(self, role, anchor):
        p = self.menu.weight
        labels = first_values(role, anchor)[self.menu.support]
        value = 0.
        for label, weight in self.groups(p, labels):
            value += self.menu.reward(weight)
            if label == 0:
                value += max(self.step(weight, self.side[key]) for key in self.actor.side_options(role))
            else:
                value += self.step(weight, self.sums[role])
        return value + 4. * max(.02, self.actor.future(role))

    def choose(self):
        chosen = []
        for role in range(3):
            if role in self.actor.certified:
                continue
            marginal = np.bincount(STATES[:, role], weights=self.actor.p, minlength=len(ATOMS))
            leading = np.argsort(-marginal, kind="stable")[:3]
            chosen.extend((role, int(anchor)) for anchor in (SCALAR, *leading))
        return max(chosen, key=lambda pair: round(self.rank(*pair), 9))


class SideProof(ScalarTransaction):
    projection = staticmethod(side_values)
    side_options = staticmethod(side_options)
    second_receipt = staticmethod(get_second)

    def __init__(self, core, params, rates, options):
        choice, qualification, reuse = options
        super().__init__(core, params, rates, choice, 0.)
        self.qualification = qualification
        self.reuse = reuse

    def begin(self, phase, ports, retained, written):
        snapshot = b""
        if phase == COLD:
            archived = (*self.archive.phases, bytes(self.archive.packet))
            snapshot = pack([packet for packet in archived if len(packet) > 4 and phase - packet[0] <= WINDOW])
            assert len(snapshot) <= FACTOR_BYTES
            self.saved = len(snapshot)
        self.archive.reopen(phase, ports)
        if snapshot:
            self.archive.phases = unpack(snapshot)
            assert pack(self.archive.phases) == snapshot
            self.archive.account()
        self.controller.begin(phase, ports, retained, written)
        evidence = side_factors(self.archive.phases, retained, written, self.projection)
        self.p, count, shared = combine(evidence, ports, phase, 6, True, edge_stay=self.edge_stay)
        self.messages.append([phase, count, shared])

    def choose_first(self, tick, role):
        if self.cycle < 3 or self.mode == "packed":
            return role, SCALAR
        if self.mode == "fixed":
            mass = np.bincount(STATES[:, role], weights=self.p, minlength=len(ATOMS))
            return role, int(mass.argmax())
        return Offer(self, tick).choose()

    def choose_second(self, tick, role, first):
        if first != 0:
            return SCALAR
        if self.mode == "fixed":
            return self.side_options(role)[0]
        return Offer(self, tick - 1).second(role)

    def condition(self, allowed):
        self.p[~allowed] = 0.
        assert self.p.sum() > 0.
        self.p /= self.p.sum()

    def accept(self, role, anchor, tag, query, value):
        atom = known_atom(anchor, tag, value)
        if query == SCALAR:
            self.condition(mask(2 * role + 1) == value)
        else:
            self.condition(self.projection(query) == value)
        self.controller.certified.add(role)
        self.archive.certificate(role, atom)
        if query != SCALAR and self.reuse:
            self.archive.packet.extend((SIDE, query, value))
            self.archive.account()
        return atom


def run(seed, scenes, actor):
    slots = ProgramStore()
    scheduled = {}
    cycles = []
    totals = Counter()
    for phase, scene in enumerate(scenes):
        ports = scene["slots"]
        actor.begin(phase, ports, slots.read_atoms(), slots.written)
        start = actor.panel()
        pending = None
        ticks = []
        count = Counter()
        for tick, task in enumerate(scene["tasks"]):
            clock = phase * WIDTH + tick
            arrivals = [scheduled.pop(clock)] if clock in scheduled else []
            actor.observe(arrivals)
            form, x = scope(task["task"], scene["aliases"])
            answer = actor.predict(form, x, task["old"])
            row = {"answer": answer, "arrivals": arrivals}
            result = int(answer == task["gold"])
            count.update(first=result, old=result * int(task["old"]),
                         released=len(arrivals), bad=int(task["bad"]))
            if task["notice"] is not None:
                scheduled[clock + 5] = [phase, task["old"], form, x, task["notice"]]
            if pending is not None:
                role, anchor, tag = pending
                query = actor.choose_second(tick, role, tag)
                value = actor.second_receipt(scene, role, anchor, tag, query)
                atom = actor.accept(role, anchor, tag, query, value)
                eviction = slots.commit(ports[role], phase, atom, ports)
                actor.stored = slots.read_atoms()
                actor.controller.spent += 1
                row.update(proof=[role, query, value], write=[role, list(atom), eviction])
                count.update(certificates=1, completed=1, paid=1, primitives=2,
                             side=int(query != SCALAR), carried=int(query != SCALAR and actor.reuse))
                pending = None
            elif tick in OPEN:
                role, reason = actor.select(tick)
                row["decision"] = reason
                count[reason] += 1
                if role is not None:
                    role, anchor = actor.choose_first(tick, role)
                    tag = get_first(scene, role, anchor)
                    actor.condition(first_values(role, anchor) == tag)
                    row["offer"] = [role, anchor, tag]
                    count.update(paid=1, primitives=2, enriched=int(anchor != SCALAR))
                    pending = role, anchor, tag
            ticks.append(row)
        assert pending is None
        end = actor.panel()
        score = verify_panel(seed, phase, DEV, end, scene["current"])
        count.update(qualified=int(score >= 18), panel_correct=score)
        totals.update(count)
        cycles.append({"start_panel": start, "end_panel": end, "qualification": score,
                       "ticks": ticks, "counts": count, "ordinary_write": None,
                       "stored": [[k, list(slots.values[k]), slots.written[k]] for k in sorted(slots.values)]})
    assert (actor.spent, totals["paid"], totals["primitives"], totals["completed"]) == (16, 32, 64, 16)
    return {"cycles": cycles, "scores": totals, "archive_bytes": actor.saved,
            "peak_archive": actor.archive.peak, "queued": list(scheduled.values())}


def controls(job):
    seed, sources, recipe, params, tuning = job
    scenes = fixture_forms(seed, DEV)
    common = recipe | {"gate": "none"}
    result = {"graph": invoke(seed, scenes, relationless(controllers(recipe, DEV, sources, True), params, tuning))}
    core = controllers(common, DEV, sources, True)
    result["scalar-durable"] = scalar_history(seed, scenes, ScalarTransaction(core, params, tuning, "flexible", 4.))
    core = controllers(common, DEV, sources, True)
    result["relation-durable"] = relation_history(seed, scenes, Rich(core, params, tuning, "all-adaptive"))
    return scenes, result, common


def work(job):
    seed, sources, _, params, tuning = job
    scenes, result, common = controls(job)
    for name, setting in OPTIONS.items():
        result[name] = run(seed, scenes, SideProof(controllers(common, DEV, sources, True), params, tuning, setting))
    return result


def main(worker=work, primary=PRIMARY):
    p = ArgumentParser(description=__doc__)
    for name in ("seeds", "exclusions", "inputs", "fit", "frozen", "calibration", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    seeds, excluded = (list(map(int, ref.read_text().split())) for ref in (a.seeds, a.exclusions))
    assert len(seeds) == len(set(seeds)) == 24 and set(seeds).isdisjoint(excluded)
    fit, frozen, calibration = map(read, (a.fit, a.frozen, a.calibration))
    assert frozen["fit_sha"] == digest(a.fit) and calibration["frozen_sha"] == digest(a.frozen)
    sources = {k: read(a.inputs / f"{k}.json") for k in INPUTS}
    origin = {k: digest(a.inputs / f"{k}.json") for k in (*INPUTS, "paced")}
    assert origin == fit["input_shas"] == calibration["input_shas"]
    assert set(seeds).isdisjoint(fit["trained_seeds"] + calibration["seeds"])
    assert set(seeds).isdisjoint(s for obj in sources.values() for s in obj["seeds"])
    recipe = read(a.inputs / "paced.json") | {"gate": sources["prior"]["chosen"]["gate"],
             "coefficients": sources["teacher"]["coefficients"], "opening_reuse": sources["teacher"]["opening_reuse"]}
    params = ([np.asarray(v) for v in fit["coefficients"]], np.asarray(fit["continuation"]["learned:12.0"]))
    library(DEV)
    results = []
    totals = {}
    jobs = [(seed, sources, recipe, params, calibration["forecasts"]["calibrated-split"]) for seed in seeds]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for seed, arms in zip(seeds, pool.map(worker, jobs), strict=True):
            for method, arm in arms.items():
                tally = totals.setdefault(method, Counter())
                tally.update(arm["scores"])
                tally["attained"] += arm["scores"]["qualified"] >= 18
            results.append(arms)
            print(seed, {k: (v["scores"]["first"], v["scores"].get("side", 0)) for k, v in arms.items()}, flush=True)
    rows = [{k: {"total": v["scores"]} for k, v in job.items()} for job in results]
    contrast = paired(rows, primary, tuple(k for k in totals if k != primary), "first", .2)
    gates = {key: totals[primary][key] >= max(totals[k][key] for k in totals if k != primary)
             for key in ("qualified", "attained")}
    selected = contrast["delta_pp"] >= 1. and contrast["ci95_pp"][0] > 0. and all(gates.values())
    save_json(a.output, {"seeds": seeds, "basis": origin, "calibration": digest(a.calibration),
                         "totals": totals, "contrast": contrast, "qualification_gates": gates,
                         "selected": selected, "runs": results})
    print({k: (v["first"], v["qualified"], v["attained"], v["side"], v["completed"])
           for k, v in totals.items()}, flush=True)
    print(contrast, gates, selected, flush=True)


if __name__ == "__main__":
    main()
