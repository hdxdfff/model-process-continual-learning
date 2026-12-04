"""Compare pay-per-receipt policies on 500-task closed histories."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np

from scripts.run_autonomy_affine_panel_policy import library
from scripts.run_autonomy_affine_recombined_factors import ATOMS, DEV, OLD, STATES
from scripts.run_autonomy_affine_value_policy import INPUTS
from scripts.run_autonomy_physical_affine_capacity import evaluate
from scripts.run_autonomy_protected_affine_control import WIDTH, ProgramStore, scope, verify_panel
from scripts.study_autonomy_affine_lookahead import Menu
from scripts.study_autonomy_affine_proof_with_side_receipt import SideProof, controls
from scripts.study_autonomy_affine_receipt_allocation import controllers
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_retained_prior import paired
from scripts.verify_autonomy_packed_verdict import digest, read

WINDOWS = (0, 7)
PHASES = 20
TARGET = 18
MAIN = "prefix-flex-26"
SIZE = len(ATOMS)
INDEX = {atom: key for key, atom in enumerate(ATOMS)}
ARMS = {
    "reserve-32": ("reserve", 32, "fixed"),
    "anchor-32": ("reserve", 32, "anchor"),
    "prefix-32": ("reserve", 32, "short"),
    "prefix-flex-32": ("flex", 32, "short"),
    "fixed-26": ("fixed", 26, "fixed"),
    "random-26": ("random", 26, "fixed"),
    "reserve-26": ("reserve", 26, "fixed"),
    MAIN: ("flex", 26, "short"),
    "prefix-flex-25": ("flex", 25, "short"),
}


@lru_cache(maxsize=3)
def profiles(max_depth):
    result = []
    for ones in range(SIZE + 1):
        for twos in range(SIZE - ones + 1):
            threes = SIZE - ones - twos
            sizes = (ones, twos, threes)
            if any(sizes[max_depth:]) or 25 * ones + 5 * twos + threes > 125:
                continue
            result.append(sizes)
    return tuple(result)


def digits(number, length):
    chars = []
    for _ in range(length):
        number, last = divmod(number, 5)
        chars.append(last)
    assert number == 0
    return tuple(reversed(chars))


@lru_cache(maxsize=32)
def canonical(sizes):
    length = 0
    number = 0
    words = []
    for next_, group in enumerate(sizes, start=1):
        for _ in range(group):
            number *= 5 ** (next_ - length)
            words.append(digits(number, next_))
            number += 1
            length = next_
    assert len(words) == SIZE
    return tuple(words)


def lengths(p, depth, style):
    order = np.argsort(-p, kind="stable")
    mass = np.r_[0., np.cumsum(p[order])]
    if style == "anchor":
        return order, (1, 19, 0)
    if style == "fixed":
        return order, (0, 20, 0)
    candidates = profiles(depth)

    def score(group):
        a, b, _ = group
        expected = 3. - mass[a] - mass[a + b]
        risk = 1. - mass[a + b]
        return round(expected + .25 * risk, 12), -a

    return order, min(candidates, key=score)


def full_code(mass, depth, style):
    if style == "fixed":
        return tuple((gain, (gain + 2 * bias) % 5) for gain, bias in ATOMS), (0, 20, 0)
    if style == "anchor":
        anchor = int(mass.argmax())
        return tuple((0,) if i == anchor else (gain, (gain + 2 * bias) % 5)
                     for i, (gain, bias) in enumerate(ATOMS)), (1, 19, 0)
    order, shape = lengths(mass, depth, style)
    words = canonical(shape)
    keys = [None] * SIZE
    for key, word in zip(order, words, strict=True):
        keys[int(key)] = word
    return tuple(keys), shape


def affordable_code(prior, budget, style):
    if budget == 1:
        atom = int(prior.argmax())
        return tuple((0,) if k == atom else (1,) for k in range(SIZE)), (1, 0, 0)
    return full_code(prior, min(3, budget), style)


def deliver(scene, role, book, offset):
    bias = evaluate(scene["current"], str(role), 0)
    one = evaluate(scene["current"], str(role), 1)
    word = book[INDEX[((one - bias) % 5, bias)]]
    return word[offset]


def marginal(p, role):
    return np.bincount(STATES[:, role], weights=p, minlength=SIZE)


class PayperReceipt(SideProof):
    def __init__(self, seed, core, params, rates, config):
        super().__init__(core, params, rates, ("packed", 8., False))
        self.clock, self.limit, self.style = config
        self.receipts = 0
        self.milestone = None
        self.plan_count = 16 if self.limit == 32 else 13
        self.controller.quota = self.plan_count
        random = Random(seed ^ 0x243CF48D)
        self.days = set(random.sample(range(3, PHASES), self.plan_count - 3))
        self.random_roles = [random.sample(range(3), 3) for _ in range(PHASES)]

    def select_receipt(self, tick):
        if self.receipts == self.limit:
            return None, "cap", None
        if self.cycle < 3:
            if tick == 0:
                role = self.cycle
                book, shape = full_code(marginal(self.p, role), 2, "fixed")
                return role, "commission", (book, shape)
            return None, "commission-done", None
        if self.clock == "flex":
            return self.flex(tick)
        if self.clock == "reserve":
            if self.spent == self.plan_count:
                return None, "plan-done", None
            role, reason = self.select(tick)
        elif tick != 0:
            role, reason = None, "daily-once"
        elif self.clock == "random":
            role = self.random_roles[self.cycle][0] if self.cycle in self.days else None
            reason = "random"
        else:
            before = ((self.cycle - 3) * (self.plan_count - 3)) // (PHASES - 3)
            after = ((self.cycle - 2) * (self.plan_count - 3)) // (PHASES - 3)
            role = (self.cycle - 3) % 3 if after > before else None
            reason = "fixed"
        book = affordable_code(marginal(self.p, role), self.limit - self.receipts,
                               self.style) if role is not None else None
        return role, reason, book

    def flex_price(self, tick):
        balance = 6 + (self.limit - 6) * (self.cycle - 3 + tick / WIDTH) / (PHASES - 3)
        price = max(.25, 1.05 + .24 * (self.receipts - balance))
        if self.milestone is not None:
            price += .5
        return price

    def flex(self, tick):
        menu = Menu(DEV, self.p)
        w = menu.weight
        cap = self.limit - self.receipts
        next_windows = (PHASES - self.cycle - 1) * len(WINDOWS) + len(WINDOWS) - 1 - WINDOWS.index(tick)
        remaining_tasks = sum(key not in OLD for key in range(tick + 1, WIDTH))
        base = (remaining_tasks - 1) * menu.reward(w) + menu.reward(w, 10.)
        price = self.flex_price(tick)
        choices = []
        for role in range(3):
            if role in self.certified:
                continue
            p = marginal(self.p, role)
            book, shape = affordable_code(p, cap, self.style)
            support = STATES[menu.support, role]
            local = {}
            for atom, path in enumerate(book):
                group = local.setdefault(path, np.zeros_like(w))
                group[support == atom] = w[support == atom]
            score = sum((remaining_tasks - max(1,len(path))) * menu.reward(part)
                        + menu.reward(part, 10.) + max(0,len(path)-1) * menu.reward(w) * part.sum()
                        for path, part in local.items() if part.sum() > 0.)
            cost = sum(len(path) * p[k] for k, path in enumerate(book))
            future = 4. * max(0., self.future(role))
            value = score - base + future - price * cost
            choices.append((round(value, 9), role, book, shape))
        v, role, book, shape = max(choices, key=lambda option: option[0])
        forced = cap > 3 * next_windows
        if v >= 0. or forced:
            return role, "flex-settle" if forced else "flex-value", (book, shape)
        return None, "flex-reserve", None


def play(seed, scenes, actor, notice_policy=None, *, terminal_receipt=None, before_cycle=None,
         exchange_receipt=None, joint_write=None, receipt_windows=WINDOWS, paced_quote=None):
    memory = ProgramStore()
    scheduled = {}
    episodes = []
    total = Counter()
    attainment = None
    for phase, scene in enumerate(scenes):
        if before_cycle is not None:
            before_cycle(phase, actor, memory, scheduled)
        ports = scene["slots"]
        actor.begin(phase, ports, memory.read_atoms(), memory.written)
        start = actor.panel()
        packet = None
        ticks = []
        count = Counter()
        for tick, task in enumerate(scene["tasks"]):
            clock = phase * WIDTH + tick
            arrivals = [scheduled.pop(clock)] if clock in scheduled else []
            actor.observe(arrivals)
            form, x = scope(task["task"], scene["aliases"])
            guess = actor.predict(form, x, task["old"])
            event = {"answer": guess, "arrivals": arrivals}
            hit = int(guess == task["gold"])
            count.update(first=hit, old=hit*int(task["old"]), bad=int(task["bad"]), released=len(arrivals))
            if task["notice"] is not None:
                offered = notice_policy is None or notice_policy(actor,phase,tick,task["old"],form,x)
                if notice_policy is not None:
                    event["request"] = offered
                    count["requests"] += int(offered)
                if offered:
                    scheduled[clock+5] = [phase, task["old"], form, x, task["notice"]]
            if packet is None and tick in receipt_windows:
                if paced_quote is None:
                    role, decision, offer = actor.select_receipt(tick)
                else:
                    pending = [(when - phase * WIDTH, form, point)
                               for when, (stamp, old, form, point, _reply) in sorted(scheduled.items())
                               if stamp == phase and not old]
                    role, decision, offer = paced_quote(actor, tick, pending)
                event["decision"] = decision
                count[decision] += 1
                if role is not None:
                    book, sizes = offer
                    packet = (role, book, ())
                    event.update(offer=[role, sizes, book])
                    count["offers"] += 1
            if packet is not None:
                role, book, prefix = packet
                assert actor.receipts < actor.limit
                alternate = exchange_receipt(actor, scene, phase, tick, role, book, prefix) if exchange_receipt else None
                if alternate is not None:
                    reply, mask, record, proved = alternate
                    actor.condition(mask)
                    actor.receipts += 1
                    actor.controller.spent += 1
                    event["receipt"] = reply
                    event["exchange"] = record
                    writes = []
                    for target, atom in proved:
                        actor.archive.certificate(target, atom)
                        lost = memory.commit(ports[target], phase, atom, ports)
                        actor.certified.add(target)
                        writes.append([target, atom, lost])
                    actor.stored = memory.read_atoms()
                    event["entailed"] = writes
                    count.update(paid=1, primitives=2, exchanges=1, entailed=len(writes),
                                 completed=int(bool(writes)), partial=int(not writes))
                    packet = None
                    ticks.append(event)
                    continue
                side = terminal_receipt(actor, scene, role, book, prefix) if terminal_receipt else None
                if side is None:
                    reply = deliver(scene, role, book, len(prefix))
                else:
                    reply, mask, event["side"] = side
                    count["side_receipts"] += 1
                prefix += (reply,)
                legal = tuple(k for k, word in enumerate(book) if word[:len(prefix)] == prefix)
                assert legal
                active = np.isin(STATES[:, role], legal)
                if side is not None:
                    assert len(legal) == 1 and np.array_equal(active & mask, mask)
                    active = mask
                actor.condition(active)
                event["receipt"] = reply
                actor.receipts += 1
                count.update(paid=1, primitives=2)
                if len(legal) == 1 or len(prefix) == max(len(book[k]) for k in legal):
                    if len(legal) == 1:
                        atom = ATOMS[legal[0]]
                        actor.archive.certificate(role, atom)
                        lost = memory.commit(ports[role], phase, atom, ports)
                        actor.stored = memory.read_atoms()
                        actor.certified.add(role)
                        event["write"] = [role, atom, lost]
                        count.update(completed=1, short=int(len(prefix)==1), long=int(len(prefix)==3))
                    else:
                        count["partial"] += 1
                    actor.controller.spent += 1
                    packet = None
                else:
                    packet = role, book, prefix
                if joint_write is not None:
                    writes = joint_write(actor, memory, role)
                    if writes:
                        event["joint_write"] = writes
                        count.update(joint_writes=len(writes), joint_evictions=sum(w[2] is not None for w in writes))
            ticks.append(event)
        assert packet is None
        end = actor.panel()
        panel_score = verify_panel(seed, phase, DEV, end, scene["current"])
        count.update(qualified=int(panel_score >= 18), panel_correct=panel_score)
        total.update(count)
        if attainment is None and total["qualified"] == TARGET:
            attainment = [phase, actor.receipts, total["released"]]
            actor.milestone = attainment
        episodes.append({"start_panel": start, "end_panel": end, "qualification": panel_score,
                         "ticks": ticks, "counts": count,
                         "stored": [[k, list(memory.values[k]), memory.written[k]] for k in sorted(memory.values)]})
    assert total["paid"] == actor.receipts <= actor.limit
    assert total["completed"] + total["partial"] == total["offers"]
    return {"cycles": episodes, "scores": total, "archive_bytes": actor.saved,
            "peak_archive": actor.archive.peak, "cap": actor.limit, "attainment": attainment,
            "queued": list(scheduled.values())}


def work(job):
    seed, source, _, fit, tuning = job
    scenes, result, recipe = controls(job)
    for label, config in ARMS.items():
        actor = PayperReceipt(seed, controllers(recipe, DEV, source, True), fit, tuning, config)
        result[label] = play(seed, scenes, actor)
    return result


def summarize(runs):
    totals = {}
    for arms in runs:
        for method, record in arms.items():
            counter = totals.setdefault(method, Counter())
            counter.update(record["scores"])
            qualified = record["scores"]["qualified"] >= TARGET
            counter["attained"] += qualified
            if record.get("attainment") is not None:
                phase, paid, released = record["attainment"]
                counter.update(milestone_phase=phase + 1, milestone_paid=paid, milestone_released=released)
    rows = [{k: {"total": v["scores"]} for k, v in arms.items()} for arms in runs]
    same = tuple(a for a, setup in ARMS.items() if a != MAIN and setup[1] == 26)
    comparison = paired(rows, MAIN, same, "first", .2)
    matched = [min((row[k]["attainment"][1] for k in ("reserve-32","prefix-flex-32")
                    if row[k]["attainment"] is not None), default=None) for row in runs]
    treatment = [row[MAIN]["attainment"][1] if row[MAIN]["attainment"] is not None else None for row in runs]
    jointly = [pair for pair in zip(treatment, matched, strict=True) if None not in pair]
    chosen, control = (sum(group) for group in zip(*jointly)) if jointly else (0, 0)
    feedback = {"both": len(jointly),
                "treatment_only": sum(a is not None and b is None for a,b in zip(treatment,matched,strict=True)),
                "control_only": sum(a is None and b is not None for a,b in zip(treatment,matched,strict=True)),
                "treatment_at_target": chosen,"control_at_target": control,
                "reduction": 1.-chosen/control if control else None}
    return totals, comparison, feedback


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("seeds", "exclusions", "inputs", "fit", "frozen", "calibration", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    seeds, old = (list(map(int,p.read_text().split())) for p in (args.seeds,args.exclusions))
    assert len(seeds) == len(set(seeds)) == 24 and set(seeds).isdisjoint(old)
    fit, frozen, cal = map(read,(args.fit,args.frozen,args.calibration))
    assert frozen["fit_sha"] == digest(args.fit) and cal["frozen_sha"] == digest(args.frozen)
    data = {k: read(args.inputs/f"{k}.json") for k in INPUTS}
    inputs = {k: digest(args.inputs/f"{k}.json") for k in (*INPUTS,"paced")}
    assert inputs == fit["input_shas"] == cal["input_shas"]
    assert set(seeds).isdisjoint(fit["trained_seeds"]+cal["seeds"])
    assert set(seeds).isdisjoint(s for obj in data.values() for s in obj["seeds"])
    recipe = read(args.inputs/"paced.json") | {"gate": data["prior"]["chosen"]["gate"],
               "coefficients": data["teacher"]["coefficients"], "opening_reuse": data["teacher"]["opening_reuse"]}
    params = ([np.asarray(v) for v in fit["coefficients"]],np.asarray(fit["continuation"]["learned:12.0"]))
    library(DEV)
    jobs = [(seed,data,recipe,params,cal["forecasts"]["calibrated-split"]) for seed in seeds]
    runs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed, arms in zip(seeds,pool.map(work,jobs),strict=True):
            runs.append(arms)
            print(seed, {k:(v["scores"]["first"],v["scores"]["paid"],v["scores"].get("short",0))
                         for k,v in arms.items()}, flush=True)
    totals, contrast, feedback = summarize(runs)
    save_json(args.output,{"seeds":seeds,"runs":runs,"totals":totals,"contrast":contrast,
                           "feedback":feedback,"inputs":inputs,"calibration":digest(args.calibration)})
    print({k:(v["first"],v["qualified"],v["attained"],v["paid"],v["short"],v["long"],v["completed"])
           for k,v in totals.items()},flush=True)
    print(contrast,feedback,flush=True)


if __name__ == "__main__":
    main()
