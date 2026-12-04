"""Exercise one real 21st publication with matched eviction choices."""

from collections import Counter

import numpy as np

from scripts.autonomy_composed_output_factors import CAPACITY, WIDTH
from scripts.autonomy_composed_posterior import choices
from scripts.autonomy_composed_rank import EPOCHS, PERIOD, example
from scripts.autonomy_condition_before_projection import study_queries
from scripts.run_autonomy_consolidation_timing import witness
from scripts.run_autonomy_hidden_rank_bank import STEPS, ZERO, binding
from scripts.run_autonomy_late_numeric_long import fields
from scripts.run_autonomy_composed_scoped_ordinal import scope
from scripts.verify_autonomy_versioned_receipt_learning import assess


def public_loss(points, mass):
    field, ties, codes = study_queries()
    found = np.take_along_axis(codes, choices(np.asarray(points), field, ties), axis=1)
    erased = np.take_along_axis(codes, choices(np.asarray(ZERO)[:1], field, ties), axis=1)[:, 0]
    total = 0.
    for ballots, none in zip(found, erased, strict=True):
        values = np.bincount(ballots, weights=mass, minlength=6)
        total += values.max() - values[none]
    return total / len(found)


def order(slots, restored, tasks):
    old = Counter(scope(card) for t, card in enumerate(tasks) if t >= STEPS - 100
                  and 0 <= card["date"] < t // PERIOD)
    ranked = []
    for j, key in enumerate(slots[:-1]):
        cost = round(public_loss(restored["readouts"][key], restored["mass"][key]) + .025 * old[key], 10)
        ranked.append([j, cost, old[key]])
    return min(ranked, key=lambda q: (q[1], q[0]))[0], ranked


def run_pressure(draw, seed, arm, final, call):
    world, _, _ = binding(draw, seed)
    slots = final["state"]["slots"]
    before = final["audit"]
    assert len(slots) == CAPACITY and all(slots)
    source = slots[-1]
    key = source.rsplit(":", 1)[0] + f":{EPOCHS}"
    assert key not in slots
    predicted, ranking = order(slots, before, world["tasks"])
    body = {}
    for mode, victim in (("fifo", 0), ("predicted", predicted)):
        calls = []

        def ask(op, **values):
            q = values | {"op": op}
            received = call(q)
            calls.append([q, received])
            return received["reply"]

        assert ask("restore", name=f"{seed}-{arm}-{STEPS}") == slots
        assert ask("start", scope=key) == ZERO
        points, mass = before["readouts"][source], before["mass"][source]
        fitted = ask("fit", support=points, initial_mass=mass)
        assert fitted["max_error"] <= 2e-5
        released = ask("commit", slot=victim)
        assert released["evicted"] == slots[victim] and released["slots"][victim] == key
        assert released["mass"] == mass and released["support"] == fitted["support"]
        after = ask("audit")
        assert set(after["readouts"]) == set(slots) - {slots[victim]} | {key}
        for preserved in set(slots) - {slots[victim]}:
            assert all(after[name][preserved] == before[name][preserved] for name in ("readouts", "mass", "erased"))
        assert after["readouts"][key] == fitted["support"] and len(fitted["support"]) == WIDTH
        card = world["tasks"][(EPOCHS - 1) * PERIOD]
        votes = [ask("vote", scope=key, **fields(example(q))) for q in witness(draw, seed, EPOCHS - 1, card)[:4]]
        body[mode] = {"victim": victim, "lost": slots[victim], "after": after, "votes": votes, "rpcs": calls}
    return {"source": source, "new": key, "ranking": ranking, "branches": body}


def grade(draw, seed, data, final):
    from scripts.autonomy_composed_posterior import score_set
    from scripts.verify_autonomy_physical_late_receipts import Trace

    world, truth, _ = binding(draw, seed)
    tapes = {k: Trace(v) for k, v in data["branches"].items()}

    # Use independent sequence consumption and a physical weight audit in each branch.
    references = final["audit"]
    slots = final["state"]["slots"]
    wanted, ranking = order(slots, references, world["tasks"])
    assert ranking == data["ranking"] and data["source"] == slots[-1]
    assert data["new"] == slots[-1].rsplit(":", 1)[0] + f":{EPOCHS}"
    picks = {"fifo": 0, "predicted": wanted}
    results = {}
    before = []
    for era, k in enumerate(slots):
        tasks = witness(draw, seed, era, world["tasks"][era * PERIOD])
        before.append(assess(tasks, np.asarray(references["readouts"][k]), np.asarray(references["mass"][k]), truth))
    for mode, victim in picks.items():
        received = data["branches"][mode]
        src, key, tape = data["source"], data["new"], tapes[mode]
        assert received["victim"] == victim and received["lost"] == slots[victim]
        assert tape.use("restore", name=f"{seed}-{final['arm']}-{STEPS}") == slots
        assert tape.use("start", scope=key) == ZERO
        points, mass = references["readouts"][src], references["mass"][src]
        written = tape.use("fit", support=points, initial_mass=mass)
        np.testing.assert_allclose(written["support"], points, atol=2e-5, rtol=0.)
        exchanged = tape.use("commit", slot=victim)
        assert exchanged["slots"] == slots[:victim] + [key] + slots[victim + 1:]
        assert exchanged["evicted"] == slots[victim]
        after = tape.use("audit")
        assert after == received["after"] and len(after["readouts"]) == CAPACITY
        assert after["readouts"][key] == exchanged["support"] == written["support"]
        assert after["mass"][key] == exchanged["mass"] == mass and after["erased"][key] == ZERO
        preserved = set(slots) - {slots[victim]}
        for attr in ("readouts", "mass", "erased"):
            assert set(after[attr]) == preserved | {key}
            assert all(after[attr][k] == references[attr][k] for k in preserved)
        check = witness(draw, seed, EPOCHS - 1, world["tasks"][(EPOCHS - 1) * PERIOD])
        for i, q in enumerate(check[:4]):
            item = example(q)
            want = int(score_set(np.asarray(after["readouts"][key]), np.asarray(mass), item[3], item[-1], item[4]))
            assert tape.use("vote", scope=key, **fields(item)) == received["votes"][i] == want
        tape.complete()
        old = slots[victim]
        panel = witness(draw, seed, victim, world["tasks"][victim * PERIOD])
        masked = assess(panel, np.asarray(references["erased"][old]), np.asarray(references["mass"][old]), truth)
        results[mode] = {"lost": old, "before": before[victim], "after": masked, "bill": tape.bill, "peak": tape.peak}
    return {"probes": sum(before), "pre": before, "branches": results}
