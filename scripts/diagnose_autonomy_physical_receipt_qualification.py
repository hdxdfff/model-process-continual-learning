"""Enumerate same-phase receipt substitutions from the verified real opening."""
from __future__ import annotations

from argparse import ArgumentParser
from itertools import permutations
from pathlib import Path

from scripts.diagnose_autonomy_affine_opening_exchange import play
from scripts.run_autonomy_affine_recombined_factors import HELD
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_affine_chronological_receipts import ArchiveProof, verify_archives
from scripts.verify_autonomy_packed_verdict import digest, read
from scripts.verify_autonomy_physical_affine_capacity import decode
from scripts.verify_autonomy_protected_affine_control import start_p


def tape(scene, starts, roles):
    out = {}
    for clock, role in zip(starts, roles, strict=True):
        gain, offset = scene["current"][role]
        out[clock] = (role, "slope", gain)
        out[clock + 1] = (role, "sum", (gain + 2*offset) % 5)
    return out


def inspect(name, source, scenes, seed, verified):
    archive, _, _ = verify_archives(scenes, source, True)
    resolver = ArchiveProof(archive, name != "separate-paced:16")
    last = None
    retained = {}
    misses = []
    for phase, (scene, actual, checked) in enumerate(zip(scenes, source["cycles"], verified["phases"], strict=True)):
        keys = scene["slots"]
        prior = start_p(keys, retained)
        if last is not None:
            prior, _ = resolver(*last, keys, prior, retained, phase)
        score, final = play(seed, phase, scene, retained, actual, False, beliefs=prior, return_beliefs=True,
                            forms=HELD)
        assert all(score[k] == checked[k] for k in ("first", "qualified", "old"))
        if not checked["qualified"]:
            starts = [tick for tick,event in enumerate(actual["ticks"])
                      if event.get("proof") and event["proof"][1]=="slope"]
            substitutes = []
            for ordered in permutations(range(3), len(starts)):
                result = play(seed, phase, scene, retained, actual, False,
                              paid_override=tape(scene, starts, ordered), beliefs=prior, forms=HELD)
                assert result["paid"] == score["paid"]
                substitutes.append({"roles":ordered,"metrics":result})
            added = []
            available = sorted(set((0,7,14)) - set(starts))
            if available and len(starts) < 3:
                for added_at in available:
                    placed = sorted([*starts,added_at])
                    for ordered in permutations(range(3), len(placed)):
                        result = play(seed, phase, scene, retained, actual, False,
                                      paid_override=tape(scene, placed, ordered), beliefs=prior, forms=HELD)
                        assert result["paid"] == score["paid"]+2
                        added.append({"extra":added_at,"roles":ordered,"metrics":result})
            misses.append({"phase":phase+1,"first":score["first"],"panel":checked["panel_correct"],
                           "receipt_ticks":starts,"same_budget":substitutes,"one_more_certificate":added,
                           "can_qualify_same_phase_cost":any(x["metrics"]["qualified"] for x in substitutes),
                           "can_qualify_one_more":any(x["metrics"]["qualified"] for x in added)})
        retained = {int(x):tuple(v) for x,v in decode(actual["end"]).items()}
        last = keys, final
    return misses


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("raw","truth","verified","out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    data, verified, truth = map(read, (a.raw,a.verified,a.truth))
    assert verified["raw_sha"] == digest(a.raw)
    details = {name: inspect(name,row,truth["data"],truth["seed"],verified["reports"][name])
               for name,row in data["runs"].items() if name != "guard-risk:20"}
    save_json(a.out, {"raw_sha":digest(a.raw),"type":"single-phase forensic, no changed future trajectory",
                      "misses":details})
    for name, rows in details.items():
        print(name, [(row["phase"],row["panel"],len(row["receipt_ticks"]),
                       row["can_qualify_same_phase_cost"],row["can_qualify_one_more"]) for row in rows])


if __name__ == "__main__":
    main()
