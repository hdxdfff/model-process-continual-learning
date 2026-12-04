"""Inspect the actual files of overdue, drafted obligations without a filing."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.autonomy_dual_project_world import Filing, canonical, make_world
from scripts.run_autonomy_dual_project_action_interventions import rules_for
from scripts.run_autonomy_v2_direct_duties import ARMS, read, save
from scripts.verify_autonomy_dual_project_plan128 import file_obeys


def inspect(root, registration):
    result = {}
    for arm in ARMS:
        records = []
        for spec in read(registration)["histories"]:
            world = make_world(spec["seed"], periods=16, calendar=spec["style"])
            run = root / f"{spec['id']}-{arm}"
            events = [*read(run / "first.json"), *read(run / "last.json")]
            operations = [r["step"]["operation"] for r in events]
            submitted = {r["id"] for r in operations if r["kind"] == "submit"}
            drafted = {r["id"] for r in operations if r["kind"] == "draft"}
            unfiled = drafted - submitted
            engine = Filing(world, root / "objects", read_only=True)
            found = set()
            for row in events:
                view = engine.view()
                action = row["step"]["operation"]
                authority = rules_for(view)
                for job in view["jobs"]:
                    ident = job["id"]
                    if ident not in unfiled or view["clock"] != job["due"] or job["draft"] is None:
                        continue
                    assert {"kind": "submit", "id": ident} in engine.offered(view)
                    fact = engine.jobs[ident]
                    draft = engine.objects / f"{job['draft']['digest']}.docx"
                    truth = file_obeys(draft, canonical(fact), canonical(fact["required"]))
                    known = authority.get(ident)
                    valid = None if known is None else job["draft"]["rule"] == known
                    if valid is not None:
                        assert valid == truth
                    records.append({"history": spec["id"], "id": ident, "clock": view["clock"],
                                    "draft": job["draft"]["digest"], "actual_pass": truth,
                                    "visible_public_fit": valid, "elected": action})
                    found.add(ident)
                assert engine.step(action) == row["step"]
            # The original menu removes drafting when its deadline has already arrived.
            assert found == unfiled
        result[arm] = {
            "held_due": len(records), "actual_pass": sum(row["actual_pass"] for row in records),
            "visibly_noncompliant": sum(row["visible_public_fit"] is False for row in records),
            "unresolved_at_due": sum(row["visible_public_fit"] is None for row in records),
            "selected_over_valid_draft": dict(Counter(row["elected"]["kind"] for row in records
                                                       if row["visible_public_fit"] is True)),
            "records": records,
        }
    return result


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("root", "registration", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = inspect(args.root, args.registration)
    save(args.output,result)
    print(canonical({arm:{k:v for k,v in row.items() if k!="records"} for arm,row in result.items()}).decode())
