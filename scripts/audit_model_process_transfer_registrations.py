"""Recheck source and held-task exclusion across both continuation studies."""
from collections import Counter
from pathlib import Path
from sys import argv
from scripts.model_process_cycle_workload import file_hash, put
from scripts.run_model_process_paid_binding import geometry
from scripts.verify_model_process_paid_binding import examples
from scripts.verify_model_process_cycle_study import read, semantics

transfer, local, out = map(Path, argv[1:])
tm=read(transfer/"method.json")
tr=read(transfer/"registration.json")
assert tr["method"] == file_hash(transfer/"method.json")
registered=transfer/"origin-geometries.json"
assert tm["origin_exclusion"] == file_hash(registered)
geometry_hold=set(read(registered))
local_reg=read(local/"registration.json")
seen=set(read(transfer/"excluded.json"))
private_shapes, union = set(), set()
counts=Counter()
for e in tr["cohorts"]:
    root=transfer/"cohorts"/str(e["seed"])
    for name, expected in e["origin"]["files"].items():
        assert file_hash(root/name)==expected
    origin=read(root/"origin-support.json")
    private_shapes.update(geometry(r["item"]) for r in origin)
    assert len(origin)==100 and len({row["receipt"]["id"] for row in origin})==100
    stream, _, audit, _, panel, _=examples(root,e,tm,seen,forbidden=geometry_hold)
    numeric=[geometry(r) for r in stream]
    assert len(numeric)==len(set(numeric))
    for split, entries in (("stream",stream),("audit",audit),("panel",[r for group in panel for r in group])):
        counts[split]+=len(entries)
        union.update(semantics(r["task"])[1] for r in entries)
assert private_shapes == geometry_hold and len({e["origin"]["seed"] for e in tr["cohorts"]})==10
s=set()
total=0
for entry in local_reg["entries"]:
    path=local/"cohorts"/str(entry["seed"])/"queries.json"
    assert entry["queries"]==file_hash(path)
    queries=read(path)
    shape={semantics(r["task"])[1] for r in queries}
    assert len(shape)==len(queries) and shape.isdisjoint(s) and shape.isdisjoint(union)
    assert not any(geometry(row) in geometry_hold for row in queries)
    s.update(shape)
    total+=len(queries)
record={"transfer_registration":file_hash(transfer/"registration.json"),"local_registration":file_hash(local/"registration.json"),
        "verified_prior_feedback_entries":1000,"unique_prior_numeric_geometries":len(geometry_hold),
        "transfer":{"distinct_recipient_histories":len(tr["cohorts"]),"rows":counts},
        "local":{"distinct_holdout_histories":len(local_reg["entries"]),"rows":total},
        "new_split_raw_overlap":len(s & union),
        "origin_normalized_overlap":0}
put(out,record)
print(record)
