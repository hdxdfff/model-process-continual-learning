"""Freeze novelty tags from registered inputs before opening any new outcomes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_private_transfer import ORIGIN_SUPPORT
from scripts.run_model_process_paid_binding import SHEETS, geometry
from scripts.verify_model_process_cycle_study import read, semantics


def checked(file, digest):
    assert file_hash(file)==digest, file
    return read(file)


def registered_shapes(root):
    reg=read(root/"registration.json")
    pairs=(("public","stream"),("audit-public","audit"),("panel-public","panels"))
    for entry in reg["cohorts"]:
        store=root/"cohorts"/str(entry["seed"])
        for source,key in pairs:
            contents=checked(store/(source+".json"),entry["objects"][source])[key]
            rows=[r for panel in contents for r in panel] if key=="panels" else contents
            yield from rows


def local_holdouts(root):
    reg=read(root/"registration.json")
    for entry in reg["entries"]:
        path=root/"cohorts"/str(entry["seed"])/"queries.json"
        yield from checked(path,entry["queries"])


def mask(registry, observed, training, protected):
    cumulative, overlapping=Counter(),Counter()
    seen_geometry=defaultdict(Counter)
    items=[]
    for entry, buckets in registry:
        row_masks={}
        for name, rows in buckets:
            novel=[]
            for row in rows:
                form=geometry(row)
                assert form not in training and form not in protected
                old=form in observed
                cumulative[name]+=1
                overlapping[name]+=old
                seen_geometry[name][form]+=1
                if not old:
                    novel.append(row["task"]["task_id"])
            row_masks[name]=novel
        items.append({"seed":entry["seed"],"novel_tasks":row_masks})
    return {
        "count":dict(cumulative),
        "earlier_geometry_overlap":dict(overlapping),
        "within_new_study_unique_geometries":{name:len(forms) for name,forms in seen_geometry.items()},
        "histories":items,
    }


def audit(root, earlier_reference, local_selection):
    reg=read(root/"registration.json")
    method=checked(root/"method.json",reg["method"])
    assert not method["engineering"] and method["factorial"] and len(reg["cohorts"])==10
    excluded=set(checked(root/"excluded.json",method["exclusion"]))
    guard=set(checked(root/"origin-geometries.json",method["origin_exclusion"]))
    prior_rows=tuple(registered_shapes(earlier_reference))
    prior_literal={semantics(row["task"])[1] for row in prior_rows}
    earlier={geometry(row) for row in prior_rows}
    protected={geometry(row) for row in local_holdouts(local_selection)}
    assert prior_literal <= excluded
    assert protected <= guard
    training=set()
    history_shapes=set()
    registries=[]
    for entry in reg["cohorts"]:
        cohort=root/"cohorts"/str(entry["seed"])
        origins=checked(cohort/ORIGIN_SUPPORT,entry["origin"]["files"][ORIGIN_SUPPORT])
        assert len(origins)==100
        training.update(geometry(s["item"]) for s in origins)
        records={name:checked(cohort/(name+".json"),entry["objects"][name])
                 for name in ("public","panel-public","audit-public")}
        audit_rows=records["audit-public"]["audit"]
        panels=[row for panel in records["panel-public"]["panels"] for row in panel]
        registered=records["public"]["stream"]
        all_rows=(*registered,*audit_rows,*panels)
        assert len(registered)==500 and len(panels)==480 and len(audit_rows)==96
        assert len({geometry(row) for row in all_rows})==len(all_rows)
        for row in all_rows:
            literal=semantics(row["task"])[1]
            assert literal not in excluded and literal not in history_shapes
            history_shapes.add(literal)
        registries.append((entry,(("stream",registered),("held",audit_rows),("panel",panels))))
    assert training | protected == guard
    detail=mask(registries,earlier,training,protected)
    return {
        "registration":file_hash(root/"registration.json"),
        "earlier_reference":file_hash(earlier_reference/"registration.json"),
        "local_selection":file_hash(local_selection/"registration.json"),
        "training_geometries":len(training),
        "protected_local_holdout_geometries":len(protected),
        "raw_prior_overlap":0,
        "normalized_training_or_local_selection_overlap":0,
        "meaning":"Earlier paid benchmark geometries do not belong to the inherited training receipts. Tags are for sensitivity checks; the complete registered cohorts remain primary.",
        **detail,
    }


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--earlier-reference",type=Path,required=True)
    p.add_argument("--local-selection",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    result=audit(args.study,args.earlier_reference,args.local_selection)
    put(args.output,result)
    print("REGISTERED NOVELTY",result["count"],result["earlier_geometry_overlap"])
