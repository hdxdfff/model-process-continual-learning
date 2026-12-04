"""Locate the actual filing decisions changed by valuation and calibrated forecasts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.audit_model_process_v2_neural_delivery import activities
from scripts.model_process_cycle_workload import file_hash, put
from scripts.verify_model_process_cycle_study import read


PAIRS = (
    ("trained-calibrated_tail","trained-calibrated"),
    ("trained-calibrated_tail","trained-public_tail"),
    ("trained-calibrated_tail","trained-calibrated_peer_tail"),
)


def first_difference(left, right, left_trace, right_trace, *, fixed_forecast):
    for index,(own, public) in enumerate(zip(left,right,strict=True)):
        if own != public:
            before, alternative = left_trace[index], right_trace[index]
            assert before["view"]==alternative["view"]
            if fixed_forecast:
                assert before["quality"]==alternative["quality"]
                assert before["values"]!=alternative["values"]
            else:
                assert before["quality"]!=alternative["quality"]
            return {"clock":index,"own":own,"public":public}
    return None


def paired_actions(first, second, *, fixed_forecast):
    left, right = read(first/"events.json"), read(second/"events.json")
    le, re = read(first/"end.json"), read(second/"end.json")
    la, ra = activities(left), activities(right)
    assert len(la)==len(ra)==128
    ld, rd = set(le["accepted"]), set(re["accepted"])
    first = first_difference(la,ra,left,right,fixed_forecast=fixed_forecast)
    if first is None:
        assert ld==rd and le["used"]==re["used"]
    return {
        "first":first,
        "changed_clocks":sum(u!=v for u,v in zip(la,ra,strict=True)),
        "only_left":sorted(ld-rd),
        "only_right":sorted(rd-ld),
        "left_cost":le["used"],
        "right_cost":re["used"],
    }


def totals(rows):
    kinds = Counter()
    for row in rows:
        delta=row["first"]
        if delta is not None:
            kinds[delta["own"]["kind"]+"/"+delta["public"]["kind"]]+=1
    return {
        "paths":len(rows),
        "changed_paths":sum(row["first"] is not None for row in rows),
        "changed_clocks":sum(row["changed_clocks"] for row in rows),
        "left_only_filings":sum(len(row["only_left"]) for row in rows),
        "right_only_filings":sum(len(row["only_right"]) for row in rows),
        "left_cost":sum(row["left_cost"] for row in rows),
        "right_cost":sum(row["right_cost"] for row in rows),
        "first_changes":kinds,
    }


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    deliver=args.study/"delivery"
    proof=read(deliver/"verification.json")
    reg=read(args.study/"registration.json")
    assert proof["verified"] and proof["registration"]==file_hash(args.study/"registration.json")
    assert proof["future_values"]==file_hash(deliver/"development-future-values.json")
    marked={}
    for lhs,rhs in PAIRS:
        rows=[]
        for item in proof["histories"]:
            for actor in item["actors"]:
                seed=actor["seed"]
                prefix=f"{item['history']}-{seed}-"
                diff=paired_actions(deliver/(prefix+lhs),deliver/(prefix+rhs),fixed_forecast=rhs=="trained-calibrated")
                tracked=actor["delivery"]
                assert tracked[lhs]["accepted"]-tracked[rhs]["accepted"]==len(diff["only_left"])-len(diff["only_right"])
                rows.append({"history":item["history"],"style":item["style"],"seed":seed,**diff})
        assert len(rows)==3*dict(reg["budget_valuation"]["cohorts"])["sealed"]
        marked[lhs+"/vs/"+rhs]={"aggregate":totals(rows),"histories":rows}
    tables=read(deliver/"development-future-values.json")
    shadow_cost={}
    for author,table in tables.items():
        shadow_cost[author] = {
            str(n):[round(a-b,12) for a,b in zip(values[1:],values[:-1],strict=True)]
            for n,values in enumerate(table) if n in (1,4,8,15)
        }
    put(args.output,{"verification":file_hash(deliver/"verification.json"),
                     "decision_effects":marked,"marginal_development_values":shadow_cost})
    print({k:v["aggregate"] for k,v in marked.items()})


if __name__=="__main__":
    main()
