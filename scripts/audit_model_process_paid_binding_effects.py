"""Aggregate paid protocol results by independent history and replay paired estimates."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from json import dumps, loads
from math import fsum
from pathlib import Path
from random import Random

from scripts.model_process_private_transfer import RETRIEVAL_MODES


PAIRS = (
    ("posterior-active5", "posterior-fixed5"),
    ("posterior-active4", "posterior-fixed4"),
    ("posterior-active4", "posterior-fixed5"),
    ("posterior-fixed5", "gradient-fixed5"),
)


def read(path):
    return loads(path.read_bytes())


def get_score(row, group, field):
    counts = row["scores"][group]
    return counts[field] / counts["n"]


def samples(values, draws):
    size = len(values)
    return sorted(fsum(values[i] for i in draw) / size for draw in draws)


def bounds(ordered, places=8):
    return [round(ordered[int((len(ordered)-1)*q)], places) for q in (0.025, 0.975)]


def diff(left, right, draws):
    values = [a-b for a,b in zip(left,right,strict=True)]
    return {"active": round(fsum(left)/len(left),8), "baseline": round(fsum(right)/len(right),8),
            "diff": round(fsum(values)/len(values),8), "interval": bounds(samples(values,draws)),
            "per_history": values}


def bootstrap_report(records, method):
    rng = Random(method["bootstrap_seed"])
    n = len(records)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(method["bootstrap_draws"])]
    result = {}
    fields = ("code","numeric","first","sustained","attainment","paid")
    if method.get("opening_scopes"):
        fields += ("opening_code", "opening_numeric", "opening_attainment", "crossed_numeric", "return_numeric")
    for left, right in method.get("comparisons", PAIRS):
        arms = ([row["arms"][left] for row in records], [row["arms"][right] for row in records])
        report = {}
        for field in fields:
            values = []
            for name, modes in zip((left, right), arms, strict=True):
                view = "rag-" if name in RETRIEVAL_MODES else ""
                attainment = "rag_attainment" if view else "attainment"
                if field in ("code","numeric"):
                    measure = "code" if field=="code" else "digit"
                    values.append([get_score(mode,view+"stream/all",measure) for mode in modes])
                elif field in ("opening_code", "opening_numeric", "crossed_numeric", "return_numeric"):
                    group, metric = field.split("_")
                    values.append([get_score(mode, view + "stream/" + group, "code" if metric == "code" else "digit")
                                   for mode in modes])
                elif field == "opening_attainment":
                    window = method["opening_scopes"]
                    values.append([sum(p["hit"] for p in mode[attainment][:window]) / window for mode in modes])
                else:
                    key = "hit" if field=="attainment" else field
                    values.append([fsum(p[key] for p in mode[attainment])/len(mode[attainment]) for mode in modes])
            a,b = values
            record = diff(a,b,draws)
            if field in ("first","sustained","paid") and fsum(b)>0:
                record["relative_reduction"] = round(1-fsum(a)/fsum(b),8)
                ratios = sorted(1-fsum(a[k] for k in draw)/fsum(b[k] for k in draw)
                                for draw in draws if fsum(b[k] for k in draw)>0)
                record["relative_interval"] = bounds(ratios)
            report[field] = record
        result[left+"/vs/"+right] = report
    return result, draws


def total_scores(rows):
    totals = defaultdict(Counter)
    for row in rows:
        for group, counts in row["scores"].items():
            totals[group].update(counts)
    return totals


def factorial_summary(records, method, draws, paired):
    profiles=method["factorial"]
    assert set(profiles)=={"joint/joint","joint/local","local/joint","local/local"}
    dispatch="posterior-inherited-local-active5"
    strongest=method["strongest_control"]["policy"]
    stream_view,closed_view=method["strongest_control"]["views"]
    sections=("stream/opening","stream/crossed","stream/return","stream/all","held/transfer")
    estimates={}
    for section in sections:
        estimates[section]={}
        for field in ("code","digit"):
            ys={f:[get_score(row["arms"][m],section,field) for row in records] for f,m in profiles.items()}
            jj,jl,lj,ll=(ys[f] for f in ("joint/joint","joint/local","local/joint","local/local"))
            model1,model0=[],[]
            practice1,practice0=[],[]
            for a,b,c,d in zip(jj,jl,lj,ll,strict=True):
                model1.append((c+d)/2)
                model0.append((a+b)/2)
                practice1.append((b+d)/2)
                practice0.append((a+c)/2)
            estimates[section][field]={
                "inherited_weights":diff(model1,model0,draws),
                "online_update_rule":diff(practice1,practice0,draws),
                "interaction":diff([d-b for b,d in zip(jl,ll,strict=True)],
                                   [c-a for a,c in zip(jj,lj,strict=True)],draws),
            }
    local=profiles["local/local"]
    for row in records:
        arms=row["arms"]
        assert all(arms[m]["resources"]["purchases"]==arms[strongest]["resources"]["purchases"] for m in profiles.values())
        assert all(arms[m]["resources"]["retrieval_reads"]==0 for m in (*profiles.values(),dispatch))
    primary=diff([get_score(r["arms"][local],"stream/all","code") for r in records],
                 [get_score(r["arms"][strongest],stream_view,"code") for r in records],draws)
    held=diff([get_score(r["arms"][local],"held/transfer","digit") for r in records],
              [get_score(r["arms"][strongest],closed_view,"digit") for r in records],draws)
    old=diff([get_score(r["arms"][local],"old-after/all","code") for r in records],
             [get_score(r["arms"][local],"old-before/all","code") for r in records],draws)
    cost=paired[dispatch+"/vs/"+local]
    thresholds=method["thresholds"]
    return {"estimates":estimates,"primary":primary,"held_same_support":held,"old_skill_local":old,
            "cost_within_same_local_weights":{f:cost[f] for f in ("paid","first","sustained","attainment")},
            "registered_checks":{
                "all_histories":len(records)==method["histories"] and not method["engineering"],
                "same_receipt_first_attempt":100*primary["diff"]>=thresholds["first_attempt_pp"] and
                        100*primary["interval"][0]>thresholds["first_attempt_ci_lower_pp_exclusive"],
                "average_old_skill":100*old["diff"]>=thresholds["old_skill_min_pp"],
                "threshold_feedback":cost["first"]["relative_reduction"]>=thresholds["threshold_feedback_relative_reduction"],
            }}


def acquisition_summary(records, method, draws, paired):
    plan = method["acquisition_comparison"]
    active, fixed = plan["private_active"], plan["private_fixed"]
    retrieval = (plan["retrieval_fixed"], plan["retrieval_active"])
    first = [get_score(row["arms"][active], "stream/all", "code") for row in records]
    controls = [[get_score(row["arms"][name], "rag-stream/all", "code") for row in records]
                for name in retrieval]
    strongest = max(range(len(retrieval)), key=lambda i: fsum(controls[i]))
    advantage = diff(first, controls[strongest], draws)
    deltas = [[p - q for p, q in zip(first, control, strict=True)] for control in controls]
    paired_max_interval = bounds(sorted(
        min(fsum(delta[i] for i in draw) / len(draw) for delta in deltas)
        for draw in draws
    ))
    advantage.update({"baseline_mode": retrieval[strongest], "interval": paired_max_interval})
    old = diff([get_score(row["arms"][fixed], "old-after/all", "code") for row in records],
               [get_score(row["arms"][fixed], "old-before/all", "code") for row in records], draws)
    held = diff([get_score(row["arms"][active], "held/transfer", "digit") for row in records],
                [get_score(row["arms"][retrieval[strongest]], "rag-held/transfer", "digit") for row in records], draws)
    cost = paired[active+"/vs/"+fixed]["first"]
    cutoffs = method["thresholds"]
    return {
        "primary": advantage, "held_against_first_attempt_control": held,
        "old_skill_local": old, "same_model_threshold_cost": cost,
        "actual_active_purchase_overlap": sum((Counter(row["active_acquisition"]) for row in records), Counter()),
        "registered_checks": {
            "all_histories": len(records)==method["histories"] and not method["engineering"],
            "strongest_control_first_attempt": 100*advantage["diff"] >= cutoffs["first_attempt_pp"] and
                100*advantage["interval"][0] > cutoffs["first_attempt_ci_lower_pp_exclusive"],
            "average_old_skill": 100*old["diff"] >= cutoffs["old_skill_min_pp"],
            "threshold_feedback": cost["relative_reduction"] >= cutoffs["threshold_feedback_relative_reduction"],
        },
    }


def summary(report, method, diagnostics):
    records = report["histories"]
    recomputed, draws = bootstrap_report(records,method)
    assert recomputed == report["paired"]
    assert report["registration"] == diagnostics["registration"]
    assert [r["seed"] for r in records] == [r["seed"] for r in diagnostics["histories"]]
    modes = {}
    for mode in method["policy"]:
        rows = [r["arms"][mode] for r in records]
        probes = [p for row in rows for p in row["attainment"]]
        rag = [p for row in rows for p in row["rag_attainment"]]
        resource = Counter()
        quarter = defaultdict(Counter)
        diagnostics_total = defaultdict(Counter)
        for row, other in zip(rows,diagnostics["histories"],strict=True):
            resource.update(row["resources"])
            sections = other["arms"][mode]
            for label in ("purchase","protocol"):
                group = sections.get(label,{})
                if label=="protocol":
                    for partition, values in group["quarters"].items():
                        quarter[partition].update(values)
                    group = group["all"]
                diagnostics_total[label].update(group)
        totals = total_scores(rows)
        old = {}
        for field in ("code","digit"):
            old[field] = diff([get_score(row,"old-after/all",field) for row in rows],
                              [get_score(row,"old-before/all",field) for row in rows],draws)
        families = {}
        for key in totals:
            if not key.startswith("old-before/family/"):
                continue
            later = key.replace("old-before/","old-after/",1)
            families[key.rsplit("/",1)[-1]] = {
                "n":totals[key]["n"],
                "code_gain":round((totals[later]["code"]-totals[key]["code"])/totals[key]["n"],8),
                "digit_gain":round((totals[later]["digit"]-totals[key]["digit"])/totals[key]["n"],8),
            }
        modes[mode] = {
            "scopes":len(probes), "resources":resource, "scores":totals, "old_after_minus_before":old,
            "old_family":families,"first_by_cap":[sum(p["first"]<=q for p in probes) for q in range(method["censor"])],
            "sustained":sum(p["sustained"]!=method["censor"] for p in probes),
            "terminal_hit":sum(p["terminal_hit"] for p in probes),
            "diagnostics":diagnostics_total, "quarter":quarter,
        }
        if rag:
            modes[mode]["rag_first_by_cap"] = [sum(p["first"]<=q for p in rag) for q in range(method["censor"])]
            if method.get("acquisition_comparison"):
                modes[mode]["rag_sustained"] = sum(p["sustained"]!=method["censor"] for p in rag)
                modes[mode]["rag_terminal_hit"] = sum(p["terminal_hit"] for p in rag)
    main = []
    comparisons = (
        ("posterior-active5","posterior-fixed5","stream/all","stream/all"),
        ("posterior-active5","gradient-fixed5","stream/all","stream/all"),
        ("posterior-active5","frozen","stream/all","rag-stream/all"),
        ("posterior-active5","frozen","held/transfer","held/transfer"),
        ("posterior-active5","frozen","held/transfer","rag-held/transfer"),
    )
    if method.get("opening_scopes"):
        inherited = "posterior-inherited-fixed5"
        policies = [name for name in method["inherited_policies"] if name in modes]
        sections = ("stream/opening", "stream/crossed", "stream/return", "stream/all", "held/transfer")
        comparisons = tuple((policy, "frozen", phase, "rag-" + phase)
                            for policy in policies for phase in sections)
        if "posterior-fixed5" in modes:
            comparisons += tuple((inherited, "posterior-fixed5", phase, phase) for phase in sections)
    for comparison in comparisons:
        active,control,group,reference = comparison
        changes = {}
        for field in ("code","digit"):
            changes[field] = diff([get_score(r["arms"][active],group,field) for r in records],
                                  [get_score(r["arms"][control],reference,field) for r in records],draws)
        main.append({"active":active,"control":control,"group":group,"reference":reference,**changes})
    result = {"registration":report["registration"],"primary_reproduced":True,
              "histories":len(records),"pairs":recomputed,"comparisons":main,"arms":modes}
    if method.get("factorial"):
        result["factorial"] = factorial_summary(records,method,draws,recomputed)
    if method.get("acquisition_comparison"):
        result["acquisition"] = acquisition_summary(records,method,draws,recomputed)
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    report = read(args.root/"verification.json")
    method = read(args.root/"method.json")
    diagnoses = read(args.root/"acquisition-diagnostics.json")
    result = summary(report,method,diagnoses)
    with args.output.open("x",encoding="utf-8",newline="\n") as stream:
        stream.write(dumps(result,indent=2,sort_keys=True)+"\n")
    print("REPLAYED PAIRED ESTIMATES",result["histories"],len(result["pairs"]))
