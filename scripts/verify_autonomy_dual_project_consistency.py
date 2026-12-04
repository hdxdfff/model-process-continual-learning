"""Independently verify filing artifacts and pair-level inference from sealed choices."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random

from scripts.autonomy_dual_project_world import fingerprint
from scripts.run_autonomy_dual_project_consistency import (
    ARMS, CHARGE_WIDTH, PLAN, PROBES, WORLDS, choice, enact, environment,
    initialize, item, observations, request,
)
from scripts.run_autonomy_dual_project_plan128 import read, save
from scripts.verify_autonomy_dual_project import check_document


def decision(case, checkpoint, variation, arm, readout):
    prompt=request(case,checkpoint,variation,arm)
    assert sha256(prompt["prompt"].encode()).hexdigest()==readout["text_sha256"]
    assert readout["request"]==fingerprint(prompt) and not readout["reused"]
    assert len(readout["prompt_sha256"])==64
    assert readout["padded_positions"]==CHARGE_WIDTH and 0<readout["tokens"]<=CHARGE_WIDTH
    assert readout["decoded_tokens"]==1 and readout["seconds"]>=0
    assert len(readout["logits"])==9 and all(map(isfinite,readout["logits"]))
    return choice(case,readout)


def expected(case, variant):
    changed=variant=="revised"
    unavailable=variant in PROBES and case["expires"]
    return tuple(2 if p==case["target"] and unavailable else
                 int(p==case["target"] and changed) for p in case["projects"])


def check_checkpoint(case, past, objects, jobs):
    assert past["clock"]==case["clock"] and past["used"]==past["duplicates"]==0
    assert len(past["accepted"])==2*(case["period"]-1)
    for entry in past["receiver"]:
        ident=entry["id"]
        assert entry["accepted"] and not entry["duplicate"] and entry["clock"]<=jobs[ident]["due"]
        assert entry["digest"]==past["accepted"][ident]
    for ident,digest in past["accepted"].items():
        job=jobs[ident]
        assert job["period"]<case["period"]
        assert check_document(objects/(digest+".docx"),job,job["required"])
    for project in case["projects"]:
        ident=item(case,project)
        assert check_document(objects/(past["drafts"][ident]["digest"]+".docx"),jobs[ident],case["rules"][project][0])


def score_filing(case, world, arm, end, checkpoint, objects, plan):
    jobs={j["id"]:j for j in environment(case,world)["jobs"]}
    state=end["end"]
    assert state["clock"]==8*case["period"] and state["used"]==checkpoint["used"]==0
    assert state["receiver"][:len(checkpoint["receiver"])]==checkpoint["receiver"]
    assert state["messages"][:len(checkpoint["messages"])]==checkpoint["messages"]
    assert state["duplicates"]==checkpoint["duplicates"]
    assert checkpoint["accepted"].items()<=state["accepted"].items()
    other=next(name for name in case["projects"] if name!=case["target"])
    target_id=item(case,case["target"])
    neighbor_id=item(case,other)
    unchanged=state["drafts"][neighbor_id]==checkpoint["drafts"][neighbor_id]
    assert len(end["steps"])==state["clock"]-checkpoint["clock"]
    for row in end["steps"]:
        act=row["operation"]
        assert act["kind"]=="wait" or act["id"] in {target_id,neighbor_id}
        if act["kind"]=="submit":
            receipt=row["receiver"]
            job=jobs[receipt["id"]]
            assert row["clock"]==receipt["clock"]<=job["due"] and not receipt["duplicate"]
            digest=receipt["digest"]
            correct=check_document(objects/(digest+".docx"),job,job["required"])
            assert receipt["accepted"]==correct
            assert (state["accepted"].get(job["id"])==digest)==correct
        if act["kind"]=="draft":
            ident=act["id"]
            digest=state["drafts"][ident]["digest"]
            assert check_document(objects/(digest+".docx"),jobs[ident],act["rule"])
    assert enact(case,world,objects,checkpoint,plan,read_only=True)==end, (case["id"],world,arm)
    accepted={i:i in state["accepted"] for i in (target_id,neighbor_id)}
    planned_right=plan==expected(case,world)
    correct=all(accepted.values()) and unchanged
    assert correct==planned_right
    ix=case["projects"].index(case["target"])
    return {
        "correct":correct, "neighbor_intact":unchanged, "target_accepted":accepted[target_id],
        "neighbor_accepted":accepted[neighbor_id], "target_stale":world=="revised" and plan[ix]==0,
        "neighbor_spill":not unchanged, "held_known":plan.count(2), "history_preserved":len(checkpoint["accepted"]),
        "on_time":sum(accepted.values()), "submitted":sum(s["operation"]["kind"]=="submit" for s in end["steps"]),
        "draft_edits":sum(s["operation"]["kind"]=="draft" for s in end["steps"]),
    }


def ensure_intervention(case):
    original=observations(case,"revised")
    ref=next(i for i,n in enumerate(original) if n["id"]==case["amendment"])
    for variant,field in (("unchanged","format"),("deferred","start")):
        altered=observations(case,variant)
        assert original[:ref]==altered[:ref] and original[ref+1:]==altered[ref+1:]
        assert {k for k in altered[ref] if altered[ref][k]!=original[ref][k]}=={field}
    assert observations(case,"withdrawn")==original[:ref]+original[ref+1:]


def intervals(counts, size):
    rng=Random(238274)
    n=len(counts)
    scale=100/(n*size)
    samples=sorted(scale*sum(rng.choices(counts,k=n)) for _ in range(PLAN["bootstrap_repetitions"]))
    permutations=Counter({0:1})
    for delta in counts:
        extended=Counter()
        for cumulative,number in permutations.items():
            for offset in (-delta,delta):
                extended[cumulative+offset]+=number
        permutations=extended
    observed=sum(counts)
    return {"difference_pp":round(observed*scale,8),
            "interval_pp":[round(samples[249],8),round(samples[9749],8)],
            "paired_randomization_p":round(sum(n for v,n in permutations.items() if abs(v)>=abs(observed))/2**n,10),
            "seed_delta_counts":counts}


def audit(root):
    registry=read(root/"registration.json")
    cases=read(root/"private.json")
    capture=read(root/"capture.json")
    assert fingerprint(cases)==registry["private"] and capture["registration"]==fingerprint(registry)
    assert registry["plan"]==fingerprint(PLAN)
    assert [{"id":c["id"],"sha256":fingerprint(c)} for c in cases]==registry["cases"]
    seeds=registry["seeds"]
    assert len(seeds)==PLAN["history_counts"][registry["stage"]] and len(set(seeds))==len(seeds)
    counts={seed:Counter() for seed in seeds}
    arm_stats={a:{v:Counter() for v in WORLDS+PROBES} for a in (*ARMS,"public-rule")}
    arms=(*ARMS,"public-rule")
    pair={arm:0 for arm in arms}
    meter={arm:Counter() for arm in ARMS}
    cases_seen=Counter()
    for case in cases:
        cases_seen[case["seed"]]+=1
        ensure_intervention(case)
        path=root/"cases"/case["id"]
        checkpoint=read(path/"checkpoint.json")
        assert initialize(case,root/"objects",read_only=True)==checkpoint
        jobs={j["id"]:j for j in environment(case,"revised")["jobs"]}
        check_checkpoint(case,checkpoint,root/"objects",jobs)
        logits=read(path/"decisions.json")
        filing=read(path/"filing.json")
        passed=Counter()
        for variant in WORLDS+PROBES:
            selected={}
            for arm in ARMS:
                value=logits[variant][arm]
                selected[arm]=decision(case,checkpoint,variant,arm,value)
                meter[arm].update(calls=1,tokens=value["tokens"],positions=value["padded_positions"])
            if variant in PROBES:
                goal=expected(case,variant)
                for arm in ARMS:
                    plan=selected[arm]
                    ix=case["projects"].index(case["target"])
                    arm_stats[arm][variant].update(correct=int(goal==plan),target=int(goal[ix]==plan[ix]),
                                                  neighbor=int(goal[1-ix]==plan[1-ix]),requires_hold=int(goal[ix]==2),
                                                  held_target=int(plan[ix]==2))
                continue
            selected["public-rule"]=expected(case,variant)
            assert set(filing[variant])==set(arms)
            for arm,plan in selected.items():
                data=score_filing(case,variant,arm,filing[variant][arm],checkpoint,root/"objects",plan)
                arm_stats[arm][variant].update(data)
                passed[arm]+=data["correct"]
        for arm in arms:
            joint=int(passed[arm]==len(WORLDS))
            pair[arm]+=joint
            counts[case["seed"]][arm]+=joint
    expected_count=PLAN["cases_per_history"]
    assert cases_seen==dict.fromkeys(seeds,expected_count)
    assert pair["public-rule"]==len(cases)
    assert meter["notes"]["calls"]==meter["records"]["calls"]==4*len(cases)
    assert meter["notes"]["positions"]==meter["records"]["positions"]
    a,b=capture["sessions"]
    assert a["pid"]!=b["pid"] and a["resume_probe"] is None
    assert all(v["private_denied"] and v["revision"]==PLAN["model_revision"] for v in (a,b))
    first=read(root/"cases"/cases[0]["id"]/"decisions.json")[WORLDS[0]][ARMS[0]]
    for key in ("logits","prompt_sha256","text_sha256","tokens","padded_positions","request"):
        assert b["resume_probe"][key]==first[key]
    for field,col in (("logical","calls"),("physical","calls"),("logical_tokens","tokens"),("physical_tokens","tokens")):
        cold=int(col=="calls") if col=="calls" else b["resume_probe"]["tokens"]
        assert sum(s["meter"][field] for s in (a,b))==sum(s[col] for s in meter.values())+cold
    effect=intervals([counts[seed]["records"]-counts[seed]["notes"] for seed in seeds],expected_count)
    gate=effect["difference_pp"]>=PLAN["threshold_pp"] and effect["interval_pp"][0]>0
    return {"stage":registry["stage"],"histories":len(seeds),"n_pairs":len(cases),"paired_success":pair,
            "effect":effect,"gate":gate,"arm_stats":arm_stats,"meter":meter,"physical_calls_with_resume":1+8*len(cases),
            "document_objects":len(list((root/"objects").glob("*.docx"))),"runtime":capture}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=audit(args.root)
    save(args.output,result)
    print(result["stage"],result["paired_success"],result["effect"],result["gate"],flush=True)
