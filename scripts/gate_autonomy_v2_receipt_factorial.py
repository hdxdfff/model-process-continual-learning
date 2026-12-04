"""Decide which reviewer can be adopted using historical receipts before new scoring."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import fsum
from pathlib import Path
from random import Random

from model_process import ProcessStore
from model_process.residency import ResidentSlot
from scripts.analyze_autonomy_v2_authored_filings import solve_public
from scripts.capture_autonomy_v2_authored_filings import EXPERTS, HISTORY_SIZE, WIDTH, best_finding
from scripts.run_autonomy_v2_authored_filings import forecast_value, prompt_hash, softmax
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.run_autonomy_v2_receipt_factorial import REGULARIZED_UNIFORM, actor_catalog, inference, input_case, spawn
from scripts.verify_autonomy_v2_receipt_review import (
    calibration_features, estimate_prior, predict_public, sigmoid, store_pointers, verified_object,
)


SEED=12490866
PER_HISTORY=6
CANDIDATE=REGULARIZED_UNIFORM
MODES=("frozen",CANDIDATE)
COMPARATORS=("frozen","external","external-random")


def development_cases(baseline):
    cfg=read(baseline/"registration.json")
    public=read(baseline/"public.json")
    assert cfg["public"]==digest(baseline/"public.json")
    archive=read(baseline/"captured/sealed.json")
    assert archive["registration"]==digest(baseline/"registration.json")
    world=read(baseline/"evaluator.json")
    assert cfg["evaluator"]==digest(baseline/"evaluator.json")
    originals={}
    for actor in EXPERTS:
        path=baseline/"captured"/f"draft-{actor}.json"
        assert digest(path)==archive["outputs"][path.name]
        originals[actor]=[x for packet in read(path) for x in packet["rows"]]
    positions={(q["history"],q["job"]):i for i,q in enumerate(public)}
    rng=Random(SEED)
    receipts={}
    packets=[]
    for history in world["histories"]:
        h=history["history"]
        purchased={}
        for actor in EXPERTS:
            path=baseline/"filings"/f"{h}-{actor}-public"
            events,state=read(path/"events.json"),read(path/"end.json")
            for filename in ("events.json","end.json"):
                asset=path/filename
                receipts[asset.relative_to(baseline).as_posix()]=digest(asset)
            assert state["used"]==len(state["checks"])==8
            for row in events:
                event=row["operation"]
                if event["operation"]["kind"]!="check":
                    continue
                key=event["operation"]["id"]
                raw=state["checks"][key]
                assert raw["visible"]==event["clock"]+1 and raw["source"]=="checked registrar"
                purchased.setdefault(key,[]).append(raw["finding"])
        for job in sorted(rng.sample(sorted(purchased),PER_HISTORY)):
            i=positions[h,job]
            item=public[i]
            expected=solve_public(item)
            assert expected==world["expected"][item["id"]] and {expected}==set(purchased[job])
            for a in EXPERTS:
                logits=originals[a][i]["logits"]
                number=best_finding(originals[a][i])
                packets.append({"item":item,"author":a,"style":history["style"],"finding":number,
                                "target":int(number==expected),"draft_logits":logits})
    assert len(packets)==len(world["histories"])*len(EXPERTS)*PER_HISTORY
    return packets,receipts


def apply_rule(rows, forecasts, priors):
    observed=defaultdict(lambda:defaultdict(list))
    for i,row in enumerate(rows):
        a=row["author"]
        q=row["item"]
        p={mode:forecast_value(forecasts[f"{mode}-{a}"][i]) for mode in MODES}
        for src,tag in (("selected","external"),("random","external-random")):
            layer=priors[src]
            x=calibration_features(q,softmax({"logits":row["draft_logits"]}),row["finding"],
                                   p["frozen"],predict_public(layer,q))
            p[tag]=sigmoid(fsum(w*z for w,z in zip(layer["weights"],x,strict=True)))
        for arm,probability in p.items():
            observed[a,(row["style"])][arm].append((probability-row["target"])**2)
    strata=defaultdict(dict)
    for (a,calendar),loss in observed.items():
        strata[a][calendar]={k:round(fsum(v)/len(v),12) for k,v in loss.items()}
    selected={}
    for a in EXPERTS:
        assert len(strata[a])==2
        eligible=all(loss[CANDIDATE]<min(loss[x] for x in COMPARATORS) for loss in strata[a].values())
        selected[a]=CANDIDATE if eligible else "frozen"
    return {"selection":selected,"brier_by_author_and_calendar":dict(strata),"reviewed_drafts":len(rows)}


def execute(args):
    root=args.output
    cfg=read(root/"registration.json")
    captured=root/"captured"
    existing=read(captured/"sealed.json")
    rows,receipts=development_cases(args.baseline)
    path=root/"adoption"
    path.mkdir()
    save(path/"cases.json",{"examples":rows,"receipts":receipts})
    store=ProcessStore(path/"store")
    identities={f"{mode}-{a}":"reader" for mode in MODES for a in EXPERTS}
    states={}
    for ident in identities:
        manifest=existing["sources"][ident]
        state={n:verified_object(captured/"store"/"objects",token).read_bytes() for n,token in manifest.items()}
        states[ident]=state
        spawn(store,ident,cfg,state,"historical adoption test")
    workers=actor_catalog(args,path,store,identities)
    reviewed={}
    inputs=[input_case(row["item"],row["finding"]) for row in rows]
    with ResidentSlot(store,workers.launch) as slot:
        for ident in identities:
            current=slot.activate(ident)
            packed=[inference(current,"review",inputs[i:i+HISTORY_SIZE]) for i in range(0,len(inputs),HISTORY_SIZE)]
            save(path/f"{ident}.json",packed)
            reviewed[ident]=[line for packet in packed for line in packet["rows"]]
            slot.park()
    priors={source:estimate_prior(read(root/"acquisition"/f"{source}.json")) for source in ("selected","random")}
    report=apply_rule(rows,reviewed,priors)
    active={}
    for a,selected in report["selection"].items():
        ident=f"adopted-{a}"
        state={"goals":{"mode":"receipt reviewer"},"reference":digest(path/"cases.json")}
        initial=store.spawn(ident,cfg["base"],states[f"frozen-{a}"],state)
        head=initial["head"]
        if selected==CANDIDATE:
            head=store.publish(ident,initial,states[f"{selected}-{a}"],{"kind":"historical workload adoption"},state)
        assert store.process(ident)["head"]==head
        active[a]={"initial":initial["head"],"current":head}
    seal=report|{"heads":active,"workers":list(workers.evidence(5)),"capture":digest(captured/"sealed.json"),
                 "outputs":{f.name:digest(f) for f in path.glob("*.json")}}
    save(path/"sealed.json",seal)
    print("Sealed independently sourced adoption",report,"commits",active,flush=True)


def verify(root,baseline,existing,priors):
    path=root/"adoption"
    seal=read(path/"sealed.json")
    assert seal["capture"]==digest(root/"captured/sealed.json")
    assert seal["outputs"]=={p.name:digest(p) for p in path.glob("*.json") if p.name!="sealed.json"}
    rows,receipts=development_cases(baseline)
    assert receipts==read(path/"cases.json")["receipts"] and rows==read(path/"cases.json")["examples"]
    assert len(seal["workers"])==len({w["pid"] for w in seal["workers"]})==4
    reviewed={}
    for worker in seal["workers"]:
        ident=worker["actor"]
        log=path/worker["log"]
        assert digest(log)==worker["log_sha256"] and worker["allocated_cuda"]>0 and worker["reaped"]
        assert log.read_bytes().count(b"Kernel denied evaluator read")==worker["kernel_denied"]==5
        packets=read(path/f"{ident}.json")
        assert all(len(packet["rows"])*WIDTH==packet["positions"] and
                   packet["adapter"]==existing["sources"][ident]["adapters.safetensors"] and
                   packet["peak"]>0 and packet["seconds"]>0 for packet in packets)
        reviews=[r for packet in packets for r in packet["rows"]]
        for original,found in zip(rows,reviews,strict=True):
            assert found["prompt"]==prompt_hash(original["item"]["question"],original["finding"])
            assert len(found["logits"])==5 and 0<found["tokens"]<=WIDTH
        reviewed[ident]=reviews
    assert set(reviewed)=={f"{m}-{a}" for m in MODES for a in EXPERTS}
    report=apply_rule(rows,reviewed,priors)
    assert all(seal[k]==v for k,v in report.items())
    store=path/"store"
    objects=store/"objects"
    pointers=store_pointers(store/"metadata.sqlite")
    for actor,kind in report["selection"].items():
        current=seal["heads"][actor]["current"]
        original=seal["heads"][actor]["initial"]
        node=read(verified_object(objects,current))
        parent=read(verified_object(objects,original))
        changed=kind==CANDIDATE
        assert pointers[f"adopted-{actor}"]==(current,1+int(changed))
        assert node["objects"]==existing["sources"][f"{kind}-{actor}"]
        assert parent["objects"]==existing["sources"][f"frozen-{actor}"]
        assert (current!=original)==changed
        assert not changed or node["parent"]==original
    return report|{"gate":digest(path/"sealed.json"),"workers":len(seal["workers"]),"refused_reads":5*len(seal["workers"])}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for k in ("output","baseline","source","weights","launcher"):
        parser.add_argument("--"+k,type=Path)
    for k in ("site","library"):
        parser.add_argument("--"+k,type=Path,action="append",default=[])
    execute(parser.parse_args())
