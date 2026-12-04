"""independently verify matched receipt budgets, adapter states, and real filing outcomes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import fsum, isfinite
from pathlib import Path
from random import Random

from scripts.analyze_autonomy_v2_authored_filings import solve_public
from scripts.autonomy_dual_project_world import canonical, fingerprint, make_world
from scripts.autonomy_v2_authored_world import AuthoredFiling
from scripts.autonomy_v2_random_receipt_source import receipt_rows
from scripts.capture_autonomy_v2_authored_filings import (
    AUTHORS, EXPERTS, HISTORY_SIZE, WIDTH, CLOCKS, CHECK_BUDGET, best_finding, task_geometry,
)
from scripts.run_autonomy_v2_authored_filings import (
    advance, delivery_counts, forecast_value, independent_receipts, interval, prompt_hash, read_packets, softmax,
)
from scripts.run_autonomy_v2_receipt_factorial import (
    CHOSEN, UNIFORM, REGULARIZED_CHOSEN, REGULARIZED_UNIFORM, CELLS, TRAINED, MODES, CROSS, PENALTY, input_source,
)
from scripts.run_autonomy_v2_receipt_review import BOOK, EPOCHS, FIT_BATCH, FIT_SEED, HELD_HISTORIES
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.verify_autonomy_v2_receipt_review import (
    audit_state, audit_training, calibration_features, estimate_prior, optimizer_steps, predict_public,
    sigmoid, slots, verified_object,
)


FORECASTS=("public","frozen","external","external-random",*CELLS,"peer")
PRIMARY=REGULARIZED_UNIFORM
PAIRS={"random_receipts_plain":(CHOSEN,UNIFORM),"random_receipts_anchored":(REGULARIZED_CHOSEN,REGULARIZED_UNIFORM),
       "anchor_selected":(CHOSEN,REGULARIZED_CHOSEN),"anchor_random":(UNIFORM,REGULARIZED_UNIFORM),
       "primary_public":("public",PRIMARY),"primary_frozen":("frozen",PRIMARY),
       "primary_external":("external",PRIMARY),"primary_external_random":("external-random",PRIMARY),
       "primary_peer":("peer",PRIMARY)}


def verify_files(folder,seal):
    assert seal["outputs"]=={p.name:digest(p) for p in folder.glob("*.json") if p.name!="sealed.json"}


def verify_workers(folder,seal,expected):
    workers=seal["workers"]
    assert Counter(w["actor"] for w in workers)==expected
    assert len({w["pid"] for w in workers})==len(workers)
    for worker in workers:
        path=folder/worker["log"]
        assert digest(path)==worker["log_sha256"] and worker["reaped"] and worker["allocated_cuda"]>0
        assert path.read_bytes().count(b"Kernel denied evaluator read")==worker["kernel_denied"]==5


def audit_fit(root, baseline, reg, samples, capture):
    folder=root/"fit"
    seal=read(folder/"sealed.json")
    verify_files(folder,seal)
    verify_workers(folder,seal,dict.fromkeys(TRAINED,1))
    assert seal["registration"]==digest(root/"registration.json") and capture["fit"]==digest(folder/"sealed.json")
    original_path=root/"captured"/"store"/"objects"
    original={actor:audit_state(original_path,reg["weights"][actor]) for actor in AUTHORS}
    base=original[EXPERTS[0]]
    slow={key for key in base if ".slow." in key}
    fast=base.keys()-slow
    assert slow and fast and all(".fast." in key for key in fast)
    expected_book={f"{actor}.{name.replace('.fast.','.',1)}":original[actor][name]
                   for actor in EXPERTS for name in fast}
    baseline_capture=read(baseline/"captured/sealed.json")
    baseline_cfg=read(baseline/"registration.json")
    assert digest(baseline/"registration.json")==reg["previous_registration"]
    assert digest(baseline/"captured/sealed.json")==reg["previous_training"]
    assert read(baseline/"development.json")==[{k:v for k,v in r.items() if k!="references"} for r in samples["selected"]]
    previous_fit=audit_training(baseline,baseline_cfg,baseline_capture,read(baseline/"development.json"))
    previous_fit["reused"]=True
    previous_objects=baseline/"captured/store/objects"
    previous_tail=read(verified_object(previous_objects,baseline_capture["training_head"]))
    previous=audit_state(previous_objects,previous_tail["objects"])
    weights={CHOSEN:{k:previous[k] for k in slow}}
    metrics={CHOSEN:previous_fit}
    objects=folder/"store/objects"
    for arm in TRAINED:
        fit=[r for r in samples[input_source(arm)] if r["split"]=="fit"]
        rng=Random(FIT_SEED)
        before=None
        updates,records,positions,tokens,peak,seconds=0,0,0,0,0,0.
        for epoch in range(1,EPOCHS+1):
            artifact=read(folder/f"{arm}-{epoch}.json")
            assert (artifact["arm"],artifact["epoch"])==(arm,epoch)
            current=read(verified_object(objects,artifact["head"]))
            assert current["base"]==reg["base"] and current["process_id"]==arm
            assert current["state"]["seal"]==reg["public"]
            if before:
                assert current["parent"]==before
            before=artifact["head"]
            adapters=audit_state(objects,current["objects"])
            assert all(adapters[k]==base[k] for k in fast)
            book=slots(objects/current["objects"][BOOK])
            assert book==expected_book
            count=(len(fit)+FIT_BATCH-1)//FIT_BATCH
            steps=optimizer_steps(objects,current["objects"])
            assert len(steps)==len(slow) and set(steps)=={count*epoch}
            order=list(range(len(fit)))
            rng.shuffle(order)
            assert [row["order"] for row in artifact["steps"]]==[order[i:i+FIT_BATCH] for i in range(0,len(order),FIT_BATCH)]
            for record in artifact["steps"]:
                effect=record["metrics"]
                n=2*len(record["order"])
                assert effect["examples"]==n and effect["positions"]==n*WIDTH and 0<effect["tokens"]<=n*WIDTH
                assert effect["peak"]>0 and effect["seconds"]>0 and 0<effect["gradient"] and isfinite(effect["gradient"])
                assert set(effect["scores"])==set(EXPERTS) and all(isfinite(x) and x>=0 for x in effect["scores"].values())
                updates+=1
                records+=n
                positions+=effect["positions"]
                tokens+=effect["tokens"]
                peak=max(peak,effect["peak"])
                seconds+=effect["seconds"]
        assert before==seal["heads"][arm]
        weights[arm]={k:adapters[k] for k in slow}
        metrics[arm]={"reused":False,"fit_receipt_labels":len(fit),"optimizer_steps":updates,
                      "physical_sequence_backwards":records,"tensor_positions":positions,"input_tokens":tokens,
                      "peak_cuda_allocated":peak,"seconds":round(seconds,6),
                      "changed_slow_tensors":sum(adapters[k]!=base[k] for k in slow),"unchanged_fast_tensors":len(fast)}
    for mode in MODES:
        for actor in EXPERTS:
            identity=f"{mode}-{actor}"
            manifest=capture["sources"][identity]
            tensors=audit_state(original_path,manifest)
            assert tensors==(original[actor] | weights.get(mode,{}))
            assert all(v==reg["weights"][actor][k] for k,v in manifest.items() if k!="adapters.safetensors")
    assert all(capture["sources"][a]==reg["weights"][a] for a in AUTHORS)
    return metrics,seal


def capture_arrays(root, baseline, reg, samples, cases):
    folder=root/"captured"
    sealed=read(folder/"sealed.json")
    assert sealed["registration"]==digest(root/"registration.json")
    verify_files(folder,sealed)
    roles={**dict.fromkeys(AUTHORS,1),**{f"{mode}-{a}":1+int(mode==REGULARIZED_UNIFORM)
                                        for mode in MODES for a in EXPERTS}}
    verify_workers(folder,sealed,roles)
    fit,fit_seal=audit_fit(root,baseline,reg,samples,sealed)
    drafts={a:read_packets(folder/f"draft-{a}.json",reg,a,len(cases),4) for a in AUTHORS}
    metrics={"weights":sealed["sources"]}
    reviews={}
    for mode in MODES:
        for actor in EXPERTS:
            for author in EXPERTS if mode in CROSS else (actor,):
                ident=f"{mode}-{actor}"
                reviews[mode,actor,author]=read_packets(folder/f"{ident}-{author}.json",metrics,ident,len(cases),5)
    for i,case in enumerate(cases):
        q=case["question"]
        shapes={(drafts[a][i]["prompt"],drafts[a][i]["tokens"]) for a in AUTHORS}
        assert len(shapes)==1 and next(iter(shapes))[0]==prompt_hash(q)
        for author in EXPERTS:
            n=best_finding(drafts[author][i])
            shapes={(raw[i]["prompt"],raw[i]["tokens"]) for key,raw in reviews.items() if key[-1]==author}
            assert len(shapes)==1 and next(iter(shapes))[0]==prompt_hash(q,n)
    for actor,cold in sealed["cold"].items():
        ident=f"{REGULARIZED_UNIFORM}-{actor}"
        process_ids=[w["pid"] for w in sealed["workers"] if w["actor"]==ident]
        assert process_ids==[cold["initial"],cold["restored"]]
        assert cold["readout"]==fingerprint(reviews[REGULARIZED_UNIFORM,actor,actor][:HISTORY_SIZE])
        checkpoint=read(verified_object(folder/"store"/"objects",cold["head"]))
        assert checkpoint["process_id"]==ident and checkpoint["objects"]==sealed["sources"][ident]
    assert set(sealed["cold"])==set(EXPERTS)
    return drafts,reviews,fit,sealed,fit_seal


def probabilities(item,index,author,calibration,drafts,reviews):
    p=predict_public(calibration["selected"],item)
    if author=="symbolic":
        return {"public":1.}
    if author=="initial":
        return {"public":p}
    packet=drafts[author][index]
    ranked=softmax(packet)
    found=best_finding(packet)
    raw=forecast_value(reviews["frozen",author,author][index])
    peer,=set(EXPERTS)-{author}
    learned={mode:forecast_value(reviews[mode,author,author][index]) for mode in CELLS}
    other=forecast_value(reviews[PRIMARY,peer,author][index])
    external={}
    for source,arm in (("selected","external"),("random","external-random")):
        model=calibration[source]
        features=calibration_features(item,ranked,found,raw,predict_public(model,item))
        external[arm]=round(sigmoid(fsum(w*x for w,x in zip(model["weights"],features,strict=True))),12)
    return {"public":p,"frozen":raw,"peer":other} | external | learned


def measure(histories,records):
    targets=histories[0]["delivery"]
    outcome={arm:{f:sum(h["delivery"][arm][f] for h in histories) for f in
                  ("accepted","last_quarter","used","duplicates","rejected")} for arm in targets}
    groups=defaultdict(list)
    for row in records:
        groups[row["history"]].append(row)
    brier=lambda row,arm:(row["p"][arm]-row["correct"])**2
    risk={arm:round(fsum(brier(r,arm) for r in records)/len(records),12) for arm in FORECASTS}
    mean={arm:round(fsum(r["p"][arm] for r in records)/len(records),12) for arm in FORECASTS}
    pairs={}
    def differences(history,control,candidate):
        rows=groups[history["history"]]
        assert len(rows)==2*HISTORY_SIZE
        q=fsum(brier(r,control)-brier(r,candidate) for r in rows)/len(rows)
        count=sum(history["delivery"][f"{a}-{candidate}"]["accepted"]-history["delivery"][f"{a}-{control}"]["accepted"]
                  for a in EXPERTS)
        return q,count
    for name,(control,candidate) in PAIRS.items():
        pairs[name]={"brier_reduction":interval(histories,lambda h:differences(h,control,candidate)[0],1.),
                     "delivery_pp":interval(histories,lambda h:differences(h,control,candidate)[1],100/(2*HISTORY_SIZE))}
    def nonlinear(h,j):
        left=differences(h,CHOSEN,REGULARIZED_CHOSEN)[j]
        right=differences(h,UNIFORM,REGULARIZED_UNIFORM)[j]
        return right-left
    pairs["interaction"]={"brier_reduction":interval(histories,lambda h:nonlinear(h,0),1.),
                          "delivery_pp":interval(histories,lambda h:nonlinear(h,1),100/(2*HISTORY_SIZE))}
    return {"delivery":outcome,"brier":risk,"mean_forecast":mean,"effects":pairs,
            "first_correct":{a:sum(h["first_correct"][a] for h in histories) for a in AUTHORS},
            "receipts_per_arm":len(histories)*HISTORY_SIZE}


def evaluate(root, prior, baseline, result, *, replay=False):
    registry=read(root/"registration.json")
    selected,randomized=receipt_rows(prior,root/"acquisition",replay=True)
    assert registry["beta"]==PENALTY and registry["acquisition_summary"]==digest(root/"acquisition/summary.json")
    samples={"selected":selected,"random":randomized}
    for name in samples:
        assert digest(root/"acquisition"/f"{name}.json")==registry["acquisition"][name]
    assert digest(root/"public.json")==registry["public"]
    cases=read(root/"public.json")
    drafts,reviews,fit,seal,fit_seal=capture_arrays(root,baseline,registry,samples,cases)
    calibration={tag:estimate_prior(rows) for tag,rows in samples.items()}
    from scripts.gate_autonomy_v2_receipt_factorial import verify as audit_adoption
    adoption=audit_adoption(root,baseline,seal,calibration)
    if not replay:
        result.mkdir()
        (result/"objects").mkdir()
        save(result/"calibration.json",calibration)
    assert read(result/"calibration.json")==calibration
    assert digest(root/"evaluator.json")==registry["evaluator"]
    gold=read(root/"evaluator.json")
    assert len({x["seed"] for x in gold["histories"]})==HELD_HISTORIES
    assert Counter(x["style"] for x in gold["histories"])=={"regular":4,"contended":4}
    geometry=[task_geometry(row["question"]) for row in cases]
    assert geometry==[row["geometry"] for row in cases]
    assert len(geometry)==len(set(geometry))==HELD_HISTORIES*HISTORY_SIZE
    assert set(geometry).isdisjoint(registry["excluded"])
    labels={q["id"]:solve_public(q) for q in cases}
    assert labels==gold["expected"]
    modes=[("initial","public"),("symbolic","symbolic")]+[(a,k) for a in EXPERTS for k in FORECASTS]
    histories,records,objects=[],[],set()
    for i,history in enumerate(gold["histories"]):
        start=i*HISTORY_SIZE
        indices=range(start,start+HISTORY_SIZE)
        name=history["history"]
        world=make_world(history["seed"],periods=16,calendar=history["style"])
        world["check_limit"]=CHECK_BUDGET
        assert Counter((cases[j]["family"],labels[cases[j]["id"]]) for j in indices)=={(f,k):4 for f in (0,1) for k in "0123"}
        first=dict.fromkeys(AUTHORS,0)
        for job,j in zip(world["jobs"],indices,strict=True):
            item=cases[j]
            assert (item["job"],item["history"])==(job["id"],name)
            job.update(problem=item,finding=labels[item["id"]])
            for actor in AUTHORS:
                digit=best_finding(drafts[actor][j])
                ok=digit==job["finding"]
                first[actor]+=ok
                if actor in EXPERTS:
                    records.append({"history":name,"actor":actor,"job":job["id"],"finding":digit,"correct":ok,
                                    "p":probabilities(item,j,actor,calibration,drafts,reviews)})
        actual={}
        for a,arm in modes:
            name_arm=a if a=="symbolic" else f"{a}-{arm}"
            path=result/f"{name}-{name_arm}"
            choices={cases[j]["job"]:labels[cases[j]["id"]] if a=="symbolic" else best_finding(drafts[a][j]) for j in indices}
            given={cases[j]["job"]:probabilities(cases[j],j,a,calibration,drafts,reviews) for j in indices}
            engine=AuthoredFiling(world,result/"objects",choices,read_only=replay)
            if replay:
                trace,mid,end=advance(engine,given,arm,None)
                assert trace==read(path/"events.json") and end==read(path/"end.json")
                assert canonical(mid)==canonical(read(path/"midpoint.json"))
            else:
                path.mkdir()
                trace,mid,end=advance(engine,given,arm,path)
                save(path/"events.json",trace)
                save(path/"end.json",end)
            physical,state=independent_receipts(world,result/"objects",trace,choices)
            assert state==end
            objects |= physical
            actual[name_arm]=delivery_counts(world,trace,end)
        histories.append(history | {"first_correct":first,"delivery":actual})
        print("Factorial filing effects sealed",name,flush=True)
    assert objects=={p.name for p in (result/"objects").glob("*.docx")}
    report=measure(histories,records) | {"history":histories,"forecasts":records,"train":fit,
              "clocks":len(histories)*len(modes)*CLOCKS,"files":len(objects),"captured":digest(root/"captured/sealed.json"),
              "registration":digest(root/"registration.json"),"calibration":digest(result/"calibration.json"),
              "gpu_workers":len(seal["workers"])+len(fit_seal["workers"]),
              "denials":sum(w["kernel_denied"] for s in (seal,fit_seal) for w in s["workers"]),
              "cold_readouts":len(seal["cold"]),"adoption":adoption}
    report["adopted_delivery"]={actor:report["delivery"][f"{actor}-{arm}"]["accepted"]
                               for actor,arm in adoption["selection"].items()}
    if replay:
        assert report==read(result/"summary.json")
    else:
        save(result/"summary.json",report)
    print(canonical({k:v for k,v in report.items() if k not in ("history","forecasts")}).decode(),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("root","prior","baseline","result"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--replay",action="store_true")
    a=parser.parse_args()
    evaluate(a.root,a.prior,a.baseline,a.result,replay=a.replay)
