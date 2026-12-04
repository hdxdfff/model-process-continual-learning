"""Rebuild receipt supervision, paired forecasts and actual filing results."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from json import loads
from math import exp, fsum, isfinite, log
from pathlib import Path
from random import Random
from sqlite3 import connect
from struct import unpack

from scripts.analyze_autonomy_v2_authored_filings import solve_public
from scripts.autonomy_dual_project_world import canonical, fingerprint, make_world
from scripts.autonomy_v2_authored_world import AuthoredFiling
from scripts.capture_autonomy_v2_authored_filings import (
    AUTHORS, EXPERTS, HISTORY_SIZE, WIDTH, CLOCKS, CHECK_BUDGET, best_finding, task_geometry,
)
from scripts.run_autonomy_v2_authored_filings import (
    advance,delivery_counts,feature,forecast_value,independent_receipts,interval,prompt_hash,read_packets,softmax,
)
from scripts.run_autonomy_v2_receipt_review import (
    BOOK,EPOCHS,FIT_BATCH,FIT_SEED,HELD_HISTORIES,SCORES,LEARNED,FROZEN,development,
)
from scripts.run_autonomy_v2_direct_duties import digest, read, save


ARMS = ("public","raw","external","own","peer")
COMPARATORS = tuple(arm for arm in ARMS if arm != "own")
BUNDLE_COPIES = ("adapters.safetensors","config.json","optimizer.safetensors","optimizer.json")
RISK_STEPS, RISK_STEP, RISK_PENALTY = 600, .15, .03


def tensor_values(path):
    raw = path.read_bytes()
    end = 8+int.from_bytes(raw[:8],"little")
    assert 8 < end < len(raw)
    entries = loads(raw[8:end])
    data, last = {}, 0
    for key, value in sorted(((k,v) for k,v in entries.items() if k != "__metadata__"),
                             key=lambda item:item[1]["data_offsets"]):
        left,right = value["data_offsets"]
        assert left == last and left < right <= len(raw)-end
        data[key] = (value["dtype"],value["shape"],raw[end+left:end+right])
        last = right
    assert end+last == len(raw)
    return data


def slots(path):
    return {name:(dtype,shape,sha256(raw).hexdigest()) for name,(dtype,shape,raw) in tensor_values(path).items()}


def optimizer_steps(objects, manifest):
    registry = read(objects/manifest["optimizer.json"])
    tree = dict(registry["dict"])
    slow = dict(tree["slow"]["dict"])
    state = dict(slow["state"]["dict"])
    arrays = tensor_values(objects/manifest["optimizer.safetensors"])
    counters = []
    for item in state.values():
        token = dict(item["dict"])["step"]["tensor"]
        dtype,shape,raw = arrays[token]
        assert dtype=="F32" and shape==[]
        counters.append(unpack("<f",raw)[0])
    return counters


def store_pointers(path):
    with connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        assert db.execute("PRAGMA quick_check").fetchone()==("ok",)
        return {row[0]:row[1:] for row in db.execute("SELECT id,head,generation FROM processes")}


def verified_object(directory, fingerprint):
    path = directory/fingerprint
    assert len(fingerprint)==64 and digest(path)==fingerprint
    return path


def audit_state(folder, manifest):
    assert set(BUNDLE_COPIES) <= set(manifest)
    for fingerprint in manifest.values():
        verified_object(folder,fingerprint)
    return slots(folder/manifest["adapters.safetensors"])


def audit_training(root, registration, seal, dev):
    folder = root/"captured"
    objects = folder/"store"/"objects"
    original = {actor:audit_state(objects,registration["weights"][actor]) for actor in AUTHORS}
    keys = set(original[EXPERTS[0]])
    slow = {k for k in keys if ".slow." in k}
    fast = keys - slow
    assert slow and fast and all(".fast." in k for k in fast)
    assert all(state.keys()==keys and all(state[k]==original[EXPERTS[0]][k] for k in slow)
               for state in original.values())
    fit = [row for row in dev if row["split"]=="fit"]
    rng = Random(FIT_SEED)
    steps_seen, trained_rows, positions, tokens, peak, serial_seconds = 0,0,0,0,0,0.
    previous = None
    for epoch in range(1,EPOCHS+1):
        data = read(folder/f"training-epoch-{epoch}.json")
        assert data["epoch"] == epoch
        verified = read(verified_object(objects,data["head"]))
        assert verified["base"] == registration["base"] and verified["process_id"] == "training"
        assert verified["state"]["source"] == seal["registration"]
        assert set(verified["objects"]) == set(BUNDLE_COPIES) | {BOOK}
        current = audit_state(objects,verified["objects"])
        assert all(current[key] == original[EXPERTS[0]][key] for key in fast)
        counters = optimizer_steps(objects,verified["objects"])
        assert len(counters)==len(slow) and set(counters)=={epoch*((len(fit)+FIT_BATCH-1)//FIT_BATCH)}
        book = slots(objects/verified["objects"][BOOK])
        assert book == {f"{actor}.{k.replace('.fast.','.',1)}":original[actor][k]
                        for actor in EXPERTS for k in fast}
        if previous is not None:
            assert verified["parent"] == previous
        previous = data["head"]
        order = list(range(len(fit)))
        rng.shuffle(order)
        expected = [order[i:i+FIT_BATCH] for i in range(0,len(order),FIT_BATCH)]
        assert [step["order"] for step in data["steps"]] == expected
        for step in data["steps"]:
            cost = step["metrics"]
            n = 2*len(step["order"])
            assert cost["examples"]==n and cost["positions"]==n*WIDTH and 0 < cost["tokens"] <= n*WIDTH
            assert set(cost["scores"])==set(EXPERTS) and all(isfinite(v) and v>=0 for v in cost["scores"].values())
            assert isfinite(cost["gradient"]) and cost["gradient"]>0 and cost["seconds"]>0 and cost["peak"]>0
            steps_seen += 1
            trained_rows += n
            positions += cost["positions"]
            tokens += cost["tokens"]
            peak = max(peak,cost["peak"])
            serial_seconds += cost["seconds"]
    assert data["head"]==seal["training_head"]
    trained = {k:current[k] for k in slow}
    assert any(trained[k] != original[EXPERTS[0]][k] for k in slow)
    for mode in SCORES:
        for actor in EXPERTS:
            identity = f"{mode}-{actor}"
            manifest = seal["sources"][identity]
            state = audit_state(objects,manifest)
            assert state == original[actor] | (trained if mode==LEARNED else {})
            assert all(manifest[k] == registration["weights"][actor][k] for k in BUNDLE_COPIES
                       if k != "adapters.safetensors")
    return {"fit_receipt_labels":len(fit), "historical_calibration_labels":len(dev)-len(fit),
            "optimizer_steps":steps_seen,"physical_sequence_backwards":trained_rows,"tensor_positions":positions,
            "input_tokens":tokens,"peak_cuda_allocated":peak,"seconds":round(serial_seconds,6),
            "updated_slow_tensors":sum(trained[k]!=original[EXPERTS[0]][k] for k in slow),
            "unchanged_fast_tensors_per_state":len(fast)}


def audit_capture(root, reg, public, dev):
    folder = root/"captured"
    seal = read(folder/"sealed.json")
    assert seal["registration"]==digest(root/"registration.json")
    assert seal["outputs"]=={f.name:digest(f) for f in folder.glob("*.json") if f.name!="sealed.json"}
    fit = audit_training(root,reg,seal,dev)
    actors = Counter(w["actor"] for w in seal["workers"])
    assert actors == {"training":1,**{a:1 for a in AUTHORS},
                      **{f"{mode}-{a}":1+int(mode==LEARNED) for mode in SCORES for a in EXPERTS}}
    assert len({w["pid"] for w in seal["workers"]})==len(seal["workers"])
    for worker in seal["workers"]:
        log_file = folder/worker["log"]
        assert worker["allocated_cuda"]>0 and worker["reaped"]
        assert log_file.read_bytes().count(b"Kernel denied evaluator read")==worker["kernel_denied"]==4
        assert digest(log_file)==worker["log_sha256"]
    drafts = {actor:read_packets(folder/f"draft-{actor}.json",reg,actor,len(public),4) for actor in AUTHORS}
    combined = {"weights":seal["sources"]}
    reviews = {}
    for mode in SCORES:
        for reviewer in EXPERTS:
            ident = f"{mode}-{reviewer}"
            for author in EXPERTS:
                path = folder/f"{ident}-{author}.json"
                reviews[mode,reviewer,author] = read_packets(path,combined,ident,len(public),5)
            if mode == LEARNED:
                twin = seal["witnesses"][ident]
                ids = [w["pid"] for w in seal["workers"] if w["actor"]==ident]
                assert ids == [twin["first_pid"],twin["restored_pid"]]
                assert twin["readout"]==fingerprint(reviews[mode,reviewer,reviewer][:HISTORY_SIZE])
                state = read(verified_object(folder/"store"/"objects",twin["head"]))
                assert state["process_id"]==ident and state["objects"]==seal["sources"][ident]
    for i,item in enumerate(public):
        q = item["question"]
        shape = {(drafts[actor][i]["prompt"],drafts[actor][i]["tokens"]) for actor in AUTHORS}
        assert len(shape)==1 and next(iter(shape))[0]==prompt_hash(q)
        for author in EXPERTS:
            n = best_finding(drafts[author][i])
            shapes = {(reviews[mode,actor,author][i]["prompt"],reviews[mode,actor,author][i]["tokens"])
                      for mode in SCORES for actor in EXPERTS}
            assert len(shapes)==1 and next(iter(shapes))[0]==prompt_hash(q,n)
    return drafts,reviews,fit,seal


def audit_gate(root, capture, dev):
    from scripts.gate_autonomy_v2_receipt_review import assess_gate

    directory = root/"development-gate"
    sealed = read(directory/"sealed.json")
    assert sealed["source"]==digest(root/"captured/sealed.json")
    assert sealed["outputs"]=={p.name:digest(p) for p in directory.glob("*.json") if p.name!="sealed.json"}
    cases = [row for row in dev if row["split"]=="calibration"]
    assert len(sealed["workers"])==len(capture["sources"])==4
    assert len({w["pid"] for w in sealed["workers"]})==4
    predicted = {}
    for worker in sealed["workers"]:
        log = directory/worker["log"]
        assert worker["kernel_denied"]==log.read_bytes().count(b"Kernel denied evaluator read")==4
        assert digest(log)==worker["log_sha256"] and worker["allocated_cuda"]>0 and worker["reaped"]
        identity = worker["actor"]
        manifest = capture["sources"][identity]
        packets = read(directory/f"{identity}.json")
        for packet in packets:
            assert packet["adapter"]==manifest["adapters.safetensors"] and packet["peak"]>0
            assert packet["seconds"]>0 and packet["positions"]==len(packet["rows"])*WIDTH
        rows = [row for packet in packets for row in packet["rows"]]
        for case,row in zip(cases,rows,strict=True):
            assert row["prompt"]==prompt_hash(case["item"]["question"],case["finding"])
            assert 0 < row["tokens"] <= WIDTH and len(row["logits"])==5 and all(isfinite(v) for v in row["logits"])
        predicted[identity] = rows
    assert set(predicted)==set(capture["sources"])
    for i in range(len(cases)):
        assert len({predicted[identity][i]["tokens"] for identity in predicted})==1
    decision = assess_gate(dev,predicted)
    assert all(sealed[k]==v for k,v in decision.items())
    store = directory/"store"/"objects"
    pointers = store_pointers(store.parent/"metadata.sqlite")
    assert set(sealed["publication"])==set(EXPERTS)
    for actor,row in sealed["publication"].items():
        accepted = decision["selected"]==LEARNED
        assert row["accepted"]==accepted==(row["initial"]!=row["current"])
        prior, after = (read(verified_object(store,row[key])) for key in ("initial","current"))
        assert prior["process_id"]==after["process_id"]==f"deployed-{actor}"
        assert prior["objects"]==capture["sources"][f"{FROZEN}-{actor}"]
        assert after["objects"]==capture["sources"][f'{decision["selected"]}-{actor}']
        assert not accepted or after["parent"]==row["initial"]
        audit_state(store,after["objects"])
        assert pointers[f"deployed-{actor}"] == (row["current"],1+int(accepted))
    return decision | {"seal":digest(directory/"sealed.json"),"publication":sealed["publication"],
                       "workers":len(predicted),"real_sequences":sum(map(len,predicted.values()))}


def logit(probability):
    x = min(max(probability,.001),.999)
    return log(x/(1.-x))


def sigmoid(value):
    return 1./(1.+exp(-value))


def public_estimate(rows):
    levels, families = defaultdict(list),defaultdict(list)
    for row in rows:
        levels[feature(row["item"])].append(row["target"])
        families[row["item"]["family"]].append(row["target"])
    base = {k:round((sum(v)+4)/(len(v)+8),12) for k,v in families.items()}
    rates = {k:round((sum(v)+8*base[int(k.startswith("filter"))])/(len(v)+8),12) for k,v in levels.items()}
    return base,rates


def predict_public(model,item):
    return model["rates"].get(feature(item),model["families"][str(item["family"])])


def calibration_features(item, probabilities, finding, raw, public):
    return (1., *(.25*logit(p) for p in (public,max(probabilities),raw)),
            float(item["family"]==0),float(feature(item) in ("sort-tied","filter-packed")),
            *(float(finding==digit) for digit in "012"))


def estimate_prior(dev):
    base,rates = public_estimate(dev)
    model = {"families":{str(k):v for k,v in base.items()},"rates":rates}
    X = [calibration_features(r["item"],softmax({"logits":r["draft_logits"]}),r["finding"],r["raw_self"],
                              predict_public(model,r["item"])) for r in dev]
    y = [r["target"] for r in dev]
    weights = [0.]*len(X[0])
    for step in range(RISK_STEPS):
        errors = [sigmoid(fsum(w*x for w,x in zip(weights,row,strict=True)))-outcome for row,outcome in zip(X,y,strict=True)]
        derivative = [fsum(error*value for error,value in zip(errors,column,strict=True))/len(y)
                      for column in zip(*X,strict=True)]
        weights = [round(w-RISK_STEP*(grad+RISK_PENALTY*w*bool(j)),11)
                   for j,(w,grad) in enumerate(zip(weights,derivative,strict=True))]
    return model | {"weights":weights,"rows":len(y),"steps":RISK_STEPS,"step_size":RISK_STEP,"ridge":RISK_PENALTY}


def arm_values(item,index,author,model,drafts,reviews):
    base = predict_public(model,item)
    if author=="symbolic":
        return {"public":1.}
    if author=="initial":
        return {"public":base}
    peer = EXPERTS[1-EXPERTS.index(author)]
    answer = drafts[author][index]
    raw = forecast_value(reviews[FROZEN,author,author][index])
    factors = calibration_features(item,softmax(answer),best_finding(answer),raw,base)
    external = sigmoid(fsum(w*x for w,x in zip(model["weights"],factors,strict=True)))
    return {"public":base,"raw":raw,"external":round(external,12),
            "own":forecast_value(reviews[LEARNED,author,author][index]),
            "peer":forecast_value(reviews[LEARNED,peer,author][index])}


def assess(histories, forecasts):
    names = histories[0]["delivery"]
    actions = {name:{field:sum(h["delivery"][name][field] for h in histories)
                     for field in ("accepted","last_quarter","used","duplicates","rejected")} for name in names}
    win = {}
    for comp in COMPARATORS:
        def contrast(hist):
            p = hist["delivery"]
            return sum(p[f"{actor}-own"]["accepted"]-p[f"{actor}-{comp}"]["accepted"] for actor in EXPERTS)
        win[comp] = interval(histories,contrast,100./(2*HISTORY_SIZE))
    by_history = defaultdict(list)
    for row in forecasts:
        by_history[row["history"]].append(row)
    errors = {arm:round(fsum((f["p"][arm]-f["correct"])**2 for f in forecasts)/len(forecasts),12) for arm in ARMS}
    gains = {}
    for comp in COMPARATORS:
        def contrast(history):
            rows = by_history[history["history"]]
            assert len(rows) == 2*HISTORY_SIZE
            return fsum((r["p"][comp]-r["correct"])**2 - (r["p"]["own"]-r["correct"])**2 for r in rows)/len(rows)
        gains[comp] = interval(histories,contrast,1.)
    return {"delivery":actions,"delivery_own_minus":win,"brier":errors,"brier_other_minus_own":gains,
            "first_correct":{actor:sum(h["first_correct"][actor] for h in histories) for actor in AUTHORS}}


def replay(root, prior, results, check_only=False):
    reg = read(root/"registration.json")
    _,_,_,dev,files = development(prior)
    assert reg["prior_receipts"] == files and digest(prior/"registration.json")==reg["prior_registration"]
    assert digest(root/"development.json")==reg["development"] and dev==read(root/"development.json")
    assert digest(root/"public.json")==reg["public"]
    rows = read(root/"public.json")
    drafts,reviews,fit,seal = audit_capture(root,reg,rows,dev)
    deployment = audit_gate(root,seal,dev)
    calibration = estimate_prior(dev)
    if not check_only:
        results.mkdir()
        (results/"objects").mkdir()
        save(results/"calibration.json",calibration)
    assert read(results/"calibration.json")==calibration
    assert digest(root/"evaluator.json")==reg["evaluator"]
    truth = read(root/"evaluator.json")
    anchors = [item["geometry"] for item in rows]
    assert len(anchors)==len(set(anchors))==HELD_HISTORIES*HISTORY_SIZE
    assert set(anchors).isdisjoint(reg["prior_geometries"])
    labels = {r["id"]:solve_public(r) for r in rows}
    assert labels==truth["expected"] and all(s==task_geometry(r["question"]) for r,s in zip(rows,anchors,strict=True))
    histories, forecasts, covered = [],[],set()
    assert Counter(h["style"] for h in truth["histories"])=={"regular":4,"contended":4}
    assert len({h["seed"] for h in truth["histories"]})==HELD_HISTORIES
    for offset,hist in enumerate(truth["histories"]):
        name = hist["history"]
        start = offset*HISTORY_SIZE
        indices = range(start,start+HISTORY_SIZE)
        world = make_world(hist["seed"],periods=16,calendar=hist["style"])
        world["check_limit"] = CHECK_BUDGET
        assert Counter((rows[i]["family"],labels[rows[i]["id"]]) for i in indices)=={
            (a,b):4 for a in (0,1) for b in "0123"}
        first,deliveries = dict.fromkeys(AUTHORS,0),{}
        for job,i in zip(world["jobs"],indices,strict=True):
            item = rows[i]
            assert (item["history"],item["job"])==(name,job["id"])
            job["problem"],job["finding"] = item,labels[item["id"]]
            for actor in AUTHORS:
                actual = best_finding(drafts[actor][i])
                first[actor] += int(actual==job["finding"])
                if actor in EXPERTS:
                    forecasts.append({"history":name,"actor":actor,"job":job["id"],
                                      "finding":actual,"correct":actual==job["finding"],
                                      "p":arm_values(item,i,actor,calibration,drafts,reviews)})
        modes = [("initial","public"),("symbolic","symbolic")]
        modes += [(a,arm) for a in EXPERTS for arm in ARMS]
        for actor,arm in modes:
            ident = f"{actor}-{arm}" if actor!="symbolic" else actor
            path = results/f"{name}-{ident}"
            options = {rows[i]["job"]:labels[rows[i]["id"]] if actor=="symbolic" else best_finding(drafts[actor][i])
                       for i in indices}
            given = {rows[i]["job"]:arm_values(rows[i],i,actor,calibration,drafts,reviews) for i in indices}
            engine = AuthoredFiling(world,results/"objects",options,read_only=check_only)
            if check_only:
                trace,midpoint,end = advance(engine,given,arm,None)
                assert trace==read(path/"events.json") and end==read(path/"end.json")
                assert canonical(midpoint)==canonical(read(path/"midpoint.json"))
            else:
                path.mkdir()
                trace,_,end = advance(engine,given,arm,path)
                save(path/"events.json",trace)
                save(path/"end.json",end)
            physical, state = independent_receipts(world,results/"objects",trace,options)
            assert state==end
            covered |= physical
            deliveries[ident] = delivery_counts(world,trace,end)
        histories.append(hist | {"first_correct":first,"delivery":deliveries})
        print("Receipt-supervised review replay",name,flush=True)
    assert covered=={p.name for p in (results/"objects").glob("*.docx")}
    report = assess(histories,forecasts) | {"training":fit,"histories":histories,"forecasts":forecasts,
             "deployment":deployment,"clocks":len(histories)*(2+2*len(ARMS))*CLOCKS,"docx":len(covered),"workers":len(seal["workers"]),
             "denials":sum(w["kernel_denied"] for w in seal["workers"]),"model_cold_replays":len(seal["witnesses"]),
             "capture":digest(root/"captured/sealed.json"),"registration":digest(root/"registration.json"),
             "calibration":digest(results/"calibration.json")}
    live = "own" if deployment["selected"]==LEARNED else "raw"
    report["pre_reveal_selected_delivery"] = {a:report["delivery"][f"{a}-{live}"]["accepted"] for a in EXPERTS}
    if check_only:
        assert report==read(results/"summary.json")
    else:
        save(results/"summary.json",report)
    print(canonical({k:v for k,v in report.items() if k not in ("forecasts","histories")}).decode(),flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("root","prior","result"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    replay(args.root,args.prior,args.result,args.replay)
