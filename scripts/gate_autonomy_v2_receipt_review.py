"""Use released development receipts to approve or hold the shared reviewer."""

from argparse import ArgumentParser
from hashlib import sha256
from math import fsum
from pathlib import Path

from model_process import ProcessStore
from model_process.residency import ResidentSlot
from scripts.capture_autonomy_v2_authored_filings import EXPERTS, HISTORY_SIZE, WIDTH
from scripts.check_model_process_qwen_residency import QwenWorkers
from scripts.run_autonomy_v2_authored_filings import forecast_value, prompt_hash, softmax
from scripts.run_autonomy_v2_receipt_review import FROZEN, LEARNED, SCORES, inference, input_case
from scripts.run_autonomy_v2_direct_duties import digest, read, save


def assess_gate(dev, predicted):
    from scripts.verify_autonomy_v2_receipt_review import calibration_features, estimate_prior, predict_public, sigmoid

    model = estimate_prior([row for row in dev if row["split"]=="fit"])
    cases = [row for row in dev if row["split"]=="calibration"]
    aggregate = {FROZEN:[],"external":[],LEARNED:[]}
    by_author = {actor:{arm:[] for arm in aggregate} for actor in EXPERTS}
    for i,row in enumerate(cases):
        actor = row["author"]
        raw, gained = (predicted[f"{mode}-{actor}"][i] for mode in SCORES)
        measured = {FROZEN:forecast_value(raw),LEARNED:forecast_value(gained)}
        votes = softmax({"logits":row["draft_logits"]})
        values = calibration_features(row["item"],votes,row["finding"],measured[FROZEN],
                                      predict_public(model,row["item"]))
        measured["external"] = round(sigmoid(fsum(w*x for w,x in zip(model["weights"],values,strict=True))),12)
        for name,p in measured.items():
            residual = (p-row["target"])**2
            aggregate[name].append(residual)
            by_author[actor][name].append(residual)
    def means(terms):
        return {name:round(fsum(values)/len(values),12) for name,values in terms.items()}
    total = means(aggregate)
    selected = LEARNED if total[LEARNED] < min(total[FROZEN],total["external"]) else FROZEN
    return {"selected":selected,"brier":total,"cases":len(cases),
            "by_author":{a:means(rows) for a,rows in by_author.items()}}


def execute(args):
    root = args.output
    fitted = root/"captured"
    sealed = read(fitted/"sealed.json")
    reg = read(root/"registration.json")
    dev = read(root/"development.json")
    assert digest(root/"development.json") == reg["development"]
    gate = root/"development-gate"
    gate.mkdir()
    store = ProcessStore(gate/"store")
    cases = [input_case(row["item"],row["finding"]) for row in dev if row["split"]=="calibration"]
    sources = sealed["sources"]
    book = {}
    for identity,manifest in sources.items():
        state = {name:(fitted/"store"/"objects"/key).read_bytes() for name,key in manifest.items()}
        assert {name:sha256(raw).hexdigest() for name,raw in state.items()}==manifest
        book[identity] = state
        row = store.spawn(identity,reg["base"],state,{"goals":{"mode":"receipt validation"}})
        store.move(identity,row,row["head"],"HIBERNATED")
    workers = QwenWorkers(gate,args.source.resolve(),
                           (root/"evaluator.json",root/"registration.json",root/"development.json",store.root/"metadata.sqlite"),
                           {identity:{"arm":"reader","seed":821129} for identity in sources},args,
                           worker_module="scripts.run_autonomy_v2_receipt_review")
    forecasts = {}
    with ResidentSlot(store,workers.launch) as slot:
        for identity in sources:
            current = slot.activate(identity)
            batches = [inference(current,"review",cases[start:start+HISTORY_SIZE])
                       for start in range(0,len(cases),HISTORY_SIZE)]
            for batch in batches:
                assert batch["adapter"]==sources[identity]["adapters.safetensors"]
                assert batch["positions"]==len(batch["rows"])*WIDTH
            save(gate/f"{identity}.json",batches)
            forecasts[identity] = [r for b in batches for r in b["rows"]]
            assert all(row["prompt"]==prompt_hash(case["question"],case["finding"])
                       for case,row in zip(cases,forecasts[identity],strict=True))
            slot.park()
    judgment = assess_gate(dev,forecasts)
    publications = {}
    for actor in EXPERTS:
        identity = f"deployed-{actor}"
        state = {"goals":{"mode":"receipt reviewer"},"calibration":digest(root/"development.json")}
        initial = store.spawn(identity,reg["base"],book[f"{FROZEN}-{actor}"],state)
        head = initial["head"]
        if judgment["selected"]==LEARNED:
            head = store.publish(identity,initial,book[f"{LEARNED}-{actor}"],
                                 {"kind":"development receipt validation","brier":judgment["brier"]},state)
        final = store.process(identity)
        assert final["head"]==head
        publications[actor] = {"initial":initial["head"],"current":head,"accepted":head!=initial["head"]}
    save(gate/"sealed.json",judgment | {"publication":publications,"workers":list(workers.evidence(4)),
        "source":digest(fitted/"sealed.json"),"outputs":{f.name:digest(f) for f in gate.glob("*.json")}})
    print("Sealed candidate judgment",judgment,"state transitions",publications,flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("output","source","weights","launcher"):
        parser.add_argument("--"+key,type=Path)
    for key in ("private","library","site"):
        parser.add_argument("--"+key,type=Path,action="append",default=[])
    execute(parser.parse_args())
