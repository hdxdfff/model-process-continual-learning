"""Isolated factorial training and sealed first-draft review on new histories."""

from argparse import ArgumentParser
from hashlib import sha256
from json import loads
from pathlib import Path
from random import Random
from secrets import randbelow
from sys import stderr

from model_process import ProcessStore, TrainingExample
from model_process.isolated_backend import serve_backend
from model_process.residency import ResidentSlot
from scripts.autonomy_dual_project_world import canonical, fingerprint, make_world
from scripts.capture_autonomy_v2_authored_filings import (
    AUTHORS, EXPERTS, STYLES, WIDTH, CLOCKS, CHECK_BUDGET, HISTORY_SIZE, best_finding, task_geometry,
)
from scripts.check_model_process_qwen_residency import QwenWorkers
from scripts.run_autonomy_v2_receipt_review import (
    BOOK, EPOCHS, FIT_BATCH, FIT_SEED, HELD_HISTORIES, ReceiptReviewer, history_batches, import_source, inference, input_case,
)
from scripts.run_autonomy_v2_direct_duties import digest, read, save
from scripts.verify_autonomy_v2_complementary_self_assessment import expected


PENALTY = .25
CHOSEN = "selected-direct"
UNIFORM = "random-direct"
REGULARIZED_CHOSEN = "selected-anchored"
REGULARIZED_UNIFORM = "random-anchored"
TRAINED = (UNIFORM, REGULARIZED_CHOSEN, REGULARIZED_UNIFORM)
CELLS = (CHOSEN,*TRAINED)
MODES = ("frozen",*CELLS)
CROSS = ("frozen",REGULARIZED_UNIFORM)


def input_source(role):
    return "random" if role.startswith("random-") else "selected"


def register(root, prior, baseline, commit):
    from scripts.run_targeted_table_confirmatory_audit import new_table

    r=read(baseline/"registration.json")
    old=read(prior/"registration.json")
    assert digest(prior/"registration.json")==r["prior_registration"]
    if (root/"registration.json").exists():
        raise FileExistsError(root/"registration.json")
    anchor_inputs={}
    for source in ("selected","random"):
        path=root/"acquisition"/f"{source}.json"
        anchor_inputs[source]=digest(path)
        rows=read(path)
        assert len(rows)==132 and sum(row["split"]=="fit" for row in rows)==98
        if source=="selected":
            witness=read(baseline/"development.json")
            assert [{k:v for k,v in row.items() if k!="references"} for row in rows]==witness
    old_public=read(baseline/"public.json")
    exclusions={*r["prior_geometries"],*(row["geometry"] for row in old_public)}
    used=set(exclusions)
    occupied={h["seed"] for base in (prior,baseline) for h in read(base/"evaluator.json")["histories"]}
    public,truth=[],{"histories":[],"expected":{}}
    for i in range(HELD_HISTORIES):
        typ=STYLES[int(i>=HELD_HISTORIES//2)]
        ident=f"sealed-{i+1:02d}"
        seed=randbelow(2**62-1)+1
        while seed in occupied:
            seed=randbelow(2**62-1)+1
        occupied.add(seed)
        rng=Random(f"receipt-factorial-v2:{seed}")
        strata=[(family,digit) for family in (0,1) for digit in range(4) for _ in range(4)]
        rng.shuffle(strata)
        world=make_world(seed,periods=16,calendar=typ)
        truth["histories"].append({"seed":seed,"style":typ,"history":ident,"cohort":"sealed"})
        for job,(family,digit) in zip(world["jobs"],strata,strict=True):
            while True:
                _,_,question=new_table(rng,family,digit)
                shape=task_geometry(question)
                if shape not in used:
                    break
            used.add(shape)
            key=sha256(question.encode()).hexdigest()
            entry={"question":question,"geometry":shape,"id":key,"family":family,"job":job["id"],"history":ident}
            assert expected(entry)==str(digit)
            public.append(entry)
            truth["expected"][key]=str(digit)
    save(root/"public.json",public)
    save(root/"evaluator.json",truth)
    (root/"evaluator.json").chmod(0o600)
    reg={"commit":commit,"weights":old["weights"],"base":old["base"],"prior_capture":r["prior_capture"],
         "acquisition":anchor_inputs,"previous_training":digest(baseline/"captured/sealed.json"),
         "previous_registration":digest(baseline/"registration.json"),
         "acquisition_summary":digest(root/"acquisition/summary.json"),"excluded":sorted(exclusions),
         "public":digest(root/"public.json"),"evaluator":digest(root/"evaluator.json"),
         "epochs":EPOCHS,"fit_batch":FIT_BATCH,"fit_seed":FIT_SEED,"width":WIDTH,"beta":PENALTY,"clock":CLOCKS,"budget":CHECK_BUDGET}
    save(root/"registration.json",reg)
    print("Factorial sealed",len(exclusions),"excluded",len(public),"held",digest(root/"registration.json"),flush=True)


class AnchoredReviewer(ReceiptReviewer):
    def training_inputs(self,examples):
        torch=self.torch
        rows=[loads(e.prompt) for e in examples]
        references={a:torch.tensor([row["references"][a] for row in rows],device=self.core.device).logit() for a in EXPERTS}
        return [row["case"] for row in rows],references

    def training_loss(self,estimate,targets,reference,reviewer):
        ordinary=super().training_loss(estimate,targets,None,reviewer)
        drift=(estimate.logit()-reference[reviewer]).square().mean()
        return ordinary+PENALTY*drift


def worker(args):
    for file in args.private:
        try:
            file.read_bytes()
        except PermissionError:
            print("Kernel denied evaluator read",file.name,flush=True,file=stderr)
        else:
            raise AssertionError(f"worker gained access to {file.name}")
    learner=AnchoredReviewer if args.arm=="anchored" else ReceiptReviewer
    role="training" if args.arm in ("training","anchored") else "reader"
    serve_backend(learner(args.weights,args.seed,role))


def initial_inputs(args, reg):
    from safetensors.torch import load, save as tensor_bytes
    from torch import equal

    snapshots=import_source(args.prior,reg)
    weights={a:load(blobs["adapters.safetensors"]) for a,blobs in snapshots.items()}
    slow={k for k in weights[EXPERTS[0]] if ".slow." in k}
    assert slow and all(equal(weights[a][k],weights[EXPERTS[0]][k]) for a in AUTHORS for k in slow)
    book={f"{a}.{k.replace('.fast.','.',1)}":v for a in EXPERTS for k,v in weights[a].items() if k not in slow}
    return snapshots,weights,slow,snapshots[EXPERTS[0]]|{BOOK:tensor_bytes(book)}


def actor_catalog(args,root,store,role):
    ids={ident:{"arm":mode,"seed":821129} for ident,mode in role.items()}
    denied=(args.output/"evaluator.json",args.output/"registration.json",args.output/"acquisition/selected.json",
            args.output/"acquisition/random.json",store.root/"metadata.sqlite")
    return QwenWorkers(root,args.source.resolve(),denied,ids,args,
                       worker_module="scripts.run_autonomy_v2_receipt_factorial")


def spawn(store,identity,cfg,state,kind):
    ref=store.spawn(identity,cfg["base"],state,{"goals":{"mode":kind},"seal":cfg["public"]})
    store.move(identity,ref,ref["head"],"HIBERNATED")


def fit(args):
    from safetensors.torch import load
    from torch import equal

    root=args.output
    cfg=read(root/"registration.json")
    data={source:read(root/"acquisition"/f"{source}.json") for source in ("selected","random")}
    assert all(digest(root/"acquisition"/f"{s}.json")==cfg["acquisition"][s] for s in data)
    snapshots,original,slow,base=initial_inputs(args,cfg)
    fitted=root/"fit"
    fitted.mkdir()
    store=ProcessStore(fitted/"store")
    roles={x:"anchored" if x.endswith("-anchored") else "training" for x in TRAINED}
    workers=actor_catalog(args,fitted,store,roles)
    heads={}
    with ResidentSlot(store,workers.launch) as slot:
        for ident,role in roles.items():
            spawn(store,ident,cfg,base,ident)
            process=slot.activate(ident)
            source=input_source(ident)
            choices=[r for r in data[source] if r["split"]=="fit"]
            examples=[]
            for row in choices:
                case=input_case(row["item"],row["finding"])
                payload=case if role=="training" else {"case":case,"references":row["references"]}
                examples.append(TrainingExample(canonical(payload).decode(),str(row["target"])))
            rng=Random(FIT_SEED)
            for epoch in range(1,EPOCHS+1):
                order=list(range(len(examples)))
                rng.shuffle(order)
                calls=[]
                for start in range(0,len(order),FIT_BATCH):
                    indices=order[start:start+FIT_BATCH]
                    meters=process.backend.consolidate([examples[i] for i in indices],1)
                    calls.append({"order":indices,"metrics":meters})
                head=process.checkpoint()
                current=load(process.backend.snapshot()["adapters.safetensors"])
                assert all(equal(current[k],original[EXPERTS[0]][k]) for k in current.keys()-slow)
                assert any(not equal(current[k],original[EXPERTS[0]][k]) for k in slow)
                save(fitted/f"{ident}-{epoch}.json",{"arm":ident,"epoch":epoch,"head":head,"steps":calls})
                print("Factorial optimizer checkpoint",ident,epoch,head,flush=True)
            heads[ident]=head
            slot.park()
    save(fitted/"sealed.json",{"registration":digest(root/"registration.json"),"heads":heads,
                              "workers":list(workers.evidence(5)),
                              "outputs":{p.name:digest(p) for p in fitted.glob("*.json")}})
    print("Factorial fitting sealed",digest(fitted/"sealed.json"),flush=True)


def pull_adapters(directory,head):
    from safetensors.torch import load

    path=directory/head
    assert digest(path)==head
    manifest=read(path)
    blob=directory/manifest["objects"]["adapters.safetensors"]
    assert digest(blob)==manifest["objects"]["adapters.safetensors"]
    return load(blob.read_bytes())


def capture(args):
    from safetensors.torch import save as tensor_bytes
    from torch import equal

    root=args.output
    cfg=read(root/"registration.json")
    assert digest(root/"public.json")==cfg["public"]
    public=read(root/"public.json")
    batches=history_batches(public)
    snapshots,original,slow,_=initial_inputs(args,cfg)
    fit_seal=read(root/"fit/sealed.json")
    assert fit_seal["registration"]==digest(root/"registration.json")
    assert digest(args.baseline/"captured/sealed.json")==cfg["previous_training"]
    previous=read(args.baseline/"captured/sealed.json")
    states={CHOSEN:pull_adapters(args.baseline/"captured/store/objects",previous["training_head"])}
    states.update({mode:pull_adapters(root/"fit/store/objects",head) for mode,head in fit_seal["heads"].items()})
    for loaded in states.values():
        assert all(equal(loaded[k],original[EXPERTS[0]][k]) for k in loaded.keys()-slow)
    directory=root/"captured"
    directory.mkdir()
    store=ProcessStore(directory/"store")
    snapshots_by_role={a:snapshots[a] for a in AUTHORS}
    for mode in MODES:
        for a in EXPERTS:
            ident=f"{mode}-{a}"
            current=snapshots[a]
            if mode!="frozen":
                current=current|{"adapters.safetensors":tensor_bytes(original[a]|{k:states[mode][k] for k in slow})}
            snapshots_by_role[ident]=current
    manifests={a:{k:sha256(v).hexdigest() for k,v in b.items()} for a,b in snapshots_by_role.items()}
    workers=actor_catalog(args,directory,store,dict.fromkeys(snapshots_by_role,"reader"))
    drafts, cold={},{}
    with ResidentSlot(store,workers.launch) as slot:
        for ident,state in snapshots_by_role.items():
            spawn(store,ident,cfg,state,ident)
        for a in AUTHORS:
            current=slot.activate(a)
            packed=[inference(current,"draft",[input_case(x) for x in part]) for part in batches]
            save(directory/f"draft-{a}.json",packed)
            drafts[a]=[best_finding(x) for packet in packed for x in packet["rows"]]
            slot.park()
            print("First fields sealed",a,len(drafts[a]),flush=True)
        for mode in MODES:
            for reviewer in EXPERTS:
                ident=f"{mode}-{reviewer}"
                current=slot.activate(ident)
                for author in EXPERTS if mode in CROSS else (reviewer,):
                    reports=[]
                    for i,part in enumerate(batches):
                        values=drafts[author][i*HISTORY_SIZE:(i+1)*HISTORY_SIZE]
                        reports.append(inference(current,"review",[input_case(p,v) for p,v in zip(part,values,strict=True)]))
                    save(directory/f"{ident}-{author}.json",reports)
                    print("Receipt factorial reviewer sealed",ident,author,len(drafts[author]),flush=True)
                if mode==REGULARIZED_UNIFORM:
                    cold[reviewer]={"initial":current.backend.pid,"head":current.checkpoint()}
                slot.park()
        for reviewer in EXPERTS:
            ident=f"{REGULARIZED_UNIFORM}-{reviewer}"
            current=slot.activate(ident)
            cases=[input_case(p,v) for p,v in zip(batches[0],drafts[reviewer][:HISTORY_SIZE],strict=True)]
            restored=inference(current,"review",cases)
            packed=read(directory/f"{ident}-{reviewer}.json")[0]
            assert restored["rows"]==packed["rows"] and restored["adapter"]==packed["adapter"]
            assert current.backend.pid!=cold[reviewer]["initial"]
            cold[reviewer]|={"restored":current.backend.pid,"readout":fingerprint(restored["rows"])}
            slot.park()
    save(directory/"sealed.json",{"registration":digest(root/"registration.json"),"fit":digest(root/"fit/sealed.json"),
                                  "sources":manifests,"cold":cold,"workers":list(workers.evidence(5)),
                                  "outputs":{p.name:digest(p) for p in directory.glob("*.json")}})
    print("Factorial readouts sealed",digest(directory/"sealed.json"),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","fit","capture","worker"))
    for key in ("output","prior","baseline","source","weights","launcher"):
        parser.add_argument("--"+key,type=Path)
    for key in ("private","library","site"):
        parser.add_argument("--"+key,type=Path,action="append",default=[])
    parser.add_argument("--seed",type=int)
    parser.add_argument("--arm")
    parser.add_argument("--commit")
    a=parser.parse_args()
    if a.mode=="register":
        register(a.output,a.prior,a.baseline,a.commit)
    elif a.mode=="fit":
        fit(a)
    elif a.mode=="capture":
        capture(a)
    else:
        worker(a)
