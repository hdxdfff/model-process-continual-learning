"""Locate task execution versus label binding, without changing the qualified model."""

from argparse import ArgumentParser
from pathlib import Path

from scripts.model_process_cycle_workload import DELAY,LABELS,file_hash,put,seal_reads
from scripts.verify_model_process_cycle_study import read,semantics,statistics,validate_dataset


ARMS=("learned_binding","visible_binding","visible_binding_and_remainder","canonical_binding")


def format_binding(values):
    return "Verified remainder-to-label binding for this exact input format: " + ", ".join(
        f"{i} -> {values[str(i)]}" for i in range(len(LABELS))) + "."


def authorized_binding(public,ledger):
    assert len(public)==len(ledger)==500
    known={}
    for index,(item,event) in enumerate(zip(public,ledger,strict=True)):
        assert event["step"]==index and event["task_id"]==item["task_id"]
        assert event["release_clock"]==index+1+DELAY<=len(public)+DELAY
        residue=str(semantics(item)[0])
        target=event["receipt"]["verified_target"]
        assert target in LABELS
        protocol=known.setdefault(item["protocol"],{})
        assert protocol.setdefault(residue,target)==target
    assert all(set(entry)==set("0123") and set(entry.values())==set(LABELS) for entry in known.values())
    return known


def capture(args):
    import torch

    from model_process import ProcessStore
    from mpbench.h1_workload import Task
    from scripts.model_process_cycle_backend import CycleBackend
    from scripts.run_model_process_cycle_study import seals

    root,out,seed=args.reference,args.output,args.seed
    plan=read(args.protocol)
    assert plan["code"]==file_hash(Path(__file__)) and plan["arms"]==list(ARMS)
    entry,=[r for r in read(root/"registration.json")["cohorts"] if r["seed"]==seed]
    home=root/"cohorts"/str(seed)
    guard=seal_reads(home/f"{name}.json" for name in ("audit-private","evaluator"))
    donor=root/"runs"/str(seed)/"online-lora"
    assert file_hash(home/"public.json")==entry["objects"]["public"]
    assert file_hash(home/"audit-public.json")==entry["objects"]["audit-public"]
    public=read(home/"public.json")["stream"]
    ledger=read(donor/"ledger.json")["submissions"]
    keys=authorized_binding(public,ledger)
    independent=read(home/"audit-public.json")["audit"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    backend=CycleBackend(args.model,seed,True)
    store=ProcessStore(donor/"state")
    final=read(donor/"session-100.json")
    backend.restore(store.snapshot(final["head"]))
    private=seals(backend)
    assert private==final["snapshot"]
    raw={arm:[] for arm in ARMS}
    for item in independent:
        task=Task(**item)
        raw["learned_binding"].append(task.prompt())
        context=format_binding(keys[task.protocol])
        raw["visible_binding"].append(context+"\n"+task.prompt())
        remainder=semantics(item)[0]
        raw["visible_binding_and_remainder"].append(
            context+f"\nThe exact arithmetic remainder for this task has been independently computed as {remainder}. "
            "Use the binding for this supplied remainder.\n"+task.prompt())
        canonical=format_binding({str(i):v for i,v in enumerate(LABELS)})
        raw["canonical_binding"].append(canonical+"\n"+task.prompt())
    results={}
    for arm,texts in raw.items():
        wrapped=[backend.prompt(text) for text in texts]
        lengths=[len(backend.tokenize(prompt)) for prompt in wrapped]
        assert max(lengths)<=320
        predictions=[p for i in range(0,len(wrapped),4) for p in backend.probabilities(wrapped[i:i+4])]
        results[arm]={"forecasts":predictions,"forward_sequences":len(wrapped),
                      "forward_padded":320*len(wrapped),"forward_tokens":sum(lengths)}
    assert results["learned_binding"]["forecasts"]==read(donor/"audit-capture.json")["predictions"]["100"]["forecasts"]
    assert seals(backend)==private
    put(out/f"tasks-{seed}.json",{"seed":seed,"plan":file_hash(args.protocol),"public_probe":entry["objects"]["audit-public"],
                                  "terminal_snapshot":private,"guard":guard,"binding":keys,"arms":results})


def score(args):
    plan=read(args.protocol)
    assert plan["code"]==file_hash(Path(__file__)) and plan["after_primary_reveal"] is True
    root=args.reference
    registration=read(root/"registration.json")
    assert len(registration["cohorts"])==3
    assert all((args.output/f"tasks-{r['seed']}.json").is_file() for r in registration["cohorts"])
    aggregate={arm:{"all":0,"retention":0,"transfer":0,"dsl":0,"table":0}
               for arm in (*ARMS,"symbolic_after_release")}
    details={}
    for entry in registration["cohorts"]:
        seed=str(entry["seed"])
        home=root/"cohorts"/seed
        public,_,audit,truth=validate_dataset(home,entry)
        donor=root/"runs"/seed/"online-lora"
        tape=read(args.output/f"tasks-{seed}.json")
        assert tape["plan"]==file_hash(args.protocol) and tape["public_probe"]==entry["objects"]["audit-public"]
        assert tape["guard"]==["audit-private.json","evaluator.json"]
        assert tape["terminal_snapshot"]==read(donor/"session-100.json")["snapshot"]
        probs=tape["arms"]
        assert probs["learned_binding"]["forecasts"]==read(donor/"audit-capture.json")["predictions"]["100"]["forecasts"]
        mapping=authorized_binding(public,read(donor/"ledger.json")["submissions"])
        assert mapping==tape["binding"]
        hidden=[r["label"] for r in truth]
        canonical=[LABELS[semantics(t)[0]] for t in audit]
        symbolic=[mapping[t["protocol"]][str(semantics(t)[0])] for t in audit]
        dims={"all":range(len(audit))}
        for key in ("retention","transfer"):
            dims[key]=[i for i,r in enumerate(truth) if r["lane"]==key]
        for key in ("dsl","table"):
            dims[key]=[i for i,r in enumerate(audit) if r["domain"]==key]
        data={}
        for arm in ARMS:
            expected=canonical if arm=="canonical_binding" else hidden
            measured=probs[arm]
            assert measured["forward_sequences"]==48 and measured["forward_padded"]==48*320
            values=measured["forecasts"]
            data[arm]={key:statistics([values[i] for i in ids],[expected[i] for i in ids])["correct"]
                       for key,ids in dims.items()}
        data["symbolic_after_release"]={key:sum(symbolic[i]==hidden[i] for i in ids) for key,ids in dims.items()}
        for arm,scored in data.items():
            for key,ans in scored.items():
                aggregate[arm][key]+=ans
        details[seed]=data
    put(args.result,{"reference":file_hash(root/"registration.json"),"plan":file_hash(args.protocol),
                     "same_evaluation":144,"extra_real_forwards":3*len(ARMS)*48,"totals":aggregate,
                     "histories":details,"exploratory":True})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("capture","score"))
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--seed",type=int)
    p.add_argument("--model",type=Path)
    p.add_argument("--result",type=Path)
    args=p.parse_args()
    (capture if args.phase=="capture" else score)(args)
