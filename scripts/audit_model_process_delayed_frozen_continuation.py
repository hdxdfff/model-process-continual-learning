"""Replay the first update and audit its effect when later parameters stay fixed."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from scripts.model_process_cycle_workload import TASKS,file_hash,put,seal_reads
from scripts.model_process_delayed_utility import ANCHORS,ARMS,HORIZONS,legal_receipt
from scripts.verify_model_process_cycle_study import chosen,read,validate_dataset


def capture(args):
    import torch

    from model_process import ProcessStore,TrainingExample
    from scripts.model_process_cycle_backend import CycleBackend
    from scripts.run_model_process_cycle_study import seals

    root,qualification,path=args.reference,args.qualification,args.output
    plan=read(args.protocol)
    assert plan["code"]==file_hash(Path(__file__)) and plan["anchors"]==list(ANCHORS)
    scope=read(qualification/"method.json")
    seed=args.seed
    entry,=[row for row in read(root/"registration.json")["cohorts"] if row["seed"]==seed]
    guard=seal_reads(root/"cohorts"/str(seed)/f"{name}.json" for name in ("evaluator","audit-private"))
    donor=root/"runs"/str(seed)/"online-lora"
    ledger=read(donor/"ledger.json")["submissions"]
    primary=read(qualification/f"fork-novel-{seed}.json")
    assert primary["method"]==file_hash(qualification/"method.json")
    assert [r["anchor"] for r in primary["cases"]]==scope["anchors"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    start=monotonic()
    backend=CycleBackend(args.model,seed,True)
    store=ProcessStore(donor/"state")
    traces=[]
    for case in primary["cases"]:
        anchor=case["anchor"]
        initial=store.snapshot(case["original_parent"])
        backend.restore(initial)
        assert seals(backend)==case["snapshot"]
        source=case["trajectories"]["submit"][0]
        receipt=legal_receipt(ledger,source["source"],anchor)
        example=TrainingExample(receipt["observation"],receipt["receipt"]["verified_target"])
        fitted=backend.update_fast([example],1)
        applied=backend.snapshot()
        assert fitted==source["metrics"] and seals(backend)==source["candidate"]==source["current"]
        output={}
        for arm,private in (("submit",applied),("retain",initial)):
            backend.restore(private)
            beginning=seals(backend)
            anchor_mark=case["trajectories"][arm][0]["current"]
            assert beginning==anchor_mark
            forecasts=[]
            tokens=0
            for cycle in range(anchor+1,anchor+HORIZONS[-1]+1):
                subset=ledger[(cycle-1)*TASKS:cycle*TASKS]
                values=[backend.infer(row["observation"]) for row in subset]
                tokens+=sum(len(backend.tokenize(row["observation"])) for row in subset)
                if cycle==anchor+1:
                    assert values==case["trajectories"][arm][1]["predictions"]
                forecasts.append(values)
            assert seals(backend)==beginning
            output[arm]={"fixed_snapshot":beginning,"predictions":forecasts,"forward_tokens":tokens}
        assert output["submit"]["forward_tokens"]==output["retain"]["forward_tokens"]
        traces.append({"anchor":anchor,"candidate":source["candidate"],"branches":output})
        print("Frozen continuation sealed",seed,anchor,flush=True)
    put(path/f"frozen-{seed}.json",{"plan":file_hash(args.protocol),"seed":seed,
         "primary":file_hash(qualification/f"fork-novel-{seed}.json"),"guard":guard,"cases":traces,
         "shared_backwards":len(traces),"forward_sequences":len(traces)*2*TASKS*HORIZONS[-1],
         "seconds":monotonic()-start,"peak_cuda_bytes":torch.cuda.max_memory_allocated()})


def sign(value):
    return (value>0)-(value<0)


def score(args):
    root,qualification,path=args.reference,args.qualification,args.output
    plan=read(args.protocol)
    frozen=read(root/"registration.json")["cohorts"]
    scored=read(args.primary)
    assert plan["code"]==file_hash(Path(__file__)) and plan["anchors"]==list(ANCHORS)
    assert scored["method"]==file_hash(qualification/"method.json")
    assert len(frozen)==3 and all((path/f"frozen-{r['seed']}.json").is_file() for r in frozen)
    values={}
    for entry,publication in zip(frozen,scored["histories"],strict=True):
        seed=entry["seed"]
        assert seed==publication["seed"]
        _,due,_,_=validate_dataset(root/"cohorts"/str(seed),entry)
        tape=read(path/f"frozen-{seed}.json")
        source=qualification/f"fork-novel-{seed}.json"
        assert tape["primary"]==file_hash(source) and tape["plan"]==file_hash(args.protocol)
        assert tape["guard"]==["audit-private.json","evaluator.json"]
        assert tape["shared_backwards"]==len(ANCHORS) and tape["forward_sequences"]==2*len(ANCHORS)*TASKS*12
        items=[]
        for fork,primary,raw in zip(tape["cases"],publication["rows"],read(source)["cases"],strict=True):
            anchor=primary["anchor"]
            assert fork["anchor"]==raw["anchor"]==anchor
            counts={}
            for arm in ARMS:
                predicted=fork["branches"][arm]
                assert predicted["fixed_snapshot"]==raw["trajectories"][arm][0]["current"]
                assert predicted["predictions"][0]==raw["trajectories"][arm][1]["predictions"]
                values2=[chosen(p)==due[(anchor+i)*TASKS+j]["label"]
                         for i,day in enumerate(predicted["predictions"])
                         for j,p in enumerate(day)]
                assert len(values2)==12*TASKS
                counts[arm]={str(h):sum(values2[:h*TASKS]) for h in HORIZONS}
            measured={str(h):counts["submit"][str(h)]-counts["retain"][str(h)] for h in HORIZONS}
            assert measured["1"]==primary["effects"]["1"]
            items.append({"anchor":anchor,"continued_learning":primary["effects"],"frozen":measured,
                          "frozen_correct":counts})
        values[str(seed)]=items
    cells=[row for history in values.values() for row in history]
    assert len(cells)==18
    changes=[(sign(r["continued_learning"]["12"]),sign(r["frozen"]["12"])) for r in cells]
    put(args.result,{"plan":file_hash(args.protocol),"primary":file_hash(args.primary),
                     "matched_pairs":len(cells),"frozen_future_answers":len(cells)*2*12*TASKS,
                     "treatment_sign_disagreement":sum(a!=b for a,b in changes if a and b),
                     "equal_treatment_sign":sum(a==b for a,b in changes if a and b),
                     "ties":sum(not a or not b for a,b in changes),
                     "by_horizon":{kind:{str(h):sum(r[kind][str(h)] for r in cells) for h in HORIZONS}
                                   for kind in ("continued_learning","frozen")},
                     "history":values})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("capture","score"))
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--qualification",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--primary",type=Path)
    p.add_argument("--result",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--seed",type=int)
    args=p.parse_args()
    (capture if args.phase=="capture" else score)(args)
