"""Compare preserving an occupied fast adapter against clearing it during a slow fit."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from pathlib import Path

from safetensors.torch import load
import torch

from model_process import Experience, ModelProcess, ProcessStore
from mpbench.h1_workload import Task
from scripts.model_process_cycle_backend import CycleBackend
from scripts.model_process_cycle_workload import LABELS, file_hash, put, seal_reads
from scripts.run_model_process_cycle_study import DROP, loss, seals


class PromotionBackend(CycleBackend):
    def consolidate(self, examples, steps):
        assert all(not torch.count_nonzero(layer.slow.B).item() for layer in self.layers.values())
        with torch.no_grad():
            for layer in self.layers.values():
                layer.slow.load_state_dict(layer.fast.state_dict())
                layer.fast.B.zero_()
        self.slow_optimizer.load_state_dict(self.fast_optimizer.state_dict())
        return super().consolidate(examples,steps)


def read(path):
    return loads(Path(path).read_bytes())


def inspect(study, output, seed):
    source=study/"runs"/str(seed)/"process"
    init=read(source/"initial.json")["head"]
    prior=init
    store=ProcessStore(source/"state")
    trials=[]
    for path in sorted(source.glob("cycle-*.json")):
        row=read(path)
        u=row["update"]
        if u["decision"]["action"]=="consolidate":
            blob=store.snapshot(prior)["adapters.safetensors"]
            assert u["before"]["adapters.safetensors"]==sha256(blob).hexdigest()
            parts=load(blob)
            has_fast=any(torch.count_nonzero(x).item() for k,x in parts.items() if k.endswith(".fast.B"))
            has_slow=any(torch.count_nonzero(x).item() for k,x in parts.items() if k.endswith(".slow.B"))
            before,after=[g["losses"] for g in u["gate"]]
            trials.append({"cycle":row["cycle"],"head":prior,"fast_occupied":has_fast,"slow_occupied":has_slow,
                           "accepted":u["result"]["accepted"],"delta":{k:after[k]-v for k,v in before.items()}})
        prior=row["head"]
    eligible=[trial["cycle"] for trial in trials if trial["fast_occupied"] and not trial["slow_occupied"]]
    assert len(eligible)>=4
    output.mkdir(exist_ok=False)
    put(output/"protocol.json",{"registration":file_hash(study/"registration.json"),"seed":seed,
        "window":[eligible[0],eligible[len(eligible)//3],eligible[len(eligible)*2//3],eligible[-1]],
        "cases":trials,"scope":"development same-state slow-write mechanism",
        "selection":"four equally spaced chronological cases with occupied fast and empty slow",
        "source":file_hash(Path(__file__)),
        "arms":["clear-and-fit","preserve-and-fit"],"train_backward_per_arm":1,"human":0})
    print("Registered slow-write comparisons",len(trials),len(eligible),flush=True)


def collect(study, output, model):
    method=read(output/"protocol.json")
    assert method["registration"]==file_hash(study/"registration.json") and method["source"]==file_hash(Path(__file__))
    seed=method["seed"]
    home=study/"cohorts"/str(seed)
    private=seal_reads(home/f"{r}.json" for r in ("audit-private","evaluator"))
    public=[Task(**p) for p in read(home/"audit-public.json")["audit"]]
    source=study/"runs"/str(seed)/"process"
    due=read(source/"ledger.json")["submissions"]
    checkpoint=ProcessStore(source/"state")
    matched=ProcessStore(output/"state")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for cycle in method["window"]:
        prereg=next(row for row in method["cases"] if row["cycle"]==cycle)
        factual=read(source/f"cycle-{cycle:03d}.json")["update"]
        state=checkpoint.snapshot(prereg["head"])
        for arm in method["arms"]:
            Model=PromotionBackend if arm=="preserve-and-fit" else CycleBackend
            backend=Model(model,seed,False)
            backend.restore(state)
            process=ModelProcess.spawn(matched,backend,f"mp-{cycle}-{arm}")
            assert seals(backend)==factual["before"]
            step=factual["source"]
            item=due[step]
            process.observe(Experience(f"receipt-{step}",process.process_id,process.commit,
                item["observation"],(item["action"],),"verified delayed same-state receipt",1.,
                "sealed-cycle",f"release={item['release_clock']}",True,item["receipt"]["verified_target"]))
            prompts=[due[i]["observation"] for i in factual["gates"].values()]
            panels=[backend.prompt(item.prompt()) for item in public]
            expected=[due[i]["receipt"]["verified_target"] for i in factual["gates"].values()]
            book=[]
            def validate(model_state):
                values=model_state.probabilities(prompts)
                score={key:loss(r,label) for key,r,label in zip(factual["gates"],values,expected,strict=True)}
                held=[]
                for offset in range(0,len(panels),4):
                    held.extend(model_state.probabilities(panels[offset:offset+4]))
                book.append({"losses":score,"held":held,"gates":values})
                return {key:-value for key,value in score.items()}
            result=process.consolidate(validate,steps=1,replay_limit=1,max_drop=DROP)
            if arm=="clear-and-fit":
                assert result["accepted"]==factual["result"]["accepted"]
                assert all(r["losses"]==prior["losses"] and r["gates"]==prior["probabilities"]
                           for r,prior in zip(book,factual["gate"],strict=True))
            after=seals(backend)
            if not result["accepted"]:
                assert after==factual["before"]
            process.hibernate()
            put(output/f"{cycle}-{arm}.json",{"cycle":cycle,"arm":arm,"before":factual["before"],"state":after,
                  "observed":book,"guard":private,"write":result,"head":process.commit,"backward":1})
            print("Matched slow candidate",cycle,arm,result["accepted"],flush=True)


def score(study,output):
    method=read(output/"protocol.json")
    seed=method["seed"]
    cohort,=[c for c in read(study/"registration.json")["cohorts"] if c["seed"]==seed]
    private=study/"cohorts"/str(seed)/"audit-private.json"
    assert file_hash(private)==cohort["objects"]["audit-private"]
    found={str(c):{a:read(output/f"{c}-{a}.json") for a in method["arms"]} for c in method["window"]}
    labels=[row["label"] for row in read(private)["audit"]]
    all_counts={mode:Counter() for mode in method["arms"]}
    rows={}
    for cycle,arms in found.items():
        assert arms[method["arms"][0]]["before"]==arms[method["arms"][1]]["before"]
        rows[cycle]={}
        for arm,r in arms.items():
            assert r["backward"]==1
            g=r["observed"]
            first,last=[sum(y==LABELS[max(range(len(LABELS)),key=p.__getitem__)]
                            for y,p in zip(labels,d["held"],strict=True)) for d in g]
            before,after=[sum(loss(p,y) for p,y in zip(d["held"],labels,strict=True))/len(labels) for d in g]
            all_counts[arm].update(accept=int(r["write"]["accepted"]),actual_first=first,actual_candidate=last)
            rows[cycle][arm]={"accept":r["write"]["accepted"],"held_correct":[first,last],
                             "held_nll":[before,after],
                             "gate":{k:g[1]["losses"][k]-v for k,v in g[0]["losses"].items()}}
    put(output/"summary.json",{"input":file_hash(output/"protocol.json"),"cases":rows,"totals":all_counts})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("inspect","collect","score"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",type=Path)
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.phase=="inspect":
        inspect(a.study,a.output,a.seed)
    elif a.phase=="collect":
        collect(a.study,a.output,a.model)
    else:
        score(a.study,a.output)
