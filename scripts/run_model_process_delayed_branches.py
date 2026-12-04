"""Replay an actual submitted and rolled-back update through matched future learning."""

from argparse import ArgumentParser
from os import getpid
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from model_process import Experience, ModelProcess, ProcessStore
from mpbench.h1_workload import Task
from scripts.model_process_cycle_workload import TASKS, file_hash, put, seal_reads
from scripts.model_process_delayed_utility import (
    ANCHORS, ARMS, FEATURES, HORIZONS, PANEL_CLOCKS, VERSION, actions, features, interval,
    legal_receipt, witness_code,
)
from scripts.verify_model_process_cycle_study import chosen, read


FROZEN_FILES = (
    "scripts/model_process_delayed_utility.py", "scripts/run_model_process_delayed_branches.py",
    "scripts/model_process_cycle_backend.py", "scripts/calibrate_model_process_gate.py",
    "scripts/model_process_cycle_workload.py", "src/model_process/runtime.py",
    "src/model_process/store.py", "src/model_process/neural.py", "src/model_process/records.py",
    "src/mpbench/h1_workload.py",
)


def register(args):
    output = args.output
    sources = (("cycle",args.cycle,"online-lora"),("quota",args.quota,"dense")) if args.kind!="qualification" else (
        ("novel",args.novel,"online-lora"),)
    histories = []
    for tag,source,arm in sources:
        assert source is not None
        for entry in read(source/"registration.json")["cohorts"]:
            histories.append({"tag":tag,"seed":entry["seed"],"entry":entry,
                              "arm":arm,"source":file_hash(source/"registration.json")})
    if args.kind == "pilot":
        histories = histories[:1]
    anchors = ANCHORS[:1] if args.kind=="pilot" else ANCHORS
    output.mkdir()
    (output/"scratch").mkdir()
    specification = {"version":VERSION,"kind":args.kind,"histories":histories,"anchors":anchors,
                     "horizons":HORIZONS,"panel_clocks":PANEL_CLOCKS,"features":FEATURES,
                     "frozen":witness_code(FROZEN_FILES),"calibration":file_hash(args.calibration),
                     "recipe":file_hash(args.recipe) if args.recipe else None}
    put(output/"method.json",specification)


def exercise(args):
    import torch

    from scripts.model_process_cycle_backend import CycleBackend
    from scripts.run_model_process_cycle_study import seals

    output, source = args.output,args.source
    specification = read(output/"method.json")
    assert specification["frozen"]==witness_code(FROZEN_FILES)
    row, = [item for item in specification["histories"] if item["seed"] == args.seed]
    assert row["source"] == file_hash(source/"registration.json")
    assert row["entry"] in read(source/"registration.json")["cohorts"]
    assert specification["calibration"] == file_hash(args.calibration)
    recipe = read(args.recipe) if args.recipe else None
    assert (file_hash(args.recipe) if args.recipe else None) == specification["recipe"]
    frozen = read(args.calibration)["coefficients"]
    args.seed = row["seed"]
    label_prefix = f"{row['tag']}-{args.seed}"
    folder = source/"runs"/str(args.seed)/row["arm"]
    cohort = source/"cohorts"/str(args.seed)
    guard = seal_reads(cohort/f"{stem}.json" for stem in ("audit-private","evaluator"))
    assert file_hash(cohort/"audit-public.json")==row["entry"]["objects"]["audit-public"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    backend = CycleBackend(args.model,args.seed,True)
    donor = ProcessStore(folder/"state")
    probes = [backend.prompt(Task(**item).prompt()) for item in read(cohort/"audit-public.json")["audit"]]
    ledger = read(folder/"ledger.json")["submissions"]
    original = {i:read(folder/f"cycle-{i:03d}.json") for i in range(1,101)}

    def panel():
        return [p for k in range(0,len(probes),4) for p in backend.probabilities(probes[k:k+4])]

    def trial(process, cycle, anchor, arm):
        factual = original[cycle]
        update = factual["update"]
        before = seals(backend)
        ids = [r["step"] for r in factual["predictions"]]
        prompts = [ledger[k]["observation"] for k in ids]
        probabilities = [process.infer(prompt) for prompt in prompts]
        released = legal_receipt(ledger,update["source"],cycle)
        ranked = probabilities[ids.index(released["step"])]
        answer = chosen(ranked)
        target=released["receipt"]["verified_target"]
        exp = Experience(f"cycle-{cycle}",process.process_id,process.commit,released["observation"],
                         (answer,),"verified delayed task result",1.,"sealed receipt",
                         released["task_id"],True,target)
        process.observe(exp)
        gate_order = list(update["gates"].values()) if cycle==anchor else []
        witnesses = [legal_receipt(ledger,j,cycle) for j in gate_order]
        readings = []
        candidate = {}
        accepted = arm=="submit" or cycle!=anchor

        def evaluate(model):
            if witnesses:
                readings.append(model.probabilities([x["observation"] for x in witnesses]))
            if not candidate:
                candidate["before"] = True
                return {"fixed-experiment":0.}
            candidate["snapshot"] = seals(model)
            return {"fixed-experiment":0. if accepted else -1.}

        result = process.learn(exp.episode_id,evaluate,steps=1,max_drop=0.)
        current = seals(backend)
        assert result["accepted"] == accepted
        assert current == (candidate["snapshot"] if accepted else before)
        assert bool(process.store.experience(process.process_id,exp.episode_id)[1])==accepted
        if arm=="submit":
            assert probabilities==[p["probability"] for p in factual["predictions"]]
            assert result["metrics"]==update["result"]["metrics"] and current==update["after"]
            if cycle==anchor:
                assert readings==[g["probabilities"] for g in update["gate"]]
        readout = panel() if cycle != anchor and cycle-anchor in PANEL_CLOCKS else None
        physical = {"backward_sequences":1,"backward_padded":320,
                    "forward_sequences":len(ids)+2+2*len(witnesses)+(len(probes) if readout else 0),
                    "forward_tokens":sum(len(backend.tokenize(p)) for p in prompts)+2*result["metrics"]["tokens"]+
                    2*sum(len(backend.tokenize(x["observation"])) for x in witnesses)+
                    (sum(len(backend.tokenize(p)) for p in probes) if readout else 0)}
        physical["forward_padded"]=320*physical["forward_sequences"]
        return {"cycle":cycle,"predictions":probabilities,"source":update["source"],
                "before":before,"candidate":candidate["snapshot"],"current":current,
                "metrics":result["metrics"],"accepted":accepted,"head":process.commit,
                "probes":readout,"gate":readings,"work":physical}

    cases = []
    for anchor in specification["anchors"]:
        prior = original[anchor-1]
        initial = donor.snapshot(prior["head"])
        backend.restore(initial)
        common = seals(backend)
        assert common == original[anchor]["update"]["before"]
        with TemporaryDirectory(prefix=f"branch-{anchor:03d}-",dir=output/"scratch") as temp:
            store = ProcessStore(Path(temp)/"state")
            parent = ModelProcess.spawn(store,backend,process_id=f"parent-{anchor}",goals={"anchor":anchor})
            names = {arm:parent.fork(arm) for arm in ARMS}
            assert len(set(names.values())) == len(ARMS)
            child = {}
            marker = output/f"decision-{label_prefix}-{anchor:03d}.json"
            for arm in ARMS:
                process = ModelProcess.resume(store,names[arm],backend)
                assert seals(backend) == common
                first = trial(process,anchor,anchor,arm)
                if arm=="submit":
                    previous_end=(anchor-1)*TASKS
                    previous=[legal_receipt(ledger,k,anchor)["receipt"]["correct"] for k in range(previous_end-20,previous_end)]
                    factual=original[anchor]["update"]
                    labels=[legal_receipt(ledger,i,anchor)["receipt"]["verified_target"] for i in factual["gates"].values()]
                    target=legal_receipt(ledger,factual["source"],anchor)["receipt"]["verified_target"]
                    signal=features(first["gate"],first["metrics"],labels,target,previous,anchor,frozen)
                    seal={"anchor":anchor,"seed":args.seed,"candidate":first["candidate"],"features":signal}
                    if recipe is not None:
                        seal["actions"]=actions(signal,recipe)
                    put(marker,seal)
                else:
                    compared=child["submit"][0]
                    assert first["candidate"]==compared["candidate"] and first["gate"]==compared["gate"]
                    assert first["metrics"]==compared["metrics"] and first["predictions"]==compared["predictions"]
                first["probes"]=panel()
                panel_count=len(probes)
                first["work"]["forward_sequences"]+=panel_count
                first["work"]["forward_padded"]+=320*panel_count
                first["work"]["forward_tokens"]+=sum(len(backend.tokenize(p)) for p in probes)
                result=[first]
                for cycle in list(interval(anchor))[1:]:
                    result.append(trial(process,cycle,anchor,arm))
                assert process.state["accepted_updates"]==HORIZONS[-1]+int(arm=="submit")
                child[arm]=result
                assert store.process(parent.process_id)==parent.ref
                assert store.snapshot(parent.commit)==initial
            assert all(a["work"]==b["work"] for a,b in zip(child["submit"],child["retain"],strict=True))
        cases.append({"anchor":anchor,"original_parent":prior["head"],"snapshot":common,
                      "decision":file_hash(marker),"trajectories":child,"isolated_parent":True})
        print(label_prefix,anchor,"both real continuations sealed",flush=True)
    counters={k:sum(step["work"][k] for case in cases for arm in ARMS for step in case["trajectories"][arm])
              for k in cases[0]["trajectories"]["submit"][0]["work"]}
    put(output/f"fork-{label_prefix}.json",
        {"method":file_hash(output/"method.json"),"source":row["source"],"seed":args.seed,"pid":getpid(),
         "guard":guard,"cases":cases,"cost":counters,"seconds":monotonic()-start,
         "peak_cuda_bytes":torch.cuda.max_memory_allocated()})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","run"))
    p.add_argument("--kind",choices=("pilot","development","qualification"))
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--cycle",type=Path)
    p.add_argument("--quota",type=Path)
    p.add_argument("--novel",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--model",type=Path)
    p.add_argument("--calibration",required=True,type=Path)
    p.add_argument("--recipe",type=Path)
    arg=p.parse_args()
    register(arg) if arg.phase=="register" else exercise(arg)


if __name__=="__main__":
    main()
