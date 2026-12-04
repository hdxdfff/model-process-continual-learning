"""Swap exact subsets of private LoRA tensors without changing the base or queries."""

from argparse import ArgumentParser
from hashlib import sha256
from json import loads
from pathlib import Path
from struct import unpack
from subprocess import check_output
from time import monotonic

from scripts.audit_model_process_semantic_transfer import (
    TARGET, bootstrap, forecast, inputs, near_answer, render, snapshots,
)
from scripts.model_process_cycle_workload import file_hash, put, seal_reads
from scripts.verify_model_process_cycle_study import read, semantics


MASKS = {"query":".q_proj.","value":".v_proj."}
MODES = ("near","far_verbal")
METHOD = "query-value-private-swap-v1"


def tensor_offsets(blob):
    size, = unpack("<Q",blob[:8])
    start = 8+size
    assert 0<size<1_000_000 and start<len(blob)
    header = loads(blob[8:start])
    tensors = {}
    for name, descriptor in header.items():
        if name=="__metadata__":
            continue
        lo,hi = descriptor["data_offsets"]
        assert 0<=lo<hi<=len(blob)-start
        tensors[name]=(descriptor["dtype"],descriptor["shape"],lo,hi)
    edges = sorted((lo,hi) for _,_,lo,hi in tensors.values())
    assert edges[0][0]==0 and edges[-1][1]==len(blob)-start
    assert all(left[1]==right[0] for left,right in zip(edges,edges[1:]))
    return start,tensors


def mix(initial, learned, mask):
    src, earlier = tensor_offsets(initial)
    dst, later = tensor_offsets(learned)
    assert earlier.keys()==later.keys() and len(earlier)==48
    assert all(sum(part in key for part in MASKS.values())==1 for key in earlier)
    output = bytearray(initial)
    changed = []
    copied = []
    for key,(dtype,shape,lo,hi) in earlier.items():
        other,dimensions,left,right = later[key]
        assert (dtype,shape,hi-lo)==(other,dimensions,right-left)
        if mask in key:
            copied.append(key)
            before = initial[src+lo:src+hi]
            after = learned[dst+left:dst+right]
            output[src+lo:src+hi] = after
            if before!=after:
                changed.append(key)
    assert len(copied)==24 and len(changed)>0
    return bytes(output), {"eligible":len(copied),"changed":len(changed)}


def register(root):
    path = Path(__file__).relative_to(Path.cwd())
    assert not check_output(["git","status","--porcelain","--",str(path)],text=True).strip()
    _, r = inputs(root)
    put(root/"ablation-method.json", {
        "design":METHOD,"code":file_hash(path),"bridge":file_hash(root/"registration.json"),"modes":MODES,
        "masks":MASKS,"histories":len(r["cohorts"]),"analysis_before_bridge_reveal":not (root/"score.json").exists(),
        "weight_bytes":"initial optimizer and RNG, each selected module exactly from learned adapter snapshot",
    })


def method(root):
    plan = read(root/"ablation-method.json")
    assert plan["code"]==file_hash(Path(__file__)) and plan["design"]==METHOD
    assert plan["bridge"]==file_hash(root/"registration.json")
    assert tuple(plan["modes"])==MODES and plan["masks"]==MASKS
    return plan


def capture(root, donor, model):
    import torch
    from scripts.run_targeted_table_development import backend

    start=monotonic()
    plan=method(root)
    _, registration=inputs(root)
    assert model.resolve().name==TARGET
    assert not (root/"module-ablation.json").exists()
    guarded=seal_reads(root/"cohorts"/str(row["seed"])/"truth.json" for row in registration["cohorts"])
    torch.manual_seed(96401)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    net=backend(model)
    models=read(root/"donor-manifest.json")["streams"]
    outcomes={}
    for entry in registration["cohorts"]:
        seed=str(entry["seed"])
        public=root/"cohorts"/seed/"public.json"
        assert file_hash(public)==entry["public"]
        data=read(public)
        source=snapshots(net,donor/"snapshots"/entry["donor"],models[entry["donor"]])
        reports={}
        for name,mask in MASKS.items():
            frames=source["initial"].copy()
            adapters, proof=mix(frames["adapters.safetensors"],source["learned"]["adapters.safetensors"],mask)
            frames["adapters.safetensors"]=adapters
            net.restore(frames)
            assert net.snapshot()==frames
            cells={}
            for mode in MODES:
                tasks=data["near" if mode=="near" else "far"]
                cells[mode]=forecast(net,render(tasks,mode),320)
            assert net.snapshot()==frames
            reports[name]={"adapter":sha256(adapters).hexdigest(),"proof":proof,"forecasts":cells}
        outcomes[seed]=reports
        print("private swap sealed in memory",seed,flush=True)
    put(root/"module-ablation.json",{"source":file_hash(root/"ablation-method.json"),
        "guarded":guarded,"outcomes":outcomes,"gpu_bytes":torch.cuda.max_memory_allocated(),
        "seconds":round(monotonic()-start,6),"paired_baseline":file_hash(root/"paired.json")})


def verify(root, donor_path, output):
    plan = method(root)
    _, registry=inputs(root)
    donors=read(root/"donor-manifest.json")["streams"]
    ablation=read(root/"module-ablation.json")
    assert ablation["source"]==file_hash(root/"ablation-method.json")
    assert ablation["paired_baseline"]==file_hash(root/"paired.json")
    assert ablation["guarded"]==["truth.json"]*12
    pairs=read(root/"paired.json")["results"]
    assert len(pairs)==len(ablation["outcomes"])==12
    table={}
    for row in registry["cohorts"]:
        seed=str(row["seed"])
        home=root/"cohorts"/seed
        assert file_hash(home/"public.json")==row["public"] and file_hash(home/"truth.json")==row["truth"]
        data, hidden=(read(home/f"{name}.json") for name in ("public","truth"))
        letters={}
        for case, item in zip(data["far"],hidden["far"],strict=True):
            actual, shape, _=semantics(case)
            assert item["residue"]==actual and item["geometry"]==shape
            letters[case["task_id"]]=(actual,"far_"+case["domain"])
        for case,item in zip(data["near"],hidden["near"],strict=True):
            actual=near_answer(case["rows"],case["family"],case["largest"])
            assert item["digit"]==actual
            letters[case["id"]]=(actual,"near_table")
        weights={}
        family=donors[row["donor"]]["arms"]
        for name in ("initial","learned"):
            file=donor_path/row["donor"]/name/"adapters.safetensors"
            assert file_hash(file)==family[name]["objects"]["adapters.safetensors"]
            weights[name]=file.read_bytes()
        methods={name:pairs[seed][name] for name in ("initial","learned")}
        for name,mask in MASKS.items():
            data=ablation["outcomes"][seed][name]
            computed,proof=mix(weights["initial"],weights["learned"],mask)
            assert sha256(computed).hexdigest()==data["adapter"] and proof==data["proof"]
            methods[name]=data["forecasts"]
        hist={}
        for arm, forecasts in methods.items():
            fine={}
            for mode in MODES:
                locked=pairs[seed]["initial"][mode]
                with_mask=forecasts[mode]
                assert len(locked)==len(with_mask)
                for a,b in zip(locked,with_mask,strict=True):
                    assert all(a[key]==b[key] for key in ("id","prompt","tokens"))
                    truth,kind=letters[b["id"]]
                    probs=b["p"]
                    assert len(probs)==4 and all(0<=k<=1 for k in probs) and abs(sum(probs)-1)<2.e-6
                    picked=max(range(4),key=probs.__getitem__)
                    descriptor=fine.setdefault(kind,{"n":0,"correct":0})
                    descriptor["n"]+=1
                    descriptor["correct"]+=picked==truth
            hist[arm]=fine
        table[seed]=hist
    totals={}
    for section in ("near_table","far_table","far_dsl"):
        sums={name:sum(x[name][section]["correct"] for x in table.values())
              for name in ("initial","query","value","learned")}
        count=sum(x["initial"][section]["n"] for x in table.values())
        interaction=[
          100*(x["learned"][section]["correct"]-x["query"][section]["correct"]-
               x["value"][section]["correct"]+x["initial"][section]["correct"])/x["initial"][section]["n"]
          for x in table.values()
        ]
        totals[section]={"correct":sums,"n":count,
            "interaction_pp":round(sum(interaction)/len(interaction),6),
            "interval_pp":bootstrap(interaction)}
    put(output,{"registration":file_hash(root/"registration.json"),"before_reveal":plan["analysis_before_bridge_reveal"],
                "source":file_hash(root/"module-ablation.json"),"results":totals,"histories":table,"new_forwards":1536})
    for name,result in totals.items():
        print(name,result,flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","capture","score"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.phase=="register":
        register(a.study)
    elif a.phase=="capture":
        capture(a.study,a.source,a.model)
    else:
        verify(a.study,a.source,a.output)


if __name__=="__main__":
    main()
