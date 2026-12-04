"""Run and verify the established Qwen online reference on the sealed numeric study data."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile

from mpbench.h1_workload import LABELS
from scripts.model_process_cycle_workload import file_hash, put
from scripts.model_process_protocol_factor import BASE
from scripts.run_model_process_protocol_factor import HELD, RUNS, budget, inputs, source_hashes
from scripts.run_model_process_step_feedback import best
from scripts.verify_model_process_cycle_study import read
from scripts.verify_model_process_protocol_factor import dataset, verify_run


SHEETS = ("public", "evaluator", "audit-public", "audit-private")
SELF = Path("scripts/compare_model_process_numeric_qwen.py")


def register(source, output):
    base, old = (read(source/name) for name in ("method.json","registration.json"))
    assert old["method"]==file_hash(source/"method.json") and not base["engineering"]
    assert base["cycles"]==100 and file_hash(source/"excluded.json")==base["exclusion"]
    original = [entry for entry in old["cohorts"] if entry["regime"]=="original"]
    assert len(original)==3
    output.mkdir()
    copyfile(source/"excluded.json", output/"excluded.json")
    for entry in original:
        rel = Path("cohorts")/str(entry["seed"])
        (output/rel).mkdir(parents=True)
        for name in SHEETS:
            sheet = rel/f"{name}.json"
            assert file_hash(source/sheet)==entry["objects"][name]
            copyfile(source/sheet,output/sheet)
            if name in ("evaluator","audit-private"):
                (output/sheet).chmod(0o600)
    put(output/"method.json",{"base":BASE,"reference_model":"Qwen3.5-2B / matched-source online direct-readout LoRA",
        "reference_implementation":file_hash(SELF),"history_registration":file_hash(source/"registration.json"),
        "files":source_hashes(),"arms":RUNS,"in_scope":"flat","cycles":100,"changes":20,"boundaries":[50,100],
        "histories":len(original),"held":HELD,"budget":budget(100),"exclusion":base["exclusion"],
        "matching":"same original task identifiers, same first verified episode each cycle; different architecture and compute"})
    put(output/"registration.json",{"method":file_hash(output/"method.json"),"cohorts":original})
    print("QWEN REGISTERED",file_hash(output/"registration.json"),[row["seed"] for row in original],flush=True)


def scores(stream, forecasts, labels, audit=False):
    summary=defaultdict(Counter)
    for row,answer,target in zip(stream,forecasts,labels,strict=True):
        bins=[target["lane"],"all"]
        bins.append(target["lane"]+"/"+row["task"]["domain"] if audit else row["task"]["domain"])
        for category in bins:
            summary[category]["n"]+=1
            summary[category]["digit"]+=int(best(answer["semantic"])==target["digit"])
            summary[category]["code"]+=int(LABELS[best(answer["code"])]==target["label"])
    return summary


def verify(root):
    method, registration=inputs(root)
    assert method["reference_implementation"]==file_hash(SELF)
    assert method["exclusion"]==file_hash(root/"excluded.json")
    seen=set(read(root/"excluded.json"))
    results=[]
    for entry in registration["cohorts"]:
        seed=entry["seed"]
        stream,released,audit,held=dataset(root/"cohorts"/str(seed),entry,method,seen)
        guesses,test,cost,checkpoint=verify_run(root/"runs"/str(seed)/"flat",method,entry,stream,released,audit,False)
        outcomes={"stream":scores(stream,guesses,released),
                  "held":scores(audit,test,held,audit=True)}
        results.append({"seed":seed,"counts":outcomes,"measured":cost,"runtime":checkpoint})
        print("QWEN VERIFIED",seed,outcomes["stream"]["all"],outcomes["held"]["transfer"],flush=True)
    put(root/"verification.json",{"verified":True,"registration":file_hash(root/"registration.json"),
        "paired_to":method["history_registration"],"histories":results})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","verify"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--source",type=Path)
    args=parser.parse_args()
    if args.mode=="register":
        register(args.source,args.output)
    else:
        verify(args.output)
