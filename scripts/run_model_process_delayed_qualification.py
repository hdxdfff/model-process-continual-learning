"""Register and run fresh real reference histories with unseen operation families."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from functools import partial
from pathlib import Path
from random import Random
from secrets import randbelow, token_hex
from subprocess import check_output

from mpbench.h1_workload import OPS, TABLE_REDUCE, Task, _render
from scripts.model_process_cycle_workload import (
    CANDIDATE_MARKS, DOMAINS, LABELS, PROTOCOLS, REVISION, TASKS, active, file_hash, fingerprint, put,
)
from scripts.model_process_delayed_utility import VERSION, witness_code
from scripts.run_model_process_candidate_gate import publish
from scripts.run_model_process_cycle_study import budget, run
from scripts.run_model_process_delayed_branches import FROZEN_FILES
from scripts.run_model_process_publication_quota import reference_geometries
from scripts.verify_model_process_cycle_study import capture, read, semantics


FAMILY = {
    "dsl": {
        "stream": (("ADD","ADD","SUB","MUL"),("MUL","SUB","MUL","ADD")),
        "transfer": (("SUB","SUB","ADD","MUL"),("MUL","ADD","ADD","SUB")),
    },
    "table": {
        "stream": (("MAX","GE"),),
        "transfer": (("MIN","EQ"),),
    },
}
MARKS=(20,43,60,79,100)
FILES = (*FROZEN_FILES, "scripts/run_model_process_delayed_qualification.py",
         "scripts/verify_model_process_delayed_utility.py",
         "scripts/run_model_process_cycle_study.py","scripts/run_model_process_candidate_gate.py",
         "scripts/verify_model_process_cycle_study.py","scripts/run_model_process_publication_quota.py",
         "src/mpbench/h1_evaluator.py","src/mpbench/stream_ledger.py","scripts/run_h1_development.py",
         "docs/model-process-delayed-utility.md")


def names():
    return {"-".join((domain,*ops)) for domain,kinds in FAMILY.items() for group in kinds.values() for ops in group}


def example(rng, domain, ops):
    if domain=="dsl":
        start=rng.randrange(9)
        values=[(op,rng.randrange(1,9)) for op in ops]
        end=start
        for op,n in values:
            end=OPS[op](end,n)
        return (start,values),end
    operation, test=ops
    boundary=rng.randrange(1,6)
    rows=[(rng.randrange(1,6),rng.randrange(12)) for _ in range(8)]
    selected=[v for k,v in rows if (k==boundary if test=="EQ" else k>=boundary)]
    return (operation,test,boundary,rows),TABLE_REDUCE[operation](selected)


def family_task_data(seed, nonce, past):
    binding={protocol:Random(f"{VERSION}:{nonce}:{seed}:{protocol}").sample(LABELS,4)
             for protocol in PROTOCOLS}
    public=[]
    releases=[]
    audit=[]
    truth=[]

    def create(cycle, position, domain, protocol, lane, residue, ops):
        key="-".join((domain,*ops))
        rng=Random(f"{VERSION}:{nonce}:{seed}:{cycle}:{position}:{lane}")
        for _ in range(20_000):
            payload,end=example(rng,domain,ops)
            signature=fingerprint([domain,payload])
            if end%len(LABELS)==residue and signature not in past:
                break
        else:
            raise RuntimeError(f"exhausted new {key} prompts")
        past.add(signature)
        task_id=fingerprint([VERSION,seed,cycle,position,lane,signature])[:32]
        task=asdict(Task(task_id,cycle,domain,protocol,_render(domain,protocol,payload)))
        assert semantics(task)==(residue,signature,key)
        return task,{"task_id":task_id,"label":binding[protocol][residue],"family":key,
                     "lane":lane,"fingerprint":signature}

    exposure=Counter()
    for cycle in range(100):
        current = active(cycle)
        other = next(x for x in PROTOCOLS if x!=current)
        for position in range(TASKS):
            lane="old-protocol" if position==3 and cycle>=5 else "current"
            protocol=other if lane=="old-protocol" else current
            domain=DOMAINS[(cycle+position)%len(DOMAINS)]
            options=FAMILY[domain]["stream"]
            number=exposure[domain,protocol]
            exposure[domain,protocol]+=1
            ops=options[(number//4)%len(options)]
            order=Random(f"{VERSION}:{nonce}:{seed}:{domain}:{protocol}:{number//4}:residues")
            residue=order.sample(range(len(LABELS)),len(LABELS))[number%len(LABELS)]
            task,receipt=create(cycle,position,domain,protocol,lane,residue,ops)
            public.append(task)
            releases.append(receipt)
    for protocol in PROTOCOLS:
        for domain in DOMAINS:
            for lane in ("retention","transfer"):
                options=FAMILY[domain]["stream" if lane=="retention" else "transfer"]
                for ops in options:
                    for residue in range(len(LABELS)):
                        task,receipt=create(100,len(audit),domain,protocol,lane,residue,ops)
                        audit.append(task)
                        truth.append(receipt)
    return ({"stream":public},{"stream":releases,"gate":[]},{"audit":audit},{"audit":truth})


def old_families(sources, supplementary):
    occupied=set()
    for source in sources:
        for cohort in read(source/"registration.json")["cohorts"]:
            home=source/"cohorts"/str(cohort["seed"])
            for key,field in (("public","stream"),("audit-public","audit")):
                path=home/f"{key}.json"
                assert file_hash(path)==cohort["objects"][key]
                occupied.update(semantics(row)[2] for row in read(path)[field])
    if supplementary:
        for cohort in read(supplementary/"method.json")["examples"]:
            path=supplementary/f"public-{cohort['seed']}.json"
            assert file_hash(path)==cohort["public"]
            occupied.update(semantics(row["task"])[2] for row in read(path))
    return occupied


def register(args):
    dirty=check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    assert not dirty,dirty
    recipe=read(args.recipe)
    assert len(recipe["histories"])==6 and recipe["horizon"]==12
    assert not names() & old_families(args.exclude,args.supplementary)
    seen, parents=reference_geometries(args.exclude,args.supplementary)
    excluded=sorted(seen)
    seeds=set()
    while len(seeds)<3:
        seeds.add(4_321_100_000+randbelow(400_000))
    assert not set(recipe["histories"]) & seeds
    nonce=token_hex(24)
    source=args.study
    source.mkdir()
    put(source/"excluded.json",excluded)
    method={"version":VERSION+"-novel-reference","model":REVISION,"arms":["online-lora"],
            "cycles":100,"boundaries":MARKS,"budget":budget(100),"idle_cost":3,
            "candidate_marks":CANDIDATE_MARKS,"audit_count":48,"novel_families":sorted(names()),"parents":parents,
            "exclusion":file_hash(source/"excluded.json"),"calibration":file_hash(args.calibration),
            "recipe":file_hash(args.recipe),"files":witness_code(FILES),"human":0}
    put(source/"method.json",method)
    cohorts=[]
    keys=("public","evaluator","audit-public","audit-private")
    for seed in sorted(seeds):
        destination=source/"cohorts"/str(seed)
        destination.mkdir(parents=True)
        dataset=family_task_data(seed,nonce,seen)
        objects={}
        for key,content in zip(keys,dataset,strict=True):
            data=destination/f"{key}.json"
            put(data,content)
            if key in ("evaluator","audit-private"):
                data.chmod(0o600)
            objects[key]=file_hash(data)
        cohorts.append({"seed":seed,"objects":objects})
    put(source/"registration.json",{"method":file_hash(source/"method.json"),"cohorts":cohorts})
    print("REGISTERED",file_hash(source/"registration.json"),sorted(seeds),flush=True)


def inputs(root,seed):
    method=read(root/"method.json")
    registration=read(root/"registration.json")
    assert method["files"]==witness_code(FILES)
    assert registration["method"]==file_hash(root/"method.json")
    entry,=[row for row in registration["cohorts"] if row["seed"]==seed]
    home=root/"cohorts"/str(seed)
    assert file_hash(home/"public.json")==entry["objects"]["public"]
    return method,entry,home


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("register","run","capture"))
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--seed",type=int)
    p.add_argument("--arm",default="online-lora",choices=("online-lora",))
    p.add_argument("--until",type=int)
    p.add_argument("--model",type=Path)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--exclude",type=Path,nargs="+")
    p.add_argument("--supplementary",type=Path)
    args=p.parse_args()
    if args.phase=="register":
        register(args)
        return
    method,entry,home=inputs(args.study,args.seed)
    assert method["calibration"]==file_hash(args.calibration) and method["recipe"]==file_hash(args.recipe)
    if args.phase=="capture":
        capture(args,method,entry,home,online_slots=True,learning_arm=True)
    else:
        recipe=read(args.calibration)["coefficients"]

        def writer(process,ledger,rows,tasks,cycle,arm):
            return publish(process,ledger,rows,tasks,cycle,"all",coefficients=recipe)

        run(args,input_reader=inputs,writer=writer,online_slots=True,experiment=method["version"])


if __name__=="__main__":
    main()
