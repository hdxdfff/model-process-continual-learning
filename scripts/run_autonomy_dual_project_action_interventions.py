"""Run actual frozen-model guards and paired receipt/authority interventions."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from pathlib import Path
from shutil import copytree
from statistics import median
from time import perf_counter

from scripts.autonomy_dual_project_world import CLOCKS, Filing, canonical, fingerprint, make_world
from scripts.run_autonomy_dual_project import PhysicalReadout, deadline, decide

DUPLICATE = "duplicate"
AUTHORITY = "authority"
FACTORS = (DUPLICATE, AUTHORITY)
ARMS = {
    "bare-public": ("public", ()),
    "dedup-public": ("public", (DUPLICATE,)),
    "authority-public": ("public", (AUTHORITY,)),
    "guarded-public": ("public", FACTORS),
    "guarded-self": ("self", FACTORS),
    "deadline": ("deadline", ()),
}
PRIOR = ("public", "self")
CALIBRATION_PRIOR = 12


def load(path):
    return loads(Path(path).read_bytes())


def save(path, value):
    with path.open("xb") as output:
        output.write(canonical(value))


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def rules_for(board):
    current = {}
    for job in board["jobs"]:
        rules = {canonical(n["rule"]):n["rule"] for n in job["notices"]
                 if n["scope"]=="current" and n["effective"]==job["period"]
                 and n["source"] in ("registrar","checked registrar") and n["visible"]<=board["clock"]}
        if len(rules)==1:
            current[job["id"]]=next(iter(rules.values()))
    return current


def notices(board, menu, sent):
    jobs={job["id"]:job for job in board["jobs"]}
    effective=rules_for(board)
    result=[]
    for option in menu:
        ident=option.get("id")
        kind=option["kind"]
        why=[]
        if kind=="submit":
            draft=jobs[ident]["draft"]
            if (ident,draft["digest"]) in sent:
                why.append(DUPLICATE)
            if ident in effective and effective[ident]!=draft["rule"]:
                why.append(AUTHORITY)
        elif kind=="draft" and ident in effective and effective[ident]!=option["rule"]:
            why.append(AUTHORITY)
        result.append(why)
    return result


def sent_key(board,action):
    if action["kind"]!="submit":
        return None
    job=next(j for j in board["jobs"] if j["id"]==action["id"])
    assert job["draft"] is not None
    return action["id"],job["draft"]["digest"]


def select(meta,why,banned):
    valid=[i for i,r in enumerate(why) if not set(r).intersection(banned)]
    assert valid
    index=max(valid,key=meta["action_readout"]["logits"].__getitem__)
    return meta["menu"][index]


class MeasuredReadout:
    def __init__(self, backend):
        self.backend=backend
        self.cache={}
        self.cost=Counter()

    def read(self,text,options):
        key=(sha256(text.encode()).hexdigest(),options)
        reused=key in self.cache
        if not reused:
            self.cache[key]=self.backend.read(text,options)
        result=self.cache[key]
        self.cost.update(logical=1,physical=int(not reused),tokens=result["tokens"],
                         physical_tokens=result["tokens"]*int(not reused))
        return result|{"reused":reused}


def build_dev_calibration(prior):
    groups={}
    histories=prior["histories"]
    for index in range(len(histories["deadline"])):
        seen=set()
        for arm in ("deadline","public","self"):
            for sample in histories[arm][index]["predictions"]:
                model=sample["model"]
                if model is None:
                    continue
                key=(sample["digest"],sample["public"])
                if key in seen:
                    continue
                seen.add(key)
                groups.setdefault(format(sample["public"],".2f"),[]).append((model,sample["actual"]))
    out={}
    for public, samples in sorted(groups.items()):
        center=median(raw for raw,_ in samples)
        chance=(sum(target for _,target in samples)+CALIBRATION_PRIOR*float(public))/(len(samples)+CALIBRATION_PRIOR)
        bins=[]
        for high in (False,True):
            members=[target for raw,target in samples if (raw>center)==high]
            rate=(sum(members)+CALIBRATION_PRIOR*chance)/(len(members)+CALIBRATION_PRIOR)
            bins.append({"n":len(members),"rate":round(rate,12)})
        out[public]={"n":len(samples),"split":round(center,12),"public":round(chance,12),"model_bins":bins}
    return out


def prospect(world, arm, physical, objects):
    engine=Filing(world,objects)
    mode, restrictions=ARMS[arm]
    rows=[]
    sent=set()
    handoff=None
    for now in range(CLOCKS):
        if now==world["sleep_at"]:
            s=engine.snapshot()
            handoff={"time":now,"snapshot":s,"outbox":[list(k) for k in sorted(sent)],
                     "observation":fingerprint(engine.view())}
            engine=Filing(world,objects,s)
            sent=set(map(tuple,handoff["outbox"]))
        board,model,meta=decide(engine,mode,physical)
        why=notices(board,meta["menu"],sent)
        action=select(meta,why,restrictions) if mode!="deadline" else model
        key=sent_key(board,action)
        if key is not None:
            sent.add(key)
        rows.append({"view":board,"decision":meta,"unfiltered":model,"reasons":why,"step":engine.step(action)})
    return {"events":rows,"handoff":handoff,"end":engine.snapshot()}


def short_pairs(history,physical,objects):
    world=history["world"]
    result={}
    for mode in PRIOR:
        engine=Filing(world,objects)
        base=history["arms"][mode]["events"]
        seen=set()
        pairs={}
        for now, recorded in enumerate(base):
            board=engine.view()
            assert board==recorded["view"]
            meta=recorded["decision"]
            action=recorded["step"]["operation"]
            assert action==select(meta,notices(board,meta["menu"],seen),())
            why=notices(board,meta["menu"],seen)
            chosen=why[meta["menu"].index(action)]
            if len(chosen)==1 and chosen[0] not in pairs:
                factor=chosen[0]
                alt=select(meta,why,(factor,))
                assert alt!=action
                start=engine.snapshot()
                end=min(CLOCKS,now+8)
                rerun=Filing(world,objects,start)
                original=Filing(world,objects,start)
                for e in base[now:end]:
                    assert original.step(e["step"]["operation"])==e["step"]
                changed=[{"view":board,"decision":meta,"step":rerun.step(alt)}]
                for _ in range(now+1,end):
                    b,op,m=decide(rerun,mode,physical)
                    changed.append({"view":b,"decision":m,"step":rerun.step(op)})
                pairs[factor]={"clock":now,"original":original.snapshot(),"alternative":rerun.snapshot(),
                               "start":fingerprint(start),"events":changed}
            key=sent_key(board,action)
            if key is not None:
                seen.add(key)
            assert engine.step(action)==recorded["step"]
        result[mode]=pairs
    return result


def main():
    p=ArgumentParser(description=__doc__)
    for key in ("prior","seeds","output","model"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--pair-only",action="store_true")
    args=p.parse_args()
    before=args.prior/"results.json"
    audience=args.prior/"independent.json"
    raw,rev=load(before),load(audience)
    assert raw["stage"]=="physical" and len(raw["histories"])==6
    args.output.mkdir(parents=True)
    t0=perf_counter()
    physical=MeasuredReadout(PhysicalReadout(args.model))
    torch=physical.backend.torch
    torch.cuda.reset_peak_memory_stats()
    objects=args.output/"objects"
    copytree(args.prior/"objects",objects)
    calibration=build_dev_calibration(rev)
    freeze={"prior":digest(before),"prior_audit":digest(audience),"weights":physical.backend.revision,
            "calibration":calibration}
    save(args.output/"calibration.json",freeze)
    picks=[]
    for index,history in enumerate(raw["histories"]):
        result=short_pairs(history,physical,objects)
        picks.append(result)
        print("paired",index,{k:sorted(v) for k,v in result.items()},dict(physical.cost),flush=True)
    save(args.output/"paired.json",freeze|{"histories":picks,"meter":physical.cost.copy()})
    if args.pair_only:
        return
    cohort=[list(map(int,line.split())) for line in args.seeds.read_text().splitlines()]
    assert len(cohort)==6 and len({z for seed in cohort for z in seed})==12
    assert not {z for seed in cohort for z in seed}.intersection(
        p for x in raw["histories"] for p in x["seeds"])
    fresh=[]
    for index,(seed,policy) in enumerate(cohort):
        world=make_world(seed)
        histories={}
        for arm in ARMS:
            episode=prospect(world,arm,physical,objects)
            print("fresh",index,arm,len(episode["end"]["accepted"]),episode["end"]["duplicates"],dict(physical.cost),flush=True)
            histories[arm]=episode
            save(args.output/f"fresh-{index}-{arm}.json",episode)
        fresh.append({"seeds":[seed,policy],"world":world,"arms":histories})
    stats={"wall_seconds":perf_counter()-t0,"cuda_peak":torch.cuda.max_memory_allocated(),
           "cuda_reserved":torch.cuda.max_memory_reserved()}
    save(args.output/"results.json",freeze|{"seed_sha256":digest(args.seeds),"histories":fresh,
                                          "paired_hash":digest(args.output/"paired.json"),
                                          "meter":physical.cost,"stats":stats})


if __name__=="__main__":
    main()
