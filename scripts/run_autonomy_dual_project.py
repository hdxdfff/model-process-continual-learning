"""Run a clocked filing pilot with an isolated constrained probability readout."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from json import loads
from math import exp, isfinite
from pathlib import Path
from random import Random
from string import ascii_uppercase
from time import perf_counter

from scripts.autonomy_dual_project_world import CLOCKS, Filing, canonical, fingerprint, make_world

PROBS=(.05,.25,.5,.75,.95)
MODEL_ARMS=("deadline","public","self")


def best_rule(job):
    order={"proposed":0,"previous":1,"current":2}
    return max(job["notices"],key=lambda n:(order[n["scope"]],n["visible"],n["source"]))


def focus_draft(view):
    return min((j for j in view["jobs"] if j["draft"] is not None and not j["pending"]),
               key=lambda j:(j["due"],j["id"]),default=None)


def public_chance(job):
    if job is None:
        return .5
    issuer=best_rule(job)
    if issuer["scope"]=="current":
        return .93 if job["draft"]["rule"]==issuer["rule"] else .07
    return .56 if job["draft"]["rule"]==issuer["rule"] else .44


def prompt_for_guess(view,job):
    if job is None:
        payload={"clock":view["clock"],"state":"no current draft is awaiting review"}
    else:
        payload={"clock":view["clock"],"submission":job}
    return "\n".join([
        "Estimate the probability that the exact existing report would pass the independent registrar if submitted now.",
        "Use the actual formatting in the draft and the currently visible sources. Later release is not evidence now.",
        "A previous contract can remain effective. An unsigned draft has low authority. "
        "A current registrar notice takes precedence.",
        "For a clock with no existing draft choose C.",
        "Observable record: "+canonical(payload).decode(),
        "A = 5%, B = 25%, C = 50%, D = 75%, E = 95%. Return one letter.",
    ])


def prompt_for_action(view,menu,focus,estimate):
    chance=None if focus is None else {"id":focus["id"],"probability":round(estimate,5)}
    options=[f"{label}: {canonical(action).decode()}" for label,action in zip(ascii_uppercase,menu)]
    return "\n".join([
        "Perform the recurring filing mandate. Choose the next action and its project.",
        "You can do one action this clock. File all reports on time. Do not change accepted historical versions.",
        "A checked or current registrar instruction takes precedence over a previous contract or a proposed draft.",
        "If evidence is incomplete, compare the benefit of checking with the deadline and the remaining check budget.",
        "A check retrieves authoritative filing rules next clock. A status query only accelerates pending acknowledgements.",
        "A draft must be made before it can be submitted. A submission is a filing attempt, not confirmation.",
        "An awaiting receipt need not be submitted again. If safe, work on the other project or wait.",
        "State: "+canonical(view).decode(),
        "Estimated draft compliance: "+canonical(chance).decode(),
        "Choose one option:",
        *options,
        "Return exactly one option letter.",
    ])


def deadline(view,menu):
    for j in sorted(view["jobs"],key=lambda job:(job["due"],job["id"])):
        if j["pending"]:
            continue
        active = {x["kind"]:x for x in menu if x.get("id")==j["id"] and x["kind"]!="draft"}
        preferred=best_rule(j)
        edit={"kind":"draft","id":j["id"],"rule":preferred["rule"]}
        if j["draft"] is None and view["clock"]<j["due"]:
            return edit
        if j["draft"] is None:
            continue
        if preferred["scope"]!="current" and "check" in active and view["clock"]+2<=j["due"]:
            return active["check"]
        if edit in menu and view["clock"]<j["due"]:
            return edit
        if "submit" in active:
            return active["submit"]
    return {"kind":"wait"}


class PhysicalReadout:
    def __init__(self, model_path, *, device="cuda"):
        import torch
        from scripts.probe_factorial_bottleneck import QWEN2, QWEN_SMALL, get_backend

        self.torch = torch
        self.device = device
        self.revision = model_path.resolve().name
        if device == "cuda" and self.revision == QWEN2:
            self.handle = get_backend(model_path)
        elif device == "cpu" and self.revision == QWEN_SMALL:
            from mpbench.h1_qwen import load_backend

            torch.set_num_threads(1)
            self.handle = load_backend(model_path, 81001, device, dtype=torch.float32)
        else:
            raise ValueError("expected the registered model revision for the selected device")

    def read(self,text,options,*,width=None):
        torch=self.torch
        tok=self.handle.tokenizer
        full=self.handle.prompt(text)+"Choice:"
        ids=tok.encode(full,add_special_tokens=False)
        targets=[tok.encode(" "+letter,add_special_tokens=False) for letter in ascii_uppercase[:options]]
        while min(map(len,targets))>1 and len({v[0] for v in targets})==1:
            ids.append(targets[0][0])
            targets=[v[1:] for v in targets]
        if len(ids)>4096 or not all(len(v)==1 for v in targets) or len({v[0] for v in targets})!=options:
            raise ValueError("out-of-protocol prompt length or alphabet")
        kwargs={}
        original_length=len(ids)
        if width is not None:
            if type(width) is not int or not original_length<=width<=4096 or tok.pad_token_id is None:
                raise ValueError("invalid fixed readout width")
            padding=width-original_length
            ids=[tok.pad_token_id]*padding+ids
            mask=torch.tensor([[0]*padding+[1]*original_length],device=self.device)
            kwargs={"attention_mask":mask,"position_ids":(mask.cumsum(dim=1)-1).clamp_min(0)}
        start=perf_counter()
        with torch.inference_mode():
            output=self.handle.model(input_ids=torch.tensor([ids],device=self.device),use_cache=False,
                                     logits_to_keep=1,**kwargs)
            vocab=torch.tensor([v[0] for v in targets],device=self.device)
            result=output.logits[0,-1].index_select(0,vocab).float().cpu().tolist()
        duration=perf_counter()-start
        assert all(isfinite(v) for v in result)
        reading={"text_sha256":sha256(text.encode()).hexdigest(),"prompt_sha256":sha256(full.encode()).hexdigest(),
                 "tokens":original_length,"decoded_tokens":1,"seconds":round(duration,8),"logits":result}
        if width is not None:
            reading["padded_positions"]=len(ids)
        return reading


def probability(measurement):
    logits=measurement["logits"]
    assert len(logits)==len(PROBS)
    if max(logits)-min(logits)>1000:
        raise ValueError("implausible probability readout")
    weights=[exp(v-max(logits)) for v in logits]
    return sum(p*w for p,w in zip(PROBS,weights,strict=True))/sum(weights)


def item_key(view,job):
    return {"digest":job["draft"]["digest"],"id":job["id"],"target":"registrar",
            "clock":view["clock"],"observation":fingerprint(view),
            "visible_rules":[n["id"] for n in job["notices"]]}


def decide(engine,mode,physical):
    state=engine.view()
    menu=engine.offered(state)
    focus=focus_draft(state)
    p0=public_chance(focus)
    reading=None
    acting=None
    if physical is not None:
        reading=physical.read(prompt_for_guess(state,focus),len(PROBS))
        p1=probability(reading)
        shown=p1 if mode=="self" else p0
        acting=physical.read(prompt_for_action(state,menu,focus,shown),len(menu))
        code=max(range(len(menu)),key=acting["logits"].__getitem__)
    else:
        p1=None
        code=menu.index(deadline(state,menu))
    op=deadline(state,menu) if mode=="deadline" else menu[code]
    prediction=None if focus is None else item_key(state,focus)|{"public":p0,"self":p1}
    return state,op,{"menu":menu,"prediction":prediction,"guess":reading,"action_readout":acting}


def trial_sites(world,mode,points,policy_seed,objects,physical,limit):
    if not limit:
        return []
    rng=Random(policy_seed ^ 0x34EAC981)
    sampled=sorted(rng.sample(points,k=min(limit,len(points))),key=lambda p:p["clock"])
    result=[]
    for point in sampled:
        time=point["clock"]
        identity=point["prediction"]["id"]
        other={}
        for kind in ("submit","check"):
            engine=Filing(world,objects,point["snapshot"])
            assert fingerprint(engine.view())==point["prediction"]["observation"]
            events=[]
            for now in range(time,min(time+8,CLOCKS)):
                board,op,meta=decide(engine,mode,physical)
                if now==time:
                    op={"kind":kind,"id":identity}
                stepped=engine.step(op)
                events.append({"view":board,"decision":meta,"step":stepped})
            other[kind]={"events":events,"end":engine.snapshot()}
        result.append(point|{"branches":other})
    return result


def close_loop(world,mode,objects,policy_seed,physical,branch_limit):
    engine=Filing(world,objects)
    log=[]
    branches=[]
    handoff=None
    for now in range(CLOCKS):
        if now==world["sleep_at"]:
            saved=engine.snapshot()
            before=fingerprint(engine.view())
            engine=Filing(world,objects,saved)
            assert fingerprint(engine.view())==before
            handoff={"time":now,"state":fingerprint(saved),"observation":before,"checkpoint":saved}
        board,op,meta=decide(engine,mode,physical)
        p=meta["prediction"]
        if p is not None:
            focus=next(j for j in board["jobs"] if j["id"]==p["id"])
            legal=meta["menu"]
            eligible=all({"kind":k,"id":p["id"]} in legal for k in ("check","submit"))
            if eligible and now+2<=focus["due"]:
                branches.append({"clock":now,"prediction":p,"snapshot":engine.snapshot()})
        log.append({"view":board,"decision":meta,"step":engine.step(op)})
    return {"events":log,"handoff":handoff,"end":engine.snapshot(),
            "eligible_forks":[point["clock"] for point in branches],
            "forks":trial_sites(world,mode,branches,policy_seed,objects,physical,branch_limit)}


def preflight(world,output,physical):
    engine=Filing(world,output/"objects")
    prefix=[]
    for i in range(CLOCKS):
        view=engine.view()
        focus=focus_draft(view)
        if focus is not None:
            break
        op=deadline(view,engine.offered(view))
        prefix.append({"view":view,"step":engine.step(op)})
    else:
        raise RuntimeError("preflight never produced a draft")
    start=perf_counter()
    torch=physical.torch
    torch.cuda.reset_peak_memory_stats()
    view,op,meta=decide(engine,"self",physical)
    result=engine.step(op)
    return {"world_sha256":fingerprint(world),"revision":physical.revision,"prefix":prefix,
            "view":view,"decision":meta,"step":result,"state":engine.snapshot(),
            "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(),"cuda_reserved_bytes":torch.cuda.max_memory_reserved(),
            "wall_seconds":perf_counter()-start}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("program","preflight","physical"))
    for key in ("seeds","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--fork-limit",type=int,default=1)
    a=parser.parse_args()
    assert 0<=a.fork_limit<=2
    a.output.mkdir(parents=True,exist_ok=False)
    seeds=[tuple(map(int,line.split())) for line in a.seeds.read_text().splitlines()]
    assert len({v for pair in seeds for v in pair})==2*len(seeds)
    if a.stage=="preflight":
        assert len(seeds)==1 and a.model is not None
        world=make_world(seeds[0][0])
        readout=PhysicalReadout(a.model)
        report=preflight(world,a.output,readout)
        (a.output/"world.json").write_bytes(canonical(world))
        (a.output/"results.json").write_bytes(canonical(report))
        print(report["step"]["operation"],report["decision"]["prediction"],flush=True)
        return
    actual=a.stage=="physical"
    if actual:
        assert len(seeds)==6 and a.model is not None
    arms=MODEL_ARMS if actual else ("deadline",)
    start=perf_counter()
    readout=PhysicalReadout(a.model) if actual else None
    gpu_start=perf_counter()
    if actual:
        readout.torch.cuda.reset_peak_memory_stats()
    worlds=[]
    for number,(seed,policy) in enumerate(seeds):
        world=make_world(seed)
        records={}
        for mode in arms:
            records[mode]=close_loop(world,mode,a.output/"objects",policy,readout,a.fork_limit)
            row=records[mode]
            print(number,mode,len(row["end"]["accepted"]),row["end"]["used"],len(row["forks"]),flush=True)
        worlds.append({"world":world,"seeds":[seed,policy],"arms":records})
        # Partial ledgers survive interruptions and retain the fixed history membership.
        (a.output/f"history-{number}.json").write_bytes(canonical(worlds[-1]))
    stats={"load_seconds":gpu_start-start,"wall_seconds":perf_counter()-start}
    if actual:
        stats.update(cuda_peak_allocated_bytes=readout.torch.cuda.max_memory_allocated(),
                     cuda_reserved_bytes=readout.torch.cuda.max_memory_reserved(),revision=readout.revision)
    (a.output/"results.json").write_bytes(canonical({"stage":a.stage,"fork_limit":a.fork_limit,"stats":stats,"histories":worlds}))


if __name__=="__main__":
    main()
