"""Commit private temporal-source learning and capture held predictions blind."""

from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from itertools import islice
from json import dumps, loads
from math import log
from os import getpid
from pathlib import Path
from subprocess import PIPE, Popen
from sys import executable
from time import monotonic

from scripts.model_process_cycle_workload import file_hash, put, seal_reads
from scripts.model_process_timed_sources import (
    ARMS, CROSS_WEIGHT, DELAY, DIGITS, MAX_DROP, SLOTS, SYMBOLS, WIDTH, register,
)
from scripts.run_model_process_step_feedback import best, digest, setup_torch
from scripts.verify_model_process_cycle_study import lookup_object, read


CONDITIONS = ("direct", "frozen", "rag", *ARMS)


def registry(root, seed):
    lock=read(root/"registration.json")
    assert file_hash(root/"method.json")==lock["method"]
    matches=[row for row in lock["cohorts"] if row["seed"]==seed]
    entry,=matches
    home=root/"cohorts"/str(seed)
    for name in ("stream.json","audit-public.json"):
        assert file_hash(home/name)==entry["objects"][name]
    denied=[root/"cohorts"/str(c["seed"])/name for c in lock["cohorts"]
            for name in ("evaluator.json","audit-private.json")]
    return read(root/"method.json"),entry,home,seal_reads(denied)


def costs(cycles):
    return {"first":SLOTS*cycles,"forward_positions":WIDTH*(SLOTS*cycles+3),
            "gate_rows":4*cycles,"gate_positions":4*cycles*WIDTH,
            "train_rows":2*cycles,"train_positions":2*cycles*WIDTH,
            "optimizer_steps":cycles,"receipt_calls":2*cycles,"purchases":2*cycles}


@contextmanager
def receipts(private, database, checksum):
    cmd=[executable,"-B","-m","scripts.model_process_timed_sources","--private",str(private),
         "--database",str(database),"--digest",checksum]
    with Popen(cmd,stdin=PIPE,stdout=PIPE,text=True) as child:
        def query(attempt):
            child.stdin.write(dumps({"operation":"verify","attempt":attempt})+"\n")
            child.stdin.flush()
            line=child.stdout.readline()
            if not line:
                raise RuntimeError("receipt worker disconnected")
            message=loads(line)
            if "error" in message:
                raise ValueError(message["error"])
            return message["result"]
        try:
            yield query
        finally:
            child.stdin.close()


def decode_receipt(text):
    item=loads(text)
    assert set(item)=={"label","example"} and item["label"] in SYMBOLS
    return item


def make_backend(weights, seed, arm):
    import torch
    from torch.nn import functional as F
    from scripts.model_process_step_backend import StepBackend

    class SourceBackend(StepBackend):
        def __init__(self):
            super().__init__(weights,seed)
            ids=[self.tokens_for(ch) for ch in SYMBOLS+DIGITS]
            assert all(len(piece)==1 for piece in ids) and len({seq[0] for seq in ids})==len(ids)
            self.digit_ids=torch.tensor([seq[0] for seq in ids],device=self.device)
            self.pending_pair=None
            self.coefficient=CROSS_WEIGHT if arm=="date-contrast" else 0.

        def read(self, prompts, alphabets):
            with torch.inference_mode():
                values=self.logits(prompts,WIDTH)
                probabilities=[]
                for row,alphabet in zip(values,alphabets,strict=True):
                    assert alphabet==DIGITS or SYMBOLS.startswith(alphabet)
                    logits=row[-len(DIGITS):] if alphabet==DIGITS else row[:len(alphabet)]
                    probabilities.append([round(x,9) for x in logits.softmax(0).cpu().tolist()])
                return probabilities

        def infer(self, observation):
            row,=self.read([observation],[SYMBOLS])
            return row

        def update_fast(self, examples, steps):
            first,=examples
            second=self.pending_pair
            assert steps==1 and second is not None
            prompts=[first.prompt,second.prompt]
            targets=[SYMBOLS.index(decode_receipt(row.target)["label"]) for row in (first,second)]
            assert targets[0]!=targets[1]
            optimizer=self.fast_optimizer
            optimizer.zero_grad(set_to_none=True)
            try:
                logits=self.logits(prompts,WIDTH)[:,:len(SYMBOLS)]
                signed=(logits[0,targets[0]]-logits[0,targets[1]]+logits[1,targets[1]]-
                        logits[1,targets[0]])*.5
                categorical=F.cross_entropy(logits,torch.tensor(targets,device=self.device))
                relation=F.softplus(-signed)
                loss=(1-self.coefficient)*categorical+self.coefficient*relation
                assert torch.isfinite(loss)
                loss.backward()
                gradient=torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group["params"]],1.0,error_if_nonfinite=True)
                optimizer.step()
                return {"optimizer_steps":1,"rows":2,"width":WIDTH,"labels":[SYMBOLS[x] for x in targets],
                        "text_hashes":[sha256(p.encode()).hexdigest() for p in prompts],
                        "input_tokens":[self.length(p) for p in prompts],
                        "causal_weight":self.coefficient,"ce":float(categorical.detach().cpu()),
                        "contrast":float(relation.detach().cpu()),"loss":float(loss.detach().cpu()),
                        "gradient":float(gradient.detach().cpu())}
            finally:
                optimizer.zero_grad(set_to_none=True)

    return SourceBackend()


def publish(process, ledger, step, previous):
    backend=process.backend
    first,second=(ledger.experience(j) for j in (step,step+1))
    anchors=[ledger.experience(j) for j in (previous,previous+1)]
    for row in first,second:
        process.observe(row)
    backend.pending_pair=second.example()
    before=process.commit
    obj=process.store.commit(before)["objects"]
    gate=[]
    cost={"optimizer_steps":1,"train_rows":2,"train_positions":2*WIDTH,
          "gate_rows":4,"gate_positions":4*WIDTH}
    attempt=ledger.begin("learn",cost,step=step)

    def verify(net):
        out=net.read([a.observation for a in anchors],[SYMBOLS,SYMBOLS])
        gate.append(out)
        return {f"earlier-{i}":log(max(values[SYMBOLS.index(decode_receipt(a.target)["label"])],1.e-9))
                for i,(a,values) in enumerate(zip(anchors,out,strict=True))}

    try:
        outcome=process.learn(first.episode_id,verify,max_drop=MAX_DROP)
    finally:
        backend.pending_pair=None
    assert len(gate)==2 and outcome["metrics"]["optimizer_steps"]==1
    if not outcome["accepted"]:
        assert process.commit==before and digest(backend)==obj
    record={"pair":[step,step+1],"old_pair":[previous,previous+1],"gate_probabilities":gate,
            "before_head":before,**outcome}
    ledger.finish(attempt,cost,record)
    return record


def witness(process, ledger, prompt):
    charge={"forward_positions":WIDTH}
    ticket=ledger.begin("probe",charge)
    row=process.infer(prompt)
    ledger.finish(ticket,charge,{"cold_replay":row})
    return row


def run(root, seed, weights, arm, stop):
    from model_process import ModelProcess, ProcessStore
    from mpbench.stream_ledger import open_stream

    started=monotonic()
    torch=setup_torch(seed)
    plan,entry,home,denied=registry(root,seed)
    cycles=plan["plan"]["cycles"]
    samples=read(home/"stream.json")
    folder=root/"runs"/str(seed)/arm
    folder.mkdir(parents=True,exist_ok=True)
    store=ProcessStore(folder/"state")
    backend=make_backend(weights,seed,arm)
    prompts=[backend.prompt(q["text"]) for q in samples]
    lengths=[backend.length(p) for p in prompts]
    assert len(samples)==cycles*SLOTS and max(lengths)<=WIDTH
    identity={"study":file_hash(root/"registration.json"),"seed":seed,"arm":arm}
    name=f"timed-{seed}-{arm}"
    start=0
    prior=None
    if stop==cycles:
        start=cycles//2
        prior=read(folder/f"session-{start}.json")
        process=ModelProcess.resume(store,name,backend)
        assert prior["pid"]!=getpid() and process.commit==prior["head"] and digest(backend)==prior["snapshot"]
    else:
        assert stop==cycles//2
        process=ModelProcess.spawn(store,backend,name,goals=identity)
        put(folder/"initial.json",{"head":process.commit,"snapshot":digest(backend)})
    with open_stream(store,name,[q["id"] for q in samples],DELAY,costs(cycles),identity) as ledger:
        assert ledger.snapshot()["cursor"]==start*SLOTS
        repeated=None
        if prior:
            repeated=witness(process,ledger,prompts[0])
            assert repeated==prior["witness"]
        with receipts(home/"evaluator.json",store.root/"metadata.sqlite",entry["objects"]["evaluator.json"]) as query:
            for cycle in range(start,stop):
                prefix=cycle*SLOTS
                forecasts=[]
                for index in range(prefix,prefix+SLOTS):
                    cost={"first":1,"forward_positions":WIDTH}
                    handle=ledger.begin("predict",cost,step=index)
                    probs=process.infer(prompts[index])
                    choice=SYMBOLS[best(probs)]
                    ledger.submit(handle,prompts[index],choice,cost)
                    forecasts.append({"step":index,"id":samples[index]["id"],"p":probs,"action":choice,"tokens":lengths[index]})
                    if index-prefix<2:
                        fee={"purchases":1}
                        bought=ledger.begin("probe",fee,step=index)
                        ledger.finish(bought,fee,{"purchased_pair":prefix})
                learned=None
                for index in (prefix,prefix+1):
                    cost={"receipt_calls":1}
                    handle=ledger.begin("verify",cost,step=index)
                    result=query(handle)
                    decode_receipt(result["verified_target"])
                    ledger.release(handle,samples[index]["id"],cost,**result)
                # The first purchased pair is reserved as independent prior evidence.
                if cycle>0:
                    pivot=((seed+cycle*13) % cycle)*SLOTS
                    learned=publish(process,ledger,prefix,pivot)
                put(folder/f"cycle-{cycle+1:03d}.json",{"forecasts":forecasts,"learning":learned,"head":process.commit})
                if cycle+1==stop or (cycle+1)%10==0:
                    print("temporal",seed,arm,cycle+1,"accepted",process.state["accepted_updates"],flush=True)
        last=witness(process,ledger,prompts[0])
        snapshot=digest(backend)
        process.hibernate()
        metered=ledger.snapshot()
        if stop==cycles:
            put(folder/"ledger.json",ledger.records())
        put(folder/f"session-{stop}.json",{"start":start,"stop":stop,"pid":getpid(),"head":process.commit,
            "snapshot":snapshot,"blocked":denied,"witness":last,"repeated":repeated,"metered":metered,
            "seconds":round(monotonic()-started,6),"peak_cuda":torch.cuda.max_memory_allocated()})


def earlier_receipts(root, seed, tasks):
    raw=read(root/"runs"/str(seed)/ARMS[0]/"ledger.json")
    return [(tasks[item["step"]],decode_receipt(item["receipt"]["verified_target"])["example"])
            for item in raw["submissions"] if item["receipt"]]


def constructed(q, tape=None):
    if tape is None or q["alphabet"]==DIGITS:
        return q["text"],None
    index=min(range(len(tape)),key=lambda i:(abs(tape[i][0]["period"]-q["period"]),
                                          abs(tape[i][0]["clock"]-q["clock"]),-i))
    match,example=tape[index]
    return f"Example from older receipt. {example}\n{q['text']}",match["id"]


def batches(items,size):
    iterator=iter(items)
    while group:=list(islice(iterator,size)):
        yield group


def capture(root, seed, weights):
    setup_torch(seed)
    plan,_,home,denied=registry(root,seed)
    audit=read(home/"audit-public.json")
    source,output=[],{}
    for fixture in audit["filings"]:
        for branch in fixture["branches"].values():
            for item in branch:
                source.append(item["source"])
                output[item["source"]["id"]]=item["format"]
    source.extend(q for fixture in audit["transfer"] for q in fixture["queries"])
    source.extend(audit["retention"])
    tape=earlier_receipts(root,seed,read(home/"stream.json"))
    backend=make_backend(weights,seed,ARMS[0])
    cycles=plan["plan"]["cycles"]
    results={}
    for condition in CONDITIONS:
        if condition=="direct":
            selected=list(output.values())
        else:
            selected=source
        memory=tape if condition=="rag" else None
        state_arm=condition if condition in ARMS else ARMS[0]
        folder=root/"runs"/str(seed)/state_arm
        checkpoint=read(folder/(f"session-{cycles}.json" if condition in ARMS else "initial.json"))
        objects=checkpoint["snapshot"]
        backend.restore({key:lookup_object(folder/"state",ref) for key,ref in objects.items()})
        assert digest(backend)==objects
        records={}
        for group in batches(selected,4):
            pair=[constructed(q,memory) for q in group]
            prompts=[backend.prompt(text) for text,_ in pair]
            alphabets=[q["alphabet"] for q in group]
            values=backend.read(prompts,alphabets)
            for q,prompt,reading,(_,retrieved) in zip(group,prompts,values,pair,strict=True):
                records[q["id"]]={"action":q["alphabet"][best(reading)],"p":reading,
                    "tokens":backend.length(prompt),"width":WIDTH,"memory":retrieved,
                    "input_sha256":sha256(prompt.encode()).hexdigest()}
        results[condition]={"snapshot":objects,"records":records}
    put(root/f"capture-{seed}.json",{"blocked":denied,"results":results})
    print("blind capture",seed,{arm:len(row["records"]) for arm,row in results.items()},flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","run","capture"))
    p.add_argument("--root",type=Path,required=True)
    for folder in ("weights","previous","v2","prior"):
        p.add_argument("--"+folder,type=Path)
    p.add_argument("--code")
    p.add_argument("--stage",choices=("pilot","formal"))
    p.add_argument("--seed",type=int)
    p.add_argument("--stop",type=int)
    p.add_argument("--arm",choices=ARMS)
    args=p.parse_args()
    if args.mode=="register":
        register(args.root,args.stage,args.code,args.previous,args.v2,args.prior)
    elif args.mode=="run":
        run(args.root,args.seed,args.weights,args.arm,args.stop)
    else:
        capture(args.root,args.seed,args.weights)
