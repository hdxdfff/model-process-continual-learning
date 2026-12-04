"""Train and score real tool-program choices with the execution authority isolated."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from scripts import run_autonomy_isolated_real_closed_loop as custody
from scripts.autonomy_candidate_updates import compact_to_slow
from scripts.autonomy_online_neural_controller import snapshot_hash
from scripts.autonomy_tool_trace_transfer import (
    CLOCKS, HISTORIES, LETTERS, ROLES, SUPPORT, generate, layout, prompt, scheduled,
)
from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_autonomy_packed_verdict import build_net
from scripts.train_h1_audit_histories import save_json
from scripts.verify_autonomy_packed_verdict import digest, read


MODULE = "scripts.run_autonomy_tool_trace_transfer"
METHOD = (
    "scripts/autonomy_tool_trace_transfer.py",
    "scripts/run_autonomy_tool_trace_transfer.py",
    "docs/autonomy-tool-trace-transfer.md",
    "src/mpbench/tool_composition.py",
)
PAD_BATCH = 8


def expect(pipe, instruction):
    request = custody.receive(pipe)
    if request != instruction:
        raise ValueError(f"unexpected receipt request {request!r}")


def send(event, **info):
    custody.send(sys.stdout, {"event":event, **info})
    return custody.receive(sys.stdin)


def infer(net, samples, role, alphabet):
    import torch

    prepared = [net.prompt(prompt(p,role))+"Action:" for p in samples]
    ids = [net.tokenizer.encode(text,add_special_tokens=False) for text in prepared]
    lengths = list(map(len,ids))
    longest = max(lengths)
    assert longest <= min(net.config.max_length, 512)
    places = sorted({n-1 for n in lengths})
    query = torch.tensor([row+[0]*(longest-len(row)) for row in ids],device=net.device)
    logits = net.model(input_ids=query, use_cache=False,
                       logits_to_keep=torch.tensor(places,device=net.device)).logits
    rows = [row[places.index(length-1)].index_select(0,alphabet).float()
            for row,length in zip(logits,lengths,strict=True)]
    bill = [{"id":case["id"],"input_tokens":longest,"true_tokens":n,
             "prompt_sha256":hashlib.sha256(text.encode()).hexdigest()}
            for case,n,text in zip(samples,lengths,prepared,strict=True)]
    return rows,bill


def choice(record, row):
    logits = row.detach().cpu().tolist()
    record["logits"] = logits
    record["choice"] = LETTERS[max(range(len(logits)),key=logits.__getitem__)]
    return record


def read_probes(net, role, alphabet, checkpoint):
    import torch

    forecasts = {}
    for field in scheduled(checkpoint):
        rows = send("probe",clock=checkpoint,group=field)
        recorded = []
        with torch.inference_mode():
            for at in range(0,len(rows),PAD_BATCH):
                values, bill = infer(net,rows[at:at+PAD_BATCH],role,alphabet)
                recorded.extend(choice(r,x) for r,x in zip(bill,values,strict=True))
        forecasts[field]=recorded
    return forecasts


def learn(net, role, alphabet, phase):
    import torch

    bill = []
    updating = not role.startswith("frozen")
    for i in range(SUPPORT):
        row = send("support",phase=phase,index=i)
        with torch.set_grad_enabled(updating):
            values, measured = infer(net,[row],role,alphabet)
            logits, = values
            record = choice(measured[0],logits)
            receipt = send("submit",id=row["id"],choice=record["choice"])
            assert receipt["certified"] in LETTERS
            record["receipt"]=receipt
            record["backwards"]=int(updating)
            record["loss"]=None
            if updating:
                net.fast_optimizer.zero_grad(set_to_none=True)
                target = LETTERS.index(receipt["certified"])
                loss = -logits.log_softmax(0)[target]
                assert bool(torch.isfinite(loss))
                loss.backward()
                clip = torch.nn.utils.clip_grad_norm_(
                    [p for g in net.fast_optimizer.param_groups for p in g["params"]],1.)
                assert bool(torch.isfinite(clip))
                net.fast_optimizer.step()
                net.fast_optimizer.zero_grad(set_to_none=True)
                record["loss"]=float(loss.detach())
                record["gradient_norm"]=float(clip)
            bill.append(record)
    return bill


def worker(args):
    import torch

    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    for name in ("method.json","verifier.json"):
        try:
            (args.folder/name).open("rb").close()
        except PermissionError:
            continue
        raise RuntimeError("authority evidence was readable beneath the worker")
    custody.send(sys.stdout,{"label_custody":"kernel-denied"})
    public = read(args.folder/"public.json")
    net = build_net(args)
    saved = net.snapshot()
    origin = snapshot_hash(saved)
    seq = [net.tokenizer.encode(" "+c,add_special_tokens=False) for c in LETTERS]
    assert all(len(xs)==1 for xs in seq) and len({x[0] for x in seq})==4
    alphabet = torch.tensor([x[0] for x in seq],device=net.device)
    params = sum(p.numel() for layer in net.layers.values()
                 for adapter in (layer.fast,layer.slow) for p in adapter.parameters())
    for index in range(public["histories"]):
        for role in ROLES:
            net.restore(saved)
            assert snapshot_hash(net.snapshot())==origin
            assert send("open",history=index,role=role) is True
            before = read_probes(net,role,alphabet,"initial")
            step_one = learn(net,role,alphabet,0)
            middle = snapshot_hash(net.snapshot())
            after_one = read_probes(net,role,alphabet,"first")
            step_two = learn(net,role,alphabet,1)
            warm = snapshot_hash(net.snapshot())
            after_two = read_probes(net,role,alphabet,"second")
            if not role.startswith("frozen"):
                compact_to_slow(net)
            merged = snapshot_hash(net.snapshot())
            after_merge = read_probes(net,role,alphabet,"compact")
            empty_fast = not any(int(torch.count_nonzero(layer.fast.B)) for layer in net.layers.values())
            assert empty_fast
            record = {"fast_updates":[step_one,step_two],"states":[origin,middle,warm,merged],
                      "private_parameters":params, "fast_empty_after_compact":empty_fast,
                      "probes":dict(zip(CLOCKS,(before,after_one,after_two,after_merge),strict=True))}
            assert send("record",history=index,role=role,result=record) is True
        print(f"Physical tool history {index+1}/{public['histories']} complete",file=sys.stderr,flush=True)
    custody.send(sys.stdout,{"completed":True,"peak_bytes":int(torch.cuda.max_memory_allocated(net.device)),
                             "pytorch":torch.__version__,"cuda":torch.version.cuda})


def register(args):
    assert args.folder.is_absolute() and not args.folder.is_relative_to(Path.cwd())
    assert len(set(args.seeds)) == len(args.seeds) == HISTORIES
    assert not subprocess.check_output(["git","status","--porcelain","--",*METHOD],text=True).strip()
    args.folder.mkdir(parents=True,exist_ok=False)
    records = [generate(seed) for seed in args.seeds]
    save_json(args.folder/"public.json",{"histories":HISTORIES,"roles":list(ROLES)})
    save_json(args.folder/"verifier.json",{"seeds":args.seeds,"records":records})
    os.chmod(args.folder/"verifier.json",0o600)
    lock = {"method_files":{p:digest(Path(p)) for p in METHOD},"formal":False,
            "public_sha":digest(args.folder/"public.json"),"verifier_sha":digest(args.folder/"verifier.json"),
            "base":QWEN2,"allocation":[SUPPORT,SUPPORT],"batches":PAD_BATCH,
            "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()}
    save_json(args.folder/"method.json",lock)


def serve_case(child, index, role, suite):
    own = {"receipts":[]}
    expect(child.stdout,{"event":"open","history":index,"role":role})
    custody.send(child.stdin,True)
    for stage in CLOCKS:
        for group in scheduled(stage):
            expect(child.stdout,{"event":"probe","clock":stage,"group":group})
            custody.send(child.stdin,[row["public"] for row in suite["probes"][group]])
        if stage not in ("initial","first"):
            continue
        phase = int(stage=="first")
        for i,items in enumerate(suite["support"][phase]):
            case,truth = items["public"],items["authority"]
            expect(child.stdout,{"event":"support","phase":phase,"index":i})
            custody.send(child.stdin,case)
            request = custody.receive(child.stdout)
            assert request["event"]=="submit" and request["id"]==case["id"] and request["choice"] in LETTERS
            correct = LETTERS[layout(case,role).index(truth["order"])]
            receipt = {"accepted":request["choice"]==correct,"certified":correct}
            custody.send(child.stdin,receipt)
            own["receipts"].append([phase,i,request["choice"],receipt])
    packet = custody.receive(child.stdout)
    assert (packet["event"],packet["history"],packet["role"])==("record",index,role)
    custody.send(child.stdin,True)
    return packet["result"] | own


def execute(args):
    assert args.folder.is_absolute() and not args.folder.is_relative_to(Path.cwd())
    assert args.scratch.is_absolute() and not args.scratch.is_relative_to(Path.cwd())
    assert not args.output.exists() and args.model.resolve().name==QWEN2
    lock = read(args.folder/"method.json")
    assert lock["method_files"]=={p:digest(Path(p)) for p in METHOD}
    for name in ("public","verifier"):
        assert digest(args.folder/f"{name}.json")==lock[f"{name}_sha"]
    suites = read(args.folder/"verifier.json")["records"]
    assert len(suites)==HISTORIES
    command,env = custody.worker_launch(args,MODULE)
    env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    env["OMP_NUM_THREADS"]="1"
    start = monotonic()
    output = {}
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,env=env) as child:
        try:
            expect(child.stdout,{"label_custody":"kernel-denied"})
            for index,suite in enumerate(suites):
                output[str(index)] = {}
                for role in ROLES:
                    output[str(index)][role] = serve_case(child,index,role,suite)
                # Retain completed paired results if a later history fails.
                save_json(args.output.with_suffix(f".history-{index}.json"),output[str(index)])
            meta = custody.receive(child.stdout)
            assert meta["completed"]
            child.stdin.close()
            assert child.wait(timeout=35)==0
        except BaseException:
            child.terminate()
            raise
    save_json(args.output,{"method_sha":digest(args.folder/"method.json"),"kernel_isolated":True,
                           "runtime_seconds":monotonic()-start,"execution":meta,"histories":output})
    print("Complete physical tool sessions",len(output)*len(ROLES),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","worker","execute"))
    for name in ("folder","model","adapter","output","scratch","launcher","torch","wheels","nvidia"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--seeds",nargs="+",type=int)
    args = parser.parse_args()
    globals()[args.mode](args)


if __name__=="__main__":
    main()
