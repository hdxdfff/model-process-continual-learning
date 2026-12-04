"""Exercise the existing OS read boundary with a frozen dual-project model worker."""

from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
from json import loads
from os import fsync, pathsep
from pathlib import Path
from subprocess import PIPE, Popen
from sys import stdin, stdout
from time import perf_counter

from scripts.autonomy_dual_project_world import canonical
from scripts.run_autonomy_dual_project import (
    PROBS, PhysicalReadout, focus_draft, probability, prompt_for_action, prompt_for_guess,
)


def send(channel,packet):
    channel.write(canonical(packet).decode()+"\n")
    channel.flush()


def receive(channel):
    line=channel.readline()
    if not line:
        raise RuntimeError("Isolated reader closed before replying")
    return loads(line)


def predict(args):
    try:
        with args.private.open("rb"):
            raise RuntimeError("The evaluator file is accessible to the reader")
    except PermissionError:
        send(stdout,{"evaluator_denied":True})
    model=PhysicalReadout(args.model, device=args.device)
    send(stdout,{"revision":model.revision})
    for item in stdin:
        message=loads(item)
        if not message:
            return
        fields={"prompt","options"}
        assert message.keys() in (fields,fields|{"width"}) and 1<=message["options"]<=26
        value=model.read(message["prompt"],message["options"],width=message.get("width"))
        send(stdout,value)


@contextmanager
def isolated_worker(args,scratch,stderr):
    source=args.source.resolve()
    model=args.model.resolve()
    protected=args.private.resolve()
    scratch.mkdir()
    runtime=[x.resolve() for x in args.site]
    roots=[source,model.parent.parent,*runtime,
           *(Path(p) for p in ("/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom"))]
    assert protected.is_file() and not any(protected==r or r in protected.parents for r in (*roots,scratch))
    device = getattr(args, "device", "cuda")
    devices = ["w:/dev/dxg"] if device == "cuda" else []
    command=["unshare","--user","--map-root-user","--pid","--net","--mount-proc","--fork",
             str(args.launcher.resolve()),*(f"r:{r}" for r in roots),f"w:{scratch}",*devices,"w:/dev/null",
             "--","/usr/bin/python3","-S","-B","-m","scripts.autonomy_dual_project_isolated","worker",
             "--model",str(model),"--private",str(protected)]
    if device != "cuda":
        command.extend(("--device", device))
    env={"PATH":"/usr/bin:/bin","HOME":str(scratch),"TMPDIR":str(scratch),"PYTHONUNBUFFERED":"1",
         "PYTHONPATH":pathsep.join(str(x) for x in (source/"src",source,*runtime)),
         "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8",
         "LD_LIBRARY_PATH":"/usr/lib/wsl/lib","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
         "HF_HOME":str(scratch/"hf"),"TORCHINDUCTOR_CACHE_DIR":str(scratch/"torchinductor")}
    with stderr.open("x") as log:
        with Popen(command,cwd=source,env=env,stdin=PIPE,stdout=PIPE,stderr=log,text=True) as process:
            try:
                assert receive(process.stdout)=={"evaluator_denied":True}
                ready=receive(process.stdout)
                yield process,ready
                send(process.stdin,{})
                if process.wait(timeout=30)!=0:
                    raise RuntimeError("Isolated model terminated unexpectedly")
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                raise


def durable(path,payload):
    with path.open("xb") as f:
        f.write(canonical(payload))
        f.flush()
        fsync(f.fileno())


def verify(args):
    prior=loads(args.reference.read_bytes())
    board,meta=prior["view"],prior["decision"]
    menu=meta["menu"]
    focus=focus_draft(board)
    assert focus is not None
    value=probability(meta["guess"])
    requests=[(prompt_for_guess(board,focus),len(PROBS)),
              (prompt_for_action(board,menu,focus,value),len(menu))]
    args.output.mkdir(parents=True,exist_ok=False)
    commitment={"reference":sha256(args.reference.read_bytes()).hexdigest(),
                "evaluator":sha256(args.private.read_bytes()).hexdigest(),
                "input_plan":[{"payload_sha256":sha256(text.encode()).hexdigest(),"options":n} for text,n in requests]}
    durable(args.output/"commitment.json",commitment)
    sessions=[]
    for i in range(2):
        started=perf_counter()
        with isolated_worker(args,args.output/f"scratch-{i}",args.output/f"worker-{i}.log") as (process,ready):
            rows=[]
            for (text,n),expected in zip(requests,(meta["guess"],meta["action_readout"]),strict=True):
                send(process.stdin,{"prompt":text,"options":n})
                result=receive(process.stdout)
                assert result["tokens"]==expected["tokens"] and result["prompt_sha256"]==expected["prompt_sha256"]
                assert result["text_sha256"]==expected["text_sha256"]
                primary=max(range(n),key=expected["logits"].__getitem__)
                selected=max(range(n),key=result["logits"].__getitem__)
                assert selected==primary
                drift=max(abs(a-b) for a,b in zip(result["logits"],expected["logits"],strict=True))
                rows.append(result|{"same_code":selected,"deviation_from_reference":drift})
            sessions.append({"evaluator_denied":True,"revision":ready["revision"],"rows":rows,
                             "seconds":perf_counter()-started})
    assert [r["logits"] for r in sessions[0]["rows"]]==[r["logits"] for r in sessions[1]["rows"]]
    assert all(s["revision"]==prior["revision"] for s in sessions)
    durable(args.output/"results.json",commitment|{"sessions":sessions})
    print("Two fresh isolated GPU readers matched both choices; both denied the sealed evaluator.",flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("worker","verify"))
    for key in ("model","private","reference","source","launcher","output"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--site",type=Path,action="append",default=[])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args=parser.parse_args()
    if args.mode=="worker":
        predict(args)
    else:
        verify(args)


if __name__=="__main__":
    main()
