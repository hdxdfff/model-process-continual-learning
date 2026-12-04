"""Validate controller-owned persistence with a separately sandboxed backend."""

from argparse import ArgumentParser
from hashlib import sha256
from os import getpid, kill
from pathlib import Path
from signal import SIGKILL
from sys import stderr

from model_process import BaseRef, Conflict, Experience, ModelProcess, ProcessStore
from model_process.isolated_backend import BackendUnavailable, IsolatedBackend, serve_backend
from scripts.model_process_cycle_workload import put
from scripts.verify_model_process_cycle_study import read


class FixtureBackend:
    base_ref=BaseRef("fixture-arithmetic","one","0"*64)

    def __init__(self):
        self.value=0

    def snapshot(self):
        return {"value":str(self.value).encode()}

    def restore(self,snapshot):
        self.value=int(snapshot["value"])

    def infer(self,observation):
        return [observation,self.value]

    def update_fast(self,examples,steps):
        self.value+=steps
        return {"steps":steps,"examples":len(examples)}

    def consolidate(self,examples,steps):
        return self.update_fast(examples,steps)

    def unload(self):
        return None


def worker(args):
    for item in args.private:
        try:
            item.read_bytes()
        except PermissionError:
            print("Kernel denied controller file",item.name,flush=True,file=stderr)
        else:
            raise AssertionError("worker had controller file access")
    if args.model:
        import torch
        from scripts.model_process_cycle_backend import CycleBackend
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        backend=CycleBackend(args.model,27183,True)
    else:
        backend=FixtureBackend()
    serve_backend(backend)


def seal(snapshot):
    return {k:sha256(v).hexdigest() for k,v in snapshot.items()}


def check(args):
    root=args.output
    root.mkdir()
    scratch=root/"worker-tmp"
    private=root/"controller-only"
    scratch.mkdir()
    private.mkdir()
    marker=private/"evaluator.json"
    put(marker,{"owner":"isolated engineering fixture"})
    store=ProcessStore(private/"store")
    sqlite=store.root/"metadata.sqlite"
    assert marker.read_bytes() and sqlite.stat().st_size
    rights=["r:/usr","r:/lib","r:/lib64","r:/etc/ld.so.cache","r:/proc","r:/sys",
            "r:/dev/urandom","w:/dev/null","w:"+str(scratch),"r:"+str(args.source)]
    python_path=[args.source/"src",args.source]
    if args.model:
        rights+=["r:"+str(args.model.parent.parent),"w:/dev/dxg"]
        rights+=["r:"+str(item) for item in args.site]
        python_path+=args.site
    command=["unshare","--user","--map-root-user","--net",str(args.launcher),*rights,"--","/usr/bin/python3",
             "-S","-B","-m","scripts.check_model_process_isolated_backend","worker",
             "--private",str(marker),"--private",str(sqlite)]
    if args.model:
        command+=["--model",str(args.model)]
        test=read(args.ledger)["submissions"][1]
        prompt,answer=test["observation"],test["receipt"]["verified_target"]
        assert test["release_clock"]>=test["step"]+1 and test["receipt"]["verified_target"]
    else:
        prompt,answer="fixture release","A"
    env={"PATH":"/usr/bin:/bin","PYTHONPATH":":".join(map(str,python_path)),"TMPDIR":str(scratch),
         "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","LD_LIBRARY_PATH":"/usr/lib/wsl/lib",
         "CUBLAS_WORKSPACE_CONFIG":":4096:8","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
         "TOKENIZERS_PARALLELISM":"false","PYTHONUTF8":"1"}
    if args.model:
        env["TORCHINDUCTOR_CACHE_DIR"]=str(scratch/"torchinductor")
    identity="split-runtime"
    workers=[]
    with (root/"worker-1.log").open("xb") as note, IsolatedBackend(
        command,cwd=args.source,env=env,stderr=note,timeout=55) as first:
        assert first.pid==first.worker_pid and first.pid!=getpid()
        workers.append(first.pid)
        process=ModelProcess.spawn(store,first,identity,goals={"fixture":"kernel-separated controller"})
        initial=process.commit
        initial_state=seal(first.snapshot())
        initial_prediction=process.infer(prompt)
        for event,approve in (("reject",False),("accept",True)):
            exp=Experience(event,identity,process.commit,prompt,("update",),"released fixture",
                           1.,"authority","released input",True,answer)
            process.observe(exp)
            measurements=iter((0.,0. if approve else -1.))
            record=process.learn(event,lambda _:{"transaction":next(measurements)},steps=1,max_drop=0.)
            assert record["accepted"]==approve
            if not approve:
                assert process.commit==initial and seal(first.snapshot())==initial_state
        committed=process.commit
        state=seal(first.snapshot())
        prediction=process.infer(prompt)
        assert committed!=initial and state!=initial_state and store.process(identity)["head"]==committed
        exp=Experience("interrupted",identity,committed,prompt,("update",),"released fixture",
                       1.,"authority","released input",True,answer)
        process.observe(exp)
        measured=0
        interrupted={}

        def fail_between_training_and_publication(model):
            nonlocal measured
            measured+=1
            if measured==1:
                return {"transaction":0.}
            interrupted.update(seal(model.snapshot()))
            assert interrupted!=state
            kill(first.pid,SIGKILL)
            raise BackendUnavailable("fixture killed the worker before publication")

        try:
            process.learn(exp.episode_id,fail_between_training_and_publication,steps=1,max_drop=0.)
        except BackendUnavailable:
            assert measured==2 and interrupted
        else:
            raise AssertionError("failed candidate was published")
        assert store.process(identity)["head"]==committed
        assert not store.experience(identity,exp.episode_id)[1]
        try:
            process.infer(prompt)
        except BackendUnavailable:
            pass
        else:
            raise AssertionError("a dead worker returned a forecast")
    with (root/"worker-2.log").open("xb") as note, IsolatedBackend(
        command,cwd=args.source,env=env,stderr=note,timeout=55) as second:
        assert second.pid==second.worker_pid and second.pid not in workers
        workers.append(second.pid)
        restored=ModelProcess.resume(store,identity,second)
        assert restored.commit==committed and seal(second.snapshot())==state
        assert restored.infer(prompt)==prediction
        try:
            process.infer(prompt)
        except Conflict:
            pass
        else:
            raise AssertionError("stale controller was not fenced")
        restored.rollback(initial)
        assert seal(second.snapshot())==initial_state and restored.infer(prompt)==initial_prediction
        restored.hibernate()
        assert store.process(identity)["status"]=="HIBERNATED"
    for i in (1,2):
        log=(root/f"worker-{i}.log").read_text(errors="replace")
        assert log.count("Kernel denied controller file")==2
    put(root/"result.json",{"reference":str(args.model) if args.model else "fixture","controller":getpid(),
        "workers":workers,"blocked_reads":4,"rejected_rollback":True,"dead_worker_fenced":True,
        "restored_snapshot":state,"interrupted_candidate":interrupted,"failed_candidate_published":False,
        "fault_stage":"after-update-before-publication","explicit_rollback":True,"hibernated":True,"base":restored.backend.base_ref.to_dict()})
    print(read(root/"result.json"),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("worker","check"))
    p.add_argument("--model",type=Path)
    p.add_argument("--private",type=Path,action="append",default=[])
    p.add_argument("--source",type=Path)
    p.add_argument("--site",type=Path,action="append",default=[])
    p.add_argument("--output",type=Path)
    p.add_argument("--launcher",type=Path)
    p.add_argument("--ledger",type=Path)
    a=p.parse_args()
    if a.phase=="worker":
        worker(a)
    else:
        check(a)
