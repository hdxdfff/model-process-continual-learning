"""Register numerical-transition histories and execute them on ModelProcess."""

from argparse import ArgumentParser
from collections import defaultdict, deque
from contextlib import contextmanager
from json import dumps, loads
from os import getpid
from pathlib import Path
from random import Random
from secrets import randbelow, token_hex
from sqlite3 import Error as SQLiteError
from subprocess import PIPE, Popen, check_output
from sys import executable, stdin, stderr
from time import monotonic

from model_process import ModelProcess, ProcessStore
from model_process.isolated_backend import IsolatedBackend, serve_backend
from model_process.store import canonical
from mpbench.h1_evaluator import Evaluator
from mpbench.h1_workload import LABELS, Task, _render
from mpbench.stream_ledger import open_stream
from scripts.model_process_cycle_workload import DELAY, TASKS, file_hash, put
from scripts.model_process_numeric_cell import ARMS, EMPTY, FILTER, REDUCE, VERSION, NumericalCell, inputs
from scripts.model_process_protocol_factor import compose, data, key, mapping
from scripts.run_h1_development import deliver
from scripts.run_model_process_delayed_qualification import example
from scripts.run_model_process_protocol_factor import exclusions
from scripts.run_model_process_step_feedback import best
from scripts.verify_model_process_cycle_study import read, semantics


REGIMES = ("original", "crossed")
SHEETS = ("public", "evaluator", "audit-public", "audit-private")
FILES = (
    "scripts/model_process_numeric_cell.py", "scripts/run_model_process_numeric_cell.py",
    "scripts/verify_model_process_numeric_cell.py", "scripts/model_process_protocol_factor.py",
    "scripts/run_model_process_protocol_factor.py", "scripts/run_model_process_delayed_qualification.py",
    "scripts/model_process_cycle_workload.py", "scripts/verify_model_process_cycle_study.py",
    "scripts/run_h1_development.py", "scripts/run_model_process_step_feedback.py",
    "src/model_process/isolated_backend.py", "src/model_process/runtime.py", "src/model_process/store.py",
    "src/model_process/neural.py", "src/mpbench/h1_evaluator.py", "src/mpbench/h1_workload.py",
    "src/mpbench/stream_ledger.py", "docs/model-process-numeric-cell.md",
)
RAG_LIMIT = 32


def hashes():
    return {name: file_hash(Path(name)) for name in FILES}


def encode(item):
    return canonical(item).decode()


def truth_trace(row):
    """Only the curator and independent release evaluator compute targets."""
    domain, parts = inputs(row)
    if domain == "dsl":
        start, moves = parts
        residues = [start]
        for rule, argument in moves:
            x = residues[-1]
            residues.append((x+argument, x-argument, x*argument)[rule] % 4)
        return residues[-1], {"residues": residues}
    reducer, filt, rows = parts
    value = EMPTY
    selected, previous, action = [], [], []
    for difference, candidate in rows:
        match = int(difference==4 if FILTER[filt]=="EQ" else difference>=4)
        take = int(value==EMPTY or (candidate>value if REDUCE[reducer]=="MAX" else candidate<value))
        selected.append(match)
        previous.append(value)
        action.append(take)
        if match and take:
            value = candidate
    return (0 if value==EMPTY else value%4), {"selected": selected, "previous": previous, "take": action}


def change_exposure(public, private, seen, seed, nonce):
    """Replace two thirds of existing table slots with crossed training combinations."""
    for row,target in zip(public["stream"], private["stream"], strict=True):
        raw = row["task"]
        if raw["domain"] != "table":
            continue
        # At the fixed update slot, table cycles are odd. Both new primitives
        # receive coverage there, while some original MAX/GE rows are retained.
        phase = (raw["cycle"]//2 + (row["index"]%TASKS)) % 3
        if phase == 0:
            continue
        operations = ("MAX","EQ") if phase==1 else ("MIN","GE")
        rng = Random(f"{VERSION}:crossed:{seed}:{nonce}:{row['index']}")
        for _ in range(20_000):
            fields, result = example(rng, "table", operations)
            if result%4 != target["digit"]:
                continue
            task = dict(raw, body=_render("table", raw["protocol"], fields))
            digit, shape, family = semantics(task)
            if shape not in seen:
                break
        else:
            raise RuntimeError("crossed training geometry is exhausted")
        seen.add(shape)
        assert digit == target["digit"]
        ident = key([VERSION,"crossed",seed,shape,row["index"],row["scope"]])[:32]
        row["task"] = dict(task, task_id=ident)
        target.update(task_id=ident, shape=shape, family=family)


def budget(cycles):
    total = cycles*TASKS
    return {"predict": total, "receipt_calls": total, "updates": cycles,
            "transition_rows": cycles*16, "audit": 98, "probes": 2, "retrieval_reads": total*RAG_LIMIT}


def register(args):
    assert not check_output(["git","status","--porcelain","--",*FILES], text=True).strip()
    assert len(args.prior_study) >= 3
    sources = args.prior_study
    if not args.engineering:
        assert args.pilot is not None and read(args.pilot/"verification.json")["verified"]
        assert read(args.pilot/"method.json")["files"] == hashes()
        sources = [*sources, args.pilot]
    seen, priors, inherited = exclusions(sources)
    cycles, count = (10,1) if args.engineering else (100,3)
    root = args.output
    root.mkdir()
    put(root/"excluded.json", sorted(seen))
    method = {"version":VERSION, "engineering":args.engineering, "files":hashes(),
              "commit":check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "cycles":cycles, "scope_count":cycles//5, "histories_per_regime":count, "arms":ARMS,
              "regimes":REGIMES, "delay":DELAY, "budget":budget(cycles), "prior":priors,
              "inherited_exclusions":inherited, "exclusion":file_hash(root/"excluded.json"),
              "primary":"unseen DSL compositions under identical local receipts and model budget",
              "crossed":"conditional generalization to MIN/EQ after partial MAX/EQ and MIN/GE exposure"}
    put(root/"method.json", method)
    cohorts, used = [], set()
    for regime in REGIMES:
        for _ in range(count):
            seed = 4_560_000_000+randbelow(80_000_000)
            while seed in used:
                seed = 4_560_000_000+randbelow(80_000_000)
            used.add(seed)
            nonce = token_hex(24)
            public, private, audit, held = data(seed, nonce, seen, cycles)
            if regime == "crossed":
                change_exposure(public,private,seen,seed,nonce)
            home = root/"cohorts"/str(seed)
            home.mkdir(parents=True)
            objects = {}
            for sheet, values in zip(SHEETS,(public,private,audit,held),strict=True):
                path = home/f"{sheet}.json"
                put(path,values)
                if sheet in ("evaluator","audit-private"):
                    path.chmod(0o600)
                objects[sheet] = file_hash(path)
            cohorts.append({"seed":seed, "regime":regime, "objects":objects})
    put(root/"registration.json", {"method":file_hash(root/"method.json"), "cohorts":cohorts})
    print("REGISTERED", file_hash(root/"registration.json"), [(e["regime"],e["seed"]) for e in cohorts],flush=True)


class NumericEvaluator(Evaluator):
    def __init__(self,args):
        super().__init__(args.private[0],args.database,args.digest)
        if file_hash(args.public)!=args.public_digest:
            raise ValueError("public receipt source changed")
        self.tasks = read(args.public)["stream"]

    def verify(self, db, step):
        answer = super().verify(db,step)
        row, verdict = self.tasks[step], self.stream[step]
        digit, trace = truth_trace(row)
        assert digit == verdict["digit"] and answer["verified_target"] == verdict["label"]
        answer["verified_target"] = encode({"id":verdict["task_id"], "scope":verdict["scope"],
            "digit":digit, "label":LABELS.index(verdict["label"]), "trace":trace})
        return answer


@contextmanager
def assessor(cohort, objects, database):
    argv = [executable,"-B","-m","scripts.run_model_process_numeric_cell","evaluator",
            "--private",str(cohort/"evaluator.json"),"--digest",objects["evaluator"],"--database",str(database),
            "--public",str(cohort/"public.json"),"--public-digest",objects["public"]]
    with Popen(argv,stdin=PIPE,stdout=PIPE,text=True) as child:
        def release(operation, attempt):
            child.stdin.write(dumps({"operation":operation,"attempt":attempt})+"\n")
            child.stdin.flush()
            line=child.stdout.readline()
            if not line:
                raise RuntimeError("receipt evaluator exited")
            response=loads(line)
            if "error" in response:
                raise ValueError(response["error"])
            return response["result"]
        try:
            yield release
        finally:
            child.stdin.close()


def run_evaluator(args):
    evaluator = NumericEvaluator(args)
    for line in stdin:
        try:
            response = {"result":evaluator.evaluate(loads(line))}
        except (KeyError,ValueError,TypeError,SQLiteError) as exc:
            response = {"error":str(exc)}
        print(dumps(response),flush=True)


def worker(args):
    import torch

    for path in args.private:
        try:
            path.read_bytes()
        except PermissionError:
            print("DENIED",path.name,file=stderr,flush=True)
        else:
            raise AssertionError(f"worker accessed {path.name}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    backend = NumericalCell(args.seed,args.arm)
    print("CPU READY",getpid(),file=stderr,flush=True)
    serve_backend(backend)


def worker_start(args,folder,seed,arm,index,forbidden, *, module="scripts.run_model_process_numeric_cell"):
    home = folder/"worker-scratch"
    home.mkdir(exist_ok=True)
    paths = ["/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom",
             args.source,*args.site,*args.library]
    env = {"PATH":"/usr/bin:/bin", "PYTHONUTF8":"1", "PYTHONPATH":":".join(map(str,(args.source/"src",args.source,*args.site))),
           "LD_LIBRARY_PATH":":".join(map(str,args.library)), "TMPDIR":str(home), "HOME":str(home),
           "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUDA_VISIBLE_DEVICES":"",
           "USER":"model-worker","TORCHINDUCTOR_CACHE_DIR":str(home/"inductor")}
    privileges = [*(f"r:{p}" for p in paths), f"w:{home}", "w:/dev/null"]
    command = ["unshare","--user","--map-root-user","--net",str(args.launcher),*privileges,
               "--","/usr/bin/python3","-S","-B","-m",module,"worker",
               "--seed",str(seed),"--arm",arm]
    for path in forbidden:
        command.extend(("--private",str(path)))
    log = folder/f"worker-{index}.log"
    with log.open("xb") as stream:
        backend = IsolatedBackend(command,cwd=args.source,env=env,stderr=stream,timeout=40)
    return backend,log


def learned_digest(backend):
    from hashlib import sha256

    return {name:sha256(value).hexdigest() for name,value in backend.snapshot().items()}


def numerics(item):
    domain, parts = inputs(item)
    if domain=="dsl":
        return domain, (parts[0],*(x for op in parts[1] for x in op))
    return domain, (parts[0],parts[1],*(x for row in parts[2] for x in row))


class ReleasedRetrieval:
    """A retrieval-only numerical comparator with an exact legal code posterior."""
    def __init__(self):
        self.window = defaultdict(lambda: deque(maxlen=RAG_LIMIT))
        self.codes = defaultdict(dict)
        self.next = 0

    def receive(self,row,packet):
        domain, vector = numerics(row)
        self.window[domain].append((vector,packet["digit"]))
        code = self.codes[packet["scope"]]
        assert code.setdefault(packet["digit"],packet["label"]) == packet["label"]
        self.next += 1

    def infer(self,item,base):
        domain, query = numerics(item)
        neighbors = sorted(self.window[domain],key=lambda pair:
                           sum(a!=b for a,b in zip(query,pair[0],strict=True)))[:4]
        votes = [0.5*x for x in base]
        for rank,(_,digit) in enumerate(neighbors,1):
            votes[digit] += 1/rank
        p = [round(v/sum(votes),12) for v in votes]
        return {"digit":p, "code":compose(p,mapping(self.codes[item["scope"]])),
                "reads":len(self.window[domain])}


def collect(ledger, verify, retrieval, items, clock):
    deliver(ledger,verify)
    if retrieval is None:
        return
    stop = min(len(items),max(0,clock-DELAY))
    for index in range(retrieval.next,stop):
        packet = loads(ledger.experience(index).target)
        retrieval.receive(items[index],packet)


def probe(ledger,process,row):
    operation = ledger.begin("probe",{"probes":1})
    out = process.infer(encode(row))
    ledger.finish(operation,{"probes":1},{"prediction":out})
    return out


def train(ledger,process,index):
    sample = ledger.experience(index)
    operation = ledger.begin("learn",{"updates":1,"transition_rows":16},step=index)
    process.observe(sample)
    result = process.learn(sample.episode_id,lambda _:{"registered_schedule":1.0},max_drop=0)
    assert result["accepted"] and result["metrics"]["steps"]==1
    measured = {"updates":1,"transition_rows":result["metrics"]["transition_rows"]}
    ledger.finish(operation,measured,{"metrics":result["metrics"]})
    return result["metrics"]


def session(args,registry,method,entry,arm):
    seed = entry["seed"]
    root = args.output
    cohort = root/"cohorts"/str(seed)
    objects = entry["objects"]
    assert file_hash(cohort/"public.json")==objects["public"]
    tasks = read(cohort/"public.json")["stream"]
    folder = root/"runs"/str(seed)/arm
    folder.mkdir(parents=True)
    store = ProcessStore(folder/"state")
    protected = [cohort/"evaluator.json",cohort/"audit-public.json",cohort/"audit-private.json",store.root/"metadata.sqlite"]
    ident = f"numeric-{seed}-{arm}"
    goals = {"registration":file_hash(root/"registration.json"),"regime":entry["regime"],"arm":arm}
    predictions, audited, sessions = [], [], []
    retrieval = ReleasedRetrieval() if arm=="frozen" else None
    cycles = method["cycles"]
    previous = None
    for block,(begin,end) in enumerate(((0,cycles//2),(cycles//2,cycles)),1):
        started=monotonic()
        backend,log = worker_start(args,folder,seed,arm,block,protected)
        with backend:
            if previous is None:
                process = ModelProcess.spawn(store,backend,ident,goals)
                put(folder/"initial.json",{"head":process.commit,"state":learned_digest(backend)})
            else:
                process = ModelProcess.resume(store,ident,backend)
                assert process.commit==previous["head"] and learned_digest(backend)==previous["state"]
            with open_stream(store,ident,[row["task"]["task_id"] for row in tasks],DELAY,method["budget"],goals) as ledger:
                assert ledger.snapshot()["cursor"]==begin*TASKS
                if previous is not None:
                    assert probe(ledger,process,tasks[0])==previous["witness"]
                with assessor(cohort,objects,store.root/"metadata.sqlite") as verify:
                    for cycle in range(begin,end):
                        first = cycle*TASKS
                        for index in range(first,first+TASKS):
                            collect(ledger,verify,retrieval,tasks,index)
                            row = tasks[index]
                            operation = ledger.begin("predict",{"predict":1,"retrieval_reads":RAG_LIMIT if retrieval else 0},step=index)
                            answer = process.infer(encode(row))
                            if retrieval:
                                answer["rag"] = retrieval.infer(row,answer["digit"])
                            action = LABELS[best(answer["code"])]
                            calls = answer["rag"]["reads"] if retrieval else 0
                            ledger.submit(operation,encode(row),action,{"predict":1,"retrieval_reads":calls})
                            predictions.append({"index":index,"head":process.commit,"answer":answer,"action":action})
                        collect(ledger,verify,retrieval,tasks,first+TASKS)
                        if arm!="frozen":
                            metric = train(ledger,process,first)
                            assert metric["source"]==tasks[first]["task"]["task_id"]
                    if end==cycles:
                        ledger.drain_clock()
                        collect(ledger,verify,retrieval,tasks,len(tasks)+DELAY)
                witness = None
                if end < cycles:
                    witness = probe(ledger,process,tasks[0])
                else:
                    source = cohort/"audit-public.json"
                    assert file_hash(source)==objects["audit-public"]
                    for row in read(source)["audit"]:
                        operation = ledger.begin("probe",{"audit":1})
                        answer = process.infer(encode(row))
                        if retrieval:
                            answer["rag"] = retrieval.infer(row,answer["digit"])
                        ledger.finish(operation,{"audit":1},{"id":row["task"]["task_id"],"digest":key(answer)})
                        audited.append(answer)
                    put(folder/"ledger.json",ledger.records())
                digest = learned_digest(backend)
                pid = backend.pid
                process.hibernate()
                counters = ledger.snapshot()
            assert not Path(f"/proc/{pid}").exists()
            notes = log.read_text()
            assert notes.count("DENIED ")==len(protected) and f"CPU READY {pid}" in notes
            previous = {"pid":pid,"begin":begin,"end":end,"head":process.commit,"state":digest,"witness":witness,
                        "log":file_hash(log),"spent":counters["measured"],"seconds":round(monotonic()-started,4)}
            sessions.append(previous)
            put(folder/f"session-{end:03d}.json",previous)
            print("CYCLES",entry["regime"],seed,arm,end,flush=True)
    assert sessions[0]["pid"]!=sessions[1]["pid"]
    put(folder/"forecasts.json",{"stream":predictions,"audit":audited})
    put(folder/"sealed.json",{"predictions":file_hash(folder/"forecasts.json"),"ledger":file_hash(folder/"ledger.json"),
                             "resume":sessions,"outputs":len(predictions)+len(audited)})


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","run","worker","evaluator"))
    for leaf in ("output","pilot","source","launcher","database","public"):
        parser.add_argument("--"+leaf,type=Path)
    for leaf in ("prior-study","site","library","private"):
        parser.add_argument("--"+leaf,type=Path,action="append",default=[])
    parser.add_argument("--digest")
    parser.add_argument("--public-digest")
    parser.add_argument("--engineering",action="store_true")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--arm",choices=ARMS)
    args=parser.parse_args()
    if args.mode=="worker":
        worker(args)
    elif args.mode=="evaluator":
        run_evaluator(args)
    elif args.mode=="register":
        register(args)
    else:
        method,registry = (read(args.output/name) for name in ("method.json","registration.json"))
        assert file_hash(args.output/"method.json")==registry["method"] and method["files"]==hashes()
        for entry in registry["cohorts"]:
            for arm in ARMS:
                if args.seed in (None,entry["seed"]) and args.arm in (None,arm):
                    session(args,registry,method,entry,arm)


if __name__=="__main__":
    main()
