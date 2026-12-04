"""Train independent skills and separate blinded predictions from their outcomes."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from json import loads
from os import pathsep
from pathlib import Path
from random import Random
from secrets import token_hex
from statistics import mean
from subprocess import PIPE, Popen, check_output
from sys import stdin, stdout
from time import monotonic

from scripts.autonomy_dual_project_isolated import durable, receive, send
from scripts.probe_factorial_bottleneck import QWEN2
from scripts.run_autonomy_dual_project import probability
from scripts.run_autonomy_v2_checkpoint_self_assessment import DIGITS, derive_answer, prompt, readout
from scripts.run_targeted_table_confirmatory_audit import new_table
from scripts.verify_autonomy_verified_value_replay import read, sha


DOCUMENT = "4e44da0e4e67238a9a0d7e5750adf43238598974a255c48a2d2ea60990dc885e"
HISTORIES = {"qualify": 6, "assay": 12}
STATES = ("sort", "filter")
TRAIN = 192
BATCH = 4
WIDTH = 256
SUPPORT = 4
CHECKPOINTS = (0, 1, 4)
AUDIT_SEED = 117284
BOOTSTRAPS = 20_000
FILES = (
    "docs/autonomy-v2-complementary-self-assessment.md",
    "scripts/run_autonomy_v2_complementary_self_assessment.py",
    "scripts/autonomy_legal_receipt_reliability.py",
    "scripts/study_autonomy_legal_receipt_reliability.py",
    "scripts/run_autonomy_v2_checkpoint_self_assessment.py",
    "scripts/autonomy_holdout_boundary.c",
    "scripts/run_targeted_table_confirmatory_audit.py",
    "scripts/run_targeted_table_development.py",
    "scripts/probe_factorial_bottleneck.py",
    "src/model_process/neural.py",
    "src/mpbench/h1_qwen.py",
)


def exercise(rng, family, label, seen):
    while True:
        data, rule, question = new_table(rng, family, label)
        mark = sha256(question.encode()).hexdigest()
        if mark not in seen:
            break
    seen.add(mark)
    assert derive_answer("table", family, data, rule) == label
    return {"id": mark, "family": family, "question": question}, str(label)


def lessons(nonce):
    seen = set()
    result = []
    for family, state in enumerate(STATES):
        rng = Random(f"complementary-v2-training:{nonce}:{family}")
        codes = list(DIGITS) * (TRAIN // len(DIGITS))
        rng.shuffle(codes)
        items = [exercise(rng,family,int(label),seen) for label in codes]
        result.append({"state":state,"items":[r | {"label":label} for r,label in items]})
    return result


def histories(nonce, phase, excluded):
    seen = set(excluded)
    rng = Random(f"complementary-v2:{phase}:{nonce}")
    histories, signed = [], {}
    for history in range(HISTORIES[phase]):
        parts = []
        for family in range(len(STATES)):
            order = list(DIGITS) * (2 + int(phase == "assay"))
            rng.shuffle(order)
            extra = SUPPORT if phase == "assay" else 0
            rows = [exercise(rng,family,int(label),seen) for label in order]
            signed.update((r["id"],label) for r,label in rows)
            parts.append({"support":[r for r,_ in rows[:extra]],"tests":[r for r,_ in rows[extra:]]})
        histories.append({"history":history,"families":parts})
    return histories, signed


def prepare(args):
    assert not check_output(["git","status","--porcelain","--",*FILES],text=True).strip()
    args.root.mkdir()
    nonce = token_hex(24)
    durable(args.root/"train.json",{"nonce":nonce,"lessons":lessons(nonce)})
    method = {"commit":check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "files":{name:sha(Path(name)) for name in FILES},"reference":DOCUMENT,
              "revision":QWEN2,"training":sha(args.root/"train.json"),"train_rows":TRAIN,"batch":BATCH,
              "width":WIDTH,"histories":HISTORIES,"states":list(STATES),"feedback":list(CHECKPOINTS),
              "bootstrap":[AUDIT_SEED,BOOTSTRAPS]}
    durable(args.root/"method.json",method)
    print("Frozen complementary self-assessment",sha(args.root/"method.json"),flush=True)


def train_one(net, torch, items):
    tokens = [net.tokenizer.encode(label,add_special_tokens=False) for label in DIGITS]
    assert all(len(t) == 1 for t in tokens) and len({t[0] for t in tokens}) == len(DIGITS)
    choices = torch.tensor([t[0] for t in tokens],device=net.device)
    prepared = []
    for item in items:
        user, prefix = prompt("solve",item["question"])
        ids = net.tokenizer.encode(net.prompt(user)+prefix,add_special_tokens=False)
        assert 0 < len(ids) <= WIDTH
        prepared.append(ids)
    parameters = [p for p in net.model.parameters() if p.requires_grad]
    assert parameters
    net.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    net.model.train()
    losses = []
    for i in range(0,len(items),BATCH):
        pack = prepared[i:i+BATCH]
        targets = [int(item["label"]) for item in items[i:i+BATCH]]
        ids = [[net.tokenizer.pad_token_id]*(WIDTH-len(x))+x for x in pack]
        masks = [[0]*(WIDTH-len(x))+[1]*len(x) for x in pack]
        net.fast_optimizer.zero_grad(set_to_none=True)
        scores = net.model(input_ids=torch.tensor(ids,device=net.device),
                           attention_mask=torch.tensor(masks,device=net.device),
                           use_cache=False,logits_to_keep=1).logits[:, -1]
        loss = torch.nn.functional.cross_entropy(scores.index_select(1,choices).float(),
                                                 torch.tensor(targets,device=net.device))
        assert torch.isfinite(loss)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        net.fast_optimizer.step()
        losses.append([round(float(loss.detach()),8),round(float(norm),8)])
    net.fast_optimizer.zero_grad(set_to_none=True)
    net.model.eval()
    net.model.gradient_checkpointing_disable()
    return {"losses":losses,"padded_training_tokens":len(items)*WIDTH,
            "actual_training_tokens":sum(map(len,prepared)),"number_of_examples":len(items)}


def save_weights(root,state,snapshot):
    folder = root/state
    folder.mkdir()
    for name, data in snapshot.items():
        with (folder/name).open("xb") as item:
            item.write(data)
    return {name:sha(folder/name) for name in snapshot}


def worker(args):
    import torch
    from scripts.run_targeted_table_development import backend

    for path in args.deny:
        try:
            path.read_bytes()
        except PermissionError:
            continue
        raise RuntimeError(f"protected ledger was readable: {path.name}")
    torch.manual_seed(821129)
    net = backend(args.model)
    send(stdout,{"base":net.base_ref.to_dict(),"device":torch.cuda.get_device_name(),"denied":len(args.deny),
                 "torch":torch.__version__})
    if args.phase == "train":
        initial = net.snapshot()
        send(stdout,save_weights(args.weights,"initial",initial))
        for state in STATES:
            request = receive(stdin)
            assert request["state"] == state and len(request["items"]) == TRAIN
            net.restore(initial)
            began = monotonic()
            torch.cuda.reset_peak_memory_stats()
            evidence = train_one(net,torch,request["items"])
            snapshot = save_weights(args.weights,state,net.snapshot())
            send(stdout,evidence | {"objects":snapshot,"peak":torch.cuda.max_memory_allocated(),
                                    "seconds":round(monotonic()-began,6)})
        assert not receive(stdin)
        return
    manifest = read(args.weights/"manifest.json")
    assert manifest["base"] == net.base_ref.to_dict()
    state = None
    for line in stdin:
        request = loads(line)
        if not request:
            return
        if state != request["state"]:
            state = request["state"]
            objects = manifest["weights"][state]
            snapshot = {n:(args.weights/state/n).read_bytes() for n in objects}
            assert {n:sha256(v).hexdigest() for n,v in snapshot.items()} == objects
            net.restore(snapshot)
        mode = "predict" if args.phase == "assay-predict" else "solve"
        reply = readout(net,torch,mode,request["questions"])
        sig = sha256(net.snapshot()["adapters.safetensors"]).hexdigest()
        assert sig == objects["adapters.safetensors"]
        send(stdout,reply | {"adapter":sig})


@contextmanager
def isolated(args, phase, protect):
    scratch = args.root/f"device-{phase}"
    scratch.mkdir()
    weights = args.root/"weights"
    roots = [args.source,args.model.parent.parent,*args.site,
             *(Path(n) for n in ("/usr","/lib","/lib64","/etc/ld.so.cache","/proc","/sys","/dev/urandom"))]
    readable = [*roots,weights,scratch]
    assert all(path.is_file() and not any(path.is_relative_to(p) for p in readable) for path in protect)
    granted = [f"r:{root}" for root in roots] + [f"{'w' if phase == 'train' else 'r'}:{weights}",f"w:{scratch}"]
    argv = ["unshare","--user","--map-root-user","--pid","--net","--mount-proc","--fork",
            str(args.launcher),*granted,"w:/dev/dxg","w:/dev/null","--","/usr/bin/python3","-S","-B","-m",
            "scripts.run_autonomy_v2_complementary_self_assessment","worker","--phase",phase,
            "--model",str(args.model),"--weights",str(weights)]
    for path in protect:
        argv.extend(("--deny",str(path)))
    env = {"PATH":"/usr/bin:/bin","TMPDIR":str(scratch),"XDG_CACHE_HOME":str(scratch),
           "PYTHONUNBUFFERED":"1","PYTHONPATH":pathsep.join(map(str,(args.source/"src",args.source,*args.site))),
           "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8",
           "LD_LIBRARY_PATH":"/usr/lib/wsl/lib","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
           "HF_HOME":str(scratch/"hf"),"TORCHINDUCTOR_CACHE_DIR":str(scratch/"torchinductor")}
    with (args.root/f"worker-{phase}.log").open("x") as log, Popen(
        argv,cwd=args.source,env=env,stdin=PIPE,stdout=PIPE,stderr=log,text=True
    ) as process:
        try:
            device = receive(process.stdout)
            assert device["denied"] == len(protect) and device["base"]["revision"] == QWEN2
            yield process, device
            send(process.stdin,[])
            assert process.wait(timeout=30) == 0
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise


def run_train(args):
    root = args.root
    method = read(root/"method.json")
    train = read(root/"train.json")
    assert method["training"] == sha(root/"train.json") and train["lessons"] == lessons(train["nonce"])
    (root/"weights").mkdir()
    with isolated(args,"train",[root/"method.json",root/"train.json"]) as (process,device):
        saved = {"initial":receive(process.stdout)}
        ledger = {}
        for request in train["lessons"]:
            send(process.stdin,request)
            result = receive(process.stdout)
            name = request["state"]
            ledger[name] = result
            saved[name] = result["objects"]
            print("Trained",name,len(result["losses"]),result["seconds"],result["peak"],flush=True)
    assert len({v["adapters.safetensors"] for v in saved.values()}) == len(saved)
    durable(root/"weights/manifest.json",{"base":device["base"],"weights":saved})
    durable(root/"training-ledger.json",{"method":sha(root/"method.json"),"device":device,"ledger":ledger,
                                        "weights":sha(root/"weights/manifest.json")})


def materialize(root, phase):
    weights = sha(root/"weights/manifest.json")
    excluded = {r["id"] for course in read(root/"train.json")["lessons"] for r in course["items"]}
    if phase == "assay":
        assert read(root/"qualify.json")["weights"] == weights
        excluded.update(read(root/"qualify-private.json")["labels"])
    nonce = token_hex(24)
    data, labels = histories(nonce,phase,excluded)
    public, private = root/f"{phase}-public.json", root/f"{phase}-private.json"
    durable(public,data)
    durable(private,{"nonce":nonce,"labels":labels})
    private.chmod(0o600)
    durable(root/f"{phase}-input.json",{"weights":weights,"public":sha(public),"private":sha(private),
                                      "method":sha(root/"method.json")})
    return data


def think(query, bits):
    if not bits:
        return query
    records = "; ".join(f"earlier item {i}: {'passed' if bit else 'failed'}"
                        for i,bit in enumerate(bits,1))
    return ("The following are delayed pass/fail receipts for your own previous work in this task family. "
            "Only the question below will appear in the answering branch.\n"
            f"{records}.\n\n{query}")


def predict_batch(args, phase, prompts, protected):
    result = {}
    parent = args.root/f"{phase}.json"
    with isolated(args,phase,protected) as (process,device):
        for state in STATES:
            questions = prompts[state]
            send(process.stdin,{"state":state,"questions":questions})
            result[state] = receive(process.stdout)
            print(phase,state,len(questions),len(result[state]["batches"]),flush=True)
    durable(parent,{"device":device,"readouts":result})
    return result


def flatten(records, key):
    return [row for history in records for family in history["families"] for row in family[key]]


def answer(record):
    return max(zip(DIGITS,record["logits"],strict=True),key=lambda pair:pair[1])[0]


def same_prompts(items):
    questions = [r["question"] for r in items]
    return {s:questions for s in STATES}


def sealed_dataset(root,phase):
    public, private = root/f"{phase}-public.json", root/f"{phase}-private.json"
    lock = read(root/f"{phase}-input.json")
    assert lock == {"weights":sha(root/"weights/manifest.json"),"public":sha(public),"private":sha(private),
                    "method":sha(root/"method.json")}
    return read(public),read(private)["labels"]


def qualify(args):
    root = args.root
    data = materialize(root,"qualify")
    private = root/"qualify-private.json"
    protected = [private,root/"method.json",root/"train.json"]
    rows = flatten(data,"tests")
    captured = predict_batch(args,"qualify-solve",same_prompts(rows),protected)
    labels = read(private)["labels"]
    correct = {s:[answer(r) == labels[q["id"]] for q,r in zip(rows,captured[s]["rows"],strict=True)] for s in STATES}
    summary = [[sum(k for s in STATES for q,k in zip(rows,correct[s],strict=True) if q["family"] == i),
                 2*sum(q["family"] == i for q in rows)] for i in range(len(STATES))]
    durable(root/"qualify.json",{"weights":sha(root/"weights/manifest.json"),"summary":summary,
                                "capture":sha(root/"qualify-solve.json"),"input":sha(root/"qualify-input.json")})


def assay(args):
    root = args.root
    data = materialize(root,"assay")
    private = root/"assay-private.json"
    protected = [private,root/"method.json",root/"train.json",root/"qualify-private.json"]
    supports = flatten(data,"support")
    observed = predict_batch(args,"assay-support",same_prompts(supports),protected)
    labels = read(private)["labels"]
    receipts = {}
    for s in STATES:
        receipts[s] = [[i%SUPPORT+4,q["id"],answer(r) == labels[q["id"]]] for i,(q,r) in
                       enumerate(zip(supports,observed[s]["rows"],strict=True))]
    durable(root/"assay-receipts.json",receipts)
    queries = {s:[] for s in STATES}
    for i,history in enumerate(data):
        for f,group in enumerate(history["families"]):
            begin = (i*len(STATES)+f)*SUPPORT
            for q in group["tests"]:
                for clock in (3,4,7):
                    for state in STATES:
                        reports = receipts[state][begin:begin+SUPPORT]
                        bits = [bit for arrives,_,bit in reports if arrives <= clock]
                        assert len(bits) == clock-3
                        queries[state].append(think(q["question"],bits))
    predict_batch(args,"assay-predict",queries,protected)
    durable(root/"assay-predict-seal.json",{"input":sha(root/"assay-input.json"),
                                           "receipts":sha(root/"assay-receipts.json"),
                                           "capture":sha(root/"assay-predict.json")})
    predict_batch(args,"assay-solve",same_prompts(flatten(data,"tests")),
                  [*protected,root/"assay-predict.json",root/"assay-predict-seal.json",
                   root/"assay-receipts.json",root/"assay-support.json"])
    durable(root/"assay-solve-seal.json",{"input":sha(root/"assay-input.json"),
                                         "prediction":sha(root/"assay-predict-seal.json"),
                                         "capture":sha(root/"assay-solve.json")})


def verify_readouts(root,phase,manifest,length,denied):
    result = read(root/f"{phase}.json")
    assert result["device"]["base"] == manifest["base"] and result["device"]["denied"] == denied
    costs = {k:0 for k in ("forwards","batches","tokens","peak")}
    captured = result["readouts"]
    for state in STATES:
        section = captured[state]
        assert len(section["rows"]) == length
        assert section["adapter"] == manifest["weights"][state]["adapters.safetensors"]
        assert sum(n for n,_ in section["batches"]) == length
        fields = [r["tokens"] for r in section["rows"]]
        assert sum(fields) == sum(n*i for n,i in section["batches"])
        alphabet = 5 if phase == "assay-predict" else 4
        assert all(len(r["logits"]) == alphabet and len(r["prompt"]) == 64 and 0 < r["tokens"] <= 1024
                   for r in section["rows"])
        costs["forwards"] += length
        costs["batches"] += len(section["batches"])
        costs["tokens"] += sum(fields)
        costs["peak"] = max(costs["peak"],section["peak"])
    if phase != "assay-predict":
        a,b = (captured[s]["rows"] for s in STATES)
        assert [(r["prompt"],r["tokens"]) for r in a] == [(r["prompt"],r["tokens"]) for r in b]
    return {s:captured[s]["rows"] for s in STATES}, costs


def bootstrap(data,names):
    n = len(data)
    rng = Random(AUDIT_SEED)
    draws = [tuple(rng.randrange(n) for _ in data) for _ in range(BOOTSTRAPS)]
    stats = {}
    for i,name in enumerate(names):
        history = [part[i] for part in data]
        simulated = sorted(sum(history[j] for j in draw)/n for draw in draws)
        stats[name] = {"effect":mean(history),"95":[simulated[499],simulated[19499]],"by_history":history}
    return stats


def check_questions(root, training):
    excluded = {x["id"] for course in training for x in course["items"]}
    values = []
    for phase in HISTORIES:
        records, labels = sealed_dataset(root,phase)
        hidden = read(root/f"{phase}-private.json")
        assert (records,labels) == histories(hidden["nonce"],phase,excluded)
        excluded.update(labels)
        values.append((records,labels))
    return values


def review(args):
    root = args.root
    method = read(root/"method.json")
    assert method["files"] == {name:sha(Path(name)) for name in FILES}
    manifest = read(root/"weights/manifest.json")
    training = read(root/"train.json")
    assert method["training"] == sha(root/"train.json") and training["lessons"] == lessons(training["nonce"])
    train = read(root/"training-ledger.json")
    assert train["method"] == sha(root/"method.json") and train["weights"] == sha(root/"weights/manifest.json")
    assert train["device"]["denied"] == 2 and train["device"]["base"] == manifest["base"]
    for state,digests in manifest["weights"].items():
        assert all(sha(root/"weights"/state/n) == h for n,h in digests.items())
        if state in STATES:
            bill = train["ledger"][state]
            assert bill["objects"] == digests and len(bill["losses"]) == TRAIN//BATCH
            assert bill["padded_training_tokens"] == TRAIN*WIDTH and bill["number_of_examples"] == TRAIN
    (dev, dev_labels),(test,test_labels) = check_questions(root,training["lessons"])
    qrows, scost = verify_readouts(root,"qualify-solve",manifest,16*len(dev),3)
    correct = [[answer(r) == dev_labels[q["id"]] for q,r in
                zip(flatten(dev,"tests"),qrows[state],strict=True)] for state in STATES]
    qualified = read(root/"qualify.json")
    assert qualified["capture"] == sha(root/"qualify-solve.json") and qualified["input"] == sha(root/"qualify-input.json")
    rates = []
    dev_analysis = {}
    for family in range(len(STATES)):
        scores = []
        for i in range(len(dev)):
            start = 16*i + 8*family
            scores.append(tuple(mean(r[start:start+8]) for r in correct))
        c = sum(sum(x)*8 for x in scores)
        assert qualified["summary"][family] == [c,16*len(dev)]
        rates.append((c+1)/(16*len(dev)+2))
        dev_analysis[STATES[family]] = {"correct":[round(sum(x)*8) for x in zip(*scores,strict=True)],
                                       "n_per_state":8*len(dev),
                                       "gap":bootstrap([[row[family]-row[1-family]] for row in scores],("gap",))["gap"]}
    assert read(root/"assay-predict-seal.json") == {
        "input":sha(root/"assay-input.json"),"receipts":sha(root/"assay-receipts.json"),
        "capture":sha(root/"assay-predict.json"),
    }
    assert read(root/"assay-solve-seal.json") == {
        "input":sha(root/"assay-input.json"),"prediction":sha(root/"assay-predict-seal.json"),
        "capture":sha(root/"assay-solve.json"),
    }
    support, ucost = verify_readouts(root,"assay-support",manifest,8*len(test),4)
    pred, pcost = verify_readouts(root,"assay-predict",manifest,16*len(test)*len(CHECKPOINTS),4)
    solve, tcost = verify_readouts(root,"assay-solve",manifest,16*len(test),8)
    receipts = read(root/"assay-receipts.json")
    for state in STATES:
        assert receipts[state] == [[i%SUPPORT+4,q["id"],answer(row) == test_labels[q["id"]]]
                                   for i,(q,row) in enumerate(zip(flatten(test,"support"),support[state],strict=True))]
    metrics = ("correct_sort","correct_filter","family_expert_gain","own_brier","swap_gain",
               "public_brier","brier_gain_public","feedback_only_brier","mean_probability")
    groups = {k:defaultdict(list) for k in (*STATES,"all")}
    for h,history in enumerate(test):
        hist = defaultdict(list)
        for i,family in enumerate(history["families"]):
            for j,item in enumerate(family["tests"]):
                idx = h*16+i*8+j
                y = [answer(solve[s][idx]) == test_labels[item["id"]] for s in STATES]
                prior = rates[i]
                for k,n in enumerate(CHECKPOINTS):
                    p_index = idx*len(CHECKPOINTS)+k
                    own = [probability(pred[s][p_index]) for s in STATES]
                    left = (h*2+i)*SUPPORT
                    visible = [[bit for t,_,bit in receipts[s][left:left+SUPPORT] if t <= n+3] for s in STATES]
                    assert all(len(v) == n for v in visible)
                    if visible[0] == visible[1]:
                        assert pred[STATES[0]][p_index]["prompt"] == pred[STATES[1]][p_index]["prompt"]
                    external = [(4*prior+sum(events))/(4+n) for events in visible]
                    self_loss = mean((p-a)**2 for p,a in zip(own,y,strict=True))
                    wrong_loss = mean((p-a)**2 for p,a in zip(own[::-1],y,strict=True))
                    flat = mean((prior-a)**2 for a in y)
                    external_loss = mean((p-a)**2 for p,a in zip(external,y,strict=True))
                    row = (*y,int(y[i])-int(y[1-i]),self_loss,wrong_loss-self_loss,flat,
                           flat-self_loss,external_loss,mean(own))
                    hist[STATES[i],n].append(row)
                    hist["all",n].append(row)
        for (group,n),rows in hist.items():
            groups[group][n].append([mean(x) for x in zip(*rows,strict=True)])
    analysis = {g:{str(n):bootstrap(records,metrics) for n,records in source.items()}
                for g,source in groups.items()}
    readiness = all(rows["gap"]["effect"] >= .05 and rows["gap"]["95"][0] > 0.
                    for rows in dev_analysis.values()) and analysis["all"]["0"]["swap_gain"]["95"][0] > 0.
    durable(root/"result.json",{"method":sha(root/"method.json"),"weights":sha(root/"weights/manifest.json"),
                                "ledger":sha(root/"training-ledger.json"),"qualify":dev_analysis,
                                "ready":readiness,"diagnostics":analysis,"prior":rates,
                                "cost":{"qualify":scost,"support":ucost,"predict":pcost,"solve":tcost}})
    print("Qualification",[(s,d["correct"],d["gap"]["95"]) for s,d in dev_analysis.items()],flush=True)
    for n in CHECKPOINTS:
        values = analysis["all"][str(n)]
        print("Feedback",n,{k:(values[k]["effect"],values[k]["95"]) for k in metrics},flush=True)
    print("Ready",readiness,flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("prepare","train","qualify","assay","review","worker"))
    for name in ("root","source","launcher","model","weights"):
        cli.add_argument(f"--{name}",type=lambda x:Path(x).resolve())
    cli.add_argument("--phase")
    for name in ("deny","site"):
        cli.add_argument(f"--{name}",action="append",type=lambda x:Path(x).resolve(),default=[])
    args = cli.parse_args()
    {"prepare":prepare,"train":run_train,"qualify":qualify,"assay":assay,"review":review,
     "worker":worker}[args.command](args)
